// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::VecDeque;
use std::sync::{
    Arc,
    atomic::{AtomicU32, Ordering::Relaxed},
};
use std::time::Duration;

use dynamo_backend_common::LLMEngine;
use dynamo_backend_common::kv_publisher::zmq_listener::{DecodedZmqKvBatch, decode_zmq_kv_batch};
use dynamo_kv_events::zmq_wire::{BlockHashValue, KvCacheSpecKind, Locality, RawKvEvent};
use dynamo_kv_hashing::routing::compute_block_hash_for_seq;
use dynamo_mocker::services::zmq_events::WriterObservation;
use dynamo_runtime::transports::zmq::sockets::{
    SubSocket, connect_sub_socket_with_monitor, multipart_message,
};
use dynamo_vllm::VllmEngine;
use futures::StreamExt;
use gdl::{ChangeKind, Coverage, Stamp};
use gdl_cache::{Edit, KvBlock, Observation, ResidentChange, SourceKind, WorkerLoad, unix_ms};
use gdl_routing::{Committed, Cut, EventPublisher, ManagedAppendError, RebuildPublisher};
use tokio::time::{Instant, MissedTickBehavior, interval};
use tokio_util::sync::CancellationToken;

use crate::{MODEL, STARTUP_TIMEOUT, node_error, transfer::Mirror};

#[cfg(test)]
mod tests;

const HEARTBEAT: Duration = Duration::from_millis(100);
// Native batches include tokens. A full Mocker can send 512 × 1,024
// five-byte token IDs plus metadata before we reduce them to hashes.
const MAX_BATCH_BYTES: usize = 4 * 1024 * 1024;
const MAX_EDITS: usize = 8192;
const CURSORS: usize = 2048;

/// The sole native cursor owner. The materialized state lives behind the
/// log handle. No broker wait or image construction runs in this loop.
struct Cache<F> {
    publish: Option<F>,
    block_size: u32,
    stamp: Stamp,
    sequence: Option<u64>,
    controlled: bool,
    evidence: Option<Observation>,
    // A barrier can complete on another task before or after the last
    // covered batch. Resolve it at that exact cut, including no-op batches.
    cuts: VecDeque<(Option<u64>, Stamp)>,
    sample: u64,
    counts: Counts,
}

impl<F: FnMut(ResidentChange) -> Result<Committed<Cut>, ManagedAppendError>> Cache<F> {
    fn new(block_size: u32, attachment: u64, controlled: bool, publish: F) -> Self {
        let mut cache = Self {
            publish: Some(publish),
            block_size,
            controlled,
            stamp: Stamp {
                scope: SourceKind::Device.scope(block_size),
                attachment,
                ..Default::default()
            },
            sequence: None,
            evidence: None,
            cuts: VecDeque::new(),
            sample: 0,
            counts: Counts::default(),
        };
        // Even a new empty worker must identify its source. A broker
        // subscription handshake alone cannot establish complete coverage.
        if controlled {
            // The controlled writer is attached before the empty Mocker
            // accepts requests. Even this base needs a matching barrier.
            cache.stamp.generation = 1;
            cache.record(ChangeKind::Clear, vec![]);
        } else {
            cache.invalidate();
        }
        cache.save();
        cache
    }

    fn load(&mut self, active_requests: u32) -> WorkerLoad {
        self.sample = self.sample.checked_add(1).unwrap_or_else(|| {
            self.retire();
            u64::MAX
        });
        WorkerLoad {
            model: MODEL.into(),
            block_size: self.block_size,
            active_requests,
            observation: self.sample,
            sampled_ms: unix_ms(),
            healthy: self.publish.is_some(),
            watermark: self.stamp,
            evidence: self.evidence,
        }
    }

    fn commit(
        &mut self,
        stamp: Stamp,
        kind: ChangeKind,
        edits: Vec<Edit>,
    ) -> Result<(), ManagedAppendError> {
        let publish = self.publish.as_mut().ok_or(ManagedAppendError::Stopped)?;
        // The live copy can be skipped. Both successes already changed the index.
        let committed = publish(ResidentChange { stamp, kind, edits })?;
        self.stamp = committed.position.stamp;
        Ok(())
    }

    fn retire(&mut self) {
        self.publish = None;
        self.evidence = None;
        self.cuts.clear();
    }

    fn invalidate(&mut self) {
        self.invalidate_after(self.stamp.generation);
    }

    fn invalidate_after(&mut self, observed: u64) {
        if self.publish.is_none() {
            return;
        }
        self.evidence = None;
        self.cuts.clear();
        let Some(generation) = self.stamp.generation.max(observed).checked_add(1) else {
            self.retire();
            return;
        };
        let stamp = Stamp {
            generation,
            revision: 0,
            coverage: Coverage::Observed,
            ..self.stamp
        };
        if let Err(error) = self.commit(stamp, ChangeKind::Invalidate, vec![]) {
            tracing::warn!(%error, "Dynamite KV invalidation refused, retiring publisher");
            self.retire();
        }
    }

    fn record(&mut self, kind: ChangeKind, edits: Vec<Edit>) -> bool {
        let Some(revision) = self.stamp.revision.checked_add(1) else {
            self.invalidate();
            return false;
        };
        let mut next = Stamp {
            revision,
            ..self.stamp
        };
        if kind == ChangeKind::Clear {
            next.coverage = Coverage::Complete;
        }
        match self.commit(next, kind, edits) {
            Ok(()) => true,
            Err(error) => {
                tracing::warn!(%error, ?kind, "Dynamite KV mutation refused");
                match error {
                    // The event stream cannot prove which edits the other
                    // cut covers. Never renumber or resubmit this batch.
                    ManagedAppendError::StampMismatch { current }
                    | ManagedAppendError::NeedsRecovery { current, .. } => {
                        self.invalidate_after(current.stamp.generation);
                    }
                    ManagedAppendError::Stopped => self.retire(),
                }
                false
            }
        }
    }

    fn save(&mut self) {
        if self.controlled && self.publish.is_some() {
            if self.cuts.len() == CURSORS {
                self.cuts.pop_front();
            }
            self.cuts.push_back((self.sequence, self.stamp));
        }
    }

    fn observe(&mut self, proof: &WriterObservation) -> gdl::Result<Option<Observation>> {
        if self.publish.is_none()
            || !self.controlled
            || proof.id == 0
            || self.evidence.is_some_and(|e| e.id >= proof.id)
        {
            return Err(gdl::Error::node("invalid KV writer observation"));
        }
        if proof.cursor > self.sequence {
            self.evidence = None;
            return Ok(None);
        }
        let stamp = self
            .cuts
            .iter()
            .rev()
            .find_map(|(cursor, stamp)| (*cursor == proof.cursor).then_some(*stamp))
            .ok_or_else(|| gdl::Error::node("KV observation crossed a lost batch or expired"))?;
        let observation = Observation {
            id: proof.id,
            captured_ms: proof.captured_ms,
            cursor: proof.cursor,
            stamp,
        };
        self.evidence = Some(observation);
        Ok(Some(observation))
    }

    fn receive(&mut self, message: tmq::Multipart) {
        if message.iter().map(|f| f.len()).sum::<usize>() > MAX_BATCH_BYTES {
            self.invalidate();
            tracing::warn!("Dynamite rejected an oversized KV batch");
            return;
        }
        match decode_zmq_kv_batch(multipart_message(message)) {
            Ok(decoded) => self.ingest(decoded),
            Err(error) => {
                self.invalidate();
                tracing::warn!(%error, "Dynamite failed to decode KV batch");
            }
        }
    }

    fn ingest(&mut self, decoded: DecodedZmqKvBatch) {
        if self.publish.is_none() || !matches!(decoded.batch.data_parallel_rank, None | Some(0)) {
            return;
        }
        let sequence = decoded.source_cursor;
        let previous = self.sequence;
        if previous.map_or(sequence != 0, |last| last.checked_add(1) != Some(sequence)) {
            self.counts.gaps += 1;
            self.invalidate();
            tracing::warn!(?previous, sequence, "Dynamite KV sequence gap");
            if previous.is_some_and(|last| sequence <= last) {
                return;
            }
        }
        self.sequence = Some(sequence);
        self.counts.batches += 1;
        let mut change = Mutation::default();
        for event in decoded.batch.events {
            if !change.apply(event, self.block_size) {
                self.invalidate();
                tracing::warn!(
                    sequence,
                    "Dynamite rejected a malformed or oversized KV batch"
                );
                return;
            }
        }
        if (change.kind == ChangeKind::Clear || !change.edits.is_empty())
            && !self.record(change.kind, change.edits)
        {
            return;
        }
        self.counts.stores += change.stores;
        self.counts.removals += change.removals;
        self.save();
        if !self.controlled && self.publish.is_some() {
            // Event-only engines can attest a new batch, never an idle tick.
            let time = decoded.batch.ts;
            self.evidence = sequence
                .checked_add(1)
                .filter(|_| time.is_finite() && time > 0.)
                .map(|id| Observation {
                    id,
                    captured_ms: (time * 1000.) as u64,
                    cursor: Some(sequence),
                    stamp: self.stamp,
                });
        }
    }

    fn log(&self, active_requests: u32) {
        let Counts {
            batches,
            stores,
            removals,
            gaps,
        } = self.counts;
        tracing::info!(
            batches,
            stores,
            removals,
            gaps,
            active_requests,
            revision = self.stamp.revision,
            generation = self.stamp.generation,
            complete = self.stamp.coverage == Coverage::Complete,
            "Dynamite KV residency"
        );
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Counts {
    batches: u64,
    stores: u64,
    removals: u64,
    gaps: u64,
}

#[derive(Default)]
struct Mutation {
    kind: ChangeKind,
    edits: Vec<Edit>,
    stores: u64,
    removals: u64,
}

impl Mutation {
    fn apply(&mut self, event: RawKvEvent, size: u32) -> bool {
        if !matches!(event.medium(), None | Some("GPU" | "DEVICE"))
            || !matches!(event.locality(), None | Some(Locality::Local))
            || event.ownership_wire().is_some()
        {
            return true;
        }
        match event {
            RawKvEvent::BlockStored {
                block_hashes,
                parent_block_hash,
                token_ids,
                block_size,
                group_idx: None | Some(0),
                kv_cache_spec_kind:
                    None | Some(KvCacheSpecKind::FullAttention | KvCacheSpecKind::MlaAttention),
                lora_name,
                cache_namespace,
                request_cache_salt,
                block_mm_infos,
                lookahead_tokens: None | Some(0),
                ..
            } if lora_name.as_deref().unwrap_or("").is_empty()
                && cache_namespace.as_deref().unwrap_or("").is_empty()
                && request_cache_salt
                    .as_ref()
                    .and_then(|s| s.as_deref())
                    .unwrap_or("")
                    .is_empty()
                && block_mm_infos.iter().flatten().all(Option::is_none) =>
            {
                if block_size != size as usize
                    || block_hashes.len().checked_mul(block_size) != Some(token_ids.len())
                    || block_hashes.len() > MAX_EDITS - self.edits.len()
                {
                    return false;
                }
                let hashes = compute_block_hash_for_seq(&token_ids, size, Default::default());
                if hashes.len() != block_hashes.len() {
                    return false;
                }
                self.stores += block_hashes.len() as u64;
                let mut parent = parent_block_hash.map(BlockHashValue::into_u64);
                for (id, local) in block_hashes.into_iter().zip(hashes) {
                    let block_hash = id.into_u64();
                    self.edits.push(Edit::Store(KvBlock {
                        dp_rank: 0,
                        block_hash,
                        parent_hash: parent.replace(block_hash),
                        tokens_hash: local.0,
                    }));
                }
            }
            RawKvEvent::BlockRemoved {
                block_hashes,
                group_idx: None | Some(0),
                ..
            } => {
                if block_hashes.len() > MAX_EDITS - self.edits.len() {
                    return false;
                }
                self.removals += block_hashes.len() as u64;
                self.edits.extend(
                    block_hashes
                        .into_iter()
                        .map(|id| Edit::Remove(id.into_u64())),
                );
            }
            RawKvEvent::AllBlocksCleared { .. } => {
                // The scope was checked above. A clear supersedes all
                // earlier operations of this batch without publishing a prefix.
                self.kind = ChangeKind::Clear;
                self.edits.clear();
            }
            _ => {}
        }
        true
    }
}

pub(super) async fn subscribe(
    endpoint: &str,
    topic: &str,
) -> gdl::Result<(SubSocket, tmq::pair::Pair)> {
    let (socket, mut monitor) = connect_sub_socket_with_monitor(endpoint, topic)
        .await
        .map_err(node_error)?;
    // This monitor reports only handshake and disconnect. A handshake does
    // not prove delivery of sequence zero, so only ingestion sets completeness.
    let event = tokio::time::timeout(STARTUP_TIMEOUT, monitor.next())
        .await
        .map_err(|_| gdl::Error::node("KV source handshake timed out"))?
        .ok_or_else(|| gdl::Error::node("KV source monitor ended before handshake"))?
        .map_err(node_error)?;
    let kind = event
        .iter()
        .next()
        .and_then(|frame| Some(u16::from_ne_bytes(frame.get(..2)?.try_into().ok()?)));
    if kind != Some(zmq::SocketEvent::HANDSHAKE_SUCCEEDED as u16) {
        return Err(gdl::Error::node(
            "KV source disconnected or invalid handshake",
        ));
    }
    Ok((socket, monitor))
}

pub(super) struct Output {
    pub load: EventPublisher<WorkerLoad>,
    pub resident: RebuildPublisher<ResidentChange>,
    pub active: Arc<AtomicU32>,
}

type Control = (
    Arc<Mirror>,
    tokio::sync::mpsc::Receiver<crate::progress::Barrier>,
);

pub(super) fn attach(mirror: Option<Arc<Mirror>>, size: u32) -> gdl::Result<Option<Control>> {
    mirror
        .map(|m| {
            if m.block_size != size as usize || !m.healthy() {
                return Err(gdl::Error::node("wrong native progress source"));
            }
            let rx = m.progress.take()?;
            Ok((m, rx))
        })
        .transpose()
}

pub(super) async fn observe(
    (mut socket, mut monitor): (SubSocket, tmq::pair::Pair),
    block_size: u32,
    engine: Arc<VllmEngine>,
    shutdown: CancellationToken,
    output: Output,
    control: Option<Control>,
) {
    let (writer, mut requests) = control.unzip();
    let attachment = writer
        .as_ref()
        .map_or_else(|| rand::random::<u64>().max(1), |m| m.attachment);
    let mut cache = Cache::new(block_size, attachment, writer.is_some(), move |c| {
        output.resident.try_append(c)
    });
    // Keep the in-flight writer barrier across socket and timer wakes.
    let proofs = async_stream::stream! {
        if let Some(receiver)=&mut requests {
            while let Some(request)=receiver.recv().await{
                yield request.receive().await;
            }
        }
        std::future::pending::<()>().await;
    };
    tokio::pin!(proofs);
    let mut waiting = None;
    let mut periodic = false;
    let mut tick = interval(HEARTBEAT);
    tick.set_missed_tick_behavior(MissedTickBehavior::Skip);
    let mut logged = Counts::default();
    let mut last_log = Instant::now();
    let lost = engine.engine_lost();
    tokio::pin!(lost);
    loop {
        let mut sample = false;
        tokio::select! {
            biased;
            _=shutdown.cancelled()=>return,
            error=&mut lost=>{
                tracing::warn!(%error,"Dynamite engine lost");
                break;
            }
            _=monitor.next()=>{
                tracing::warn!("Dynamite KV source disconnected or monitor ended");
                break;
            }
            _=tick.tick()=>{
                sample=true;
                if let Some(source)=&writer && !periodic && waiting.is_none(){
                    periodic=source.tick().is_ok();
                    if !periodic {cache.evidence=None;}
                }
            }
            Some(proof)=proofs.next(),if waiting.is_none()=>{
                if proof.ack.is_none(){periodic=false;}
                waiting=Some(proof);
            }
            incoming=socket.next()=>{
                let before=cache.counts;
                let generation=cache.stamp.generation;
                match incoming{
                    Some(Ok(message))=>cache.receive(message),
                    _=>{
                        tracing::warn!("Dynamite KV source ended");
                        break;
                    }
                }
                sample=(before.stores==0 && cache.counts.stores>0) || generation!=cache.stamp.generation;
            }
        }
        if cache.publish.is_none() || writer.as_ref().is_some_and(|m| !m.healthy()) {
            tracing::warn!("Dynamite KV source lost continuity");
            break;
        }
        if let Some(mut proof) = waiting.take() {
            let before = cache.evidence;
            if let Some(current) = proof
                .source
                .as_ref()
                .filter(|_| Instant::now() < proof.until)
            {
                match cache.observe(current) {
                    Ok(Some(observation)) => {
                        if let Some(ack) = proof.ack.take() {
                            sample = true;
                            let _ = ack.send(observation);
                        }
                    }
                    Ok(None) => waiting = Some(proof),
                    Err(_) => cache.evidence = None,
                }
            } else {
                cache.evidence = None;
            }
            sample |= before != cache.evidence;
        }
        if sample {
            let active_requests = output.active.load(Relaxed);
            output.load.publish_latest(cache.load(active_requests));
            if cache.counts != logged
                && (logged.batches == 0
                    || logged.removals == 0 && cache.counts.removals > 0
                    || last_log.elapsed() >= Duration::from_secs(1))
            {
                cache.log(active_requests);
                logged = cache.counts;
                last_log = Instant::now();
            }
        }
    }

    // A disconnected socket can still contain pre-disconnect changes.
    // Keep sampling request load with no cache evidence.
    drop((socket, monitor, waiting));
    cache.invalidate();
    cache.retire();
    loop {
        output
            .load
            .publish_latest(cache.load(output.active.load(Relaxed)));
        tokio::select! {
            _=shutdown.cancelled()=>return,
            _=tick.tick()=>{}
        }
    }
}
