// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::sync::{
    Arc,
    atomic::{AtomicU32, Ordering::Relaxed},
};
use std::time::Duration;

use dynamo_backend_common::LLMEngine;
use dynamo_backend_common::kv_publisher::zmq_listener::{DecodedZmqKvBatch, decode_zmq_kv_batch};
use dynamo_kv_events::zmq_wire::{BlockHashValue, KvCacheSpecKind, Locality, RawKvEvent};
use dynamo_kv_hashing::routing::compute_block_hash_for_seq;
use dynamo_runtime::transports::zmq::sockets::{
    SubSocket, connect_sub_socket_with_monitor, multipart_message,
};
use dynamo_vllm::VllmEngine;
use futures::StreamExt;
use gdl_cache::{KvBlock, KvSnapshot};
use gdl_routing::EventPublisher;
use tokio::time::{Instant, MissedTickBehavior, interval};
use tokio_util::sync::CancellationToken;

use crate::{MAX_BLOCKS, MODEL, STARTUP_TIMEOUT, node_error};

const HEARTBEAT: Duration = Duration::from_millis(100);
const MAX_BATCH_BYTES: usize = 1024 * 1024;

pub(super) struct Cache {
    block_size: u32,
    blocks: BTreeMap<u64, KvBlock>,
    complete: bool,
    sequence: Option<u64>,
    counts: Counts,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Counts {
    batches: u64,
    stores: u64,
    removals: u64,
    gaps: u64,
}

impl Cache {
    pub(super) fn new(block_size: u32) -> Self {
        Self {
            block_size,
            blocks: BTreeMap::new(),
            complete: false,
            sequence: None,
            counts: Counts::default(),
        }
    }

    pub(super) fn snapshot(&self, active_requests: u32) -> KvSnapshot {
        KvSnapshot {
            model: MODEL.into(),
            block_size: self.block_size,
            active_requests,
            complete: self.complete,
            blocks: self.blocks.values().cloned().collect(),
        }
    }

    fn invalidate(&mut self) {
        self.blocks.clear();
        self.complete = false;
    }

    pub(super) fn clear(&mut self) {
        self.blocks.clear();
        self.complete = true;
    }

    pub(super) fn observe_sequence(&mut self, sequence: u64) -> bool {
        let previous = self.sequence;
        match previous {
            None if sequence == 0 => self.complete = true,
            Some(last) if last.checked_add(1) == Some(sequence) => {}
            _ => {
                self.counts.gaps += 1;
                self.invalidate();
                tracing::warn!(?previous, sequence, "Dynamite KV sequence gap");
                if previous.is_some_and(|last| sequence <= last) {
                    return false;
                }
            }
        }
        self.sequence = Some(sequence);
        true
    }

    pub(super) fn store(&mut self, blocks: impl IntoIterator<Item = KvBlock>) {
        for block in blocks {
            if self.blocks.len() == MAX_BLOCKS && !self.blocks.contains_key(&block.block_hash) {
                self.invalidate();
                tracing::warn!(
                    MAX_BLOCKS,
                    "Dynamite cache snapshot exceeded its block limit"
                );
            }
            self.blocks.insert(block.block_hash, block);
            self.counts.stores += 1;
        }
    }

    pub(super) fn remove(&mut self, hashes: Vec<BlockHashValue>) {
        self.counts.removals += hashes.len() as u64;
        for hash in hashes {
            self.blocks.remove(&hash.into_u64());
        }
    }

    fn ingest(&mut self, decoded: DecodedZmqKvBatch) {
        if !matches!(decoded.batch.data_parallel_rank, None | Some(0)) {
            self.invalidate();
            tracing::warn!(rank = ?decoded.batch.data_parallel_rank, "Unexpected Dynamite KV rank");
            return;
        }
        if !self.observe_sequence(decoded.source_cursor) {
            return;
        }
        self.counts.batches += 1;
        for event in decoded.batch.events {
            self.apply(event);
        }
    }

    fn apply(&mut self, event: RawKvEvent) {
        if !matches!(event.medium(), None | Some("GPU" | "DEVICE"))
            || !matches!(event.locality(), None | Some(Locality::Local))
            || event.ownership_wire().is_some()
        {
            return;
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
                    .and_then(|salt| salt.as_deref())
                    .unwrap_or("")
                    .is_empty()
                && block_mm_infos.iter().flatten().all(Option::is_none) =>
            {
                if block_size != self.block_size as usize
                    || block_hashes.len().checked_mul(block_size) != Some(token_ids.len())
                {
                    self.invalidate();
                    tracing::warn!(
                        block_size,
                        "Dynamite received a malformed or non-full KV store"
                    );
                    return;
                }
                let local_hashes =
                    compute_block_hash_for_seq(&token_ids, self.block_size, Default::default());
                let mut parent_hash = parent_block_hash.map(BlockHashValue::into_u64);
                self.store(
                    block_hashes
                        .into_iter()
                        .zip(local_hashes)
                        .map(|(hash, local)| {
                            let block_hash = hash.into_u64();
                            KvBlock {
                                dp_rank: 0,
                                block_hash,
                                parent_hash: parent_hash.replace(block_hash),
                                tokens_hash: local.0,
                            }
                        }),
                );
            }
            RawKvEvent::BlockRemoved {
                block_hashes,
                group_idx: None | Some(0),
                ..
            } => {
                self.remove(block_hashes);
            }
            RawKvEvent::AllBlocksCleared { .. } => self.clear(),
            _ => {}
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
            blocks = self.blocks.len(),
            complete = self.complete,
            "Dynamite KV snapshot"
        );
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

pub(super) async fn observe(
    (mut socket, mut monitor): (SubSocket, tmq::pair::Pair),
    block_size: u32,
    engine: Arc<VllmEngine>,
    shutdown: CancellationToken,
    publisher: Arc<EventPublisher<KvSnapshot>>,
    active: Arc<AtomicU32>,
) {
    let mut cache = Cache::new(block_size);
    let mut tick = interval(HEARTBEAT);
    tick.set_missed_tick_behavior(MissedTickBehavior::Skip);
    let mut logged = Counts::default();
    let mut last_log = Instant::now();
    let lost = engine.engine_lost();
    tokio::pin!(lost);

    loop {
        tokio::select! {
            biased;
            _ = shutdown.cancelled() => return,
            error = &mut lost => {
                tracing::warn!(%error, "Dynamite engine lost");
                break;
            }
            _ = monitor.next() => {
                // After the initial handshake any further notification means
                // the connection is no longer continuous.
                tracing::warn!("Dynamite KV source disconnected or monitor ended");
                break;
            }
            _ = tick.tick() => {
                let active_requests = active.load(Relaxed);
                publisher.set(cache.snapshot(active_requests));
                if cache.counts != logged
                    && (logged.batches == 0
                        || (logged.removals == 0 && cache.counts.removals > 0)
                        || last_log.elapsed() >= Duration::from_secs(1))
                {
                    cache.log(active_requests);
                    last_log = Instant::now();
                    logged = cache.counts;
                }
            }
            incoming = socket.next() => {
                let before = cache.counts;
                match incoming {
                    Some(Ok(message)) if message.iter().map(|f| f.len()).sum::<usize>() <= MAX_BATCH_BYTES => {
                        match decode_zmq_kv_batch(multipart_message(message)) {
                            Ok(decoded) => cache.ingest(decoded),
                            Err(error) => {
                                cache.invalidate();
                                tracing::warn!(%error, "Dynamite failed to decode KV batch");
                            }
                        }
                    }
                    Some(Ok(_)) => {
                        cache.invalidate();
                        tracing::warn!("Dynamite rejected an oversized KV batch");
                    }
                    _ => {
                        tracing::warn!("Dynamite KV source ended");
                        break;
                    }
                }
                if (before.stores == 0 && cache.counts.stores > 0) || before.gaps != cache.counts.gaps {
                    publisher.set(cache.snapshot(active.load(Relaxed)));
                }
            }
        }
    }

    // The old SUB may still hold pre-disconnect messages. Close it and
    // keep publishing live request counts with an empty, incomplete cache.
    drop((socket, monitor));
    cache.invalidate();
    loop {
        publisher.set(cache.snapshot(active.load(Relaxed)));
        tokio::select! {
            _ = shutdown.cancelled() => return,
            _ = tick.tick() => {}
        }
    }
}
