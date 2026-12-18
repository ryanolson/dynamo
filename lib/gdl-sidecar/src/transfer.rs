// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Best-effort copy of idle CPU mocker state. The source remains intact.
//! Only full rank-zero device blocks are represented. A receipt measures
//! residency at the destination publisher, before asynchronous ZMQ delivery.
//! Each destination has one simulated 50 GiB/s link. Its serialized imports
//! pay for fresh KV between reservation and activation. `transfer_ns` is the
//! modeled payload time, excluding scheduling, control RPCs and ZMQ delivery.
//! `transfer_wait_ns` measures time in the timers, including wakeup latency.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use dynamo_kv_events::{event::KvCacheEventData, residency::StorageTier};
use dynamo_mocker::common::protocols::{KvTransferTimingMode, RawKvEvent, RawKvEventSink};
use dynamo_mocker::common::utils::{prefill_handoff_transfer_timing, sleep_precise};
use dynamo_mocker::services::zmq_events::ZmqKvEventSink;
use gdl::{Cx, Error, Result};
use gdl_messages::{MockerReply, MockerRequest, ResidentBlock};
use gdl_routing::{Handoff, Leave, LeaveCause, Trigger, TriggerOutcome, UnaryClient};
use tokio::time::Instant;

use crate::{MAX_BLOCKS, Mocker, node_error};

// Synthetic Dynamite, one rank, full attention. Every token stores both
// K and V in BF16 across 80 layers with 8 KV heads of width 128.
pub(super) const KV_BYTES_PER_TOKEN: usize = 80 * 8 * 128 * 2 * 2;
const BANDWIDTH_GIB_S: u64 = 50;

fn transfer_delay(missing: usize) -> Duration {
    // AISimulate takes decimal GB/s. The link rate here is binary GiB/s.
    let timing = prefill_handoff_transfer_timing(
        missing,
        Some((BANDWIDTH_GIB_S << 30) as f64 / 1e9),
        Some(KV_BYTES_PER_TOKEN),
        KvTransferTimingMode::DestinationMissing,
    );
    let ms = timing
        .delay_ms(missing)
        .expect("positive fixed KV link rate");
    Duration::from_secs_f64(ms / 1000.0)
}

type Image = BTreeMap<u64, ResidentBlock>;

pub(super) struct Mirror {
    image: Mutex<Image>,
    block_size: usize,
}

impl Mirror {
    pub fn new(block_size: u32) -> Self {
        Self {
            image: Mutex::default(),
            block_size: block_size as usize,
        }
    }

    pub fn export(&self) -> Result<Vec<ResidentBlock>> {
        Ok(self
            .image
            .lock()
            .map_err(node_error)?
            .values()
            .cloned()
            .collect())
    }

    fn apply(&self, events: &[RawKvEvent]) -> anyhow::Result<()> {
        let mut image = self
            .image
            .lock()
            .map_err(|_| anyhow::anyhow!("KV mirror poisoned"))?;
        for event in events {
            if event.storage_tier != StorageTier::Device {
                continue;
            }
            match &event.event.data {
                KvCacheEventData::Stored(store) => {
                    let ids = event.block_token_ids.as_deref().unwrap_or_default();
                    anyhow::ensure!(ids.len() == store.blocks.len(), "missing block tokens");
                    anyhow::ensure!(
                        ids.iter().all(|tokens| tokens.len() == self.block_size),
                        "invalid native KV block length"
                    );
                    let mut parent = store.parent_hash.map(|hash| hash.0);
                    for (block, tokens) in store.blocks.iter().zip(ids) {
                        let hash = block.block_hash.0;
                        image.insert(
                            hash,
                            ResidentBlock {
                                hash,
                                parent,
                                tokens: tokens.to_vec(),
                            },
                        );
                        parent = Some(hash);
                    }
                }
                KvCacheEventData::Removed(remove) => {
                    for hash in &remove.block_hashes {
                        image.remove(&hash.0);
                    }
                }
                KvCacheEventData::Cleared => image.clear(),
            }
        }
        anyhow::ensure!(image.len() <= MAX_BLOCKS, "KV mirror exceeds capacity");
        Ok(())
    }
}

pub(super) struct Observed {
    pub mirror: Arc<Mirror>,
    pub zmq: ZmqKvEventSink,
}

impl RawKvEventSink for Observed {
    fn publish(&self, event: RawKvEvent) -> anyhow::Result<()> {
        self.publish_batch(vec![event])
    }

    fn publish_batch(&self, events: Vec<RawKvEvent>) -> anyhow::Result<()> {
        let observed = self.mirror.apply(&events);
        self.zmq.publish_batch(events)?;
        observed
    }
}

/// One path per leaf, longest first with a stable tie break. Missing parents
/// are possible after eviction. Never turn a surviving suffix into a root.
fn paths(image: &Image) -> Vec<Vec<u64>> {
    let parents: BTreeSet<_> = image.values().filter_map(|b| b.parent).collect();
    let mut paths = Vec::new();
    for leaf in image.keys().filter(|hash| !parents.contains(hash)) {
        let mut path = Vec::new();
        let mut next = Some(*leaf);
        while let Some(hash) = next {
            let Some(block) = image.get(&hash) else { break };
            if path.len() == image.len() {
                break;
            }
            path.push(hash);
            next = block.parent;
        }
        if next.is_none() {
            path.reverse();
            paths.push(path);
        }
    }
    paths.sort_by_key(|path| std::cmp::Reverse(path.len()));
    paths
}

impl Mocker {
    async fn move_prefix(&self, cx: &Cx, tokens: Vec<u32>) -> Result<(usize, Duration)> {
        let mut waited = Duration::ZERO;
        let elapsed = &mut waited;
        let moved = self
            .server
            .service
            .import_prefix_with_transfer(tokens, |missing| async move {
                if missing != 0 {
                    let delay = transfer_delay(missing);
                    let start = std::time::Instant::now();
                    sleep_precise(delay).await;
                    *elapsed = start.elapsed();
                }
                // A ready timer can race the deadline. Check again before activation.
                cx.check()?;
                Ok(())
            })
            .await
            .map_err(node_error)?;
        Ok((moved, waited))
    }

    pub(super) async fn import(
        &self,
        cx: &Cx,
        source: &str,
        blocks: Vec<ResidentBlock>,
    ) -> Result<MockerReply> {
        let exported = blocks.len();
        if exported > MAX_BLOCKS {
            return Err(Error::node("oversized KV image"));
        }
        if blocks
            .iter()
            .any(|b| b.tokens.len() != self.mirror.block_size)
        {
            return Err(Error::node(
                "KV image block length differs from destination block size",
            ));
        }
        let image: Image = blocks.into_iter().map(|b| (b.hash, b)).collect();
        if image.len() != exported {
            return Err(Error::node("duplicate KV block"));
        }
        let paths = paths(&image);
        let mut transfer_tokens = 0;
        let mut waited = Duration::ZERO;
        for path in &paths {
            cx.check()?;
            let tokens = path
                .iter()
                .flat_map(|hash| image[hash].tokens.iter().copied())
                .collect();
            let (moved, elapsed) = self.move_prefix(cx, tokens).await?;
            transfer_tokens += moved;
            waited += elapsed;
        }

        // Recheck the whole set after the last activation. A later sequence
        // can evict an earlier one. Only count uninterrupted resident prefixes.
        cx.check()?;
        let resident = self.mirror.image.lock().map_err(node_error)?;
        let mut covered = BTreeSet::new();
        let mut sequences = 0;
        for path in paths {
            let prefix = path
                .iter()
                .take_while(|hash| resident.get(hash) == image.get(hash));
            let mut count = 0;
            for hash in prefix {
                covered.insert(*hash);
                count += 1;
            }
            sequences += u32::from(count == path.len());
        }
        let blocks = covered.len() as u32;
        tracing::info!(
            source,
            exported,
            imported = blocks,
            transfer_tokens,
            transfer_bytes = transfer_tokens * KV_BYTES_PER_TOKEN,
            transfer_ns = transfer_delay(transfer_tokens).as_nanos() as u64,
            transfer_wait_ns = waited.as_nanos() as u64,
            kv_bytes_per_token = KV_BYTES_PER_TOKEN,
            bandwidth_gib_s = BANDWIDTH_GIB_S,
            sequences,
            phase = phase(cx),
            "Dynamite KV import"
        );
        Ok(MockerReply::Imported { blocks, sequences })
    }
}

type Client = UnaryClient<MockerRequest, MockerReply>;

fn phase(cx: &Cx) -> &str {
    cx.meta()
        .get("dynamite-phase")
        .map_or("leave", String::as_str)
}

/// Warm a replacement while this worker still serves. The receipt describes
/// only this image. Both engines can admit or evict more blocks before drain.
pub(super) async fn prepare(trigger: Trigger, local: Client, relay: Client) -> TriggerOutcome {
    let mut cx = trigger.cx().clone();
    cx.insert_meta("dynamite-phase", "prepare");
    let source = trigger.fence().instance().to_string();
    match bounded_copy(
        &cx,
        trigger.deadline(),
        &source,
        local,
        relay,
        std::future::ready(()),
    )
    .await
    {
        Handoff::Nothing => TriggerOutcome::Nothing,
        Handoff::Done => TriggerOutcome::Done,
        Handoff::Partial { moved, left } => TriggerOutcome::Partial { moved, left },
        Handoff::Failed(error) => TriggerOutcome::Failed(error),
    }
}

pub(super) async fn handoff(leave: Leave, local: Client, relay: Client) -> Handoff {
    if leave.cause() != LeaveCause::Stop {
        return Handoff::Nothing;
    }
    let source = leave.fence().instance().to_string();
    // Never credit an earlier receipt. Reimport the final image even when
    // preparation succeeded, since either side may have evicted a prefix.
    bounded_copy(
        leave.cx(),
        leave.deadline(),
        &source,
        local,
        relay,
        leave.drained(),
    )
    .await
}

async fn bounded_copy(
    cx: &Cx,
    deadline: Instant,
    source: &str,
    local: Client,
    relay: Client,
    ready: impl Future<Output = ()>,
) -> Handoff {
    let result = tokio::select! {
        biased;
        error = cx.done() => Err(error),
        _ = tokio::time::sleep_until(deadline) => Err(Error::deadline_exceeded()),
        result = async {
            ready.await;
            cx.check()?;
            if Instant::now() >= deadline {
                return Err(Error::deadline_exceeded());
            }
            transfer(cx, source, local, relay).await
        } => result,
    };
    result.unwrap_or_else(|error| {
        tracing::warn!(source, phase = phase(cx), %error, "Dynamite KV handoff unconfirmed");
        Handoff::Failed(error.to_string())
    })
}

async fn transfer(cx: &Cx, source: &str, local: Client, relay: Client) -> Result<Handoff> {
    let MockerReply::Exported(blocks) = local.call(cx, MockerRequest::Export).await? else {
        return Err(Error::node("missing KV export"));
    };
    let exported = blocks.len() as u64;
    tracing::info!(source, phase = phase(cx), exported, "Dynamite KV export");
    if exported == 0 {
        return Ok(Handoff::Nothing);
    }
    let block_size = blocks[0].tokens.len() as u64;
    let request = MockerRequest::Import {
        source: source.into(),
        blocks,
    };
    let MockerReply::Imported { blocks, sequences } = relay.call(cx, request).await? else {
        return Err(Error::node("missing KV receipt"));
    };
    cx.check()?;
    let moved = u64::from(blocks);
    let left = exported
        .checked_sub(moved)
        .ok_or_else(|| Error::node("invalid KV receipt"))?;
    tracing::info!(
        source,
        exported,
        phase = phase(cx),
        imported = moved,
        sequences,
        lost_tokens = left * block_size,
        "Dynamite KV handoff"
    );
    Ok(if left == 0 {
        Handoff::Done
    } else {
        Handoff::Partial { moved, left }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MockerConfig;
    use gdl::{Build, Unary};
    use gdl_routing::{__runtime::LeaveParts, Fence, InstanceId, Routing};
    use tokio::sync::watch;
    use tokio::time::{Duration, Instant};

    fn block(hash: u64, parent: Option<u64>) -> ResidentBlock {
        ResidentBlock {
            hash,
            parent,
            tokens: vec![42; 16],
        }
    }

    #[test]
    fn bf16_volume_uses_binary_gib_per_second() {
        assert_eq!(KV_BYTES_PER_TOKEN, 320 * 1024);
        assert_eq!(transfer_delay(0), Duration::ZERO);
        assert_eq!(transfer_delay(256), Duration::from_nanos(1_562_500));
        assert_eq!(transfer_delay(8192), Duration::from_millis(50));
    }

    #[tokio::test]
    async fn native_reservation_charges_only_missing_kv_before_activation() {
        let c = Mocker::build(MockerConfig::default(), ()).await.unwrap();
        let cx = Cx::new();
        let root = vec![11; 4096];
        let start = std::time::Instant::now();
        let (tokens, waited) = c.move_prefix(&cx, root.clone()).await.unwrap();
        assert_eq!(tokens, 4096);
        let elapsed = start.elapsed();
        tracing::info!(?elapsed, ?waited, "Test 1.25 GiB KV transfer");
        assert!(waited >= Duration::from_millis(25));
        assert_eq!(c.mirror.export().unwrap().len(), 256);
        assert_eq!(
            c.move_prefix(&cx, root.clone()).await.unwrap(),
            (0, Duration::ZERO)
        );
        let branch = [root, vec![12; 16]].concat();
        let (tokens, waited) = c.move_prefix(&cx, branch).await.unwrap();
        assert_eq!(tokens, 16);
        assert!(waited >= Duration::from_nanos(97_656));
        assert_eq!(c.mirror.export().unwrap().len(), 257);
    }

    #[tokio::test]
    async fn failed_transfer_does_not_activate_destination_blocks() {
        let c = Mocker::build(MockerConfig::default(), ()).await.unwrap();
        let root = vec![77; 32];
        let result = c
            .server
            .service
            .import_prefix_with_transfer(root.clone(), |missing| {
                assert_eq!(missing, 32);
                assert!(c.mirror.export().unwrap().is_empty());
                async { anyhow::bail!("copy interrupted") }
            })
            .await;
        assert_eq!(result.unwrap_err().to_string(), "copy interrupted");
        assert_eq!(c.move_prefix(&Cx::new(), root).await.unwrap().0, 32);
    }

    #[test]
    fn longest_sequences_first_with_shared_parents_and_no_orphan_replay() {
        let image = [
            block(10, None),
            block(1, Some(10)),
            block(2, Some(10)),
            block(3, Some(2)),
            block(4, Some(99)),
            block(5, Some(4)),
            block(6, Some(6)),
            block(7, Some(6)),
            block(8, Some(10)),
        ]
        .into_iter()
        .map(|b| (b.hash, b))
        .collect();
        assert_eq!(paths(&image), [vec![10, 2, 3], vec![10, 1], vec![10, 8]]);
    }

    #[tokio::test]
    async fn orphan_is_reported_as_lost_and_never_installed_as_a_root() {
        let a = Arc::new(Mocker::build(MockerConfig::default(), ()).await.unwrap());
        a.mirror.image.lock().unwrap().insert(2, block(2, Some(1)));
        let c = Arc::new(Mocker::build(MockerConfig::default(), ()).await.unwrap());
        let result = transfer(&Cx::new(), "a", Client::local(a), Client::local(c.clone()))
            .await
            .unwrap();
        assert_eq!(result, Handoff::Partial { moved: 0, left: 1 });
        assert!(c.mirror.export().unwrap().is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn leave_budget_includes_drain_and_never_starts_a_late_export() {
        struct Unexpected;
        impl Unary for Unexpected {
            type Req = MockerRequest;
            type Resp = MockerReply;

            async fn call(&self, _: &Cx, _: MockerRequest) -> Result<MockerReply> {
                panic!("called a unary service before drain")
            }
        }
        let client = Client::local(Arc::new(Unexpected));
        let (_drain, drained) = watch::channel(false);
        let leave = Leave::new(LeaveParts {
            operation: None,
            cause: LeaveCause::Stop,
            external: false,
            routing: watch::channel(Routing::Confirmed).1,
            drained,
            deadline: Instant::now() + Duration::from_secs(2),
            cx: Cx::new(),
            fence: Fence::new(InstanceId::from_u128(1), None),
        });
        assert!(matches!(
            handoff(leave, client.clone(), client).await,
            Handoff::Failed(_)
        ));
    }
}
