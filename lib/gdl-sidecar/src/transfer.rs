// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Best-effort copy of idle CPU mocker state. The source remains intact.
//! Only full rank-zero device blocks are represented. A receipt measures
//! residency at the destination publisher, before asynchronous ZMQ delivery.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use dynamo_kv_events::{event::KvCacheEventData, residency::StorageTier};
use dynamo_mocker::common::protocols::{RawKvEvent, RawKvEventSink};
use dynamo_mocker::services::zmq_events::ZmqKvEventSink;
use gdl::{Cx, Error, Result};
use gdl_messages::{MockerReply, MockerRequest, ResidentBlock};
use gdl_routing::{Handoff, Leave, LeaveCause, UnaryClient};

use crate::{BLOCK_SIZE, MAX_BLOCKS, Mocker, node_error};

type Image = BTreeMap<u64, ResidentBlock>;

#[derive(Default)]
pub(super) struct Mirror(Mutex<Image>);

impl Mirror {
    pub fn export(&self) -> Result<Vec<ResidentBlock>> {
        Ok(self
            .0
            .lock()
            .map_err(node_error)?
            .values()
            .cloned()
            .collect())
    }

    fn apply(&self, events: &[RawKvEvent]) -> anyhow::Result<()> {
        let mut image = self
            .0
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
                    let mut parent = store.parent_hash.map(|hash| hash.0);
                    for (block, tokens) in store.blocks.iter().zip(ids) {
                        let hash = block.block_hash.0;
                        image.insert(
                            hash,
                            ResidentBlock {
                                hash,
                                parent,
                                tokens: tokens.as_slice().try_into()?,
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
        let image: Image = blocks.into_iter().map(|b| (b.hash, b)).collect();
        if image.len() != exported {
            return Err(Error::node("duplicate KV block"));
        }
        let paths = paths(&image);
        for path in &paths {
            cx.check()?;
            let tokens = path.iter().flat_map(|hash| image[hash].tokens).collect();
            self.server
                .service
                .import_prefix(tokens)
                .await
                .map_err(node_error)?;
        }

        // Recheck the whole set after the last activation. A later sequence
        // can evict an earlier one. Only count uninterrupted resident prefixes.
        cx.check()?;
        let resident = self.mirror.0.lock().map_err(node_error)?;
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
            sequences,
            "Dynamite KV import"
        );
        Ok(MockerReply::Imported { blocks, sequences })
    }
}

type Client = UnaryClient<MockerRequest, MockerReply>;

pub(super) async fn handoff(leave: Leave, local: Client, relay: Client) -> Handoff {
    if leave.cause() != LeaveCause::Stop {
        return Handoff::Nothing;
    }
    let source = leave.fence().instance().to_string();
    let cx = leave.cx();
    tokio::select! {
        biased;
        error = cx.done() => Handoff::Failed(error.to_string()),
        _ = tokio::time::sleep_until(leave.deadline()) => Handoff::Failed("KV handoff deadline".into()),
        result = async {
            leave.drained().await;
            transfer(cx, &source, local, relay).await
        } => match result {
            Ok(outcome) => outcome,
            Err(error) => {
                tracing::warn!(source, %error, "Dynamite KV handoff unconfirmed");
                Handoff::Failed(error.to_string())
            }
        }
    }
}

async fn transfer(cx: &Cx, source: &str, local: Client, relay: Client) -> Result<Handoff> {
    let MockerReply::Exported(blocks) = local.call(cx, MockerRequest::Export).await? else {
        return Err(Error::node("missing KV export"));
    };
    let exported = blocks.len() as u64;
    tracing::info!(source, exported, "Dynamite KV export");
    if exported == 0 {
        return Ok(Handoff::Nothing);
    }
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
        imported = moved,
        sequences,
        lost_tokens = left * u64::from(BLOCK_SIZE),
        "Dynamite KV handoff"
    );
    Ok(if left == 0 {
        Handoff::Done
    } else {
        Handoff::Partial { moved, left }
    })
}
