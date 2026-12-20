// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{Image, MAX_BLOCKS, ResidentBlock, node_error};
use std::sync::{Arc, Mutex, OnceLock};

use crate::progress::Progress;
use dynamo_kv_events::{event::KvCacheEventData, residency::StorageTier};
use dynamo_mocker::common::protocols::{RawKvEvent, RawKvEventSink};
use dynamo_mocker::services::zmq_events::{ObservedWriter, ZmqKvEventSink};
use gdl::{Error, Result};
use gdl_cache::Observation;
use tokio::sync::oneshot;

pub(crate) struct Mirror {
    pub(super) image: Mutex<Image>,
    pub(crate) block_size: usize,
    pub(crate) attachment: u64,
    pub(crate) progress: Progress,
    writer: OnceLock<ObservedWriter>,
}

impl Mirror {
    pub(crate) fn new(block_size: u32) -> Self {
        Self {
            image: Mutex::default(),
            block_size: block_size as usize,
            attachment: rand::random::<u64>().max(1),
            progress: Progress::default(),
            writer: OnceLock::new(),
        }
    }

    pub(crate) fn connect(self: Arc<Self>, zmq: ZmqKvEventSink) -> Arc<dyn RawKvEventSink> {
        assert!(
            self.writer.set(zmq.observed()).is_ok(),
            "one writer per KV source"
        );
        Arc::new(Observed(self))
    }

    fn writer(&self) -> Result<&ObservedWriter> {
        self.writer
            .get()
            .filter(|w| w.healthy())
            .ok_or_else(|| Error::node("unavailable KV writer"))
    }

    pub(crate) fn healthy(&self) -> bool {
        self.writer().is_ok() && !self.image.is_poisoned()
    }

    pub(crate) fn export(&self) -> Result<Vec<ResidentBlock>> {
        let image = self.image.lock().map_err(node_error)?;
        self.writer()?;
        Ok(image.values().cloned().collect())
    }

    pub(crate) fn tick(&self) -> Result<()> {
        let _image = self.image.lock().map_err(node_error)?;
        self.progress.submit(self.writer()?, None)
    }

    /// Name the exact prefix set at the barrier. No transport or proof
    /// wait occurs while a native change is waiting for the mirror lock.
    pub(super) fn confirm(&self, requested: &Image, paths: &[Vec<u64>]) -> Result<Coverage> {
        let resident = self.image.lock().map_err(node_error)?;
        let mut covered = std::collections::BTreeSet::new();
        let mut sequences = 0;
        for path in paths {
            let mut count = 0;
            for hash in path
                .iter()
                .take_while(|hash| resident.get(hash) == requested.get(hash))
            {
                covered.insert(*hash);
                count += 1;
            }
            sequences += u32::from(count == path.len());
        }
        let proof = if covered.is_empty() {
            None
        } else {
            let (ack, rx) = oneshot::channel();
            self.progress.submit(self.writer()?, Some(ack))?;
            Some(rx)
        };
        Ok(Coverage {
            covered: covered.into_iter().collect(),
            sequences,
            proof,
        })
    }

    fn publish(&self, events: Vec<RawKvEvent>) -> anyhow::Result<()> {
        let writer = self
            .writer
            .get()
            .ok_or_else(|| anyhow::anyhow!("no KV writer"))?;
        let mut image = self
            .image
            .lock()
            .map_err(|_| anyhow::anyhow!("KV mirror poisoned"))?;
        if !writer.healthy() {
            anyhow::bail!("KV writer lost continuity");
        }
        self.apply(&mut image, &events)
            .inspect_err(|_| writer.invalidate())?;
        writer.publish_batch(events)
    }

    fn apply(&self, image: &mut Image, events: &[RawKvEvent]) -> anyhow::Result<()> {
        for raw in events {
            if raw.storage_tier != StorageTier::Device {
                continue;
            }
            match &raw.event.data {
                KvCacheEventData::Stored(store) => {
                    let ids = raw.block_token_ids.as_deref().unwrap_or_default();
                    anyhow::ensure!(ids.len() == store.blocks.len(), "missing block tokens");
                    let mut parent = store.parent_hash.map(|hash| hash.0);
                    for (block, tokens) in store.blocks.iter().zip(ids) {
                        anyhow::ensure!(
                            tokens.len() == self.block_size,
                            "invalid native KV block length"
                        );
                        let hash = block.block_hash.0;
                        anyhow::ensure!(parent != Some(hash), "self-parent in device cache");
                        let block = ResidentBlock {
                            hash,
                            parent,
                            tokens: tokens.clone(),
                            detached: parent.is_some_and(|p| !image.contains_key(&p)),
                        };
                        if image.get(&hash) != Some(&block) {
                            unlink(image, hash);
                            image.insert(hash, block);
                        }
                        parent = Some(hash);
                    }
                }
                KvCacheEventData::Removed(remove) => {
                    for hash in &remove.block_hashes {
                        unlink(image, hash.0);
                    }
                }
                KvCacheEventData::Cleared => image.clear(),
            }
        }
        anyhow::ensure!(image.len() <= MAX_BLOCKS, "KV mirror exceeds capacity");
        Ok(())
    }
}

// The physical mock cache holds at most 512 rows. A removed parent
// must never reattach a surviving suffix on reuse of the same hash.
fn unlink(image: &mut Image, hash: u64) {
    if image.remove(&hash).is_some() {
        for child in image.values_mut().filter(|row| row.parent == Some(hash)) {
            child.detached = true;
        }
    }
}

pub(super) struct Coverage {
    pub covered: Vec<u64>,
    pub sequences: u32,
    pub proof: Option<oneshot::Receiver<Observation>>,
}

struct Observed(Arc<Mirror>);
impl RawKvEventSink for Observed {
    fn publish(&self, event: RawKvEvent) -> anyhow::Result<()> {
        self.0.publish(vec![event])
    }
    fn publish_batch(&self, events: Vec<RawKvEvent>) -> anyhow::Result<()> {
        self.0.publish(events)
    }
}
