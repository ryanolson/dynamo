// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An opt-in, ordered source observation for a single rank of the Mocker.

use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::ensure;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, oneshot};

use super::*;

const QUEUE_BYTES: usize = 8 * 1024 * 1024;
const MIN_CHARGE: usize = 4096;

/// Only this handle can submit to its writer. Losing a source mutation
/// fences observations for this attachment, even if later work succeeds.
pub struct ObservedWriter {
    writer: ZmqKvEventSink,
    healthy: Arc<AtomicBool>,
    budget: Arc<Semaphore>,
}

impl ObservedWriter {
    pub(super) fn new(writer: ZmqKvEventSink) -> Self {
        Self {
            writer,
            healthy: Arc::new(AtomicBool::new(true)),
            budget: Arc::new(Semaphore::new(QUEUE_BYTES)),
        }
    }

    /// Enqueue in the same critical section as source admission. Await outside it.
    pub fn observe(&self) -> Result<oneshot::Receiver<WriterObservation>> {
        let permit = self.reserve(MIN_CHARGE)?;
        let (reply, receive) = oneshot::channel();
        let captured_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)?
            .as_millis()
            .try_into()?;
        self.send(Command::Observe(Barrier {
            reply,
            captured_ms,
            healthy: self.healthy.clone(),
            _permit: permit,
        }))?;
        Ok(receive)
    }

    /// Reports local writer continuity. The consumer must still check the cursor.
    pub fn healthy(&self) -> bool {
        self.healthy.load(Ordering::Acquire) && !self.writer.tx.is_closed()
    }

    /// Prevent the current attachment from issuing any more proofs.
    pub fn invalidate(&self) {
        self.healthy.store(false, Ordering::Release);
    }

    fn reserve(&self, bytes: usize) -> Result<OwnedSemaphorePermit> {
        ensure!(self.healthy(), "KV source lost continuity");
        Ok(self
            .budget
            .clone()
            .try_acquire_many_owned(bytes.try_into()?)?)
    }

    fn send(&self, command: Command) -> Result<()> {
        self.writer
            .tx
            .send(command)
            .map_err(|_| anyhow::anyhow!("ZMQ writer stopped"))
    }

    fn admit(&self, events: Vec<RawKvEvent>) -> Result<()> {
        if events.is_empty() {
            return Ok(());
        }
        let mut bytes = allocation(&events);
        for raw in &events {
            ensure!(
                raw.event.dp_rank == self.writer.dp_rank,
                "mixed rank in KV batch"
            );
            if let Some(id) = &raw.session_id {
                bytes = bytes.saturating_add(id.capacity());
            }
            if let Some(ids) = &raw.block_token_ids {
                bytes = bytes.saturating_add(allocation(ids));
                for block in ids {
                    bytes = bytes.saturating_add(allocation(block));
                }
            }
            match &raw.event.data {
                KvCacheEventData::Stored(store) => {
                    ensure!(
                        store.blocks.iter().all(|b| b.mm_extra_info.is_none()),
                        "unsupported multimodal KV"
                    );
                    let ids = raw.block_token_ids.as_deref().unwrap_or_default();
                    ensure!(
                        ids.len() == store.blocks.len()
                            && ids
                                .iter()
                                .all(|block| block.len() == self.writer.block_size as usize),
                        "incomplete block tokens"
                    );
                    bytes = bytes.saturating_add(allocation(&store.blocks));
                }
                KvCacheEventData::Removed(remove) => {
                    bytes = bytes.saturating_add(allocation(&remove.block_hashes));
                }
                KvCacheEventData::Cleared => {}
            }
        }
        let permit = self.reserve(bytes.max(MIN_CHARGE))?;
        self.send(Command::Batch(
            events,
            Some(Admission {
                healthy: self.healthy.clone(),
                _permit: permit,
                sent: false,
            }),
        ))
    }
}

impl RawKvEventSink for ObservedWriter {
    fn publish(&self, event: RawKvEvent) -> Result<()> {
        self.publish_batch(vec![event])
    }

    fn publish_batch(&self, events: Vec<RawKvEvent>) -> Result<()> {
        self.admit(events).inspect_err(|_| self.invalidate())
    }
}

fn allocation<T>(buffer: &Vec<T>) -> usize {
    buffer.capacity().saturating_mul(std::mem::size_of::<T>())
}

/// Cursor zero is the first emission. A writer that has never emitted has no cursor.
#[derive(Debug)]
pub struct WriterObservation {
    pub id: u64,
    pub captured_ms: u64,
    pub cursor: Option<u64>,
}

pub(super) enum Command {
    Batch(Vec<RawKvEvent>, Option<Admission>),
    Observe(Barrier),
}

pub(super) struct Admission {
    healthy: Arc<AtomicBool>,
    _permit: OwnedSemaphorePermit,
    pub(super) sent: bool,
}

impl Drop for Admission {
    fn drop(&mut self) {
        // Also covers serialization failure, task cancellation and unwinding.
        if !self.sent {
            self.healthy.store(false, Ordering::Release);
        }
    }
}

pub(super) struct Barrier {
    reply: oneshot::Sender<WriterObservation>,
    captured_ms: u64,
    healthy: Arc<AtomicBool>,
    _permit: OwnedSemaphorePermit,
}

impl Barrier {
    pub(super) fn answer(self, id: &mut u64, next: u64) {
        let Some(advanced) = id.checked_add(1) else {
            self.healthy.store(false, Ordering::Release);
            return;
        };
        if self.healthy.load(Ordering::Acquire) {
            *id = advanced;
            let _ = self.reply.send(WriterObservation {
                id: advanced,
                captured_ms: self.captured_ms,
                cursor: next.checked_sub(1),
            });
        }
    }
}
