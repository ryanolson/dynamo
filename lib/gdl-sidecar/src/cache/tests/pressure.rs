// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::tests::subjects::{plane_using, publishers, read_as, readers};
use bytes::Bytes;
use futures::future::BoxFuture;
use gdl_cache::{CLOCK_UNCERTAINTY_MS, EvidenceReader};
use gdl_events::{MemoryBroker, PublishClient, PublishError};
use gdl_routing::InstanceId;
use std::sync::atomic::AtomicBool;
use tokio::time::{advance, timeout};

/// The source must be able to keep draining native batches and sampling
/// load even if neither GDL subject can reach the shared transport.
struct Stalled {
    broker: Arc<MemoryBroker>,
    open: AtomicBool,
    release: tokio::sync::Notify,
}

impl PublishClient for Stalled {
    fn publish(&self, name: Arc<str>, bytes: Bytes) -> BoxFuture<'_, Result<(), PublishError>> {
        Box::pin(async move {
            let wake = self.release.notified();
            if !self.open.load(Relaxed) {
                wake.await;
            }
            self.broker.try_publish(name, bytes)
        })
    }

    fn try_publish(&self, name: Arc<str>, bytes: Bytes) -> Result<(), PublishError> {
        if !self.open.load(Relaxed) {
            return Err(PublishError::QueueFull);
        }
        self.broker.try_publish(name, bytes)
    }
}

#[tokio::test(start_paused = true)]
async fn a_five_second_blocked_transport_cannot_stop_native_admission_or_load_sampling() {
    let id = InstanceId::from_u128(1);
    let broker = Arc::new(MemoryBroker::default());
    let blocked = Arc::new(Stalled {
        broker: broker.clone(),
        open: AtomicBool::new(false),
        release: Default::default(),
    });
    let plane = plane_using(id, &broker, blocked.clone());
    plane.roster().join(id);
    let (load, resident) = publishers(&plane).await;
    let (loads, changes) = readers(&plane).await;
    let mut reader = EvidenceReader::new(loads, changes, CLOCK_UNCERTAINTY_MS);
    plane.ready().await.unwrap();
    let mut cache = Cache::new(SIZE, 3, true, |change| resident.try_append(change));
    let mut item = store(1, None, 9);
    let start = Instant::now();
    let mut spent = Duration::ZERO;
    let mut sampled = Duration::ZERO;
    for tick in 0..50 {
        for cursor in 30 * tick..30 * (tick + 1) {
            if let RawKvEvent::BlockStored {
                block_hashes,
                token_ids,
                ..
            } = &mut item
            {
                *block_hashes = (64 * cursor..64 * cursor + 64)
                    .map(BlockHashValue::Unsigned)
                    .collect();
                token_ids.resize(64 * SIZE as usize, 9);
            }
            let input = batch(cursor, vec![item.clone()]);
            let begin = std::time::Instant::now();
            cache.ingest(input);
            spent += begin.elapsed();
        }
        let begin = std::time::Instant::now();
        let proof = native(tick + 1, cache.sequence);
        cache.observe(&proof).unwrap().unwrap();
        let report = cache.load(tick as u32);
        assert_eq!(report.watermark.revision, 1 + 30 * (tick + 1));
        assert_eq!(report.observation, tick + 1);
        load.set(report);
        sampled += begin.elapsed();
        advance(HEARTBEAT).await;
    }
    assert_eq!(start.elapsed(), Duration::from_secs(5));
    assert_eq!(resident.position().0.sequence, 1501);
    assert!(resident.dropped() > 0, "the live queue did not fill");
    assert!(reader.get(id).is_none());
    eprintln!(
        "1500 x 64 native stores: {spent:?}, 50 samples: {sampled:?}, {} live refusals",
        resident.dropped()
    );
    blocked.open.store(true, Relaxed);
    blocked.release.notify_waiters();
    timeout(Duration::from_secs(2), async {
        loop {
            if let Some(view) = reader.get(id)
                && view.load.active_requests == 49
                && view.index().is_some_and(|index| index.len() == 96_000)
            {
                assert_eq!(view.proof().unwrap().cursor, Some(1499));
                break;
            }
            assert!(reader.changed().await);
        }
    })
    .await
    .expect("resume from the committed source cut");
}

#[tokio::test(start_paused = true)]
async fn idle_progress_serves_a_late_join_but_a_lost_last_removal_blocks_both_readers() {
    let id = InstanceId::from_u128(1);
    let broker = Arc::new(MemoryBroker::default());
    let plane = plane_using(id, &broker, broker.clone());
    plane.roster().join(id);
    let (load, resident) = publishers(&plane).await;
    let (loads, changes) = readers(&plane).await;
    let mut fronts = vec![EvidenceReader::new(loads, changes, CLOCK_UNCERTAINTY_MS)];
    plane.ready().await.unwrap();
    let mut cache = Cache::new(SIZE, 4, true, |change| resident.try_append(change));
    cache.ingest(batch(0, vec![store(7, None, 13)]));
    for tick in 0..124 {
        if tick == 50 {
            let (loads, changes) = read_as(&plane, "late").await;
            fronts.push(EvidenceReader::new(loads, changes, CLOCK_UNCERTAINTY_MS));
        }
        if tick < 100 || tick == 122 {
            cache.observe(&native(tick + 1, Some(0))).unwrap().unwrap();
        } else if tick == 123 {
            assert!(cache.observe(&native(tick + 1, Some(1))).unwrap().is_none());
        }
        load.set(cache.load(tick as u32));
        advance(HEARTBEAT).await;
        for front in &mut fronts {
            let view = timeout(Duration::from_secs(2), async {
                loop {
                    if let Some(view) = front.get(id)
                        && view.load.active_requests == tick as u32
                        && (tick >= 100 || view.index().is_some())
                    {
                        break view;
                    }
                    assert!(front.changed().await);
                }
            })
            .await
            .expect("expected this load observation");
            if tick < 100 || tick == 122 {
                assert_eq!(view.index().unwrap().matched([hash(13)]), 1);
            } else if tick >= 120 {
                assert!(
                    view.index().is_none(),
                    "expired or unprocessed source proof"
                );
            }
        }
    }
    assert_eq!(resident.position().0.sequence, 2);
}
