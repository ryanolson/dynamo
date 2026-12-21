// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::tests::subjects::{plane_using, publishers, read_as, readers};
use bytes::Bytes;
use futures::future::BoxFuture;
use gdl_cache::{CLOCK_UNCERTAINTY_MS, EvidenceReader, LoadOnlyReason, WorkerEvidence};
use gdl_events::{Fault, MemoryBroker, PublishClient, PublishError};
use gdl_routing::{InstanceId, Unavailable};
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
        load.publish_latest(report);
        sampled += begin.elapsed();
        advance(HEARTBEAT).await;
    }
    assert_eq!(start.elapsed(), Duration::from_secs(5));
    assert_eq!(resident.position().0.sequence, 1501);
    assert!(resident.dropped() > 0, "the live queue did not fill");
    assert!(matches!(reader.get(id), WorkerEvidence::NoLoad { .. }));
    eprintln!(
        "1500 x 64 native stores: {spent:?}, 50 samples: {sampled:?}, {} live refusals",
        resident.dropped()
    );
    blocked.open.store(true, Relaxed);
    blocked.release.notify_waiters();
    timeout(Duration::from_secs(2), async {
        loop {
            if let WorkerEvidence::Ready { load, index } = reader.get(id)
                && load.active_requests == 49
                && index.len() == 96_000
            {
                assert_eq!(index.proof().cursor, Some(1499));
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
        load.publish_latest(cache.load(tick as u32));
        advance(HEARTBEAT).await;
        for front in &mut fronts {
            let view = timeout(Duration::from_secs(2), async {
                loop {
                    match front.get(id) {
                        WorkerEvidence::Ready { load, index }
                            if load.active_requests == tick as u32 =>
                        {
                            break Ok(index);
                        }
                        WorkerEvidence::LoadOnly { load, reason }
                            if tick >= 100 && load.active_requests == tick as u32 =>
                        {
                            break Err(reason);
                        }
                        _ => {}
                    }
                    assert!(front.changed().await);
                }
            })
            .await
            .expect("expected this load observation");
            if tick < 100 || tick == 122 {
                assert_eq!(view.unwrap().matched([hash(13)]), 1);
            } else if tick >= 120 {
                assert_eq!(
                    view.err(),
                    Some(if tick == 123 {
                        LoadOnlyReason::MissingProof
                    } else {
                        LoadOnlyReason::StaleProof
                    })
                );
            }
        }
    }
    assert_eq!(resident.position().0.sequence, 2);
}

#[tokio::test(start_paused = true)]
async fn a_failed_second_edit_advances_neither_the_committed_cut_nor_a_pinned_view() {
    let id = InstanceId::from_u128(1);
    let broker = Arc::new(MemoryBroker::default());
    let plane = plane_using(id, &broker, broker.clone());
    plane.roster().join(id);
    let (_load, log) = publishers(&plane).await;
    let (_loads, mut reader) = readers(&plane).await;
    plane.ready().await.unwrap();
    let mut source = Cache::new(SIZE, 3, true, |c| log.try_append(c));
    source.ingest(batch(0, vec![store(1, None, 1)]));
    let (current, _) = log.position();
    let pinned = timeout(Duration::from_secs(2), async {
        loop {
            if let Ok(view) = reader.get(id)
                && view.cut() == current
            {
                break view;
            }
            assert!(reader.changed().await);
        }
    })
    .await
    .expect("the original root");
    let first = pinned.index().rows().next().unwrap().block;
    let bad = ResidentChange {
        stamp: Stamp {
            revision: current.stamp.revision + 1,
            ..current.stamp
        },
        kind: ChangeKind::Update,
        edits: vec![
            Edit::Remove(1),
            Edit::Store(KvBlock {
                dp_rank: 1,
                ..first
            }),
        ],
    };
    assert_eq!(
        log.try_append(bad),
        Err(ManagedAppendError::NeedsRecovery {
            current,
            cause: RecoveryCause::InvalidChange,
        })
    );
    assert_eq!(log.position(), (current, false));
    assert!(pinned.index().contains_path_to(first));
}

async fn wait_for(
    reader: &mut EvidenceReader,
    id: InstanceId,
    ready: impl Fn(WorkerEvidence) -> bool,
) {
    timeout(Duration::from_secs(1), async {
        while !ready(reader.get(id)) {
            assert!(reader.changed().await);
        }
    })
    .await
    .expect("evidence transition");
}

#[tokio::test(start_paused = true)]
async fn an_overtaking_load_and_a_real_gap_only_withhold_credit_from_the_affected_worker() {
    use WorkerEvidence::*;
    let broker = Arc::new(MemoryBroker::default());
    // Stop the reader's private requests without blocking either worker's live traffic.
    let requests = Arc::new(Stalled {
        broker: broker.clone(),
        open: AtomicBool::new(true),
        release: Default::default(),
    });
    let [a, b, front] = [1, 2, 99].map(InstanceId::from_u128);
    let selector = plane_using(front, &broker, requests.clone());
    let left = plane_using(a, &broker, broker.clone());
    let right = plane_using(b, &broker, broker.clone());
    let (report_a, log_a) = publishers(&left).await;
    let (report_b, log_b) = publishers(&right).await;
    let (loads, changes) = readers(&selector).await;
    let mut reader = EvidenceReader::new(loads, changes.clone(), CLOCK_UNCERTAINTY_MS);
    assert!(matches!(
        reader.get(a),
        NoLoad {
            log: Err(Unavailable::NotListed)
        }
    ));
    selector.roster().join(a);
    selector.roster().join(b);
    assert!(matches!(
        reader.get(a),
        NoLoad {
            log: Err(Unavailable::AwaitingBase)
        }
    ));
    for plane in [&left, &right, &selector] {
        plane.ready().await.unwrap();
    }
    let mut first = Cache::new(SIZE, 3, true, |c| log_a.try_append(c));
    let mut second = Cache::new(SIZE, 4, true, |c| log_b.try_append(c));
    first.observe(&native(1, None)).unwrap().unwrap();
    second.ingest(batch(0, vec![store(2, None, 2)]));
    second.observe(&native(1, Some(0))).unwrap().unwrap();
    report_a.publish_latest(first.load(1));
    report_b.publish_latest(second.load(2));
    wait_for(
        &mut reader,
        a,
        |v| matches!(v, Ready { index, .. } if index.is_empty()),
    )
    .await;
    let warm = |v| matches!(v, Ready { index, .. } if index.matched([hash(2)]) == 1);
    wait_for(&mut reader, b, warm).await;
    requests.open.store(false, Relaxed);

    let mut ahead = first.load(3);
    ahead.watermark.revision += 1;
    report_a.publish_latest(ahead);
    wait_for(&mut reader, a, |v| {
        matches!(v, LoadOnly { load, reason: LoadOnlyReason::WatermarkAhead }
        if load.active_requests == 3)
    })
    .await;
    assert!(changes.get(a).is_ok(), "load alone must not start a repair");
    assert!(warm(reader.get(b)));
    first.ingest(batch(0, vec![store(1, None, 1)]));
    wait_for(
        &mut reader,
        a,
        |v| matches!(v, Ready { index, .. } if index.matched([hash(1)]) == 1),
    )
    .await;

    // The lost removal is followed by a new store of the same key.
    broker.fault_next(Fault::Lose);
    first.ingest(batch(1, vec![remove(1)]));
    first.ingest(batch(2, vec![store(1, None, 7)]));
    wait_for(&mut reader, a, |v| {
        matches!(
            v,
            LoadOnly {
                reason: LoadOnlyReason::LogUnavailable(Unavailable::Repairing(_)),
                ..
            }
        )
    })
    .await;
    assert_eq!(broker.fault_stats().lost, 1);
    assert!(warm(reader.get(b)));
    requests.open.store(true, Relaxed);
    requests.release.notify_waiters();
    wait_for(&mut reader, a, |v| {
        matches!(v, Ready { index, .. }
        if index.matched([hash(1)]) == 0 && index.matched([hash(7)]) == 1)
    })
    .await;
    assert!(warm(reader.get(b)));
}
