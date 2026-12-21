// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod pressure;

use super::*;
use dynamo_kv_events::zmq_wire::KvEventBatch;
use gdl::Recover;
use gdl_cache::{DEFAULT_BLOCK_SIZE as SIZE, ResidentIndex};
use gdl_routing::{LiveCopy, RecoveryCause};
use serde_json::json;

fn receipt(change: &ResidentChange, live: LiveCopy) -> Result<Committed<Cut>, ManagedAppendError> {
    Ok(Committed {
        position: Cut {
            sequence: 1,
            stamp: change.stamp,
        },
        live,
    })
}

fn batch(cursor: u64, events: Vec<RawKvEvent>) -> DecodedZmqKvBatch {
    DecodedZmqKvBatch {
        source_cursor: cursor,
        batch: KvEventBatch {
            ts: unix_ms() as f64 / 1000.,
            events,
            data_parallel_rank: Some(0),
        },
    }
}

fn store(id: u64, parent: Option<u64>, token: u32) -> RawKvEvent {
    serde_json::from_value(json!({
        "type":"BlockStored","block_hashes":[id],"parent_block_hash":parent,"block_size":SIZE,
        "token_ids":vec![token;SIZE as usize],"group_idx":0
    }))
    .unwrap()
}

fn remove(id: u64) -> RawKvEvent {
    serde_json::from_value(json!({
        "type":"BlockRemoved","block_hashes":[id],"group_idx":0
    }))
    .unwrap()
}

fn native(id: u64, cursor: Option<u64>) -> WriterObservation {
    WriterObservation {
        id,
        cursor,
        captured_ms: unix_ms(),
    }
}

fn hash(token: u32) -> u64 {
    compute_block_hash_for_seq(&[token; SIZE as usize], SIZE, Default::default())[0].0
}

#[test]
fn only_rank_zero_consumes_its_numbers_and_filtered_batches_keep_the_same_cut() {
    let mut index = ResidentIndex::default();
    let mut cache = Cache::new(SIZE, 4, true, |c| {
        c.apply(&mut index).unwrap();
        receipt(&c, LiveCopy::Queued)
    });
    let proof = cache.observe(&native(1, None)).unwrap().unwrap();
    assert!(proof.cursor.is_none());
    cache.ingest(batch(0, vec![store(7, None, 1)]));
    let cut = cache.load(2).watermark;
    let mut alien = batch(55, vec![RawKvEvent::AllBlocksCleared { ownership: None }]);
    alien.batch.data_parallel_rank = Some(1);
    cache.ingest(alien);
    let mut other = store(8, None, 2);
    if let RawKvEvent::BlockStored { group_idx, .. } = &mut other {
        *group_idx = Some(1);
    }
    cache.ingest(batch(1, vec![other]));
    let proof = cache.observe(&native(2, Some(1))).unwrap().unwrap();
    assert_eq!(proof.stamp, cut);
    assert_eq!(proof.cursor, Some(1));
    assert_eq!(cache.load(2).active_requests, 2);
    assert_eq!(index.len(), 1);
    assert_eq!(index.matched([hash(1)]), 1);
}

#[test]
fn loss_of_event_zero_or_a_removal_discards_prior_links_and_preserves_only_observed_paths() {
    let mut index = ResidentIndex::default();
    let mut cache = Cache::new(SIZE, 4, true, |c| {
        c.apply(&mut index).unwrap();
        receipt(&c, LiveCopy::Queued)
    });
    cache.ingest(batch(1, vec![store(11, None, 1), store(22, Some(11), 2)]));
    let first = cache.load(0).watermark;
    assert_eq!(first.coverage, Coverage::Observed);
    let warm = cache.observe(&native(1, Some(1))).unwrap().unwrap();
    assert_eq!(warm.stamp, first);
    // The final native batch was lost. A connected socket is insufficient.
    assert!(cache.observe(&native(2, Some(2))).unwrap().is_none());
    assert!(cache.load(0).evidence.is_none());
    cache.ingest(batch(3, vec![store(33, Some(22), 3)]));
    assert!(cache.observe(&native(2, Some(2))).is_err());
    cache.ingest(batch(4, vec![store(44, None, 4), store(55, Some(44), 5)]));
    let next = cache.observe(&native(3, Some(4))).unwrap().unwrap();
    assert_eq!(next.stamp.generation, first.generation + 1);
    assert_eq!(next.stamp.coverage, Coverage::Observed);
    assert_eq!(index.len(), 3);
    assert_eq!(index.matched([hash(1), hash(2), hash(3)]), 0);
    assert_eq!(index.matched([hash(3)]), 0);
    assert_eq!(index.matched([hash(4), hash(5)]), 2);
}

#[test]
fn the_writer_barrier_resolves_at_exactly_its_committed_batch() {
    let mut cache = Cache::new(SIZE, 7, true, |c| receipt(&c, LiveCopy::SkippedFull));
    let first = native(2, Some(0));
    assert!(cache.observe(&first).unwrap().is_none());
    cache.ingest(batch(0, vec![store(7, None, 1), store(8, Some(7), 2)]));
    let cut = cache.load(1).watermark;
    cache.ingest(batch(1, vec![remove(7)]));
    assert_eq!(cache.observe(&first).unwrap().unwrap().stamp, cut);
    assert_eq!(cache.load(0).watermark.revision, cut.revision + 1);
    let second = cache.observe(&native(3, Some(1))).unwrap().unwrap();
    let again = cache.observe(&native(4, Some(1))).unwrap().unwrap();
    assert!(again.id > second.id);
    assert_eq!(again.stamp, second.stamp);
}

#[test]
fn a_recreated_parent_cannot_restore_a_previously_evicted_link() {
    let mut index = ResidentIndex::default();
    let mut cache = Cache::new(SIZE, 7, false, |c| {
        c.apply(&mut index).unwrap();
        receipt(&c, LiveCopy::Queued)
    });
    cache.ingest(batch(0, vec![store(1, None, 11), store(2, Some(1), 22)]));
    let before = cache.load(0).watermark;
    cache.ingest(batch(1, vec![remove(1), store(1, None, 33)]));
    let after = cache.load(0).watermark;
    assert_eq!(after.revision, before.revision + 1);
    assert_eq!(index.matched([hash(33), hash(22)]), 1);
}

#[test]
fn an_event_only_source_cannot_renew_evidence_on_its_load_timer() {
    let mut cache = Cache::new(SIZE, 7, false, |c| receipt(&c, LiveCopy::Queued));
    cache.ingest(batch(0, vec![store(1, None, 11)]));
    let first = cache.load(1);
    assert!(first.evidence.is_some());
    for n in 0..100 {
        let sample = cache.load(n);
        assert!(sample.observation > first.observation);
        assert_eq!(sample.evidence, first.evidence);
        assert_eq!(sample.active_requests, n);
    }
    cache.ingest(batch(
        1,
        vec![
            RawKvEvent::AllBlocksCleared { ownership: None },
            store(2, None, 2),
        ],
    ));
    let cleared = cache.load(1);
    assert_eq!(cleared.watermark.coverage, Coverage::Complete);
    assert!(cleared.evidence.unwrap().id > first.evidence.unwrap().id);
}

#[test]
fn a_failed_or_malformed_batch_has_no_partial_revision_or_evidence() {
    let mut index = ResidentIndex::default();
    let mut cache = Cache::new(SIZE, 4, false, |c| {
        if c.edits.len() > 1 {
            return Err(ManagedAppendError::NeedsRecovery {
                current: Cut {
                    sequence: 2,
                    stamp: Stamp {
                        revision: c.stamp.revision - 1,
                        ..c.stamp
                    },
                },
                cause: RecoveryCause::InvalidChange,
            });
        }
        c.apply(&mut index).unwrap();
        receipt(&c, LiveCopy::Queued)
    });
    cache.ingest(batch(0, vec![store(1, None, 11)]));
    let before = cache.load(0);
    cache.ingest(batch(1, vec![remove(1), store(2, None, 22)]));
    let lost = cache.load(0);
    assert!(lost.evidence.is_none());
    assert_eq!(lost.watermark.generation, before.watermark.generation + 1);
    assert_eq!(lost.watermark.revision, 0);
    let mut malformed = store(1, None, 22);
    if let RawKvEvent::BlockStored { token_ids, .. } = &mut malformed {
        token_ids.pop();
    }
    cache.ingest(batch(2, vec![store(1, None, 11), malformed]));
    assert_eq!(
        cache.load(0).watermark.generation,
        lost.watermark.generation + 1
    );
    assert!(index.is_empty());
}

#[test]
fn the_error_cut_controls_invalidation_and_a_failed_reset_retires_the_source() {
    for refuse_reset in [false, true] {
        let mut calls = Vec::new();
        let mut cache = Cache::new(SIZE, 4, false, |change| {
            calls.push((change.kind, change.stamp.generation, change.stamp.revision));
            match calls.len() {
                3 => Err(ManagedAppendError::StampMismatch {
                    current: Cut {
                        sequence: 17,
                        stamp: Stamp {
                            generation: 5,
                            ..change.stamp
                        },
                    },
                }),
                4 if refuse_reset => Err(ManagedAppendError::NeedsRecovery {
                    current: Cut {
                        sequence: 17,
                        stamp: Stamp {
                            generation: 5,
                            ..change.stamp
                        },
                    },
                    cause: RecoveryCause::Unhealthy,
                }),
                _ => receipt(&change, LiveCopy::SkippedFull),
            }
        });
        cache.ingest(batch(0, vec![store(1, None, 1)]));
        assert!(cache.load(0).evidence.is_some());
        cache.ingest(batch(1, vec![remove(1)]));
        let lost = cache.load(2);
        assert_eq!(lost.healthy, !refuse_reset);
        assert!(lost.evidence.is_none());
        cache.ingest(batch(2, vec![store(2, None, 2)]));
        let next = cache.load(3);
        assert_eq!(next.active_requests, 3);
        assert_eq!(next.evidence.is_some(), !refuse_reset);
        if !refuse_reset {
            assert_eq!((lost.watermark.generation, lost.watermark.revision), (6, 0));
            assert_eq!((next.watermark.generation, next.watermark.revision), (6, 1));
        }
        assert_eq!(calls[3], (ChangeKind::Invalidate, 6, 0));
        assert_eq!(calls.len(), if refuse_reset { 4 } else { 5 });
    }
}

#[test]
fn a_stopped_publisher_is_dropped_without_retry_while_load_continues() {
    let token = Arc::new(());
    let weak = Arc::downgrade(&token);
    let mut cache = Cache::new(SIZE, 4, false, move |change| {
        let _guard = &token;
        if change.kind == ChangeKind::Invalidate {
            return receipt(&change, LiveCopy::Queued);
        }
        Err(ManagedAppendError::Stopped)
    });
    cache.ingest(batch(0, vec![store(1, None, 1)]));
    assert!(weak.upgrade().is_none(), "publisher stayed alive");
    let load = cache.load(3);
    assert_eq!(load.active_requests, 3);
    assert!(!load.healthy);
    assert!(load.evidence.is_none());
}

#[test]
fn a_large_observed_index_preserves_every_root_after_the_mock_physical_limit() {
    let mut index = ResidentIndex::default();
    let mut cache = Cache::new(SIZE, 1, true, |c| {
        c.apply(&mut index).unwrap();
        receipt(&c, LiveCopy::Queued)
    });
    for start in (1..=117_000).step_by(1_000) {
        cache.record(
            ChangeKind::Update,
            (start..start + 1000)
                .map(|id| {
                    Edit::Store(KvBlock {
                        dp_rank: 0,
                        block_hash: id,
                        parent_hash: None,
                        tokens_hash: id,
                    })
                })
                .collect(),
        );
    }
    let load = cache.load(3);
    assert!(rmp_serde::to_vec(&load).unwrap().len() < 1024);
    assert_eq!(index.len(), 117_000);
}

#[test]
fn one_long_prompt_can_fill_the_mocker_without_exceeding_native_admission() {
    use gdl_cache::LONG_BLOCK_SIZE;
    let mut event = store(1, None, 1);
    let RawKvEvent::BlockStored {
        block_size,
        block_hashes,
        token_ids,
        ..
    } = &mut event
    else {
        unreachable!()
    };
    *block_size = LONG_BLOCK_SIZE as usize;
    *block_hashes = (1..=crate::MAX_BLOCKS as u64)
        .map(BlockHashValue::Unsigned)
        .collect();
    // A real vocabulary can include token IDs that need all five bytes
    // in MessagePack. The native socket includes every token in the batch.
    *token_ids = vec![100_000; crate::MAX_BLOCKS * *block_size];
    let payload = rmp_serde::to_vec_named(&(1.0_f64, [event], Some(0_i32))).unwrap();
    assert!(payload.len() > 1024 * 1024);
    let mut index = ResidentIndex::default();
    let mut cache = Cache::new(LONG_BLOCK_SIZE, 6, true, |c| {
        c.apply(&mut index).unwrap();
        receipt(&c, LiveCopy::Queued)
    });
    let frame = |data| tmq::Multipart::from(vec![Vec::new(), 0_u64.to_be_bytes().to_vec(), data]);
    cache.receive(frame(payload));
    assert_eq!(cache.counts.stores, crate::MAX_BLOCKS as u64);
    assert_eq!(cache.stamp.coverage, Coverage::Complete);
    assert_eq!(cache.stamp.revision, 2);
    let generation = cache.stamp.generation;
    cache.receive(frame(vec![0; MAX_BATCH_BYTES + 1]));
    assert_eq!(cache.stamp.generation, generation + 1);
    assert_eq!(cache.stamp.coverage, Coverage::Observed);
    assert!(index.is_empty());
}
