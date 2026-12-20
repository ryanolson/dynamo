// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compare source identities, parent links and prefix matches, independently
//! of page layout and of the synthetic event numbers in a tree dump.
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use dynamo_kv_events::event::{
    KvCacheEvent, KvCacheEventData, KvCacheStoreData, KvCacheStoredBlockData, RouterEvent,
};
use dynamo_kv_hashing::{ExternalSequenceBlockHash, LocalBlockHash};
use dynamo_kv_indexer::host::{KvIndexerMetrics, LocalKvIndexer, WorkerKvQueryResponse as Reply};
use gdl::{ChangeKind, Coverage, Recover, Stamp};
use gdl_cache::{Edit, KvBlock, ResidentChange, ResidentIndex, ResidentStore, SourceKind};
use gdl_routing::Rebuild;
use tokio_util::sync::CancellationToken;

const PATHS: u64 = 1_170;
const LENGTH: u64 = 100;
const LAST: u64 = 100 + PATHS;
type Rows = BTreeMap<u64, (Option<u64>, u64)>;

fn store(path: u64) -> RouterEvent {
    let base = path * 4096;
    let blocks = (1..=LENGTH)
        .map(|i| KvCacheStoredBlockData {
            block_hash: ExternalSequenceBlockHash(0x8000_0000_0000_0000 + base + i),
            tokens_hash: LocalBlockHash(0x4000_0000_0000_0000 + base + i),
            mm_extra_info: None,
        })
        .collect();
    RouterEvent::new(
        7,
        KvCacheEvent {
            event_id: 100 + path,
            dp_rank: 0,
            data: KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash: None,
                start_position: None,
                blocks,
            }),
        },
    )
}

fn fold(rows: &mut Rows, event: &RouterEvent) {
    assert_eq!(event.worker_id, 7);
    assert_eq!(event.event.dp_rank, 0);
    match &event.event.data {
        KvCacheEventData::Stored(stored) => {
            let mut parent = stored.parent_hash.map(|id| id.0);
            assert!(parent.is_none_or(|id| rows.contains_key(&id)));
            for block in &stored.blocks {
                let id = block.block_hash.0;
                assert!(rows.insert(id, (parent, block.tokens_hash.0)).is_none());
                parent = Some(id);
            }
        }
        KvCacheEventData::Removed(remove) => {
            for hash in &remove.block_hashes {
                rows.remove(&hash.0);
            }
        }
        KvCacheEventData::Cleared => rows.clear(),
    }
}

fn matches(rows: &Rows, tokens: &[u64]) -> usize {
    let mut frontier = BTreeSet::from([None]);
    for (depth, &wanted) in tokens.iter().enumerate() {
        frontier = rows
            .iter()
            .filter_map(|(&id, &(parent, hash))| {
                (hash == wanted && frontier.contains(&parent)).then_some(Some(id))
            })
            .collect();
        if frontier.is_empty() {
            return depth;
        }
    }
    tokens.len()
}

fn mutation(revision: u64, event: &RouterEvent) -> ResidentChange {
    let KvCacheEventData::Stored(store) = &event.event.data else {
        panic!("expected a store")
    };
    let mut parent = store.parent_hash.map(|id| id.0);
    let edits = store
        .blocks
        .iter()
        .map(|block| {
            let block_hash = block.block_hash.0;
            Edit::Store(KvBlock {
                dp_rank: event.event.dp_rank,
                block_hash,
                parent_hash: parent.replace(block_hash),
                tokens_hash: block.tokens_hash.0,
            })
        })
        .collect();
    ResidentChange {
        stamp: Stamp {
            scope: SourceKind::Device.scope(16),
            attachment: 714,
            generation: 1,
            revision,
            coverage: Coverage::Observed,
        },
        kind: ChangeKind::Update,
        edits,
    }
}

fn check(index: &ResidentIndex, reference: &Rows) {
    assert_eq!(index.len(), reference.len());
    let mut seen = Rows::new();
    for row in index.rows() {
        assert!(!row.detached);
        let block = row.block;
        assert_eq!(block.dp_rank, 0);
        assert!(
            block.parent_hash.is_none_or(|p| seen.contains_key(&p)),
            "child before parent"
        );
        assert!(
            seen.insert(block.block_hash, (block.parent_hash, block.tokens_hash))
                .is_none()
        );
    }
    equal(reference, &seen);
    for n in 1..=(reference.len() as u64 / LENGTH) {
        let route = (1..=LENGTH).map(|i| 0x4000_0000_0000_0000 + n * 4096 + i);
        assert_eq!(index.matched(route), LENGTH as usize);
    }
}

fn equal(a: &Rows, b: &Rows) {
    assert_eq!(a.len(), b.len());
    for (id, row) in a {
        assert_eq!(b.get(id), Some(row), "block {id}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tree_dump_is_parent_first_and_resumes_at_the_real_event_cursor() {
    let stop = CancellationToken::new();
    let indexer = LocalKvIndexer::new(
        stop.clone(),
        16,
        Arc::new(KvIndexerMetrics::new_unregistered()),
        2,
    );
    let mut live = Arc::new(ResidentIndex::default());
    let mut suffix = ResidentIndex::default();
    let mut reference = Rows::new();
    let mut recent = Rows::new();
    for n in 1..=PATHS {
        let event = store(n);
        fold(&mut reference, &event);
        live = ResidentStore.apply(&live, &mutation(n, &event)).unwrap();
        if n == PATHS - 2 {
            suffix = live.as_ref().clone();
        }
        if n <= PATHS - 2 {
            fold(&mut recent, &event);
        }
        indexer.apply_event_with_buffer(event).await.unwrap();
    }
    indexer.flush_and_wait().await.unwrap();
    let range = indexer
        .get_events_in_id_range(Some(LAST - 1), Some(LAST))
        .await;
    let range_size = rmp_serde::to_vec_named(&range).unwrap().len();
    let Reply::Events {
        events,
        last_event_id,
    } = range
    else {
        panic!("recent changes left history")
    };
    assert_eq!(last_event_id, LAST);
    assert_eq!(events.len(), 2);
    for event in events {
        mutation(event.event.event_id - 100, &event)
            .apply(&mut suffix)
            .unwrap();
        fold(&mut recent, &event);
    }
    equal(&reference, &recent);
    check(&suffix, &recent);
    drop((recent, suffix));

    let expired = indexer.get_events_in_id_range(Some(101), None).await;
    let bytes = rmp_serde::to_vec_named(&expired).unwrap().len();
    let Reply::TreeDump {
        events,
        last_event_id,
        ..
    } = expired
    else {
        panic!("missing dump")
    };
    assert_eq!(last_event_id, LAST);
    assert_ne!(events.last().unwrap().event.event_id, last_event_id);
    let mut recovered = Rows::new();
    for event in events {
        fold(&mut recovered, &event);
    }
    equal(&reference, &recovered);
    assert_eq!(reference.len(), 117_000);
    let mut image = ResidentIndex::default();
    let mut wire = 0;
    for record in ResidentStore.restore(live.clone()).unwrap() {
        let row = record.unwrap();
        let encoded = rmp_serde::to_vec(&row).unwrap();
        wire += encoded.len();
        ResidentChange::insert(&mut image, rmp_serde::from_slice(&encoded).unwrap()).unwrap();
    }
    assert!((1 << 20..16 << 20).contains(&wire));
    check(&live, &reference);
    check(&image, &recovered);
    let tokens = [
        0x4000_0000_0000_1001,
        0x4000_0000_0000_1002,
        0x4000_0000_0000_2003,
    ];
    assert_eq!(matches(&reference, &tokens), 2);
    assert_eq!(live.matched(tokens), 2);
    assert_eq!(image.matched(tokens), 2);
    println!("GDL row payload {wire} bytes, excluding framing");
    assert_eq!(matches(&recovered, &tokens), 2);
    println!(
        "Dynamo: {} blocks, range {range_size} bytes, image {bytes} bytes, cursor {last_event_id}",
        reference.len()
    );

    let next = store(PATHS + 1);
    fold(&mut reference, &next);
    indexer.apply_event_with_buffer(next).await.unwrap();
    indexer.flush_and_wait().await.unwrap();
    let reply = indexer
        .get_events_in_id_range(Some(last_event_id + 1), None)
        .await;
    let Reply::Events {
        events,
        last_event_id,
    } = reply
    else {
        panic!("no live suffix")
    };
    assert_eq!(last_event_id, LAST + 1);
    assert_eq!(events.len(), 1);
    fold(&mut recovered, &events[0]);
    mutation(PATHS + 1, &events[0]).apply(&mut image).unwrap();
    check(&image, &recovered);
    equal(&reference, &recovered);
    stop.cancel();
}
