// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use gdl::{ChangeKind, Coverage, Recover, Stamp};
use gdl_cache::{
    Edit, KvBlock, ResidentChange, ResidentIndex, ResidentRow, ResidentStore, SourceKind,
};
use gdl_routing::Rebuild;
use std::sync::Arc;

fn row(id: u64, parent: Option<u64>, tokens: u64) -> KvBlock {
    KvBlock {
        dp_rank: 0,
        block_hash: id,
        parent_hash: parent,
        tokens_hash: tokens,
    }
}
fn put(id: u64, parent: Option<u64>, tokens: u64) -> Edit {
    Edit::Store(row(id, parent, tokens))
}
fn change(revision: u64, edits: Vec<Edit>) -> ResidentChange {
    ResidentChange {
        stamp: Stamp {
            scope: SourceKind::Device.scope(16),
            attachment: 402,
            generation: 1,
            revision,
            coverage: Coverage::Observed,
        },
        kind: ChangeKind::Update,
        edits,
    }
}

fn restore(snapshot: Arc<ResidentIndex>) -> ResidentIndex {
    let mut image = ResidentIndex::default();
    for record in ResidentStore.restore(snapshot).unwrap() {
        ResidentChange::insert(&mut image, record.unwrap()).unwrap();
    }
    image
}

#[test]
fn a_recreated_parent_cannot_restore_a_previously_evicted_link() {
    let start = change(
        1,
        vec![put(1, None, 11), put(2, Some(1), 22), put(3, Some(2), 33)],
    );
    let shared = ResidentStore.apply(&Arc::default(), &start).unwrap();
    let mut next = ResidentStore
        .apply(&shared, &change(2, vec![Edit::Remove(1), put(1, None, 44)]))
        .unwrap();
    assert_eq!(shared.matched([11, 22, 33]), 3);
    assert_eq!(next.matched([11, 22]), 0);
    assert_eq!(next.matched([44, 22]), 1);
    assert!(!next.contains_path_to(row(2, Some(1), 22)));
    let mut recovered = restore(next.clone());
    assert_eq!(recovered.matched([44, 22]), 1);
    let relink = change(3, vec![put(2, Some(1), 22)]);
    next = ResidentStore.apply(&next, &relink).unwrap();
    relink.apply(&mut recovered).unwrap();
    for view in [next.as_ref(), &recovered] {
        assert_eq!(view.matched([44, 22, 33]), 2);
        assert!(view.contains_path_to(row(2, Some(1), 22)));
        assert!(!view.contains_path_to(row(3, Some(2), 33)));
    }
}

#[test]
fn repeating_a_detached_store_preserves_the_same_links_after_restore() {
    let start = change(
        1,
        vec![
            put(1, None, 11),
            put(2, Some(1), 22),
            put(3, Some(2), 33),
            Edit::Remove(1),
        ],
    );
    let mut publisher = ResidentStore.apply(&Arc::default(), &start).unwrap();
    let mut reader = restore(publisher.clone());
    let repeat = change(2, vec![put(2, Some(1), 22)]);
    publisher = ResidentStore.apply(&publisher, &repeat).unwrap();
    repeat.apply(&mut reader).unwrap();

    for view in [publisher.as_ref(), &reader] {
        let mut rows: Vec<_> = view.rows().collect();
        rows.sort_by_key(|r| r.block.block_hash);
        assert_eq!(
            rows,
            [
                ResidentRow {
                    block: row(2, Some(1), 22),
                    detached: true
                },
                ResidentRow {
                    block: row(3, Some(2), 33),
                    detached: false
                },
            ]
        );
        assert_eq!(view.matched([11, 22, 33]), 0);
    }

    let relink = change(3, vec![put(1, None, 11), put(2, Some(1), 22)]);
    publisher = ResidentStore.apply(&publisher, &relink).unwrap();
    relink.apply(&mut reader).unwrap();
    for view in [publisher.as_ref(), &reader] {
        assert_eq!(view.matched([11, 22, 33]), 2);
        assert!(!view.contains_path_to(row(3, Some(2), 33)));
    }
}

#[test]
fn siblings_with_the_same_local_hash_and_hidden_paths_survive_a_restore() {
    let start = change(
        1,
        vec![
            put(8, None, 8),
            put(10, Some(8), 9),
            put(11, Some(8), 9),
            put(12, Some(10), 10),
            put(13, Some(11), 11),
            put(7, Some(1), 7),
            put(1, None, 1),
        ],
    );
    let shared = ResidentStore.apply(&Arc::default(), &start).unwrap();
    for view in [shared.as_ref(), &restore(shared.clone())] {
        assert_eq!(view.matched([8, 9, 10]), 3);
        assert_eq!(view.matched([8, 9, 11]), 3);
        assert_eq!(view.matched([8, 9, 8]), 2);
        assert_eq!(view.matched([1, 7]), 1);
        assert_eq!(view.len(), 7);
        assert!(!view.contains_path_to(row(11, Some(8), 10)));
    }
}

#[test]
fn invalid_records_and_failed_batches_do_not_publish_a_partial_edit() {
    let first = row(1, None, 1);
    let mut image = ResidentIndex::default();
    for block in [
        row(3, Some(1), 2),
        row(2, Some(2), 2),
        KvBlock {
            dp_rank: 1,
            ..first
        },
    ] {
        assert!(
            ResidentChange::insert(
                &mut image,
                ResidentRow {
                    block,
                    detached: false
                }
            )
            .is_err()
        );
    }
    let good = ResidentRow {
        block: first,
        detached: false,
    };
    ResidentChange::insert(&mut image, good).unwrap();
    assert!(ResidentChange::insert(&mut image, good).is_err());
    let image = Arc::new(image);
    assert!(
        ResidentStore
            .apply(
                &image,
                &change(
                    2,
                    vec![
                        Edit::Remove(1),
                        Edit::Store(KvBlock {
                            dp_rank: 1,
                            ..first
                        })
                    ]
                )
            )
            .is_err()
    );
    assert!(image.contains_path_to(first));
}

#[test]
fn a_numbered_invalidation_discards_every_link_and_an_empty_clear_is_verified() {
    let mut image = ResidentIndex::default();
    change(1, vec![put(2, None, 12), put(3, Some(2), 13)])
        .apply(&mut image)
        .unwrap();
    let mut marker = change(0, vec![]);
    marker.kind = ChangeKind::Invalidate;
    marker.stamp.generation += 1;
    marker.apply(&mut image).unwrap();
    assert!(image.is_empty());
    assert_eq!(image.matched([12, 13]), 0);
    marker.kind = ChangeKind::Clear;
    marker.stamp.coverage = Coverage::Complete;
    marker.stamp.revision = 1;
    marker.edits.push(put(4, None, 14));
    marker.apply(&mut image).unwrap();
    assert_eq!(image.matched([14]), 1);
    marker.edits.clear();
    marker.stamp.revision = 2;
    marker.apply(&mut image).unwrap();
    assert!(image.is_empty());
}
