// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One test process and one thread so the allocator sees both transient
//! writes and retained roots, without other tests contributing allocations.
use gdl::{ChangeKind, Coverage, Recover, Snapshot, Stamp};
use gdl_cache::{Edit, KvBlock, ResidentChange, ResidentIndex, SourceKind};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering::Relaxed},
    },
    time::Instant,
};

struct Counting;
#[global_allocator]
static ALLOCATOR: Counting = Counting;
static TOTAL: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: forward every allocation and its unchanged layout to System.
// The counters use only atomics and cannot call the allocator recursively.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forward the caller's valid allocation layout.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            TOTAL.fetch_add(layout.size(), Relaxed);
            let prior = LIVE.fetch_add(layout.size(), Relaxed);
            PEAK.fetch_max(prior + layout.size(), Relaxed);
        }
        ptr
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Relaxed);
        // SAFETY: the caller supplies the original System pointer and layout.
        unsafe { System.dealloc(ptr, layout) };
    }
}

fn store(number: u64, rows: std::ops::Range<u64>) -> ResidentChange {
    ResidentChange {
        stamp: Stamp {
            scope: SourceKind::Device.scope(16),
            attachment: 127,
            generation: 7,
            revision: number,
            coverage: Coverage::Observed,
        },
        kind: ChangeKind::Update,
        edits: rows
            .map(|n| {
                Edit::Store(KvBlock {
                    dp_rank: 0,
                    block_hash: u64::MAX - n,
                    parent_hash: None,
                    tokens_hash: (1 << 63) + n,
                })
            })
            .collect(),
    }
}

#[test]
fn live_and_range_edits_copy_only_the_paths_to_changed_rows() {
    let baseline = LIVE.load(Relaxed);
    PEAK.store(baseline, Relaxed);
    let mut tree = ResidentIndex::default();
    let started = Instant::now();
    for n in 0..1170 {
        store(n + 1, n * 100..n * 100 + 100)
            .apply(&mut tree)
            .unwrap();
    }
    let build = started.elapsed();
    let held = LIVE.load(Relaxed) - baseline;
    assert_eq!(tree.len(), 117_000);
    assert!(ResidentChange::retained_bytes(&tree) >= held);
    assert!(ResidentChange::retained_bytes(&tree) <= 64 << 20);

    let before = TOTAL.load(Relaxed);
    let pinned = tree.clone();
    assert_eq!(ResidentChange::row_count(&pinned), 117_000);
    assert_eq!(
        TOTAL.load(Relaxed),
        before,
        "capturing an index must share its roots"
    );
    let mut cursor = ResidentChange::snapshot_rows(&pinned);
    let one = store(1171, 117_000..117_001);
    let before = TOTAL.load(Relaxed);
    let mut live = tree.clone();
    one.apply(&mut live).unwrap();
    let publication = TOTAL.load(Relaxed) - before;
    let before = TOTAL.load(Relaxed);
    let mut range = tree.clone();
    one.apply(&mut range).unwrap();
    let range = Arc::new(range);
    let repair = TOTAL.load(Relaxed) - before;
    for bytes in [publication, repair] {
        assert!(bytes > 0 && bytes < 16 * 1024, "copied {bytes} bytes");
    }
    for view in [range.as_ref(), &live] {
        assert_eq!(view.len(), 117_001);
        assert_eq!(view.matched([(1 << 63) + 117_000]), 1);
    }
    assert_eq!(tree.matched([(1 << 63) + 117_000]), 0);

    let restore = Instant::now();
    let mut recovered = ResidentIndex::default();
    let mut bytes = 0;
    for row in &mut cursor {
        bytes += rmp_serde::to_vec(&row).unwrap().len();
        ResidentChange::insert(&mut recovered, row).unwrap();
    }
    let install = restore.elapsed();
    assert_eq!(recovered.len(), 117_000);
    assert!(recovered.rows().eq(tree.rows()));
    assert!((1 << 20..16 << 20).contains(&bytes));
    let peak = PEAK.load(Relaxed) - baseline;
    drop((recovered, range, live, cursor, pinned, tree, one));
    assert!(LIVE.load(Relaxed) <= baseline + 4096);
    println!(
        "117000 rows, encoded records {bytes} B, root {held} B, peak {peak} B, live {publication} B, range {repair} B, build {build:?}, local restore {install:?}"
    );
}
