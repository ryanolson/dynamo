// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use gdl_cache::KvBlock;

use super::*;

#[test]
fn cache_reader_uses_only_the_bound_subject() {
    assert!(TwoTier::SUBSCRIBES.is_empty());
}

#[test]
fn snapshot_credit_expires_after_two_seconds() {
    let sample = Arc::new(snapshot(3, 3));
    let read = |age| {
        fresh_snapshot(EventValue {
            value: Arc::clone(&sample),
            age,
        })
    };
    assert_eq!(read(Duration::from_secs(2)).as_ref(), Some(&sample));
    assert!(read(Duration::from_secs(2) + Duration::from_nanos(1)).is_none());
}

fn first_id() -> InstanceId {
    InstanceId::from_u128(1)
}

fn second_id() -> InstanceId {
    InstanceId::from_u128((1 << 64) + 1)
}

fn tokens() -> Vec<u32> {
    (0..(3 * BLOCK_SIZE + 1)).collect()
}

fn snapshot(active_requests: u32, matches: usize) -> KvSnapshot {
    let blocks = compute_block_hash_for_seq(&tokens(), BLOCK_SIZE, Default::default())
        .iter()
        .take(matches)
        .enumerate()
        .map(|(idx, hash)| KvBlock {
            dp_rank: 0,
            block_hash: idx as u64 + 10,
            parent_hash: (idx > 0).then_some(idx as u64 + 9),
            tokens_hash: hash.0,
        })
        .collect();
    KvSnapshot {
        model: MODEL.to_owned(),
        block_size: BLOCK_SIZE,
        active_requests,
        complete: true,
        blocks,
    }
}

fn pick(
    turn: usize,
    declined: &[InstanceId],
    first: Option<KvSnapshot>,
    second: Option<KvSnapshot>,
) -> gdl::Result<InstanceId> {
    let first = first.map(Arc::new);
    let second = second.map(Arc::new);
    let instances = [second_id(), first_id()];
    let policy = Mutex::new(build_policy().unwrap());
    let winner = choose(
        &policy,
        turn,
        MODEL,
        &tokens(),
        Instances::new("engine", &instances),
        declined,
        |id| {
            if id == first_id() {
                first.clone()
            } else {
                assert_eq!(id, second_id());
                second.clone()
            }
        },
    )?;
    Ok(winner.id())
}

#[test]
fn cache_hit_beats_idle_worker_at_both_rotations() {
    for turn in 0..2 {
        assert_eq!(
            pick(turn, &[], Some(snapshot(3, 3)), Some(snapshot(0, 0))).unwrap(),
            first_id()
        );
    }
    // The partial fourth block counts in the request size but earns no cache credit.
    assert_eq!(
        pick(0, &[], Some(snapshot(3, 2)), Some(snapshot(0, 0))).unwrap(),
        second_id()
    );
}

#[test]
fn high_load_overrides_cache() {
    assert_eq!(
        pick(0, &[], Some(snapshot(33, 3)), Some(snapshot(0, 0))).unwrap(),
        second_id()
    );
}

#[test]
fn gap_wrong_parent_and_wrong_rank_stop_the_prefix() {
    let hashes = compute_block_hash_for_seq(&tokens(), BLOCK_SIZE, Default::default());
    let mut gap = snapshot(0, 3);
    gap.blocks.remove(1);
    assert_eq!(matched_blocks(&gap, &hashes), 1);

    let mut wrong_parent = snapshot(0, 3);
    wrong_parent.blocks[1].parent_hash = None;
    assert_eq!(matched_blocks(&wrong_parent, &hashes), 1);

    let mut wrong_rank = snapshot(0, 3);
    wrong_rank.blocks[1].dp_rank = 1;
    assert_eq!(matched_blocks(&wrong_rank, &hashes), 1);

    let mut unordered = snapshot(0, 3);
    unordered.blocks.reverse();
    assert_eq!(matched_blocks(&unordered, &hashes), 3);
}

#[test]
fn initial_loss_allows_only_observed_rooted_chains() {
    let hashes = compute_block_hash_for_seq(&tokens(), BLOCK_SIZE, Default::default());
    let mut partial = snapshot(0, 3);
    partial.complete = false;
    let root = partial.blocks.remove(0);
    assert_eq!(matched_blocks(&partial, &hashes), 0);
    partial.blocks.push(root);
    assert_eq!(matched_blocks(&partial, &hashes), 3);
    partial.blocks[0].tokens_hash ^= 1;
    assert_eq!(matched_blocks(&partial, &hashes), 1);
}

#[test]
fn midstream_gap_cannot_bridge_a_missing_parent_or_rank() {
    let hashes = compute_block_hash_for_seq(&tokens(), BLOCK_SIZE, Default::default());
    let before = snapshot(0, 3);
    assert_eq!(matched_blocks(&before, &hashes), 3);
    let mut after = before;
    after.complete = false;
    let mut middle = after.blocks.remove(1);
    assert_eq!(matched_blocks(&after, &hashes), 1);
    middle.dp_rank = 1;
    after.blocks.push(middle);
    assert_eq!(matched_blocks(&after, &hashes), 1);
    after.blocks[2].dp_rank = 0;
    assert_eq!(matched_blocks(&after, &hashes), 3);
}

#[test]
fn skips_cache_credit_for_ineligible_snapshots() {
    let hashes = compute_block_hash_for_seq(&tokens(), BLOCK_SIZE, Default::default());
    let good = snapshot(0, 3);
    for bad in [
        KvSnapshot {
            complete: false,
            blocks: Vec::new(),
            ..good.clone()
        },
        KvSnapshot {
            model: "other".to_owned(),
            ..good.clone()
        },
        KvSnapshot {
            block_size: 32,
            ..good
        },
    ] {
        assert_eq!(matched_blocks(&bad, &hashes), 0);
    }
}

#[test]
fn cache_credit_requires_a_dynamite_request() {
    let policy = Mutex::new(build_policy().unwrap());
    let snapshots = [Arc::new(snapshot(3, 3)), Arc::new(snapshot(0, 0))];
    let instances = [first_id(), second_id()];
    let winner = choose(
        &policy,
        0,
        "other",
        &tokens(),
        Instances::new("engine", &instances),
        &[],
        |id| Some(snapshots[usize::from(id == second_id())].clone()),
    )
    .unwrap();
    assert_eq!(winner.id(), second_id());
}

#[test]
fn cold_ties_rotate_and_declined_workers_are_excluded() {
    assert_eq!(pick(0, &[], None, None).unwrap(), first_id());
    assert_eq!(pick(1, &[], None, None).unwrap(), second_id());
    assert_eq!(
        pick(0, &[first_id()], Some(snapshot(0, 3)), None).unwrap(),
        second_id()
    );
    assert!(pick(0, &[first_id(), second_id()], None, None).is_err());
}

#[test]
fn incompatible_profiles_receive_no_cache_credit() {
    let short = snapshot(0, 3);
    let long = KvSnapshot {
        block_size: gdl_cache::LONG_BLOCK_SIZE,
        ..snapshot(0, 0)
    };
    assert_eq!(pick(1, &[], Some(short), Some(long)).unwrap(), second_id());
}
