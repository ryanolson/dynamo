// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use gdl::{ChangeKind, Coverage, Recover, Stamp};
use gdl_cache::{Edit, KvBlock, SourceKind};

use super::*;

#[test]
fn cache_reader_uses_only_the_bound_subject() {
    assert!(TwoTier::SUBSCRIBES.is_empty());
}

#[derive(Clone)]
struct Sample {
    model: String,
    block_size: u32,
    active_requests: u32,
    complete: bool,
    blocks: Vec<KvBlock>,
}

impl Sample {
    fn estimate(&self, prompt: &mut Prompt<'_>) -> Estimate {
        let mut index = ResidentIndex::default();
        let stamp = Stamp {
            scope: SourceKind::Device.scope(BLOCK_SIZE),
            generation: 1,
            attachment: 1,
            revision: 1,
            coverage: if self.complete {
                Coverage::Complete
            } else {
                Coverage::Observed
            },
        };
        let edits: Vec<_> = self
            .blocks
            .iter()
            .filter(|row| row.dp_rank == 0)
            .copied()
            .map(Edit::Store)
            .collect();
        if !edits.is_empty() {
            ResidentChange {
                stamp,
                kind: ChangeKind::Update,
                edits,
            }
            .apply(&mut index)
            .unwrap();
        }
        prompt.estimate(
            &self.model,
            self.block_size,
            self.active_requests,
            Some(&index),
        )
    }
}

fn matched_blocks(sample: &Sample) -> usize {
    let tokens = tokens();
    sample.estimate(&mut Prompt::new(MODEL, &tokens)).matched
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

fn snapshot(active_requests: u32, matches: usize) -> Sample {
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
    Sample {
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
    first: Option<Sample>,
    second: Option<Sample>,
) -> gdl::Result<InstanceId> {
    let instances = [second_id(), first_id()];
    let policy = Mutex::new(build_policy().unwrap());
    let winner = choose(
        &policy,
        turn,
        MODEL,
        &tokens(),
        Instances::new("engine", &instances),
        declined,
        |id, prompt| {
            if id == first_id() {
                first.as_ref().map(|s| s.estimate(prompt))
            } else {
                assert_eq!(id, second_id());
                second.as_ref().map(|s| s.estimate(prompt))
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
    let mut gap = snapshot(0, 3);
    gap.blocks.remove(1);
    assert_eq!(matched_blocks(&gap), 1);

    let mut wrong_parent = snapshot(0, 3);
    wrong_parent.blocks[1].parent_hash = None;
    assert_eq!(matched_blocks(&wrong_parent), 1);

    let mut wrong_rank = snapshot(0, 3);
    wrong_rank.blocks[1].dp_rank = 1;
    assert_eq!(matched_blocks(&wrong_rank), 1);

    let mut unordered = snapshot(0, 3);
    unordered.blocks.reverse();
    // Native changes only establish links to a parent already observed.
    assert_eq!(matched_blocks(&unordered), 1);
    unordered.blocks.extend(snapshot(0, 3).blocks);
    assert_eq!(matched_blocks(&unordered), 3);
}

#[test]
fn initial_loss_allows_only_observed_rooted_chains() {
    let mut partial = snapshot(0, 3);
    partial.complete = false;
    let root = partial.blocks.remove(0);
    assert_eq!(matched_blocks(&partial), 0);
    partial.blocks.push(root);
    assert_eq!(matched_blocks(&partial), 1);
    partial.blocks.rotate_right(1);
    assert_eq!(matched_blocks(&partial), 3);
    partial.blocks[1].tokens_hash ^= 1;
    assert_eq!(matched_blocks(&partial), 1);
}

#[test]
fn midstream_gap_cannot_bridge_a_missing_parent_or_rank() {
    let before = snapshot(0, 3);
    assert_eq!(matched_blocks(&before), 3);
    let mut after = before;
    after.complete = false;
    let mut middle = after.blocks.remove(1);
    assert_eq!(matched_blocks(&after), 1);
    middle.dp_rank = 1;
    after.blocks.push(middle);
    assert_eq!(matched_blocks(&after), 1);
    after.blocks[2].dp_rank = 0;
    assert_eq!(matched_blocks(&after), 2);
    after.blocks.swap(1, 2);
    assert_eq!(matched_blocks(&after), 3);
}

#[test]
fn skips_cache_credit_for_ineligible_snapshots() {
    let good = snapshot(0, 3);
    for bad in [
        Sample {
            complete: false,
            blocks: Vec::new(),
            ..good.clone()
        },
        Sample {
            model: "other".to_owned(),
            ..good.clone()
        },
        Sample {
            block_size: 32,
            ..good
        },
    ] {
        assert_eq!(matched_blocks(&bad), 0);
    }
}

#[test]
fn cache_credit_requires_a_dynamite_request() {
    let policy = Mutex::new(build_policy().unwrap());
    let snapshots = [snapshot(3, 3), snapshot(0, 0)];
    let instances = [first_id(), second_id()];
    let winner = choose(
        &policy,
        0,
        "other",
        &tokens(),
        Instances::new("engine", &instances),
        &[],
        |id, prompt| Some(snapshots[usize::from(id == second_id())].estimate(prompt)),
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
    let long = Sample {
        block_size: gdl_cache::LONG_BLOCK_SIZE,
        ..snapshot(0, 0)
    };
    assert_eq!(pick(1, &[], Some(short), Some(long)).unwrap(), second_id());
}
