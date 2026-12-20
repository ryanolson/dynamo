// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::{DEFAULT_BLOCK_SIZE, SourceKind};

fn sample(id: u64, now: u64) -> WorkerLoad {
    let watermark = Stamp {
        scope: SourceKind::Device.scope(DEFAULT_BLOCK_SIZE),
        attachment: 11,
        generation: 1,
        revision: 10,
        coverage: Coverage::Observed,
    };
    WorkerLoad {
        model: MODEL.into(),
        block_size: DEFAULT_BLOCK_SIZE,
        active_requests: 1,
        observation: id,
        sampled_ms: now,
        healthy: true,
        watermark,
        evidence: Some(Observation {
            id,
            captured_ms: now,
            cursor: Some(0),
            stamp: watermark,
        }),
    }
}

fn read(clock: &mut Clock, load: &WorkerLoad, wall: u64) -> Option<bool> {
    clock.read(load, wall, Instant::now(), Duration::ZERO, 100)
}

#[tokio::test(start_paused = true)]
async fn passive_beats_and_new_load_ticks_cannot_refresh_cache_evidence() {
    let mut clocks = [Clock::default(), Clock::default()];
    let start = 100_000;
    let mut load = sample(1, start);
    for tick in 0..=100 {
        let now = start + 100 * tick;
        load = sample(tick + 1, now);
        for clock in clocks.iter_mut().take(if tick < 50 { 1 } else { 2 }) {
            assert_eq!(read(clock, &load, now), Some(true));
        }
        tokio::time::advance(Duration::from_millis(100)).await;
    }
    // A fresh load still repeats the prior writer observation.
    for tick in 1..=21 {
        let now = start + 100 * (100 + tick);
        load.observation += 1;
        load.sampled_ms = now;
        for clock in &mut clocks {
            assert_eq!(read(clock, &load, now), Some(tick < 19));
        }
        tokio::time::advance(Duration::from_millis(100)).await;
    }
    assert_eq!(
        read(&mut Clock::default(), &load, load.sampled_ms),
        Some(false)
    );
    tokio::time::advance(Duration::from_secs(3)).await;
    assert_eq!(read(&mut clocks[0], &load, load.sampled_ms), None);
}

#[tokio::test(start_paused = true)]
async fn evidence_deadline_can_only_shorten_until_new_proof_even_if_wall_time_regresses() {
    let mut clock = Clock::default();
    let mut load = sample(1, 100_000);
    assert_eq!(read(&mut clock, &load, 101_800), Some(true));
    tokio::time::advance(Duration::from_millis(105)).await;
    assert_eq!(read(&mut clock, &load, 100_000), None);
    load.observation += 1;
    assert_eq!(read(&mut clock, &load, 100_000), Some(false));
    load.evidence.as_mut().unwrap().id += 1;
    assert_eq!(read(&mut clock, &load, 100_000), None);
    load.observation += 1;
    assert_eq!(read(&mut clock, &load, 100_000), Some(true));
    assert_eq!(read(&mut Clock::default(), &load, 99_899), None);
    assert_eq!(read(&mut Clock::default(), &load, 101_901), None);
}

#[tokio::test(start_paused = true)]
async fn regression_and_same_id_rewrites_do_not_change_an_accepted_load_or_proof() {
    let mut clock = Clock::default();
    let mut load = sample(5, 100_000);
    assert_eq!(read(&mut clock, &load, 100_000), Some(true));
    load.observation = 4;
    assert_eq!(read(&mut clock, &load, 100_000), None);
    load.observation = 6;
    load.watermark.revision = 9;
    assert_eq!(read(&mut clock, &load, 100_000), None);
    load.watermark.revision = 11;
    load.evidence.as_mut().unwrap().captured_ms += 1;
    assert_eq!(read(&mut clock, &load, 100_000), Some(false));
    load.observation = 7;
    load.healthy = false;
    assert_eq!(read(&mut clock, &load, 100_000), Some(false));
}

#[test]
fn a_load_is_a_lower_bound_in_one_generation() {
    let mut load = sample(1, 100_000);
    let cut = load.watermark;
    assert!(covers(cut, &load));
    assert!(covers(
        Stamp {
            revision: 11,
            ..cut
        },
        &load
    ));
    assert!(!covers(Stamp { revision: 9, ..cut }, &load));
    assert!(!covers(
        Stamp {
            attachment: 12,
            ..cut
        },
        &load
    ));
    assert!(!covers(
        Stamp {
            generation: 2,
            ..cut
        },
        &load
    ));
    assert!(!covers(
        Stamp {
            coverage: Coverage::Unknown,
            ..cut
        },
        &load
    ));
    assert!(!covers(
        Stamp {
            scope: SourceKind::Prompts.scope(DEFAULT_BLOCK_SIZE),
            ..cut
        },
        &load
    ));
    load.evidence.as_mut().unwrap().stamp.revision = 12;
    assert!(!covers(cut, &load));
}

#[tokio::test(start_paused = true)]
async fn an_unmet_writer_cursor_blocks_prior_proof_even_with_a_fresh_load() {
    let mut clock = Clock::default();
    let mut load = sample(1, 100_000);
    let saved = load.evidence;
    assert_eq!(read(&mut clock, &load, 100_000), Some(true));
    load.observation += 1;
    load.evidence = None;
    assert_eq!(read(&mut clock, &load, 100_001), Some(false));
    load.observation += 1;
    load.evidence = saved;
    assert_eq!(read(&mut clock, &load, 100_002), Some(false));
    load.observation += 1;
    load.evidence.as_mut().unwrap().id += 1;
    assert_eq!(read(&mut clock, &load, 100_003), Some(true));
}

#[test]
fn a_receipt_needs_the_exact_observation_or_a_later_one_in_the_same_order() {
    let receipt = sample(3, 100_000).evidence.unwrap();
    let later = Observation {
        id: 4,
        captured_ms: 100_100,
        ..receipt
    };
    assert!(receipt.includes(receipt));
    assert!(later.includes(receipt), "unchanged cache after re-import");
    assert!(
        !receipt.includes(later),
        "a previous prepare cannot confirm leave"
    );
    for current in [
        Observation {
            captured_ms: 100_001,
            ..receipt
        },
        Observation {
            cursor: Some(1),
            ..receipt
        },
        Observation {
            cursor: None,
            ..later
        },
        Observation {
            stamp: Stamp {
                attachment: 22,
                ..receipt.stamp
            },
            ..later
        },
        Observation {
            stamp: Stamp {
                generation: 2,
                ..receipt.stamp
            },
            ..later
        },
        Observation {
            stamp: Stamp {
                revision: 9,
                ..receipt.stamp
            },
            ..later
        },
    ] {
        assert!(!current.includes(receipt), "unrelated proof: {current:?}");
    }
}
