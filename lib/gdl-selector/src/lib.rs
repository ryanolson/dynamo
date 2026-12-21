// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Run Dynamo's two-tier cost function on GDL load reports and recovered indexes.

use std::{
    io::{self, Write},
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use dynamo_kv_hashing::{LocalBlockHash, routing::compute_block_hash_for_seq};
use dynamo_kv_router::plugins::{RouterPluginRegistry, host::RouterPluginRegistryHostExt};
use dynamo_router_protocol::{WorkerType, identity::RoutingPartitionRef, worker::WorkerWithDpRank};
use dynamo_slot_tracker::WorkerLoadProjection;
use dynamo_worker_selection::{
    CandidateData, CandidateRank, CandidateRowSource, RankVisitor, WorkerCacheData, WorkerCapacity,
    WorkerInputs, WorkerLoadInput, WorkerSelectionPolicy, WorkerSelectionPolicyContext,
    WorkerSelectionRequest,
    host::{
        CallerHints, SelectionConfig, WorkerSelectionPolicyHostExt, WorkerSelectionRequestHostExt,
        request_info, worker_load_input,
    },
};
use gdl::Build;
use gdl_cache::{
    CLOCK_UNCERTAINTY_MS, DEFAULT_BLOCK_SIZE as BLOCK_SIZE, EvidenceReader, MODEL, ResidentChange,
    ResidentIndex, WorkerEvidence, WorkerLoad, supported_block_size,
};
use gdl_messages::EngineRequest;
use gdl_routing::{
    Choice, Instance, InstanceId, Instances, LatestEvents, RecoveredLog, Request, Selector,
};

/// Select an engine using Dynamo's two-tier policy and each worker's latest cache state.
pub struct TwoTier {
    cache: EvidenceReader,
    turn: AtomicUsize,
    policy: Mutex<WorkerSelectionPolicy>,
}

/// Resources for the two-tier selector.
#[derive(gdl::Config)]
pub struct TwoTierSettings {
    #[gdl(resource)]
    pub worker_load: LatestEvents<WorkerLoad>,
    #[gdl(resource)]
    pub resident: RecoveredLog<ResidentChange>,
    /// Upper bound on the age error between worker and front clocks.
    #[serde(default)]
    pub clock_uncertainty_ms: Option<u64>,
}

impl Build for TwoTier {
    type Config = TwoTierSettings;
    type Metrics = ();

    async fn build(settings: TwoTierSettings, (): ()) -> gdl::Result<Self> {
        Ok(Self {
            cache: EvidenceReader::new(
                settings.worker_load,
                settings.resident,
                settings
                    .clock_uncertainty_ms
                    .unwrap_or(CLOCK_UNCERTAINTY_MS),
            ),
            turn: AtomicUsize::new(0),
            policy: Mutex::new(build_policy()?),
        })
    }
}

fn build_policy() -> gdl::Result<WorkerSelectionPolicy> {
    let mut registry = RouterPluginRegistry::default();
    dynamo_router_policies::register(&mut registry)
        .map_err(|err| gdl::Error::routing(err.to_string()))?;
    let factory = registry
        .resolve_type("dynamo-two-tier-cost-fn")
        .map_err(|err| gdl::Error::routing(err.to_string()))?;
    Ok(factory(WorkerSelectionPolicyContext::new(
        &SelectionConfig::default(),
        WorkerType::Aggregated,
        RoutingPartitionRef::new(MODEL, "default"),
    )))
}

impl Selector for TwoTier {
    type Head = EngineRequest;

    async fn select<'a>(
        &'a self,
        request: Request<'a, EngineRequest>,
        instances: Instances<'a>,
    ) -> gdl::Result<Choice<'a>> {
        let head = &request.head().0;
        let selected = choose(
            &self.policy,
            self.turn.fetch_add(1, Ordering::Relaxed),
            &head.model,
            &head.token_ids,
            instances,
            request.declined(),
            |id, prompt| match self.cache.get(id) {
                WorkerEvidence::NoLoad { .. } => None,
                WorkerEvidence::LoadOnly { load, .. } => Some(prompt.score(&load, None)),
                WorkerEvidence::Ready { load, index } => Some(prompt.score(&load, Some(&index))),
            },
        )?;
        Ok(Choice::new(selected))
    }
}

fn choose<'a>(
    policy: &Mutex<WorkerSelectionPolicy>,
    turn: usize,
    model: &str,
    tokens: &[u32],
    instances: Instances<'a>,
    declined: &[InstanceId],
    mut latest: impl FnMut(InstanceId, &mut Prompt<'_>) -> Option<Estimate>,
) -> gdl::Result<Instance<'a>> {
    let mut prompt = Prompt::new(model, tokens);
    let mut eligible: Vec<_> = instances
        .iter()
        .filter(|instance| !declined.contains(&instance.id()))
        .map(|instance| {
            (
                instance,
                latest(instance.id(), &mut prompt).unwrap_or_default(),
            )
        })
        .collect();
    let candidates = eligible.len();
    if candidates == 0 {
        return Err(gdl::Error::routing("no eligible engine instances"));
    }
    // The policy breaks ties by row order. Rotate only after sorting by full instance ID.
    eligible.sort_unstable_by_key(|(instance, _)| instance.id());
    eligible.rotate_left(turn % candidates);

    let block_size = prompt.size.unwrap_or(BLOCK_SIZE);
    let rows = Rows(
        eligible
            .iter()
            .enumerate()
            .map(|(index, (_, estimate))| {
                Candidate {
                    // Row IDs stay local to this pick and keep all 128-bit instance IDs distinct.
                    worker: WorkerWithDpRank::from_worker_id(index as u64),
                    full_blocks_matched: if prompt.eligible { estimate.matched } else { 0 },
                    block_size,
                    active: estimate.active,
                }
            })
            .collect(),
    );
    let hints = CallerHints::default();
    let request = WorkerSelectionRequest::new(
        request_info(None, tokens.len(), None, None, &hints),
        block_size,
    );
    let selected = policy
        .lock()
        .map_err(|_| gdl::Error::routing("two-tier policy lock poisoned"))?
        .select_rows(&request, &rows, None, None)
        .map_err(|err| gdl::Error::routing(err.to_string()))?;
    let row = selected.worker.worker_id as usize;
    let instance = eligible[row].0;
    let Candidate {
        full_blocks_matched,
        active,
        ..
    } = rows.0[row];
    let _ = writeln!(
        io::stderr().lock(),
        "gdl_selector event=selection instance={} candidates={candidates} full_blocks_matched={full_blocks_matched} prompt_blocks={} active={active}",
        instance.id(),
        request.request_blocks(),
    );
    Ok(instance)
}

// Hash at most once for a pick. Retain only a score after inspecting
// each immutable view. Mixed units disable cache credit for every row.
struct Prompt<'a> {
    tokens: &'a [u32],
    eligible: bool,
    size: Option<u32>,
    hashes: Vec<LocalBlockHash>,
}

impl<'a> Prompt<'a> {
    fn new(model: &str, tokens: &'a [u32]) -> Self {
        Self {
            tokens,
            eligible: model == MODEL,
            size: None,
            hashes: vec![],
        }
    }

    fn score(&mut self, load: &WorkerLoad, index: Option<&ResidentIndex>) -> Estimate {
        self.estimate(&load.model, load.block_size, load.active_requests, index)
    }

    fn estimate(
        &mut self,
        model: &str,
        size: u32,
        active: u32,
        index: Option<&ResidentIndex>,
    ) -> Estimate {
        if model != MODEL || !supported_block_size(size) {
            return Estimate { active, matched: 0 };
        }
        if *self.size.get_or_insert(size) != size {
            self.eligible = false;
        }
        let matched = if self.eligible
            && let Some(index) = index
        {
            if self.hashes.is_empty() && self.tokens.len() >= size as usize {
                self.hashes = compute_block_hash_for_seq(self.tokens, size, Default::default());
            }
            index.matched(self.hashes.iter().map(|h| h.0))
        } else {
            0
        };
        Estimate { active, matched }
    }
}

#[derive(Default)]
struct Estimate {
    active: u32,
    matched: usize,
}

struct Rows(Vec<Candidate>);

impl CandidateRowSource for Rows {
    fn visit_ranks<V: RankVisitor>(&self, visitor: &mut V) {
        for candidate in &self.0 {
            if visitor.visit(candidate) {
                break;
            }
        }
    }

    fn capacity(&self, _: WorkerWithDpRank) -> WorkerCapacity {
        WorkerCapacity::default()
    }

    fn load(&self, worker: WorkerWithDpRank) -> WorkerLoadInput {
        self.0[worker.worker_id as usize].load()
    }
}

struct Candidate {
    worker: WorkerWithDpRank,
    full_blocks_matched: usize,
    block_size: u32,
    active: u32,
}

impl Candidate {
    fn load(&self) -> WorkerLoadInput {
        worker_load_input(
            WorkerLoadProjection {
                active_requests: self.active as usize,
                ..Default::default()
            },
            true,
        )
    }
}

impl CandidateRank for Candidate {
    fn worker(&self) -> WorkerWithDpRank {
        self.worker
    }

    fn capacity(&self) -> WorkerCapacity {
        WorkerCapacity::default()
    }

    fn row(&self, inputs: WorkerInputs) -> CandidateData {
        CandidateData {
            worker: self.worker,
            inputs,
            raw_cached_tokens: (self.full_blocks_matched * self.block_size as usize)
                .try_into()
                .unwrap_or(u32::MAX),
            cache: WorkerCacheData {
                device_overlap_blocks: self.full_blocks_matched as f64,
                ..Default::default()
            },
            load: self.load(),
            transfer: None,
            preferred_taint_multiplier: None,
            dp_size: 1,
        }
    }
}

#[cfg(test)]
mod tests;
