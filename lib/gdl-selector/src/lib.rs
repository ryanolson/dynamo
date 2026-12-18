// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Run Dynamo's two-tier cost function on GDL worker snapshots.

use std::{
    collections::{HashMap, HashSet},
    io::{self, Write},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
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
use gdl_cache::{DEFAULT_BLOCK_SIZE as BLOCK_SIZE, KvSnapshot, supported_block_size};
use gdl_messages::EngineRequest;
use gdl_routing::{
    Choice, EventValue, Instance, InstanceId, Instances, LatestEvents, Request, Selector,
};

const MODEL: &str = "dynamite";

/// Select an engine using Dynamo's two-tier policy and each worker's latest cache state.
pub struct TwoTier {
    cache: LatestEvents<KvSnapshot>,
    turn: AtomicUsize,
    policy: Mutex<WorkerSelectionPolicy>,
}

/// Resources for the two-tier selector.
#[derive(gdl::Config)]
pub struct TwoTierSettings {
    #[gdl(resource)]
    pub cache: LatestEvents<KvSnapshot>,
}

impl Build for TwoTier {
    type Config = TwoTierSettings;
    type Metrics = ();

    async fn build(settings: TwoTierSettings, (): ()) -> gdl::Result<Self> {
        Ok(Self {
            cache: settings.cache,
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
            |id| self.cache.of(id).and_then(fresh_snapshot),
        )?;
        Ok(Choice::new(selected))
    }
}

// LatestEvents expires rows after three beats. Apply the selector's tighter
// limit to both cache credit and load using the subscriber's steady clock.
fn fresh_snapshot(event: EventValue<KvSnapshot>) -> Option<Arc<KvSnapshot>> {
    (event.age <= Duration::from_secs(2)).then_some(event.value)
}

fn choose<'a>(
    policy: &Mutex<WorkerSelectionPolicy>,
    turn: usize,
    model: &str,
    tokens: &[u32],
    instances: Instances<'a>,
    declined: &[InstanceId],
    mut latest: impl FnMut(InstanceId) -> Option<Arc<KvSnapshot>>,
) -> gdl::Result<Instance<'a>> {
    let mut eligible: Vec<_> = instances
        .iter()
        .filter(|instance| !declined.contains(&instance.id()))
        .map(|instance| (instance, latest(instance.id())))
        .collect();
    let candidates = eligible.len();
    if candidates == 0 {
        return Err(gdl::Error::routing("no eligible engine instances"));
    }
    // The policy breaks ties by row order. Rotate only after sorting by full instance ID.
    eligible.sort_unstable_by_key(|(instance, _)| instance.id());
    eligible.rotate_left(turn % candidates);

    // The policy uses one block size for every row in a pick. Keep routing
    // by load if workers disagree, without mixing units or cache credit.
    let mut sizes = eligible.iter().filter_map(|(_, snapshot)| {
        let snapshot = snapshot.as_ref()?;
        (snapshot.model == MODEL && supported_block_size(snapshot.block_size))
            .then_some(snapshot.block_size)
    });
    let block_size = sizes.next().unwrap_or(BLOCK_SIZE);
    let hashes = if model == MODEL && sizes.all(|size| size == block_size) {
        compute_block_hash_for_seq(tokens, block_size, Default::default())
    } else {
        Vec::new()
    };
    let rows = Rows(
        eligible
            .iter()
            .enumerate()
            .map(|(index, (_, snapshot))| {
                Candidate {
                    // Row IDs stay local to this pick and keep all 128-bit instance IDs distinct.
                    worker: WorkerWithDpRank::from_worker_id(index as u64),
                    full_blocks_matched: snapshot
                        .as_ref()
                        .map_or(0, |snapshot| matched_blocks(snapshot, &hashes)),
                    block_size,
                    active: snapshot
                        .as_ref()
                        .map_or(0, |snapshot| snapshot.active_requests),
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

fn matched_blocks(snapshot: &KvSnapshot, hashes: &[LocalBlockHash]) -> usize {
    if hashes.is_empty() || snapshot.model != MODEL || !supported_block_size(snapshot.block_size) {
        return 0;
    }

    // A gap discards all prior observations. Even an incomplete snapshot can
    // prove a prefix using only the root and links observed since that gap.
    let mut children = HashMap::<_, Vec<_>>::new();
    for block in snapshot.blocks.iter().filter(|block| block.dp_rank == 0) {
        children
            .entry((block.parent_hash, block.tokens_hash))
            .or_default()
            .push(Some(block.block_hash));
    }

    // Keep every matching parent in case more than one path has the same tokens.
    let mut parents = HashSet::from([None]);
    let mut next = HashSet::new();
    for (matched, hash) in hashes.iter().enumerate() {
        for parent in parents.drain() {
            if let Some(branch) = children.get(&(parent, hash.0)) {
                next.extend(branch);
            }
        }
        if next.is_empty() {
            return matched;
        }
        std::mem::swap(&mut parents, &mut next);
    }
    hashes.len()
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
