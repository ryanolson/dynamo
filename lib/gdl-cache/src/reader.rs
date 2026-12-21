// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Join independent load and residency subjects at selection time.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::{MODEL, Observation, ResidentChange, ResidentIndex, SourceKind, WorkerLoad, unix_ms};
use gdl::{Coverage, Cut, Cx, Error, Stamp};
use gdl_routing::{EventValue, InstanceId, LatestEvents, Recovered, RecoveredLog, Unavailable};
use tokio::time::Instant;

#[cfg(test)]
mod tests;

const WINDOW: Duration = Duration::from_secs(2);
const SHARDS: usize = 32;
type Clocks = [Mutex<BTreeMap<InstanceId, Clock>>; SHARDS];

/// The examples assume synchronized clocks within 100 ms. Hosts without
/// that bound must configure a larger bound or withhold credit.
pub const CLOCK_UNCERTAINTY_MS: u64 = 100;

/// A reader has its own log cursor. Clones share its evidence deadlines.
#[derive(Clone)]
pub struct EvidenceReader {
    loads: LatestEvents<WorkerLoad>,
    resident: RecoveredLog<ResidentChange>,
    clocks: Arc<Clocks>,
    uncertainty_ms: u64,
}

impl EvidenceReader {
    /// Supply a conservative upper bound on the clock difference in milliseconds.
    pub fn new(
        loads: LatestEvents<WorkerLoad>,
        resident: RecoveredLog<ResidentChange>,
        uncertainty_ms: u64,
    ) -> Self {
        Self {
            loads,
            resident,
            clocks: Arc::new(std::array::from_fn(|_| Mutex::default())),
            uncertainty_ms,
        }
    }

    /// Read both inputs once for this worker. Release the result after the decision.
    pub fn get(&self, id: InstanceId) -> WorkerEvidence {
        self.read(id, self.loads.of(id))
    }

    /// Visit workers with fresh load, including those still repairing a gap.
    pub fn each(&self) -> impl Iterator<Item = (InstanceId, WorkerEvidence)> + '_ {
        self.loads
            .each()
            .filter_map(|(id, event)| match self.read(id, Some(event)) {
                WorkerEvidence::NoLoad { .. } => None,
                view => Some((id, view)),
            })
    }

    /// Wait for either subject to change. False ends the wait on a closed input.
    pub async fn changed(&mut self) -> bool {
        tokio::select! {
            ok=self.loads.changed()=>ok,
            ok=self.resident.changed()=>ok,
        }
    }

    /// Wait for the selected destination's post-operation observation.
    /// A later observation may cover the same cut, but it must still
    /// contain the exact paths. Never pin a view across the wait.
    pub async fn confirm(
        &mut self,
        cx: &Cx,
        deadline: Instant,
        target: InstanceId,
        receipt: Observation,
        contains: impl Fn(&ResidentIndex) -> bool,
    ) -> gdl::Result<()> {
        loop {
            cx.check()?;
            if Instant::now() >= deadline {
                break;
            }
            if let WorkerEvidence::Ready { index, .. } = self.get(target)
                && index.proof().includes(receipt)
                && contains(&index)
                && Instant::now() < deadline
            {
                return cx.check();
            }
            tokio::select! {
                biased;
                error = cx.done() => return Err(error),
                _ = tokio::time::sleep_until(deadline) => break,
                changed = self.changed() => if !changed { break },
            }
        }
        Err(Error::routing(
            "the destination did not confirm the imported KV paths",
        ))
    }

    fn read(&self, id: InstanceId, event: Option<EventValue<WorkerLoad>>) -> WorkerEvidence {
        let sample = event.and_then(|event| {
            let proof = self.observe(id, &event)?;
            Some((event.value, proof))
        });
        let log = self.resident.get(id);
        let Some((load, proof)) = sample else {
            return WorkerEvidence::NoLoad {
                log: log.map(|index| index.cut()),
            };
        };
        let index = log
            .map_err(LoadOnlyReason::LogUnavailable)
            .and_then(|root| {
                let proof = proof?;
                check_index(root.cut().stamp, load.watermark)?;
                Ok(VerifiedIndex { root, proof })
            });
        match index {
            Ok(index) => WorkerEvidence::Ready { load, index },
            Err(reason) => WorkerEvidence::LoadOnly { load, reason },
        }
    }

    fn observe(&self, id: InstanceId, event: &EventValue<WorkerLoad>) -> Option<Proof> {
        let n = id.as_u128();
        let shard = ((n ^ (n >> 64)) as usize) % SHARDS;
        let mut clocks = self.clocks[shard].lock().ok()?;
        // Only a member's observation clocks live here. Sweep churn off
        // the usual path and fail closed on excessive identities.
        if clocks.len() >= 1024 && !clocks.contains_key(&id) {
            clocks.retain(|&key, _| self.loads.of(key).is_some());
            if clocks.len() >= 1024 {
                return None;
            }
        }
        clocks.entry(id).or_default().read(
            &event.value,
            unix_ms(),
            Instant::now(),
            event.age,
            self.uncertainty_ms,
        )
    }
}

/// Evidence for one routing decision. A verified empty index is ready.
pub enum WorkerEvidence {
    /// Use the default estimate. The independent log status is diagnostic only.
    NoLoad { log: Result<Cut, Unavailable> },
    /// Score request load without granting a cache hit.
    LoadOnly {
        load: Arc<WorkerLoad>,
        reason: LoadOnlyReason,
    },
    /// Score this load and the paths proven for the same source.
    Ready {
        load: Arc<WorkerLoad>,
        index: VerifiedIndex,
    },
}

/// The immutable index and the exact proof used to accept it.
pub struct VerifiedIndex {
    root: Arc<Recovered<ResidentChange>>,
    proof: Observation,
}

impl VerifiedIndex {
    /// Includes the writer cursor required for copy confirmation.
    pub fn proof(&self) -> Observation {
        self.proof
    }
}

impl std::ops::Deref for VerifiedIndex {
    type Target = ResidentIndex;
    fn deref(&self) -> &ResidentIndex {
        self.root.index()
    }
}

/// Why fresh request load cannot yet carry cache credit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LoadOnlyReason {
    /// GDL is waiting for a base, repairing a gap or withholding this worker.
    LogUnavailable(Unavailable),
    /// The worker has retired its cache source.
    SourceUnhealthy,
    /// The latest sample has no writer observation.
    MissingProof,
    /// The observation exceeded its evidence window.
    StaleProof,
    /// The proof is inconsistent, regressed or was previously withdrawn.
    InvalidProof,
    /// Scope, attachment or generation disagrees across the inputs.
    IdentityMismatch,
    /// The reported baseline exceeds the available coverage.
    InsufficientCoverage,
    /// A newer load overtook the log. Normal live delivery can catch up.
    WatermarkAhead,
}

type Proof = Result<Observation, LoadOnlyReason>;

fn check_index(cut: Stamp, minimum: Stamp) -> Result<(), LoadOnlyReason> {
    use LoadOnlyReason::*;
    if !cut.same_source(minimum) {
        return Err(IdentityMismatch);
    }
    if cut.revision < minimum.revision {
        return Err(WatermarkAhead);
    }
    if cut.coverage == Coverage::Unknown
        || minimum.coverage == Coverage::Unknown
        || minimum.coverage == Coverage::Complete && cut.coverage != Coverage::Complete
    {
        return Err(InsufficientCoverage);
    }
    Ok(())
}

fn source_proof(load: &WorkerLoad) -> Proof {
    use LoadOnlyReason::*;
    if !load.healthy {
        return Err(SourceUnhealthy);
    }
    let proof = load.evidence.ok_or(MissingProof)?;
    if !proof.stamp.same_source(load.watermark) {
        return Err(IdentityMismatch);
    }
    if proof.id == 0
        || proof.stamp.revision > load.watermark.revision
        || proof.stamp.coverage == Coverage::Unknown
    {
        return Err(InvalidProof);
    }
    Ok(proof)
}

#[derive(Default)]
struct Clock {
    load: Option<(Sample, Instant)>,
    proof: Option<(Observation, Instant)>,
    // A source ahead of the native consumer explicitly withdraws proof.
    // An older observation cannot bring it back.
    withdrawn: bool,
}

#[derive(Clone, Copy, PartialEq)]
struct Sample {
    observation: u64,
    stamp: Stamp,
    sampled_ms: u64,
    active: u32,
    healthy: bool,
    evidence: Option<Observation>,
}

impl Clock {
    /// A missing sample rules out load scoring. A failed proof rules out cache credit.
    fn read(
        &mut self,
        load: &WorkerLoad,
        wall: u64,
        now: Instant,
        arrival: Duration,
        uncertainty: u64,
    ) -> Option<Proof> {
        let stamp = load.watermark;
        // The first invalidation can fail before there is a committed cut.
        // The worker can still count active requests without a cache source.
        let load_only_start = !load.healthy
            && load.evidence.is_none()
            && stamp.revision == 0
            && stamp.coverage == Coverage::Unknown;
        if load.model != MODEL
            || load.observation == 0
            || stamp.attachment == 0
            || stamp.generation == 0 && !load_only_start
            || SourceKind::from_scope(stamp.scope)?.scope(load.block_size) != stamp.scope
        {
            return None;
        }
        let current = Sample {
            observation: load.observation,
            stamp,
            sampled_ms: load.sampled_ms,
            active: load.active_requests,
            healthy: load.healthy,
            evidence: load.evidence,
        };
        let deadline = |captured: u64| {
            if captured == 0 || captured > wall.saturating_add(uncertainty) {
                return now;
            }
            let elapsed =
                Duration::from_millis(wall.saturating_sub(captured).saturating_add(uncertainty));
            now + WINDOW.saturating_sub(elapsed.max(arrival))
        };
        let mut expires = deadline(load.sampled_ms);
        if let Some((last, until)) = self.load {
            if current.observation < last.observation
                || current.observation == last.observation && current != last
                || stamp.scope != last.stamp.scope
                || stamp.generation < last.stamp.generation
                || stamp.generation == last.stamp.generation
                    && (stamp.attachment != last.stamp.attachment
                        || stamp.revision < last.stamp.revision
                        || last.stamp.coverage == Coverage::Complete
                            && stamp.coverage != Coverage::Complete)
            {
                return None;
            }
            if current == last {
                expires = expires.min(until);
            }
        }
        self.load = Some((current, expires));
        let timely = (now < expires).then_some(());
        let evidence = match source_proof(load) {
            Ok(evidence) => evidence,
            Err(reason) => {
                self.withdrawn = true;
                return timely.map(|()| Err(reason));
            }
        };
        let mut proof_until = deadline(evidence.captured_ms);
        if let Some((prev, until)) = self.proof
            && evidence.stamp.attachment == prev.stamp.attachment
        {
            if evidence.id < prev.id
                || evidence.id == prev.id && (self.withdrawn || evidence != prev)
                || evidence.stamp.same_source(prev.stamp)
                    && (evidence.stamp.revision < prev.stamp.revision
                        || evidence.cursor < prev.cursor)
            {
                self.withdrawn = true;
                return timely.map(|()| Err(LoadOnlyReason::InvalidProof));
            }
            if evidence.id == prev.id {
                proof_until = proof_until.min(until);
            }
        }
        self.proof = Some((evidence, proof_until));
        self.withdrawn = false;
        timely.map(|()| {
            if now < proof_until {
                Ok(evidence)
            } else {
                Err(LoadOnlyReason::StaleProof)
            }
        })
    }
}
