// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Join independent load and residency subjects at selection time.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::{MODEL, Observation, ResidentChange, ResidentIndex, SourceKind, WorkerLoad, unix_ms};
use gdl::{Coverage, Cx, Error, Result, Stamp};
use gdl_routing::{EventValue, InstanceId, LatestEvents, Recovered, RecoveredLog};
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

    /// A missing report is unknown load. A fresh report can still guide
    /// routing while its cache is unavailable.
    pub fn get(&self, id: InstanceId) -> Option<WorkerView> {
        self.read(id, self.loads.of(id)?)
    }

    /// Visit workers with fresh load, including those still repairing a gap.
    pub fn each(&self) -> impl Iterator<Item = (InstanceId, WorkerView)> + '_ {
        self.loads
            .each()
            .filter_map(|(id, event)| Some((id, self.read(id, event)?)))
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
    ) -> Result<()> {
        loop {
            cx.check()?;
            if Instant::now() >= deadline {
                break;
            }
            if let Some(view) = self.get(target)
                && view.proof().is_some_and(|p| p.includes(receipt))
                && view.index().is_some_and(&contains)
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

    fn read(&self, id: InstanceId, event: EventValue<WorkerLoad>) -> Option<WorkerView> {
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
        let load = event.value;
        let fresh = clocks.entry(id).or_default().read(
            &load,
            unix_ms(),
            Instant::now(),
            event.age,
            self.uncertainty_ms,
        )?;
        drop(clocks);
        let resident = if fresh {
            self.resident
                .get(id)
                .filter(|view| covers(view.cut().stamp, &load))
        } else {
            None
        };
        Some(WorkerView { load, resident })
    }
}

/// Use for one decision, then release the pinned view.
pub struct WorkerView {
    pub load: Arc<WorkerLoad>,
    resident: Option<Arc<Recovered<ResidentChange>>>,
}

impl WorkerView {
    /// Borrow a verified index for this decision, if its source evidence is fresh.
    pub fn index(&self) -> Option<&ResidentIndex> {
        Some(self.resident.as_ref()?.index())
    }

    /// The observation and index in this decision have passed the same checks.
    pub fn proof(&self) -> Option<Observation> {
        self.resident.as_ref()?;
        self.load.evidence
    }
}

fn covers(cut: Stamp, load: &WorkerLoad) -> bool {
    let minimum = load.watermark;
    load.healthy
        && minimum.coverage != Coverage::Unknown
        && cut.same_source(minimum)
        && cut.coverage != Coverage::Unknown
        && cut.revision >= minimum.revision
        && (minimum.coverage != Coverage::Complete || cut.coverage == Coverage::Complete)
        && load.evidence.is_some_and(|proof| {
            proof.stamp.same_source(minimum)
                && proof.stamp.coverage != Coverage::Unknown
                && proof.stamp.revision <= minimum.revision
        })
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
    /// None means unknown load. Some(false) permits a load-only decision.
    fn read(
        &mut self,
        load: &WorkerLoad,
        wall: u64,
        now: Instant,
        arrival: Duration,
        uncertainty: u64,
    ) -> Option<bool> {
        let stamp = load.watermark;
        if load.model != MODEL
            || load.observation == 0
            || stamp.attachment == 0
            || stamp.generation == 0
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
        let Some(evidence) = load.evidence.filter(|p| {
            load.healthy
                && p.id > 0
                && p.stamp.same_source(stamp)
                && p.stamp.revision <= stamp.revision
                && p.stamp.coverage != Coverage::Unknown
        }) else {
            self.withdrawn = true;
            return timely.map(|()| false);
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
                return timely.map(|()| false);
            }
            if evidence.id == prev.id {
                proof_until = proof_until.min(until);
            }
        }
        self.proof = Some((evidence, proof_until));
        self.withdrawn = false;
        timely.map(|()| now < proof_until)
    }
}
