// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use gdl::__private::{AnyResource, Shared};
use gdl::Message;
use gdl_cache::{CLOCK_UNCERTAINTY_MS, KvBlock, ResidentRow, ResidentStore};
use gdl_model::SubjectKind;
use gdl_routing::{
    __runtime::{EventPorts, SubjectType},
    LatestEvents, RecoveredLog,
};

const SUBJECTS: &[&str] = &["worker_load", "resident"];

pub(super) fn plane(id: InstanceId, broker: &Arc<MemoryBroker>) -> StateSubjects {
    plane_using(id, broker, broker.clone())
}

pub(crate) fn plane_using(
    id: InstanceId,
    broker: &Arc<MemoryBroker>,
    publish: Arc<dyn gdl_events::PublishClient>,
) -> StateSubjects {
    let mut plane = StateSubjects::new(
        id,
        Default::default(),
        Some("fleet.class.pool.ab.cd".into()),
    );
    let mut resident =
        SubjectType::rebuild::<ResidentChange, ResidentRow>("resident", "ResidentStore");
    if id != InstanceId::from_u128(99) {
        plane.roster().join(InstanceId::from_u128(99));
        resident.provide::<ResidentChange, ResidentStore>();
    }
    for (ty, encoding) in [
        (
            SubjectType::of::<WorkerLoad>("worker_load", SubjectKind::State),
            WorkerLoad::ENCODING,
        ),
        (resident, ResidentChange::ENCODING),
    ] {
        plane
            .declare(
                ty,
                encoding,
                Default::default(),
                publish.clone(),
                broker.clone(),
            )
            .unwrap();
    }
    plane
}

pub(super) async fn writers(plane: &StateSubjects) -> EventPorts {
    let ports = plane.ports("sidecar", SUBJECTS, &[]).await.unwrap();
    let mut shared = Shared::new("sidecar");
    shared.give("ResidentStore", AnyResource::new(Arc::new(ResidentStore)));
    ports.attach(&shared).unwrap();
    ports
}

pub(crate) async fn readers(
    plane: &StateSubjects,
) -> (LatestEvents<WorkerLoad>, RecoveredLog<ResidentChange>) {
    read_as(plane, "front").await
}

pub(crate) async fn read_as(
    plane: &StateSubjects,
    name: &str,
) -> (LatestEvents<WorkerLoad>, RecoveredLog<ResidentChange>) {
    let ports = plane.ports(name, &[], SUBJECTS).await.unwrap();
    Building::router(name)
        .events(ports)
        .scope(async {
            (
                LatestEvents::take("worker_load").unwrap(),
                RecoveredLog::take("resident").unwrap(),
            )
        })
        .await
}

pub(crate) async fn publishers(
    plane: &StateSubjects,
) -> (EventPublisher<WorkerLoad>, RebuildPublisher<ResidentChange>) {
    Building::new("sidecar")
        .events(writers(plane).await)
        .scope(async {
            (
                EventPublisher::current("worker_load").unwrap(),
                RebuildPublisher::current("resident").unwrap(),
            )
        })
        .await
}

pub(super) async fn state() -> (
    (EventPublisher<WorkerLoad>, RebuildPublisher<ResidentChange>),
    StateSubjects,
    Reports,
) {
    let _ = tracing_subscriber::fmt().with_test_writer().try_init();
    let broker = Arc::new(MemoryBroker::default());
    let plane = plane(InstanceId::from_u128(1), &broker);
    plane.roster().join(InstanceId::from_u128(1));
    let (load, resident) = readers(&plane).await;
    let reader = EvidenceReader::new(load, resident, CLOCK_UNCERTAINTY_MS);
    let handles = publishers(&plane).await;
    plane.ready().await.unwrap();
    (
        handles,
        plane,
        Reports {
            reader,
            previous: 0,
        },
    )
}

/// Compare the full committed tree only in the native integration tests.
pub(super) struct Reports {
    reader: EvidenceReader,
    previous: u64,
}

impl Reports {
    pub async fn next(&mut self) -> Option<Sample> {
        loop {
            if let Some(view) = self.reader.get(InstanceId::from_u128(1))
                && let (Some(proof), Some(index)) = (view.proof(), view.index())
                && proof.id > self.previous
            {
                self.previous = proof.id;
                return Some(Sample {
                    observation: proof.id,
                    complete: view.load.watermark.coverage == gdl::Coverage::Complete,
                    blocks: index.rows().map(|row| row.block).collect(),
                    model: view.load.model.clone(),
                    block_size: view.load.block_size,
                    active_requests: view.load.active_requests,
                });
            }
            if !self.reader.changed().await {
                return None;
            }
        }
    }
}

pub(super) struct Sample {
    pub observation: u64,
    pub complete: bool,
    pub blocks: Vec<KvBlock>,
    pub model: String,
    pub block_size: u32,
    pub active_requests: u32,
}

#[tokio::test(start_paused = true)]
async fn a_new_copy_needs_its_own_observation_and_live_paths_before_the_deadline() {
    use gdl::{ChangeKind, Coverage, Stamp};
    use gdl_cache::{Edit, SourceKind, unix_ms};
    use tokio::time::Instant;
    let ((load, log), _plane, mut reports) = state().await;
    let id = InstanceId::from_u128(1);
    let stamp = Stamp {
        scope: SourceKind::Device.scope(16),
        attachment: 45,
        generation: 1,
        revision: 1,
        coverage: Coverage::Complete,
    };
    let root = KvBlock {
        dp_rank: 0,
        block_hash: 1,
        tokens_hash: 2,
        parent_hash: None,
    };
    let change = ResidentChange {
        stamp,
        kind: ChangeKind::Clear,
        edits: vec![Edit::Store(root)],
    };
    assert_eq!(log.try_append(change), gdl_routing::Append::Sent);
    let sample = |n| Observation {
        id: n,
        captured_ms: unix_ms(),
        stamp,
        cursor: Some(0),
    };
    let send = |proof: Observation| {
        load.set(WorkerLoad {
            model: MODEL.into(),
            block_size: 16,
            active_requests: 0,
            observation: proof.id,
            sampled_ms: proof.captured_ms,
            healthy: true,
            watermark: stamp,
            evidence: Some(proof),
        })
    };
    let cx = Cx::new();
    let until = || Instant::now() + Duration::from_millis(400);
    let prepare = sample(1);
    send(prepare);
    let reader = &mut reports.reader;
    reader
        .confirm(&cx, until(), id, prepare, |v| v.contains_path_to(root))
        .await
        .unwrap();
    let leave = sample(2);
    let deadline = until();
    assert!(
        reader
            .confirm(&cx, deadline, id, leave, |v| v.contains_path_to(root))
            .await
            .is_err()
    );
    assert!(Instant::now() >= deadline);
    // No mutation between phases. An independent read at that same
    // revision now proves leave. A different destination still cannot.
    send(leave);
    reader
        .confirm(&cx, until(), id, leave, |v| v.contains_path_to(root))
        .await
        .unwrap();
    assert!(
        reader
            .confirm(&cx, until(), InstanceId::from_u128(2), leave, |_| true)
            .await
            .is_err()
    );
    assert!(
        reader
            .confirm(&cx, until(), id, leave, |v| v.contains_path_to(KvBlock {
                tokens_hash: 3,
                ..root
            }))
            .await
            .is_err()
    );
    cx.cancel();
    assert!(
        reader
            .confirm(&cx, until(), id, leave, |_| true)
            .await
            .is_err()
    );
}
