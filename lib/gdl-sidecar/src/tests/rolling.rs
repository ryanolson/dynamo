// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Two warm traffic streams across A+B → B+C → C+D. A third worker receives
//! each copy but becomes eligible only after its cache appears at the selector.
//! The local relay stands in for placement. All inference uses native gRPC.

use super::*;
use gdl_routing::{
    __runtime::{Erased, LeaveParts, TriggerParts, Typed},
    Fence, Handoff, Instances, LatestEvents, Leave, LeaveCause, Routing, Trigger, TriggerOutcome,
};
use gdl_selector::{TwoTier, TwoTierSettings};
use std::{cell::Cell, sync::OnceLock};
use tokio::time::{Instant, timeout};

const BOUND: Duration = Duration::from_secs(30);
const PREFIX: u32 = 224;

fn plane(id: InstanceId, broker: &Arc<MemoryBroker>) -> StateSubjects {
    let mut plane = StateSubjects::new(id, Default::default(), None);
    plane
        .declare(
            SubjectType::of::<KvSnapshot>("cache", SubjectKind::State),
            KvSnapshot::ENCODING,
            Default::default(),
            broker.clone(),
            broker.clone(),
        )
        .unwrap();
    plane
}

// Pin the same destination for prepare and leave. Require all source hashes
// at the subscriber even when user decodes concurrently add other blocks.
struct Relay {
    target: OnceLock<(InstanceId, Arc<Mocker>)>,
    prepared: OnceLock<usize>,
    latest: LatestEvents<KvSnapshot>,
}

impl Unary for Relay {
    type Req = MockerRequest;
    type Resp = MockerReply;

    async fn call(&self, cx: &Cx, request: MockerRequest) -> gdl::Result<MockerReply> {
        let (id, mocker) = self.target.get().unwrap();
        let MockerRequest::Import { ref blocks, .. } = request else {
            panic!("expected import")
        };
        let hashes: Vec<_> = blocks.iter().map(|b| b.hash).collect();
        let start = Instant::now();
        let reply = mocker.call(cx, request).await?;
        let imported = start.elapsed();
        let mut latest = self.latest.clone();
        while !latest.of(*id).is_some_and(|view| {
            view.value.complete
                && hashes
                    .iter()
                    .all(|hash| view.value.blocks.iter().any(|b| b.block_hash == *hash))
        }) {
            assert!(latest.changed().await);
        }
        let phase = cx
            .meta()
            .get("dynamite-phase")
            .map_or("leave", String::as_str);
        if phase == "prepare" {
            self.prepared.set(hashes.len()).unwrap();
        } else {
            assert!(
                hashes.len() > *self.prepared.get().unwrap(),
                "expected a new decode branch since the pre-copy"
            );
        }
        tracing::info!(phase, target = %id, blocks = hashes.len(), ?imported, visible = ?start.elapsed(), "Rolling copy");
        Ok(reply)
    }
}

struct Worker {
    id: InstanceId,
    mocker: Arc<Mocker>,
    sink: ManagedSidecar,
    relay: Arc<Relay>,
    hooks: Lifecycle,
    _plane: StateSubjects,
}

impl Worker {
    async fn start(n: u128, front: &Front) -> Self {
        let id = InstanceId::from_u128(n);
        front.plane.roster().join(id);
        let plane = plane(id, &front.broker);
        let ports = plane.ports("sidecar", &["cache"], &[]).await.unwrap();
        let mocker = Arc::new(Mocker::build(MockerConfig {}, ()).await.unwrap());
        let relay = Arc::new(Relay {
            target: OnceLock::new(),
            prepared: OnceLock::new(),
            latest: front.latest.clone(),
        });
        let hooks = Lifecycle::new();
        let sink = Building::router("sidecar")
            .events(ports)
            .lifecycle(hooks.clone())
            .scope(async {
                ManagedSidecar::build(
                    ManagedSidecarConfig {
                        cache: EventPublisher::current("cache").unwrap(),
                        mocker: UnaryClient::local(mocker.clone()),
                        relay: UnaryClient::local(relay.clone()),
                        handoff: None,
                    },
                    (),
                )
                .await
                .unwrap()
            })
            .await;
        sink.ready().await.unwrap();
        plane.ready().await.unwrap();
        Self {
            id,
            mocker,
            sink,
            relay,
            hooks,
            _plane: plane,
        }
    }

    async fn prepare(&self, target: &Worker) {
        assert!(
            self.relay
                .target
                .set((target.id, target.mocker.clone()))
                .is_ok()
        );
        let [copy] = self.hooks.take_triggers().try_into().ok().unwrap();
        let trigger = Trigger::new(TriggerParts {
            id: format!("replace-{}", self.id),
            name: "kv-copy".into(),
            revision: 1,
            payload: Arc::default(),
            deadline: Instant::now() + BOUND,
            cx: Cx::new().with_timeout(BOUND),
            fence: Fence::new(self.id, None),
            progress: Default::default(),
        });
        assert_eq!(copy.start(trigger).await, TriggerOutcome::Done);
    }

    async fn retire(&self) {
        let [hook] = self.hooks.close().try_into().ok().unwrap();
        // All previously issued calls finished before we switched eligibility.
        let leave = Leave::new(LeaveParts {
            operation: None,
            cause: LeaveCause::Stop,
            external: false,
            routing: tokio::sync::watch::channel(Routing::Confirmed).1,
            drained: tokio::sync::watch::channel(true).1,
            deadline: Instant::now() + BOUND,
            cx: Cx::new().with_timeout(BOUND),
            fence: Fence::new(self.id, None),
        });
        assert_eq!(hook.start(leave).await, Handoff::Done);
    }
}

struct Front {
    broker: Arc<MemoryBroker>,
    plane: StateSubjects,
    latest: LatestEvents<KvSnapshot>,
    selector: Typed<TwoTier>,
    round: Cell<u32>,
}

impl Front {
    async fn new() -> Self {
        let broker = Arc::new(MemoryBroker::default());
        let plane = plane(InstanceId::from_u128(99), &broker);
        let ports = plane.ports("front", &[], &["cache"]).await.unwrap();
        let latest = Building::router("front")
            .events(ports)
            .scope(async { LatestEvents::<KvSnapshot>::take("cache").unwrap() })
            .await;
        let selector = TwoTier::build(
            TwoTierSettings {
                cache: latest.clone(),
            },
            (),
        )
        .await
        .unwrap();
        plane.ready().await.unwrap();
        Self {
            broker,
            plane,
            latest,
            selector: Typed::new(Arc::new(selector)),
            round: Cell::new(0),
        }
    }

    async fn send(&self, workers: [&Worker; 2], stream: usize) -> u32 {
        // The last nine input tokens change on each request. Nine output
        // tokens cross a block boundary, adding a new leaf during each copy.
        let mut tokens = vec![1000 + stream as u32; PREFIX as usize];
        tokens.extend([2000 + self.round.get(); 9]);
        let mut head = request(tokens);
        head.0.stop_conditions.max_tokens = Some(9);
        let cx = Cx::new().with_timeout(BOUND);
        let ids = workers.map(|w| w.id);
        let picked = self
            .selector
            .select(
                &cx,
                &rmp_serde::to_vec_named(&head).unwrap(),
                EngineRequest::ENCODING,
                &[],
                Instances::new("worker", &ids),
            )
            .await
            .unwrap();
        assert_eq!(
            picked.index, stream,
            "TwoTier picked the wrong stream owner"
        );
        let mut replies = workers[picked.index].sink.generate(cx, head).await.unwrap();
        while let Some(item) = replies.next().await {
            let output = item.unwrap().0;
            if output.finish_reason.is_some() {
                let usage = output.completion_usage.unwrap();
                assert_eq!(usage.prompt_tokens, PREFIX + 9);
                assert_eq!(usage.completion_tokens, 9);
                return usage.prompt_tokens_details.unwrap().cached_tokens.unwrap();
            }
        }
        panic!("no terminal engine usage")
    }

    async fn pair(&self, workers: [&Worker; 2]) -> [u32; 2] {
        self.round.set(self.round.get() + 1);
        let (a, b) = tokio::join!(biased; self.send(workers, 0), self.send(workers, 1));
        [a, b]
    }

    // Drive both streams throughout the operation. Finish an accepted pair
    // even when the lifecycle step finishes first.
    async fn measure<T>(
        &self,
        stage: &str,
        workers: [&Worker; 2],
        action: impl Future<Output = T>,
    ) -> T {
        tokio::pin!(action);
        let start = Instant::now();
        let mut requests = 0;
        let mut cached = 0u32;
        loop {
            let pair = self.pair(workers);
            tokio::pin!(pair);
            let (counts, done) = tokio::select! {
                biased;
                value = &mut action => (pair.await, Some(value)),
                hits = &mut pair => (hits, None),
            };
            requests += 2;
            cached += counts.iter().sum::<u32>();
            assert_eq!(counts, [PREFIX; 2], "cache dip during {stage}");
            if let Some(value) = done {
                tracing::info!(
                    stage, first = %workers[0].id, second = %workers[1].id,
                    requests, cached, eligible = requests * PREFIX, input = requests * (PREFIX + 9),
                    elapsed = ?start.elapsed(), "Rolling cache hits"
                );
                return value;
            }
        }
    }
}

#[tokio::test]
async fn two_successive_replacements_keep_both_streams_warm() {
    let _ = tracing_subscriber::fmt().with_test_writer().try_init();
    timeout(BOUND, async {
        let front = Front::new().await;
        let mut workers = [
            Worker::start(1, &front).await,
            Worker::start(2, &front).await,
        ];
        assert_eq!(front.pair(workers.each_ref()).await, [0, 0]);
        let mut latest = front.latest.clone();
        for worker in &workers {
            while !latest
                .of(worker.id)
                .is_some_and(|view| view.value.complete && view.value.blocks.len() >= 14)
            {
                assert!(latest.changed().await);
            }
        }
        front
            .measure("baseline", workers.each_ref(), async {})
            .await;
        for slot in 0..2 {
            let next = front
                .measure(
                    "surge",
                    workers.each_ref(),
                    Worker::start(3 + slot as u128, &front),
                )
                .await;
            let victim = &workers[slot];
            front
                .measure("prepare", workers.each_ref(), victim.prepare(&next))
                .await;
            let mut eligible = workers.each_ref();
            eligible[slot] = &next;
            front.measure("leave", eligible, victim.retire()).await;
            front.plane.roster().leave(victim.id);
            workers[slot] = next;
            front.measure("settled", workers.each_ref(), async {}).await;
        }
    })
    .await
    .expect("rolling test exceeded its deadline");
}
