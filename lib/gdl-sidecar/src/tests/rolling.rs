// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Two warm traffic streams across A+B → B+C → C+D. A third worker receives
//! each copy but becomes eligible only after its cache appears at the selector.
//! The local relay stands in for placement. All inference uses native gRPC.

use super::subjects::{plane, readers, writers};
use super::*;
use gdl::Message;
use gdl_cache::WorkerEvidence;
use gdl_cache::{CLOCK_UNCERTAINTY_MS, KvBlock};
use gdl_routing::{
    __runtime::{Erased, LeaveParts, TriggerParts, Typed},
    Fence, Handoff, Instances, Leave, LeaveCause, Routing, Trigger, TriggerOutcome,
};
use gdl_selector::{TwoTier, TwoTierSettings};
use std::{cell::Cell, sync::OnceLock};
use tokio::time::{Instant, timeout};

const BOUND: Duration = Duration::from_secs(30);
const PREFIX: u32 = 224;

// Pin the same destination for prepare and leave. Require all source hashes
// at the subscriber even when user decodes concurrently add other blocks.
struct Relay {
    target: OnceLock<(InstanceId, Arc<Mocker>)>,
    prepared: OnceLock<usize>,
    latest: EvidenceReader,
}

impl Unary for Relay {
    type Req = MockerRequest;
    type Resp = MockerReply;

    async fn call(&self, cx: &Cx, request: MockerRequest) -> gdl::Result<MockerReply> {
        let (id, mocker) = self.target.get().unwrap();
        let MockerRequest::Import {
            ref blocks,
            transfer: attempt,
            ..
        } = request
        else {
            panic!("expected import")
        };
        let expected: Vec<_> = blocks
            .iter()
            .map(|b| {
                assert!(!b.detached);
                KvBlock {
                    dp_rank: 0,
                    block_hash: b.hash,
                    parent_hash: b.parent,
                    tokens_hash: compute_block_hash_for_seq(
                        &b.tokens,
                        b.tokens.len() as u32,
                        Default::default(),
                    )[0]
                    .0,
                }
            })
            .collect();
        let mut hashes: Vec<_> = blocks.iter().map(|b| b.hash).collect();
        hashes.sort_unstable();
        let start = Instant::now();
        let reply = mocker.call(cx, request).await?;
        let imported = start.elapsed();
        let MockerReply::Imported {
            ref covered,
            observed: Some(observed),
            transfer,
            ..
        } = reply
        else {
            panic!("no post-import proof");
        };
        assert_eq!(transfer, attempt);
        assert_eq!(&hashes, covered);
        let mut latest = self.latest.clone();
        latest
            .confirm(
                cx,
                Instant::now() + Duration::from_secs(2),
                *id,
                observed,
                |index| expected.iter().all(|b| index.contains_path_to(*b)),
            )
            .await?;
        assert!(matches!(latest.get(*id), WorkerEvidence::Ready { load, .. }
            if load.watermark.coverage == gdl::Coverage::Complete));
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
        Self::configured(n, front, None, None).await
    }

    async fn configured(
        n: u128,
        front: &Front,
        block_size: Option<u32>,
        handoff: Option<bool>,
    ) -> Self {
        let id = InstanceId::from_u128(n);
        front.plane.roster().join(id);
        let plane = plane(id, &front.broker);
        let ports = writers(&plane).await;
        let (mut config, progress) = component();
        config.block_size = block_size;
        let mocker = Arc::new(Mocker::build(config, ()).await.unwrap());
        let relay = Arc::new(Relay {
            target: OnceLock::new(),
            prepared: OnceLock::new(),
            latest: front.latest.clone(),
        });
        let hooks = Lifecycle::new();
        let sink = Building::new("sidecar")
            .events(ports)
            .lifecycle(hooks.clone())
            .scope(async {
                ManagedSidecar::build(
                    ManagedSidecarConfig {
                        progress,
                        worker_load: EventPublisher::current("worker_load").unwrap(),
                        resident: RebuildPublisher::current("resident").unwrap(),
                        mocker: UnaryClient::local(mocker.clone()),
                        relay: UnaryClient::local(relay.clone()),
                        handoff,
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
    latest: EvidenceReader,
    selector: Typed<TwoTier>,
    round: Cell<u32>,
}

impl Front {
    async fn new() -> Self {
        let broker = Arc::new(MemoryBroker::default());
        let plane = plane(InstanceId::from_u128(99), &broker);
        let (worker_load, resident) = readers(&plane).await;
        let latest =
            EvidenceReader::new(worker_load.clone(), resident.clone(), CLOCK_UNCERTAINTY_MS);
        let selector = TwoTier::build(
            TwoTierSettings {
                worker_load,
                resident,
                clock_uncertainty_ms: None,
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
        self.route(workers, Some(stream), tokens).await
    }

    async fn route(&self, workers: [&Worker; 2], expected: Option<usize>, tokens: Vec<u32>) -> u32 {
        let prompt = tokens.len() as u32;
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
        if let Some(owner) = expected {
            assert_eq!(picked.index, owner, "TwoTier picked the wrong stream owner");
        }
        let mut replies = workers[picked.index].sink.generate(cx, head).await.unwrap();
        while let Some(item) = replies.next().await {
            let output = item.unwrap().0;
            if output.finish_reason.is_some() {
                let usage = output.completion_usage.unwrap();
                assert_eq!(usage.prompt_tokens, prompt);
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
            while !matches!(latest.get(worker.id), WorkerEvidence::Ready { load, index }
                if load.watermark.coverage == gdl::Coverage::Complete && index.len() >= 14)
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

#[tokio::test]
async fn long_histories_survive_prepare_and_a_32k_leave_delta() {
    let _ = tracing_subscriber::fmt().with_test_writer().try_init();
    // This run includes 122 native calls, including 73 cold long prefills.
    // Each individual transfer still uses BOUND.
    timeout(Duration::from_secs(90), async {
        let front = Front::new().await;
        let settings = Some(1024);
        let a = Worker::configured(1, &front, settings, None).await;
        let b = Worker::configured(2, &front, settings, Some(false)).await;
        let history = |id| vec![id; 16_384 + 9];
        for id in 0..24 {
            let cold = tokio::join!(
                cached(&a.sink, history(1000 + id)),
                cached(&b.sink, history(2000 + id))
            );
            assert_eq!(cold, (0, 0));
        }
        for worker in [&a, &b] {
            let image = worker.mocker.mirror.export().unwrap();
            assert_eq!(image.len(), 384);
            assert!(image.iter().all(|block| block.tokens.len() == 1024));
        }

        let c = Worker::configured(3, &front, settings, None).await;
        let start = Instant::now();
        a.prepare(&c).await;
        assert!(start.elapsed() >= Duration::from_millis(2400));
        assert!(matches!(front.latest.get(c.id), WorkerEvidence::Ready { load, .. } if load.block_size == 1024));

        // A whole new sequence arrived after pre-copy. The relay waits for
        // all 416 native stores to reach the front before C serves any chat.
        let extra = vec![3000; 32_768 + 9];
        assert_eq!(cached(&a.sink, extra.clone()).await, 0);
        a.retire().await;
        front.plane.roster().leave(a.id);
        drop(a);
        assert!(matches!(front.latest.get(c.id), WorkerEvidence::Ready { index, .. } if index.len() == 416));
        for id in 0..24 {
            let warm = tokio::join!(
                front.route([&c, &b], Some(0), history(1000 + id)),
                front.route([&c, &b], Some(1), history(2000 + id))
            );
            assert_eq!(warm, (16_384, 16_384));
        }
        assert_eq!(front.route([&c, &b], Some(0), extra).await, 32_768);

        // Replace B without either hook. TwoTier may choose either survivor
        // for a miss. Neither should have any of B's independent histories.
        let d = Worker::configured(4, &front, settings, Some(false)).await;
        assert!(b.hooks.take_triggers().is_empty());
        assert!(b.hooks.close().is_empty());
        front.plane.roster().leave(b.id);
        drop(b);
        for id in (0..24).step_by(2) {
            let cold = tokio::join!(
                front.route([&c, &d], None, history(2000 + id)),
                front.route([&c, &d], None, history(2001 + id))
            );
            assert_eq!(cold, (0, 0));
        }
    })
    .await
    .expect("long rollover exceeded its deadline");
}
