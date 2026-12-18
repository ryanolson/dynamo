// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod readiness;
mod rolling;

use super::cache::Cache;
use super::*;
use dynamo_backend_common::{FinishReason, PreprocessedRequest, SamplingOptions, StopConditions};
use dynamo_kv_events::zmq_wire::BlockHashValue;
use dynamo_kv_hashing::routing::compute_block_hash_for_seq;
use gdl::Message;
use gdl_cache::KvBlock;
use gdl_events::MemoryBroker;
use gdl_model::{MAX_EVENT_BYTES, SubjectKind};
use gdl_routing::__runtime::{Building, StateSubjects, SubjectType};
use gdl_routing::EventStream;
use gdl_routing::InstanceId;

#[test]
fn cache_links_stores_evicts_and_invalidates_on_a_gap() {
    let mut cache = Cache::new(BLOCK_SIZE);
    let block = |block_hash, parent_hash| KvBlock {
        dp_rank: 0,
        block_hash,
        parent_hash,
        tokens_hash: 42,
    };
    let stored = [block(11, None), block(22, Some(11))];
    assert!(cache.observe_sequence(0));
    cache.store(stored.clone());
    assert_eq!(cache.snapshot(2).blocks, stored);
    assert_eq!(cache.snapshot(2).active_requests, 2);
    assert!(cache.snapshot(2).complete);

    cache.remove(vec![BlockHashValue::Unsigned(11)]);
    assert_eq!(cache.snapshot(0).blocks, [block(22, Some(11))]);

    assert!(cache.observe_sequence(2));
    assert!(cache.snapshot(0).blocks.is_empty());
    cache.store([block(33, None)]);
    assert!(!cache.snapshot(0).complete);
    assert_eq!(cache.snapshot(0).blocks, [block(33, None)]);
    assert!(!cache.observe_sequence(2));
    assert!(cache.snapshot(0).blocks.is_empty());

    cache.clear();
    assert!(cache.snapshot(0).complete);
    assert!(cache.snapshot(0).blocks.is_empty());
}

#[test]
fn loss_discards_old_links_and_keeps_new_stores_incomplete() {
    let mut cache = Cache::new(BLOCK_SIZE);
    let block = |block_hash, parent_hash| KvBlock {
        dp_rank: 0,
        block_hash,
        parent_hash,
        tokens_hash: 42,
    };
    assert!(cache.observe_sequence(1));
    cache.store([block(11, None), block(22, Some(11))]);
    assert!(!cache.snapshot(0).complete);
    assert_eq!(cache.snapshot(0).blocks.len(), 2);

    assert!(cache.observe_sequence(3));
    cache.store([block(33, Some(22))]);
    assert_eq!(cache.snapshot(0).blocks, [block(33, Some(22))]);
    assert!(cache.observe_sequence(4));
    cache.store([block(44, None), block(55, Some(44))]);
    let snapshot = cache.snapshot(0);
    assert!(!snapshot.complete);
    assert_eq!(
        snapshot.blocks,
        [block(33, Some(22)), block(44, None), block(55, Some(44))]
    );
}

#[tokio::test]
async fn kv_subscription_requires_handshake_before_ready() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("tcp://{}", listener.local_addr().unwrap());
    let connect = cache::subscribe(&endpoint, "");
    tokio::pin!(connect);
    let peer = tokio::select! {
        biased;
        _ = &mut connect => panic!("ready without a ZMQ handshake"),
        peer = listener.accept() => peer.unwrap().0,
    };
    drop(peer);
    let result = tokio::time::timeout(Duration::from_secs(2), connect)
        .await
        .expect("disconnect should fail startup promptly");
    assert!(result.is_err());
}

#[test]
fn cache_capacity_fits_the_gdl_frame_and_overflow_invalidates() {
    let mut cache = Cache::new(BLOCK_SIZE);
    assert!(cache.observe_sequence(0));
    cache.store(
        (u64::MAX - MAX_BLOCKS as u64..u64::MAX).map(|hash| KvBlock {
            dp_rank: 0,
            block_hash: hash,
            parent_hash: Some(u64::MAX),
            tokens_hash: u64::MAX,
        }),
    );
    let snapshot = cache.snapshot(u32::MAX);
    assert!(snapshot.complete);
    assert_eq!(snapshot.blocks.len(), MAX_BLOCKS);
    assert!(serde_json::to_vec(&snapshot).unwrap().len() + 256 < MAX_EVENT_BYTES);
    cache.store([KvBlock {
        dp_rank: 0,
        block_hash: u64::MAX,
        parent_hash: None,
        tokens_hash: u64::MAX,
    }]);
    assert!(!cache.snapshot(0).complete);
    assert_eq!(cache.snapshot(0).blocks.len(), 1);
}

fn request(tokens: Vec<u32>) -> EngineRequest {
    EngineRequest(
        PreprocessedRequest::builder()
            .model(MODEL.into())
            .token_ids(tokens)
            .sampling_options(SamplingOptions {
                temperature: Some(0.0),
                ..Default::default()
            })
            .output_options(Default::default())
            .stop_conditions(StopConditions {
                max_tokens: Some(3),
                ignore_eos: Some(true),
                ..Default::default()
            })
            .build()
            .unwrap(),
    )
}

async fn state() -> (
    EventPublisher<KvSnapshot>,
    StateSubjects,
    EventStream<KvSnapshot>,
) {
    let _ = tracing_subscriber::fmt().with_test_writer().try_init();
    let broker = Arc::new(MemoryBroker::default());
    let mut plane = StateSubjects::new(InstanceId::from_u128(1), Default::default(), None);
    plane
        .declare(
            SubjectType::of::<KvSnapshot>("cache", SubjectKind::State),
            KvSnapshot::ENCODING,
            Default::default(),
            broker.clone(),
            broker,
        )
        .unwrap();
    let reader = plane.ports("reader", &[], &["cache"]).await.unwrap();
    let snapshots = Building::router("reader")
        .events(reader)
        .scope(async { EventStream::<KvSnapshot>::take("cache").unwrap() })
        .await;
    plane.ready().await.unwrap();
    let ports = plane.ports("sidecar", &["cache"], &[]).await.unwrap();
    let publisher = Building::router("sidecar")
        .events(ports)
        .scope(async { EventPublisher::current("cache").unwrap() })
        .await;
    (publisher, plane, snapshots)
}

async fn native_mocker() -> (Sidecar, StateSubjects, EventStream<KvSnapshot>) {
    let (cache, plane, snapshots) = state().await;
    let sidecar = Sidecar::build(
        SidecarConfig {
            grpc_endpoint: None,
            cache,
        },
        (),
    )
    .await
    .unwrap();
    sidecar.ready().await.unwrap();
    (sidecar, plane, snapshots)
}

#[tokio::test]
async fn graceful_stop_finishes_an_accepted_native_generation() {
    let (sidecar, _plane, _snapshots) = native_mocker().await;
    let cx = Cx::new();
    let mut replies = sidecar
        .generate(cx.clone(), request(vec![99; 32]))
        .await
        .unwrap();
    let first = replies.next().await.unwrap().unwrap().0;
    assert!(!first.token_ids.is_empty());
    assert!(first.finish_reason.is_none());
    cx.request_stop();

    let mut tokens = first.token_ids.len();
    let mut finish = None;
    while let Some(reply) = replies.next().await {
        assert!(finish.is_none(), "reply after terminal finish");
        let output = reply.unwrap().0;
        tokens += output.token_ids.len();
        finish = output.finish_reason;
    }
    assert_eq!(finish, Some(FinishReason::Length), "truncated stream");
    assert_eq!(tokens, 3);
    assert_eq!(sidecar.active.load(Relaxed), 0);
}

#[tokio::test]
async fn deadline_interrupts_even_during_a_graceful_stop() {
    let (sidecar, _plane, _snapshots) = native_mocker().await;
    let cx = Cx::new().with_timeout(Duration::from_secs(60));
    let mut replies = sidecar
        .generate(cx.clone(), request(vec![99; 32]))
        .await
        .unwrap();
    cx.request_stop();
    tokio::time::pause();
    tokio::time::advance(Duration::from_secs(61)).await;
    let error = replies.next().await.unwrap().err().unwrap();
    assert_eq!(error.kind(), gdl::ErrorKind::DeadlineExceeded);
    assert!(replies.next().await.is_none());
    assert_eq!(sidecar.active.load(Relaxed), 0);

    let error = sidecar
        .generate(cx, request(vec![99; 32]))
        .await
        .err()
        .unwrap();
    assert_eq!(error.kind(), gdl::ErrorKind::DeadlineExceeded);
}

#[tokio::test]
async fn sink_streams_native_grpc_and_publishes_real_cache_state() {
    let (sidecar, _plane, mut snapshots) = native_mocker().await;
    let warm_start = 1000;
    let tokens: Vec<_> = (warm_start..warm_start + BLOCK_SIZE * 2).collect();
    let expected = compute_block_hash_for_seq(&tokens, BLOCK_SIZE, Default::default());
    let mut replies = sidecar.generate(Cx::new(), request(tokens)).await.unwrap();
    assert_eq!(sidecar.active.load(Relaxed), 1);
    let first = replies.next().await.unwrap().unwrap().0;
    assert!(!first.token_ids.is_empty());
    assert!(first.finish_reason.is_none());
    let mut finish = None;
    while let Some(reply) = replies.next().await {
        finish = reply.unwrap().0.finish_reason;
    }
    assert_eq!(finish, Some(FinishReason::Length));
    assert_eq!(sidecar.active.load(Relaxed), 0);
    let sample = tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            let snapshot = snapshots.next().await.unwrap().unwrap().value;
            if snapshot.active_requests == 0
                && let Some(root) = snapshot
                    .blocks
                    .iter()
                    .find(|b| b.parent_hash.is_none() && b.tokens_hash == expected[0].0)
                && snapshot.blocks.iter().any(|b| {
                    b.parent_hash == Some(root.block_hash) && b.tokens_hash == expected[1].0
                })
            {
                break snapshot;
            }
        }
    })
    .await
    .expect("first prompt's ZMQ stores did not reach the GDL subscriber");
    assert!(sample.complete);
    assert_eq!(sample.model, MODEL);
    assert_eq!(sample.block_size, BLOCK_SIZE);
    assert_eq!(sample.active_requests, 0);
    let heartbeat = tokio::time::timeout(Duration::from_secs(3), snapshots.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(heartbeat.value, sample);

    let warm = request((warm_start..warm_start + BLOCK_SIZE * 2 + 1).collect());
    let last = sidecar
        .generate(Cx::new(), warm)
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await
        .pop()
        .unwrap()
        .unwrap()
        .0;
    let cached_tokens = last
        .completion_usage
        .unwrap()
        .prompt_tokens_details
        .unwrap()
        .cached_tokens
        .unwrap();
    assert_eq!(cached_tokens, BLOCK_SIZE * 2);
    tracing::info!(cached_tokens, "Dynamite smoke repeated the observed prefix");

    let first_hash = expected[0].0;
    tokio::time::timeout(Duration::from_secs(10), async {
        let mut newest_hash = 0;
        for batch in 0..10 {
            let start = 10_000 + batch * 2048;
            let tokens = (start..start + 64 * BLOCK_SIZE).collect::<Vec<_>>();
            newest_hash = compute_block_hash_for_seq(
                &tokens[..BLOCK_SIZE as usize],
                BLOCK_SIZE,
                Default::default(),
            )[0]
            .0;
            let reply = sidecar
                .generate(Cx::new(), request(tokens))
                .await
                .unwrap()
                .collect::<Vec<_>>()
                .await
                .pop()
                .unwrap()
                .unwrap();
            assert_eq!(reply.0.finish_reason, Some(FinishReason::Length));
        }
        loop {
            let snapshot = snapshots.next().await.unwrap().unwrap().value;
            if snapshot.blocks.len() >= MAX_BLOCKS - 64
                && snapshot.blocks.iter().any(|b| b.tokens_hash == newest_hash)
                && snapshot.blocks.iter().all(|b| b.tokens_hash != first_hash)
            {
                break;
            }
        }
    })
    .await
    .expect("the real engine eviction did not reach the GDL subscriber");

    let cx = Cx::new();
    let mut replies = sidecar
        .generate(cx.clone(), request(vec![99; 32]))
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            let snapshot = snapshots.next().await.unwrap().unwrap().value;
            if snapshot.active_requests == 1 {
                break;
            }
        }
    })
    .await
    .expect("no active request reached the GDL subscriber");
    cx.cancel();
    let error = replies.next().await.unwrap().err().unwrap();
    assert_eq!(error.kind(), gdl::ErrorKind::Cancelled);
    assert_eq!(sidecar.active.load(Relaxed), 0);
}

async fn cached(
    sink: &impl Sink<Req = EngineRequest, Item = EngineReply>,
    tokens: Vec<u32>,
) -> u32 {
    let mut replies = sink.generate(Cx::new(), request(tokens)).await.unwrap();
    while let Some(reply) = replies.next().await {
        let output = reply.unwrap().0;
        if output.finish_reason.is_some() {
            return output
                .completion_usage
                .unwrap()
                .prompt_tokens_details
                .and_then(|details| details.cached_tokens)
                .expect("native engine must report cached tokens, including zero");
        }
    }
    panic!("no terminal engine usage")
}

#[tokio::test]
async fn drained_worker_transfers_shared_prefixes_before_replacement_chat() {
    rollover(false).await;
}

#[tokio::test]
async fn prepare_twice_then_leave_copies_the_last_branch() {
    rollover(true).await;
}

#[test]
fn handoff_is_a_runtime_setting() {
    use gdl::{ConfigSchema, Configuration};
    assert!(ManagedSidecarConfig::graph_fields().is_empty());
    assert!(MockerConfig::graph_fields().is_empty());
    type Settings = <ManagedSidecarConfig as Configuration>::Table;
    for value in ["{}", r#"{"handoff":false}"#, r#"{"handoff":true}"#] {
        serde_json::from_str::<Settings>(value).unwrap();
    }
    assert!(serde_json::from_str::<Settings>(r#"{"handoff":42}"#).is_err());
}

async fn rollover(prepare: bool) {
    use gdl_routing::{
        __runtime::{LeaveParts, TriggerParts},
        Fence, Handoff, Leave, LeaveCause, Routing, Trigger, TriggerOutcome, UnaryClient,
    };
    use std::sync::Mutex;
    use tokio::sync::watch;
    use tokio::time::{Instant, timeout};

    // Model the relay pinning one target through preparation and retirement.
    type Receipt = (Option<String>, u32, u32);
    struct Relay {
        target: Arc<Mocker>,
        receipts: Mutex<Vec<Receipt>>,
    }

    impl Unary for Relay {
        type Req = MockerRequest;
        type Resp = MockerReply;

        async fn call(&self, cx: &Cx, request: MockerRequest) -> gdl::Result<MockerReply> {
            let MockerRequest::Import { ref source, .. } = request else {
                panic!("unexpected relay request")
            };
            assert_eq!(source, &InstanceId::from_u128(1).to_string());
            let reply = self.target.call(cx, request).await?;
            let MockerReply::Imported { blocks, sequences } = reply else {
                panic!("missing receipt")
            };
            self.receipts.lock().unwrap().push((
                cx.meta().get("dynamite-phase").cloned(),
                blocks,
                sequences,
            ));
            Ok(reply)
        }
    }

    let a = Arc::new(Mocker::build(MockerConfig::default(), ()).await.unwrap());
    let c = Arc::new(Mocker::build(MockerConfig::default(), ()).await.unwrap());
    let relay = Arc::new(Relay {
        target: c.clone(),
        receipts: Mutex::default(),
    });
    let build = |mocker, relay, handoff| async move {
        let (cache, plane, snapshots) = state().await;
        let hooks = Lifecycle::new();
        let sink = Building::router("sidecar")
            .lifecycle(hooks.clone())
            .scope(async {
                ManagedSidecar::build(
                    ManagedSidecarConfig {
                        cache,
                        mocker: UnaryClient::local(mocker),
                        relay: UnaryClient::local(relay),
                        handoff,
                    },
                    (),
                )
                .await
                .unwrap()
            })
            .await;
        sink.ready().await.unwrap();
        (sink, hooks, plane, snapshots)
    };
    let (a, hooks, _a_plane, _) = build(a, relay.clone(), None).await;
    let (c, disabled, _c_plane, mut snapshots) = build(c, relay.clone(), Some(false)).await;
    assert!(disabled.take_triggers().is_empty());
    assert!(disabled.close().is_empty());
    let (b, _b_plane, _) = native_mocker().await;
    let branch = |id| [vec![11; 16], vec![id; 16], vec![17]].concat();
    assert_eq!(cached(&a, branch(12)).await, 0);
    assert_eq!(cached(&a, branch(13)).await, 16);
    assert_eq!(cached(&a, branch(12)).await, 32);
    assert_eq!(cached(&b, branch(12)).await, 0);
    assert_eq!(cached(&b, branch(12)).await, 32);

    let [copy] = hooks.take_triggers().try_into().ok().unwrap();
    assert_eq!(copy.trigger(), "kv-copy");
    assert_eq!(copy.name(), "kv-copy");
    let [hook] = hooks.close().try_into().ok().unwrap();
    let fence = Fence::new(InstanceId::from_u128(1), None);
    assert!(
        snapshots
            .next()
            .await
            .unwrap()
            .unwrap()
            .value
            .blocks
            .is_empty()
    );
    let mut expected = Vec::new();
    if prepare {
        let trigger = |revision, cx| {
            Trigger::new(TriggerParts {
                id: "move".into(),
                name: "kv-copy".into(),
                revision,
                payload: Arc::default(),
                deadline: Instant::now() + Duration::from_secs(10),
                cx,
                fence,
                progress: Default::default(),
            })
        };
        let cancelled = Cx::new();
        cancelled.cancel();
        assert!(matches!(
            copy.start(trigger(1, cancelled)).await,
            TriggerOutcome::Failed(_)
        ));
        assert!(relay.receipts.lock().unwrap().is_empty());
        for revision in [2, 3] {
            let cx = Cx::new().with_timeout(Duration::from_secs(10));
            let start = Instant::now();
            assert_eq!(
                copy.start(trigger(revision, cx.clone())).await,
                TriggerOutcome::Done
            );
            tracing::info!(revision, elapsed = ?start.elapsed(), "Test KV preparation");
            assert!(!cx.meta().contains_key("dynamite-phase"));
            expected.push((Some("prepare".to_string()), 3, 2));
            assert_eq!(*relay.receipts.lock().unwrap(), expected);
        }
        timeout(Duration::from_secs(5), async {
            loop {
                let view = snapshots.next().await.unwrap().unwrap().value;
                if view.complete && view.blocks.len() == 3 {
                    break;
                }
            }
        })
        .await
        .expect("pre-copy did not reach the GDL snapshot before leave");
        assert_eq!(cached(&a, branch(14)).await, 16);
    }
    let (drain, drained) = watch::channel(false);
    let mut leaving = hook.start(Leave::new(LeaveParts {
        operation: None,
        cause: LeaveCause::Stop,
        external: false,
        routing: watch::channel(Routing::Confirmed).1,
        drained,
        deadline: Instant::now() + Duration::from_secs(10),
        cx: Cx::new().with_timeout(Duration::from_secs(10)),
        fence,
    }));
    assert!(futures::poll!(&mut leaving).is_pending());
    assert_eq!(*relay.receipts.lock().unwrap(), expected);
    let start = Instant::now();
    drain.send(true).unwrap();
    assert_eq!(
        timeout(Duration::from_secs(10), leaving).await.unwrap(),
        Handoff::Done
    );
    tracing::info!(prepare, elapsed = ?start.elapsed(), "Test KV leave");
    let count = if prepare { 4 } else { 3 };
    expected.push((None, count, count - 1));
    assert_eq!(*relay.receipts.lock().unwrap(), expected);
    drop(a);

    // No inference on C until its own ZMQ stream has populated the GDL snapshot.
    let image = timeout(Duration::from_secs(5), async {
        loop {
            let next = snapshots.next().await.unwrap().unwrap().value;
            if next.blocks.len() == count as usize {
                break next;
            }
        }
    })
    .await
    .expect("missing import stores at C");
    assert!(image.complete);
    let root = image
        .blocks
        .iter()
        .find(|b| b.parent_hash.is_none())
        .unwrap();
    assert_eq!(
        image
            .blocks
            .iter()
            .filter(|b| b.parent_hash == Some(root.block_hash))
            .count(),
        count as usize - 1
    );
    if prepare {
        assert_eq!(cached(&c, branch(14)).await, 32);
    }
    assert_eq!(cached(&c, branch(12)).await, 32);
    assert_eq!(cached(&c, branch(13)).await, 32);
    assert_eq!(cached(&c, vec![44; 33]).await, 0);
}

#[tokio::test]
async fn unsupported_block_sizes_and_mixed_images_fail_before_activation() {
    let config =
        |size: u32| serde_json::from_value(serde_json::json!({"block_size": size})).unwrap();
    for size in [0, 32, 2048] {
        assert!(Mocker::build(config(size), ()).await.is_err());
    }
    let c = Mocker::build(config(1024), ()).await.unwrap();
    for size in [0, 16, 1023, 1025] {
        let block = |hash, len| gdl_messages::ResidentBlock {
            hash,
            parent: None,
            tokens: vec![42; len],
        };
        let request = MockerRequest::Import {
            source: "a".into(),
            blocks: vec![block(1, 1024), block(2, size)],
        };
        assert!(c.call(&Cx::new(), request).await.is_err());
        assert!(c.mirror.export().unwrap().is_empty());
    }
}
