// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use dynamo_vllm::proto::inference_server::InferenceServer;
use dynamo_vllm_mocker::VllmMockerService;
use tokio::sync::Notify;
use tokio::time::timeout;
use tonic_health_v14::ServingStatus::{NotServing, Serving};
use tonic_v14::server::NamedService;

async fn external() -> (Sidecar, mocker::Server, StateSubjects) {
    let server = mocker::Server::start(BLOCK_SIZE, None).await.unwrap();
    let ((worker_load, resident), plane, _) = state().await;
    let sidecar = Sidecar::build(
        SidecarConfig {
            grpc_endpoint: Some(server.address.clone()),
            worker_load,
            resident,
        },
        (),
    )
    .await
    .unwrap();
    (sidecar, server, plane)
}

async fn rejected(sink: &impl Sink<Req = EngineRequest, Item = EngineReply>) {
    let result = sink.generate(Cx::new(), request(vec![72; 33])).await;
    assert!(result.is_err(), "unavailable engine admitted a request");
}

#[tokio::test]
async fn sidecar_never_opens_for_an_engine_reporting_not_ready() {
    let (sidecar, server, _plane) = external().await;
    server
        .health
        .set_service_status("readiness", NotServing)
        .await;
    let error = timeout(STARTUP_TIMEOUT * 2, sidecar.ready())
        .await
        .unwrap()
        .expect_err("published a NOT_SERVING engine");
    assert!(error.to_string().contains("readiness timed out"), "{error}");
    tracing::info!(%error, "Native readiness remained closed");
    assert!(sidecar.running.get().is_none());
    rejected(&sidecar).await;
}

#[tokio::test]
async fn sidecar_rejects_new_work_after_native_health_loss() {
    let (sidecar, server, _plane) = external().await;
    sidecar.ready().await.unwrap();
    assert_eq!(cached(&sidecar, vec![72; 33]).await, 0);
    // Keep inference reachable. The native health watch is the only signal.
    server.health.set_service_status("", NotServing).await;
    let engine = &sidecar.running.get().unwrap().engine;
    let loss = timeout(STARTUP_TIMEOUT, engine.engine_lost())
        .await
        .unwrap();
    tracing::info!(%loss, "Native health loss observed");
    rejected(&sidecar).await;
    assert!(sidecar.ready().await.is_err());
}

#[tokio::test]
async fn sidecar_waits_for_readiness_then_tracks_pause_and_resume() {
    let (sidecar, server, _plane) = external().await;
    server
        .health
        .set_service_status("readiness", NotServing)
        .await;
    // Keep polling the same startup future across the change. The separate
    // timeout test holds NOT_SERVING for the entire startup budget.
    let startup = sidecar.ready();
    tokio::pin!(startup);
    assert!(
        timeout(Duration::from_millis(250), &mut startup)
            .await
            .is_err()
    );
    rejected(&sidecar).await;
    tracing::info!("Native readiness held, chat rejected");
    server.health.set_service_status("readiness", Serving).await;
    timeout(STARTUP_TIMEOUT, startup).await.unwrap().unwrap();
    assert_eq!(cached(&sidecar, vec![72; 33]).await, 0);
    let mut ready = sidecar.running.get().unwrap().engine.readiness().unwrap();
    server
        .health
        .set_service_status("readiness", NotServing)
        .await;
    timeout(STARTUP_TIMEOUT, ready.wait_for(|value| !value))
        .await
        .unwrap()
        .unwrap();
    rejected(&sidecar).await;
    assert!(sidecar.ready().await.is_err());
    tracing::info!("Native pause observed, chat rejected");
    server.health.set_service_status("readiness", Serving).await;
    timeout(STARTUP_TIMEOUT, ready.wait_for(|value| *value))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(cached(&sidecar, vec![72; 33]).await, 32);
    tracing::info!("Native resume observed, chat hit 32 tokens");
}

// Hold the real local reply so an early startup, fallback to the embedded
// server, or chat admitted before GetEndpoint is observable.
#[derive(Default)]
struct Gate {
    entered: Notify,
    release: Notify,
}

struct Local {
    gate: Arc<Gate>,
    mocker: Mocker,
}

impl Unary for Local {
    type Req = MockerRequest;
    type Resp = MockerReply;

    async fn call(&self, cx: &Cx, request: MockerRequest) -> gdl::Result<MockerReply> {
        assert!(matches!(request, MockerRequest::GetEndpoint));
        self.gate.entered.notify_one();
        self.gate.release.notified().await;
        self.mocker.call(cx, request).await
    }
}

#[tokio::test]
async fn managed_waits_for_endpoint_and_inference_then_serves_immediately() {
    timeout(STARTUP_TIMEOUT, async {
        let ((worker_load, resident), _plane, mut snapshots) = state().await;
        let (config, progress) = component();
        let mocker = Mocker::build(config, ()).await.unwrap();
        let mut health = mocker.server.health.clone();
        type Inference = InferenceServer<VllmMockerService>;
        health.clear_service_status(Inference::NAME).await;
        let gate = Arc::new(Gate::default());
        let local = Arc::new(Local {
            gate: gate.clone(),
            mocker,
        });
        let client = UnaryClient::local(local.clone());
        let mut sink = ManagedSidecar::build(
            ManagedSidecarConfig {
                progress,
                worker_load,
                resident,
                mocker: client.clone(),
                relay: client,
                handoff: Some(false),
            },
            (),
        )
        .await
        .unwrap();
        {
            let ready = sink.ready();
            tokio::pin!(ready);
            tokio::select! {
                result = &mut ready => panic!("ready before GetEndpoint: {result:?}"),
                _ = gate.entered.notified() => {}
            }
            rejected(&sink).await;
            tracing::info!("GetEndpoint held, chat rejected");
            gate.release.notify_one();
            let error = ready.await.unwrap_err();
            assert!(error.to_string().contains(Inference::NAME), "{error}");
            tracing::info!(%error, "Native inference health check failed");
        }
        assert!(sink.inner.running.get().is_none());
        rejected(&sink).await;
        health.set_serving::<Inference>().await;
        // A TCP connection alone cannot establish a ZMQ subscription.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        sink.inner.kv_endpoint = Some(format!("tcp://{}", listener.local_addr().unwrap()));
        gate.release.notify_one();
        {
            let ready = sink.ready();
            tokio::pin!(ready);
            let peer = tokio::select! {
                result = &mut ready => panic!("ready before ZMQ handshake: {result:?}"),
                peer = listener.accept() => peer.unwrap().0,
            };
            rejected(&sink).await;
            tracing::info!("ZMQ handshake held, chat rejected");
            drop(peer);
            let error = ready.await.unwrap_err();
            assert!(error.to_string().contains("handshake"), "{error}");
        }
        assert!(sink.inner.running.get().is_none());
        rejected(&sink).await;

        sink.inner.kv_endpoint = None;
        gate.release.notify_one();
        sink.ready().await.unwrap();
        assert_eq!(cached(&sink, vec![72; 33]).await, 0);
        assert_eq!(local.mocker.mirror.export().unwrap().len(), 2);
        while let Some(sample) = snapshots.next().await {
            if sample.complete && sample.blocks.len() == 2 {
                assert_eq!(cached(&sink, vec![72; 33]).await, 32);
                tracing::info!("First chat stored two blocks, repeat hit 32 tokens");
                return;
            }
        }
        panic!("missing first chat snapshot");
    })
    .await
    .unwrap();
}
