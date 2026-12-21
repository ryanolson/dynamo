// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! GDL token sink backed by vLLM's native gRPC protocol.

mod cache;
mod mocker;
mod progress;
pub use progress::WriterProgress;
#[cfg(test)]
mod tests;
mod transfer;

use std::num::NonZeroUsize;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU32, Ordering::Relaxed},
};
use std::time::Duration;

use dynamo_backend_common::{GenerateContext, KvEventSource, LLMEngine};
use dynamo_runtime::pipeline::{AsyncEngineContextProvider, Context};
use dynamo_vllm::{GrpcEndpoint, VllmEngine, VllmEngineOptions};
use futures::{FutureExt, StreamExt};
use gdl::{Build, Cx, Items, Sink, Unary};
use gdl_cache::{
    DEFAULT_BLOCK_SIZE as BLOCK_SIZE, MODEL, ResidentChange, WorkerLoad, supported_block_size,
};
use gdl_messages::{EngineReply, EngineRequest, MockerReply, MockerRequest};
use gdl_routing::{EventPublisher, Lifecycle, RebuildPublisher, UnaryClient};
use tokio::sync::{OnceCell, watch};
use tokio_util::sync::{CancellationToken, DropGuard};

use gdl_messages::MOCK_CACHE_BLOCKS as MAX_BLOCKS;
const STARTUP_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(gdl::Config)]
pub struct SidecarConfig {
    /// Native vLLM gRPC address. Omit it to start the CPU mocker on loopback.
    pub grpc_endpoint: Option<String>,
    #[gdl(resource)]
    pub worker_load: EventPublisher<WorkerLoad>,
    #[gdl(resource)]
    pub resident: RebuildPublisher<ResidentChange>,
}

/// Streams Dynamo engine outputs and observes the engine's KV cache.
#[derive(gdl::Node)]
pub struct Sidecar {
    endpoint: Option<String>,
    output: Mutex<Option<cache::Output>>,
    progress: Option<Arc<WriterProgress>>,
    active: Arc<AtomicU32>,
    running: OnceCell<Running>,
    #[cfg(test)]
    kv_endpoint: Option<String>,
}

struct Running {
    engine: Arc<VllmEngine>,
    readiness: Option<watch::Receiver<bool>>,
    _shutdown: DropGuard,
}

impl Running {
    // The native Control and Inference services can both be healthy while
    // vLLM is paused. Older engines and our CPU mocker omit this extra watch.
    fn check_serving(&self) -> gdl::Result<()> {
        if let Some(error) = self.engine.engine_lost().now_or_never() {
            return Err(node_error(error));
        }
        if self
            .readiness
            .as_ref()
            .is_some_and(|ready| !*ready.borrow())
        {
            return Err(gdl::Error::node("vLLM is not accepting requests"));
        }
        Ok(())
    }
}

impl Build for Sidecar {
    type Config = SidecarConfig;
    type Metrics = ();

    async fn build(config: SidecarConfig, (): ()) -> gdl::Result<Self> {
        let active = Arc::<AtomicU32>::default();
        Ok(Self {
            endpoint: config.grpc_endpoint,
            output: Mutex::new(Some(cache::Output {
                load: config.worker_load,
                resident: config.resident,
                active: active.clone(),
            })),
            progress: None,
            active,
            running: OnceCell::new(),
            #[cfg(test)]
            kv_endpoint: None,
        })
    }

    async fn ready(&self) -> gdl::Result<()> {
        self.running
            .get_or_try_init(|| self.start(self.endpoint.as_deref()))
            .await?
            .check_serving()
    }
}

impl Sidecar {
    async fn start(&self, endpoint: Option<&str>) -> gdl::Result<Running> {
        let mirror = match &self.progress {
            Some(progress) => Some(progress.mirror()?),
            None if endpoint.is_none() => Some(Arc::new(transfer::Mirror::new(BLOCK_SIZE))),
            None => None,
        };
        let mocker = if endpoint.is_none() {
            Some(
                mocker::Server::start(BLOCK_SIZE, mirror.clone())
                    .await
                    .map_err(node_error)?,
            )
        } else {
            None
        };
        let address = match &mocker {
            Some(server) => server.address.as_str(),
            None => endpoint.ok_or_else(|| gdl::Error::node("missing engine address"))?,
        };
        let endpoint = GrpcEndpoint::parse(address, "grpc_endpoint").map_err(node_error)?;
        let mut options = VllmEngineOptions::new(endpoint);
        options.transport.connections = NonZeroUsize::MIN;
        options.transport.startup_deadline = STARTUP_TIMEOUT;
        options.transport.connect_attempt_timeout = Duration::from_secs(2);
        let (engine, _) = VllmEngine::connect(options).await.map_err(node_error)?;
        let engine = Arc::new(engine);
        let shutdown = CancellationToken::new();
        let guard = shutdown.clone().drop_guard();
        // Own the native server through engine cleanup, including failed startup.
        tokio::spawn({
            let shutdown = shutdown.clone();
            let engine = Arc::clone(&engine);
            async move {
                shutdown.cancelled().await;
                if let Err(error) = engine.cleanup().await {
                    tracing::warn!(%error, "vLLM sidecar cleanup failed");
                }
                drop(mocker);
            }
        });

        let config = engine.start(0).await.map_err(node_error)?;
        let llm = config.llm.unwrap_or_default();
        let block_size = llm.kv_cache_block_size.unwrap_or_default();
        if config.served_model_name.as_deref() != Some(MODEL) || !supported_block_size(block_size) {
            return Err(gdl::Error::node(format!(
                "expected {MODEL} with a supported KV block size, got {:?} with block size {:?}",
                config.served_model_name, llm.kv_cache_block_size
            )));
        }
        let mut readiness = engine.readiness();
        if let Some(ready) = &mut readiness {
            tokio::select! {
                biased;
                error = engine.engine_lost() => return Err(node_error(error)),
                result = tokio::time::timeout(STARTUP_TIMEOUT, ready.wait_for(|serving| *serving)) => {
                    result.map_err(|_| gdl::Error::node("vLLM readiness timed out"))?
                        .map_err(|_| gdl::Error::node("vLLM readiness watch ended"))?;
                }
            }
        }
        let sources = tokio::time::timeout(STARTUP_TIMEOUT, engine.kv_event_sources())
            .await
            .map_err(node_error)?
            .map_err(node_error)?;
        let [
            KvEventSource::Zmq {
                endpoint,
                topic,
                dp_rank: 0,
                ..
            },
        ] = sources.as_slice()
        else {
            return Err(gdl::Error::node(
                "expected one native ZMQ KV source for rank 0",
            ));
        };
        // Fault injection after real discovery, before the ZMQ handshake.
        #[cfg(test)]
        let endpoint = self.kv_endpoint.as_deref().unwrap_or(endpoint);
        let subscription = cache::subscribe(endpoint, topic).await?;
        // A pause or engine loss during KV discovery must not populate the cell.
        let running = Running {
            engine: Arc::clone(&engine),
            readiness,
            _shutdown: guard,
        };
        running.check_serving()?;
        let control = cache::attach(mirror, block_size)?;
        // Readiness can retry until this point. Give the observer the only
        // publisher so it can retire the log while load sampling continues.
        let output = self
            .output
            .lock()
            .map_err(|_| gdl::Error::node("sidecar output lock poisoned"))?
            .take()
            .ok_or_else(|| gdl::Error::node("KV observer already started"))?;
        tracing::info!(model = MODEL, block_size, %endpoint, %topic,
            "Dynamite sidecar subscribed to native rank 0 KV events");
        tokio::spawn(cache::observe(
            subscription,
            block_size,
            engine,
            shutdown,
            output,
            control,
        ));
        Ok(running)
    }
}

impl Sink for Sidecar {
    type Req = EngineRequest;
    type Item = EngineReply;

    async fn generate(&self, cx: Cx, request: EngineRequest) -> gdl::Result<Items<EngineReply>> {
        cx.check()?;
        let running = self
            .running
            .get()
            .ok_or_else(|| gdl::Error::node("sidecar is not ready"))?;
        running.check_serving()?;
        // Multiple attempts can share a GDL request ID. Give each RPC a fresh engine ID.
        let context = Context::new(());
        tracing::trace!(gdl_request_id = %cx.id(), engine_request_id = %context.id(), "Dynamite request");
        let ctx = GenerateContext::with_metadata(context.context(), None, cx.meta().clone());
        let active = ActiveRequest::new(&self.active);
        // A graceful stop drains this bounded generation through its terminal reply.
        // Only cancellation or a deadline interrupts the native RPC.
        let mut interrupted = Box::pin(async move { cx.done().await });
        let mut output = tokio::select! {
            biased;
            error = &mut interrupted => return Err(error),
            output = running.engine.generate(request.0, ctx) => output.map_err(node_error)?,
        };
        Ok(gdl::items(async_stream::stream! {
            let active = active;
            loop {
                tokio::select! {
                    biased;
                    error = &mut interrupted => {
                        drop(output);
                        drop(active);
                        yield Err(error);
                        break;
                    }
                    item = output.next() => {
                        let Some(item) = item else { break };
                        let done = item.as_ref().map_or(true, |item| item.finish_reason.is_some());
                        if done {
                            drop(output);
                            drop(active);
                            yield item.map(EngineReply).map_err(node_error);
                            break;
                        }
                        yield item.map(EngineReply).map_err(node_error);
                    }
                }
            }
        }))
    }
}

struct ActiveRequest(Arc<AtomicU32>);

impl ActiveRequest {
    fn new(count: &Arc<AtomicU32>) -> Self {
        count.fetch_add(1, Relaxed);
        Self(Arc::clone(count))
    }
}

impl Drop for ActiveRequest {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Relaxed);
    }
}

fn node_error(error: impl std::fmt::Display) -> gdl::Error {
    gdl::Error::node(error.to_string())
}

#[derive(Default, gdl::Config)]
pub struct MockerConfig {
    #[gdl(shared)]
    pub progress: Arc<WriterProgress>,
    /// Set `block_size = 1024` under `[node.Mocker]` on every worker for
    /// long histories. Both profiles have 512 physical blocks. Default 16.
    #[serde(default)]
    pub block_size: Option<u32>,
}

/// One server per managed worker. The unary interface is only for startup
/// and rolling replacement. Inference stays on the native gRPC connection.
#[derive(gdl::Node)]
#[gdl(service = "mocker")]
pub struct Mocker {
    server: mocker::Server,
    mirror: Arc<transfer::Mirror>,
    importing: tokio::sync::Mutex<()>,
}

impl Build for Mocker {
    type Config = MockerConfig;
    type Metrics = ();

    async fn build(config: MockerConfig, (): ()) -> gdl::Result<Self> {
        let block_size = config.block_size.unwrap_or(BLOCK_SIZE);
        if !supported_block_size(block_size) {
            return Err(gdl::Error::node(format!(
                "unsupported Dynamite block_size {block_size}, expected 16 or 1024"
            )));
        }
        let mirror = Arc::new(transfer::Mirror::new(block_size));
        let server = mocker::Server::start(block_size, Some(Arc::clone(&mirror))).await?;
        config.progress.attach(Arc::clone(&mirror))?;
        Ok(Self {
            server,
            mirror,
            importing: Default::default(),
        })
    }
}

impl Unary for Mocker {
    type Req = MockerRequest;
    type Resp = MockerReply;

    async fn call(&self, cx: &Cx, request: MockerRequest) -> gdl::Result<MockerReply> {
        cx.check()?;
        match request {
            MockerRequest::GetEndpoint => Ok(MockerReply::Endpoint(self.server.address.clone())),
            MockerRequest::Export => Ok(MockerReply::Exported(self.mirror.export()?)),
            MockerRequest::Import {
                source,
                transfer,
                blocks,
            } => {
                let _guard = self.importing.try_lock().map_err(node_error)?;
                tokio::select! {
                    biased;
                    error = cx.done() => Err(error),
                    result = self.import(cx, &source, transfer, blocks) => result,
                }
            }
        }
    }
}

#[derive(gdl::Config)]
pub struct ManagedSidecarConfig {
    #[gdl(shared)]
    pub progress: Arc<WriterProgress>,
    #[gdl(resource)]
    pub worker_load: EventPublisher<WorkerLoad>,
    #[gdl(resource)]
    pub resident: RebuildPublisher<ResidentChange>,
    #[gdl(resource, service = "mocker")]
    pub mocker: UnaryClient<MockerRequest, MockerReply>,
    #[gdl(resource, service = "relay")]
    pub relay: UnaryClient<MockerRequest, MockerReply>,
    /// Enable both kv-copy and the final leave handoff. Defaults to true.
    #[serde(default)]
    pub handoff: Option<bool>,
}

/// Place beside Mocker. Relay runs on the front and forwards imports to
/// the selected replacement. Set `handoff = false` in the runtime settings
/// under `[node.Sidecar]` for the cold control. Otherwise the operator may
/// trigger `kv-copy` before retirement. Leave always takes a fresh image.
#[derive(gdl::Node)]
pub struct ManagedSidecar {
    inner: Sidecar,
    mocker: UnaryClient<MockerRequest, MockerReply>,
}

impl Build for ManagedSidecar {
    type Config = ManagedSidecarConfig;
    type Metrics = ();

    async fn build(config: ManagedSidecarConfig, (): ()) -> gdl::Result<Self> {
        let ManagedSidecarConfig {
            worker_load,
            resident,
            progress,
            mocker,
            relay,
            handoff,
        } = config;
        if handoff.unwrap_or(true) {
            let lifecycle = Lifecycle::current()?;
            let local = mocker.clone();
            let target = relay.clone();
            lifecycle.on_trigger("kv-copy", "kv-copy", move |trigger| {
                transfer::prepare(trigger, local.clone(), target.clone())
            })?;
            let local = mocker.clone();
            lifecycle.on_leave("kv-handoff", move |leave| {
                transfer::handoff(leave, local, relay)
            })?;
        }
        let mut inner = Sidecar::build(
            SidecarConfig {
                grpc_endpoint: None,
                worker_load,
                resident,
            },
            (),
        )
        .await?;
        inner.progress = Some(progress);
        Ok(Self { inner, mocker })
    }

    async fn ready(&self) -> gdl::Result<()> {
        self.inner
            .running
            .get_or_try_init(|| async {
                let cx = Cx::new().with_timeout(STARTUP_TIMEOUT);
                let MockerReply::Endpoint(address) =
                    self.mocker.call(&cx, MockerRequest::GetEndpoint).await?
                else {
                    return Err(gdl::Error::node("missing local mocker address"));
                };
                self.inner.start(Some(&address)).await
            })
            .await?
            .check_serving()
    }
}

impl Sink for ManagedSidecar {
    type Req = EngineRequest;
    type Item = EngineReply;

    async fn generate(&self, cx: Cx, request: EngineRequest) -> gdl::Result<Items<EngineReply>> {
        self.inner.generate(cx, request).await
    }
}
