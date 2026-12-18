// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! GDL token sink backed by vLLM's native gRPC protocol.

mod cache;
mod mocker;
#[cfg(test)]
mod tests;

use std::num::NonZeroUsize;
use std::sync::{
    Arc,
    atomic::{AtomicU32, Ordering::Relaxed},
};
use std::time::Duration;

use dynamo_backend_common::{GenerateContext, KvEventSource, LLMEngine};
use dynamo_runtime::pipeline::{AsyncEngineContextProvider, Context};
use dynamo_runtime::transports::zmq::sockets::connect_sub_socket_with_monitor;
use dynamo_vllm::{GrpcEndpoint, VllmEngine, VllmEngineOptions};
use futures::StreamExt;
use gdl::{Build, Cx, Items, Sink};
use gdl_cache::KvSnapshot;
use gdl_messages::{EngineReply, EngineRequest};
use gdl_routing::EventPublisher;
use tokio::sync::OnceCell;
use tokio_util::sync::{CancellationToken, DropGuard};

use cache::Cache;

const MODEL: &str = "dynamite";
const BLOCK_SIZE: u32 = 16;
const MAX_BLOCKS: usize = 512;
const STARTUP_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(gdl::Config)]
pub struct SidecarConfig {
    /// Native vLLM gRPC address. Omit it to start the CPU mocker on loopback.
    pub grpc_endpoint: Option<String>,
    #[gdl(resource)]
    pub cache: EventPublisher<KvSnapshot>,
}

/// Streams Dynamo engine outputs and observes the engine's KV cache.
#[derive(gdl::Node)]
pub struct Sidecar {
    endpoint: Option<String>,
    cache: Arc<EventPublisher<KvSnapshot>>,
    active: Arc<AtomicU32>,
    running: OnceCell<Running>,
}

struct Running {
    engine: Arc<VllmEngine>,
    _shutdown: DropGuard,
}

impl Build for Sidecar {
    type Config = SidecarConfig;
    type Metrics = ();

    async fn build(config: SidecarConfig, (): ()) -> gdl::Result<Self> {
        Ok(Self {
            endpoint: config.grpc_endpoint,
            cache: Arc::new(config.cache),
            active: Arc::default(),
            running: OnceCell::new(),
        })
    }

    async fn ready(&self) -> gdl::Result<()> {
        self.running.get_or_try_init(|| self.start()).await?;
        Ok(())
    }
}

impl Sidecar {
    async fn start(&self) -> gdl::Result<Running> {
        let mocker = if self.endpoint.is_none() {
            Some(
                mocker::Server::start(MAX_BLOCKS)
                    .await
                    .map_err(node_error)?,
            )
        } else {
            None
        };
        let address = match &mocker {
            Some(server) => server.address.as_str(),
            None => self
                .endpoint
                .as_deref()
                .expect("external endpoint was configured"),
        };
        let endpoint = GrpcEndpoint::parse(address, "grpc_endpoint").map_err(node_error)?;
        let mut options = VllmEngineOptions::new(endpoint);
        options.transport.connections = NonZeroUsize::MIN;
        options.transport.startup_deadline = STARTUP_TIMEOUT;
        options.transport.connect_attempt_timeout = Duration::from_secs(2);
        let (engine, _) = VllmEngine::connect(options).await.map_err(node_error)?;
        let engine = Arc::new(engine);
        let shutdown = CancellationToken::new();
        let running = Running {
            engine: Arc::clone(&engine),
            _shutdown: shutdown.clone().drop_guard(),
        };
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
        if config.served_model_name.as_deref() != Some(MODEL)
            || llm.kv_cache_block_size != Some(BLOCK_SIZE)
        {
            return Err(gdl::Error::node(format!(
                "expected {MODEL} with {BLOCK_SIZE}-token blocks, got {:?} with block size {:?}",
                config.served_model_name, llm.kv_cache_block_size
            )));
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
        let (socket, monitor) = connect_sub_socket_with_monitor(endpoint, topic)
            .await
            .map_err(node_error)?;
        tracing::info!(model = MODEL, block_size = BLOCK_SIZE, %endpoint, %topic,
            "Dynamite sidecar subscribed to native rank 0 KV events");
        tokio::spawn(cache::observe(
            (socket, monitor),
            engine,
            shutdown,
            Arc::clone(&self.cache),
            Arc::clone(&self.active),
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
        // Multiple attempts can share a GDL request ID. Give each RPC a fresh engine ID.
        let context = Context::new(());
        tracing::trace!(gdl_request_id = %cx.id(), engine_request_id = %context.id(), "Dynamite request");
        let ctx = GenerateContext::with_metadata(context.context(), None, cx.meta().clone());
        let active = ActiveRequest::new(&self.active);
        let mut interrupted = Box::pin(async move {
            tokio::select! {
                _ = cx.stopping() => {}
                _ = async {
                    match cx.deadline() {
                        Some(deadline) => tokio::time::sleep_until(deadline.instant().into()).await,
                        None => std::future::pending().await,
                    }
                } => {}
            }
            cx.check()
        });
        let mut output = tokio::select! {
            biased;
            stop = &mut interrupted => return Err(stop.err().unwrap_or_else(gdl::Error::cancelled)),
            output = running.engine.generate(request.0, ctx) => output.map_err(node_error)?,
        };
        Ok(gdl::items(async_stream::stream! {
            let active = active;
            loop {
                tokio::select! {
                    biased;
                    stop = &mut interrupted => {
                        drop(output);
                        drop(active);
                        if let Err(error) = stop {
                            yield Err(error);
                        }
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
