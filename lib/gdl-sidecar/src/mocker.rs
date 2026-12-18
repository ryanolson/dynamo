// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use crate::transfer::{Mirror, Observed};
use dynamo_backend_common::transport::DEFAULT_MAX_GRPC_MESSAGE_SIZE;
use dynamo_mocker::common::protocols::MockerConfig;
use dynamo_vllm::proto::{control_server::ControlServer, inference_server::InferenceServer};
use dynamo_vllm_mocker::{MockerServerConfig, VllmMockerService};
use tokio::{net::TcpListener, task::JoinHandle};
use tokio_stream::wrappers::TcpListenerStream;
use tonic_v14::transport;

use crate::{MAX_BLOCKS, MODEL};

pub(super) struct Server {
    pub address: String,
    pub service: VllmMockerService,
    #[cfg(test)]
    pub health: tonic_health_v14::server::HealthReporter,
    task: JoinHandle<()>,
}

impl Server {
    pub async fn start(block_size: u32, mirror: Option<Arc<Mirror>>) -> gdl::Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .map_err(crate::node_error)?;
        let address = format!(
            "http://{}",
            listener.local_addr().map_err(crate::node_error)?
        );
        let mut args = MockerConfig::default();
        args.engine.block_size = block_size as usize;
        args.engine.num_gpu_blocks = MAX_BLOCKS;
        args.engine.kv_cache_bytes_per_token = Some(crate::transfer::KV_BYTES_PER_TOKEN);
        args.engine.enable_prefix_caching = true;
        args.engine.speedup_ratio = 0.0;
        let service = VllmMockerService::new_with_kv_sink(
            MockerServerConfig {
                model: MODEL.into(),
                ..Default::default()
            },
            args,
            |zmq| match mirror {
                Some(mirror) => Arc::new(Observed { mirror, zmq }),
                None => Arc::new(zmq),
            },
        )
        .map_err(crate::node_error)?;
        let (health, health_service) = tonic_health_v14::server::health_reporter();
        health
            .set_serving::<ControlServer<VllmMockerService>>()
            .await;
        health
            .set_serving::<InferenceServer<VllmMockerService>>()
            .await;
        let control = service.clone();
        let task = tokio::spawn(async move {
            let result = transport::Server::builder()
                .add_service(ControlServer::new(service.clone()))
                .add_service(
                    InferenceServer::new(service)
                        .max_decoding_message_size(DEFAULT_MAX_GRPC_MESSAGE_SIZE)
                        .max_encoding_message_size(DEFAULT_MAX_GRPC_MESSAGE_SIZE),
                )
                .add_service(health_service)
                .serve_with_incoming(TcpListenerStream::new(listener))
                .await;
            if let Err(error) = result {
                tracing::error!(%error, "Dynamite mocker gRPC server failed");
            }
        });
        tracing::info!(%address, model = MODEL, blocks = MAX_BLOCKS, block_size, "Dynamite native vLLM mocker listening");
        Ok(Self {
            address,
            #[cfg(test)]
            health,
            task,
            service: control,
        })
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.task.abort();
    }
}
