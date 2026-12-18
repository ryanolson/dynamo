// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::BTreeMap,
    sync::{Arc, OnceLock},
};

use dynamo_frontend_protocols::{
    Annotated,
    worker::llm_backend::{BackendOutput, LLMEngineOutput, PreprocessedRequest},
};
use dynamo_pipeline::{
    AsyncEngine, AsyncEngineContextProvider, Context, Error as DynamoError, ManyOut,
    Operator as DynamoOperator, ResponseStream, SingleIn, async_trait,
};
use dynamo_preprocessor::{
    OpenAIPreprocessor,
    backend::{Backend, ExecutionContext},
};
use futures::StreamExt;
use gdl::{Build, Cx, Items, Next, Operator};
use gdl_messages::{ChatChunk, ChatRequest, EngineReply, EngineRequest};

mod fixture;

pub const MODEL: &str = "dynamite";

/// Render and tokenize a chat request, call the engine, and stream OpenAI chat deltas.
#[derive(gdl::Node)]
pub struct Frontend {
    preprocessor: Arc<OpenAIPreprocessor>,
    backend: Arc<Backend>,
}

impl Build for Frontend {
    type Config = BTreeMap<String, String>;
    type Metrics = ();

    async fn build(_: Self::Config, (): ()) -> gdl::Result<Self> {
        let (preprocessor, backend) = fixture::build().map_err(node_error)?;
        Ok(Self {
            preprocessor,
            backend,
        })
    }
}

impl Operator for Frontend {
    type UpReq = ChatRequest;
    type UpItem = ChatChunk;
    type DownReq = EngineRequest;
    type DownItem = EngineReply;

    async fn generate<N: Next<EngineRequest, EngineReply>>(
        &self,
        cx: Cx,
        request: ChatRequest,
        next: N,
    ) -> gdl::Result<Items<ChatChunk>> {
        cx.check()?;
        if request.0.inner.model != MODEL {
            return Err(gdl::Error::node(format!(
                "unknown model `{}`",
                request.0.inner.model
            )));
        }

        let request =
            Context::with_id_and_metadata(request.0, cx.id().to_string(), cx.meta().clone());
        let engine_error = Arc::new(OnceLock::new());
        let engine = Arc::new(EngineHop {
            cx,
            next,
            error: engine_error.clone(),
        });
        let mut replies = DynamoOperator::generate(
            self.preprocessor.as_ref(),
            request,
            Arc::new(Detokenize {
                backend: self.backend.clone(),
                engine,
            }),
        )
        .await
        .map_err(|error| error.downcast::<gdl::Error>().unwrap_or_else(node_error))?;

        Ok(gdl::items(async_stream::try_stream! {
            while let Some(reply) = replies.next().await {
                let data = reply.into_data().map_err(|error| {
                    engine_error.get().cloned().unwrap_or_else(|| node_error(error))
                })?;
                if let Some(chunk) = data {
                    yield ChatChunk(chunk);
                }
            }
        }))
    }
}

struct Detokenize {
    backend: Arc<Backend>,
    engine: ExecutionContext,
}

#[async_trait]
impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<BackendOutput>>, DynamoError>
    for Detokenize
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<BackendOutput>>, DynamoError> {
        DynamoOperator::generate(self.backend.as_ref(), request, self.engine.clone()).await
    }
}

struct EngineHop<N> {
    cx: Cx,
    next: N,
    error: Arc<OnceLock<gdl::Error>>,
}

#[async_trait]
impl<N: Next<EngineRequest, EngineReply>>
    AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, DynamoError>
    for EngineHop<N>
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, DynamoError> {
        let context = request.context();
        let (request, _) = request.into_parts();
        let stream = self
            .next
            .generate(self.cx.clone(), EngineRequest(request))
            .await?;
        let error = self.error.clone();
        let stream = stream.map(move |result| match result {
            Ok(EngineReply(reply)) => Annotated::from_data(reply),
            Err(failure) => {
                // Dynamo's annotated stream carries its own error type. Keep the
                // original GDL error for the caller as the pipeline unwinds.
                let annotated = Annotated::from_error(failure.to_string());
                let _ = error.set(failure);
                annotated
            }
        });
        Ok(ResponseStream::new(Box::pin(stream), context))
    }
}

fn node_error(error: impl std::fmt::Display) -> gdl::Error {
    gdl::Error::node(error.to_string())
}
