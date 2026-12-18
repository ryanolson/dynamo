// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Run a Dynamo pipeline operator as one call of a GDL operator.

use std::{
    marker::PhantomData,
    sync::{Arc, OnceLock},
};

use dynamo_frontend_protocols::{
    Annotated,
    openai::chat_completions::{
        NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse,
    },
    worker::llm_backend::{BackendOutput, LLMEngineOutput, PreprocessedRequest},
};
use dynamo_pipeline::{
    AsyncEngine, AsyncEngineContextProvider, Context, Error as DynamoError, ManyOut,
    Operator as DynamoOperator, ResponseStream, SingleIn, async_trait,
};
use futures::StreamExt;
use gdl::{Cx, Items, Next};
use gdl_messages::{ChatChunk, ChatRequest, EngineReply, EngineRequest, TokenReply, TokenRequest};

/// A GDL message and the Dynamo value it wraps.
pub(crate) trait Wraps: Send + 'static {
    type Inner: Send + Sync + 'static;
    fn wrap(inner: Self::Inner) -> Self;
    fn unwrap(self) -> Self::Inner;
}

macro_rules! wraps {
    ($($message:ty => $inner:ty),* $(,)?) => {$(
        impl Wraps for $message {
            type Inner = $inner;
            fn wrap(inner: $inner) -> Self {
                Self(inner)
            }
            fn unwrap(self) -> $inner {
                self.0
            }
        }
    )*};
}

wraps! {
    ChatRequest => NvCreateChatCompletionRequest,
    ChatChunk => NvCreateChatCompletionStreamResponse,
    TokenRequest => PreprocessedRequest,
    TokenReply => BackendOutput,
    EngineRequest => PreprocessedRequest,
    EngineReply => LLMEngineOutput,
}

/// Call `operator` once with `next` as its downstream engine.
///
/// The Dynamo stream carries errors as `Annotated` text. The first GDL error
/// from `next` is kept aside and returned in place of that text, so its kind
/// and message reach the caller unchanged.
pub(crate) async fn generate<Op, Up, UpItem, Down, DownItem, N>(
    operator: &Op,
    cx: Cx,
    request: Up,
    next: N,
) -> gdl::Result<Items<UpItem>>
where
    Op: DynamoOperator<
            SingleIn<Up::Inner>,
            ManyOut<Annotated<UpItem::Inner>>,
            SingleIn<Down::Inner>,
            ManyOut<Annotated<DownItem::Inner>>,
        >,
    Up: Wraps,
    UpItem: Wraps,
    Down: Wraps,
    DownItem: Wraps,
    N: Next<Down, DownItem>,
{
    cx.check()?;
    let request =
        Context::with_id_and_metadata(request.unwrap(), cx.id().to_string(), cx.meta().clone());
    let error = Arc::new(OnceLock::new());
    let downstream = Arc::new(Downstream::<N, Down, DownItem> {
        cx,
        next,
        error: error.clone(),
        types: PhantomData,
    });
    let mut replies = operator
        .generate(request, downstream)
        .await
        .map_err(|failure| failure.downcast::<gdl::Error>().unwrap_or_else(node_error))?;

    Ok(gdl::items(async_stream::try_stream! {
        while let Some(reply) = replies.next().await {
            let data = reply
                .into_data()
                .map_err(|failure| error.get().cloned().unwrap_or_else(|| node_error(failure)))?;
            if let Some(item) = data {
                yield UpItem::wrap(item);
            }
        }
    }))
}

/// A GDL `Next` as the Dynamo engine below an operator, for one call.
struct Downstream<N, Down, DownItem> {
    cx: Cx,
    next: N,
    error: Arc<OnceLock<gdl::Error>>,
    types: PhantomData<fn(Down) -> DownItem>,
}

#[async_trait]
impl<N, Down, DownItem>
    AsyncEngine<SingleIn<Down::Inner>, ManyOut<Annotated<DownItem::Inner>>, DynamoError>
    for Downstream<N, Down, DownItem>
where
    Down: Wraps,
    DownItem: Wraps,
    N: Next<Down, DownItem>,
{
    async fn generate(
        &self,
        request: SingleIn<Down::Inner>,
    ) -> Result<ManyOut<Annotated<DownItem::Inner>>, DynamoError> {
        let context = request.context();
        let (request, _) = request.into_parts();
        let stream = self
            .next
            .generate(self.cx.clone(), Down::wrap(request))
            .await?;
        let error = self.error.clone();
        let stream = stream.map(move |result| match result {
            Ok(item) => Annotated::from_data(item.unwrap()),
            Err(failure) => {
                let annotated = Annotated::from_error(failure.to_string());
                let _ = error.set(failure);
                annotated
            }
        });
        Ok(ResponseStream::new(Box::pin(stream), context))
    }
}

pub(crate) fn node_error(error: impl std::fmt::Display) -> gdl::Error {
    gdl::Error::node(error.to_string())
}
