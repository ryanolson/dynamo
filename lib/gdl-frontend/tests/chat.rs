// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The two frontend stages, called as a graph calls them:
//! `Preprocess { [edit =>] Detokenize { engine } }`.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

use dynamo_frontend_protocols::{
    Annotated,
    openai::{
        ParsingOptions,
        chat_completions::{NvCreateChatCompletionResponse, aggregator::ChatCompletionAggregator},
    },
    worker::{
        FinishReason,
        llm_backend::{LLMEngineOutput, PreprocessedRequest},
    },
};
use futures::{StreamExt, TryStreamExt, stream};
use gdl::{Build, Cx, Items, Next, Operator};
use gdl_frontend::{Detokenize, Preprocess};
use gdl_messages::{ChatRequest, EngineReply, EngineRequest, TokenReply, TokenRequest};
use serde_json::json;

const PROMPT: &[u8] = b"user: Hello!\nassistant: ";

/// What the engine does after its first token.
#[derive(Clone, Copy)]
enum End {
    /// Finish on length, reporting usage with this many cached tokens.
    Finish { cached: u32 },
    /// Fail with a routing error.
    Fail,
    /// Never answer again.
    Hang,
}

/// A stand-in for the engine sidecar: two tokens, the second as `End` says.
#[derive(Clone)]
struct Engine {
    end: End,
    seen: Arc<Mutex<Vec<PreprocessedRequest>>>,
    dropped: Arc<AtomicBool>,
}

impl Engine {
    fn new(end: End) -> Self {
        Self {
            end,
            seen: Arc::default(),
            dropped: Arc::default(),
        }
    }

    fn prompt(&self) -> Vec<u32> {
        let seen = self.seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        seen[0].token_ids.to_vec()
    }
}

/// Sets its flag when the engine's stream is dropped.
struct DropFlag(Arc<AtomicBool>);

impl Drop for DropFlag {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

impl Next<EngineRequest, EngineReply> for Engine {
    async fn generate(&self, _: Cx, request: EngineRequest) -> gdl::Result<Items<EngineReply>> {
        assert_eq!(request.0.model, "dynamite");
        assert_eq!(request.0.stop_conditions.max_tokens, Some(2));
        let prompt_tokens = request.0.token_ids.len() as u32;
        self.seen.lock().unwrap().push(request.0);

        let token = |id, finish_reason| LLMEngineOutput {
            token_ids: vec![id],
            finish_reason,
            ..Default::default()
        };
        let start = stream::iter([Ok(EngineReply(token(1_000, None)))]);
        let end = match self.end {
            End::Finish { cached } => {
                let mut last = token(31_999, Some(FinishReason::Length));
                last.completion_usage = Some(
                    serde_json::from_value(json!({
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": 2,
                        "total_tokens": prompt_tokens + 2,
                        "prompt_tokens_details": {"cached_tokens": cached},
                    }))
                    .unwrap(),
                );
                stream::iter([Ok(EngineReply(last))]).boxed()
            }
            End::Fail => stream::iter([Err(gdl::Error::routing("mocker lost"))]).boxed(),
            End::Hang => stream::pending().boxed(),
        };
        let flag = DropFlag(self.dropped.clone());
        Ok(gdl::items(start.chain(end).map(move |item| {
            let _ = &flag;
            item
        })))
    }
}

/// Preprocess's downstream: an optional forward edit on the tokenized
/// prompt, then Detokenize over the engine.
#[derive(Clone)]
struct Below {
    edit: Option<fn(&mut TokenRequest)>,
    detokenize: Arc<Detokenize>,
    engine: Engine,
}

impl Next<TokenRequest, TokenReply> for Below {
    async fn generate(&self, cx: Cx, mut request: TokenRequest) -> gdl::Result<Items<TokenReply>> {
        if let Some(edit) = self.edit {
            edit(&mut request);
        }
        self.detokenize
            .generate(cx, request, self.engine.clone())
            .await
    }
}

async fn chat(
    stream: bool,
    edit: Option<fn(&mut TokenRequest)>,
    engine: &Engine,
) -> gdl::Result<Items<gdl_messages::ChatChunk>> {
    let preprocess = Preprocess::build(Default::default(), ()).await.unwrap();
    let below = Below {
        edit,
        detokenize: Arc::new(Detokenize::build(Default::default(), ()).await.unwrap()),
        engine: engine.clone(),
    };
    let request = ChatRequest(
        serde_json::from_value(json!({
            "model": "dynamite",
            "stream": stream,
            "max_completion_tokens": 2,
            "messages": [{"role": "user", "content": "Hello!"}]
        }))
        .unwrap(),
    );
    preprocess.generate(Cx::new(), request, below).await
}

fn bytes(text: &[u8]) -> Vec<u32> {
    text.iter().copied().map(u32::from).collect()
}

/// A forward node between the stages: rewrite the user's word in the
/// tokenized prompt. The fixture's tokenizer has one token per byte.
fn howdy(request: &mut TokenRequest) {
    let hello = bytes(b"Hello!");
    let tokens = Arc::make_mut(&mut request.0.token_ids);
    let at = tokens
        .windows(hello.len())
        .position(|window| window == hello)
        .expect("the prompt holds the user's message");
    tokens.splice(at..at + hello.len(), bytes(b"Howdy!"));
}

#[tokio::test]
async fn streams_decoded_engine_tokens_with_openai_finish() {
    let engine = Engine::new(End::Finish { cached: 0 });
    let mut stream = chat(true, None, &engine).await.unwrap();

    let first = serde_json::to_value(stream.try_next().await.unwrap().unwrap().0).unwrap();
    assert_eq!(first["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(first["choices"][0]["delta"]["content"], " token1000");
    assert!(first["choices"][0]["finish_reason"].is_null());

    let rest: Vec<_> = stream.try_collect().await.unwrap();
    let last = serde_json::to_value(&rest.last().unwrap().0).unwrap();
    assert_eq!(last["choices"][0]["delta"]["content"], " token31999");
    assert_eq!(last["choices"][0]["finish_reason"], "length");
    assert_eq!(engine.prompt(), bytes(PROMPT));
}

#[tokio::test]
async fn an_edit_between_the_stages_reaches_the_engine() {
    let engine = Engine::new(End::Finish { cached: 0 });
    let chunks: Vec<_> = chat(true, Some(howdy), &engine)
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    assert_eq!(engine.prompt(), bytes(b"user: Howdy!\nassistant: "));
    let text: String = chunks
        .iter()
        .map(|chunk| serde_json::to_value(&chunk.0).unwrap())
        .filter_map(|chunk| {
            chunk["choices"][0]["delta"]["content"]
                .as_str()
                .map(str::to_owned)
        })
        .collect();
    assert_eq!(text, " token1000 token31999");
}

#[tokio::test]
async fn aggregates_a_nonstream_chat_completion_with_engine_usage() {
    let engine = Engine::new(End::Finish { cached: 16 });
    let stream = chat(false, None, &engine)
        .await
        .unwrap()
        .map(|chunk| Annotated::from_data(chunk.unwrap().0));
    let response =
        NvCreateChatCompletionResponse::from_annotated_stream(stream, ParsingOptions::default())
            .await
            .unwrap();
    let response = serde_json::to_value(response).unwrap();
    assert_eq!(response["model"], "dynamite");
    assert_eq!(
        response["choices"][0]["message"]["content"],
        " token1000 token31999"
    );
    assert_eq!(response["choices"][0]["finish_reason"], "length");
    assert_eq!(response["usage"]["completion_tokens"], 2);
    assert_eq!(response["usage"]["prompt_tokens"], PROMPT.len());
    assert_eq!(
        response["usage"]["prompt_tokens_details"]["cached_tokens"],
        16
    );
}

#[tokio::test]
async fn forwards_the_engine_stream_error_through_both_stages() {
    let engine = Engine::new(End::Fail);
    let mut stream = chat(true, None, &engine).await.unwrap();
    assert!(stream.try_next().await.unwrap().is_some());
    let Some(Err(error)) = stream.next().await else {
        panic!("expected the engine's stream error");
    };
    assert_eq!(error.kind(), gdl::ErrorKind::Routing);
    assert_eq!(error.message(), "mocker lost");
    assert!(stream.next().await.is_none());
}

#[tokio::test]
async fn dropping_the_chat_stream_drops_the_engine_stream() {
    let engine = Engine::new(End::Hang);
    let mut stream = chat(true, None, &engine).await.unwrap();
    assert!(stream.try_next().await.unwrap().is_some());
    assert!(!engine.dropped.load(Ordering::SeqCst));
    drop(stream);
    assert!(engine.dropped.load(Ordering::SeqCst));
}

#[tokio::test]
async fn an_unknown_model_is_refused_before_the_engine() {
    let engine = Engine::new(End::Finish { cached: 0 });
    let preprocess = Preprocess::build(Default::default(), ()).await.unwrap();
    let below = Below {
        edit: None,
        detokenize: Arc::new(Detokenize::build(Default::default(), ()).await.unwrap()),
        engine: engine.clone(),
    };
    let request = ChatRequest(
        serde_json::from_value(json!({
            "model": "other",
            "messages": [{"role": "user", "content": "Hello!"}]
        }))
        .unwrap(),
    );
    let Err(error) = preprocess.generate(Cx::new(), request, below).await else {
        panic!("expected the unknown model to be refused");
    };
    assert_eq!(error.kind(), gdl::ErrorKind::Node);
    assert_eq!(error.message(), "unknown model `other`");
    assert!(engine.seen.lock().unwrap().is_empty());
}
