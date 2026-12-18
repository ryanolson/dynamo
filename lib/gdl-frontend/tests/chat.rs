// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_frontend_protocols::{
    Annotated,
    openai::{
        ParsingOptions,
        chat_completions::{NvCreateChatCompletionResponse, aggregator::ChatCompletionAggregator},
    },
    worker::{FinishReason, llm_backend::LLMEngineOutput},
};
use futures::{StreamExt, TryStreamExt, stream};
use gdl::{Build, Cx, Items, Next, Operator};
use gdl_frontend::Frontend;
use gdl_messages::{ChatRequest, EngineReply, EngineRequest};
use serde_json::json;

#[derive(Clone)]
struct MockerReplies {
    fail: bool,
}

impl Next<EngineRequest, EngineReply> for MockerReplies {
    async fn generate(&self, _: Cx, request: EngineRequest) -> gdl::Result<Items<EngineReply>> {
        assert_eq!(request.0.model, "dynamite");
        let rendered = b"user: Hello!\nassistant: ";
        let expected: Vec<_> = rendered.iter().copied().map(u32::from).collect();
        assert_eq!(request.0.token_ids.as_slice(), expected);
        assert_eq!(request.0.stop_conditions.max_tokens, Some(2));
        let token = |id, finish_reason| {
            Ok(EngineReply(LLMEngineOutput {
                token_ids: vec![id],
                finish_reason,
                ..Default::default()
            }))
        };
        let start = token(1_000, None);
        let end = if self.fail {
            Err(gdl::Error::routing("mocker lost"))
        } else {
            token(31_999, Some(FinishReason::Length))
        };
        Ok(gdl::items(stream::iter([start, end])))
    }
}

fn chat_request(stream: bool) -> ChatRequest {
    ChatRequest(
        serde_json::from_value(json!({
            "model": "dynamite",
            "stream": stream,
            "max_completion_tokens": 2,
            "messages": [{"role": "user", "content": "Hello!"}]
        }))
        .unwrap(),
    )
}

#[tokio::test]
async fn streams_decoded_mocker_tokens_with_openai_finish() {
    let frontend = Frontend::build(Default::default(), ()).await.unwrap();
    let mut stream = frontend
        .generate(Cx::new(), chat_request(true), MockerReplies { fail: false })
        .await
        .unwrap();

    let first = stream.try_next().await.unwrap().unwrap().0;
    let first = serde_json::to_value(first).unwrap();
    assert_eq!(first["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(first["choices"][0]["delta"]["content"], " token1000");
    assert!(first["choices"][0]["finish_reason"].is_null());

    let rest: Vec<_> = stream.try_collect().await.unwrap();
    let last = serde_json::to_value(&rest.last().unwrap().0).unwrap();
    assert_eq!(last["choices"][0]["delta"]["content"], " token31999");
    assert_eq!(last["choices"][0]["finish_reason"], "length");
}

#[tokio::test]
async fn aggregates_a_nonstream_chat_completion_with_usage() {
    let frontend = Frontend::build(Default::default(), ()).await.unwrap();
    let stream = frontend
        .generate(
            Cx::new(),
            chat_request(false),
            MockerReplies { fail: false },
        )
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
    assert!(response["usage"]["prompt_tokens"].as_u64().unwrap() > 10);
}

#[tokio::test]
async fn forwards_the_engine_stream_error() {
    let frontend = Frontend::build(Default::default(), ()).await.unwrap();
    let mut stream = frontend
        .generate(Cx::new(), chat_request(true), MockerReplies { fail: true })
        .await
        .unwrap();
    assert!(stream.try_next().await.unwrap().is_some());
    let Some(Err(error)) = stream.next().await else {
        panic!("expected the mocker's stream error");
    };
    assert_eq!(error.kind(), gdl::ErrorKind::Routing);
    assert_eq!(error.message(), "mocker lost");
    assert!(stream.next().await.is_none());
}
