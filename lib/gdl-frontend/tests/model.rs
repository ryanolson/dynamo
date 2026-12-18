// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The stages with a real model directory in `model_dir`.
//!
//! The Qwen3 tests read the model from `GDL_FRONTEND_MODEL_DIR`, a directory
//! with Qwen3-0.6B's `config.json`, `tokenizer.json` and
//! `tokenizer_config.json`, such as its Hugging Face snapshot. They are
//! ignored by default; run them with
//!
//! ```text
//! GDL_FRONTEND_MODEL_DIR=<dir> cargo test -p gdl-frontend --test model -- --ignored
//! ```
//!
//! Set `GDL_FRONTEND_PAYLOAD_DIR` as well to write the long chat payloads
//! there as JSON.

use std::{
    collections::BTreeMap,
    fmt::Write as _,
    path::PathBuf,
    sync::{Arc, Mutex},
};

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
use gdl_frontend::{Detokenize, Preprocess};
use gdl_messages::{ChatChunk, ChatRequest, EngineReply, EngineRequest, TokenReply, TokenRequest};
use serde_json::{Value, json};

/// Qwen3's ` Paris`, and its end of turn.
const PARIS: u32 = 12_095;
const IM_END: u32 = 151_645;

/// What the Qwen3 template puts after the user's message when thinking is
/// off: `<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`.
const NO_THINKING_TAIL: [u32; 9] = [
    IM_END, 198, 151_644, 77_091, 198, 151_667, 271, 151_668, 271,
];

fn config(dir: &str) -> BTreeMap<String, String> {
    BTreeMap::from([("model_dir".to_owned(), dir.to_owned())])
}

async fn refusal(config: BTreeMap<String, String>) -> (gdl::Error, gdl::Error) {
    let Err(preprocess) = Preprocess::build(config.clone(), ()).await else {
        panic!("Preprocess built with {config:?}");
    };
    let Err(detokenize) = Detokenize::build(config.clone(), ()).await else {
        panic!("Detokenize built with {config:?}");
    };
    (preprocess, detokenize)
}

#[tokio::test]
async fn a_model_dir_without_a_model_fails_both_builds() {
    let empty = tempfile::tempdir().unwrap();
    let no_tokenizer = tempfile::tempdir().unwrap();
    std::fs::write(
        no_tokenizer.path().join("config.json"),
        json!({"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
               "eos_token_id": IM_END, "vocab_size": 151_936,
               "max_position_embeddings": 40_960})
        .to_string(),
    )
    .unwrap();
    let missing = empty.path().join("missing");
    let file = no_tokenizer.path().join("config.json");

    let cases = [
        ("", "the path must be absolute"),
        ("models/qwen3", "the path must be absolute"),
        (missing.to_str().unwrap(), "does not exist"),
        (file.to_str().unwrap(), "is not a directory"),
        (empty.path().to_str().unwrap(), "config.json"),
        (
            no_tokenizer.path().to_str().unwrap(),
            "it has no tokenizer.json",
        ),
    ];
    for (dir, cause) in cases {
        let (preprocess, detokenize) = refusal(config(dir)).await;
        for error in [preprocess, detokenize] {
            assert_eq!(error.kind(), gdl::ErrorKind::Node);
            let message = error.message();
            assert!(
                message.starts_with(&format!("cannot serve the model in model_dir `{dir}`: ")),
                "{message}"
            );
            assert!(message.contains(cause), "{message} lacks {cause:?}");
        }
    }
}

/// A stand-in engine that answers ` Paris` and ends its turn, reporting
/// usage with `cached` prompt tokens from its cache.
#[derive(Clone)]
struct Paris {
    cached: u32,
    prompts: Arc<Mutex<Vec<Vec<u32>>>>,
}

impl Paris {
    fn new(cached: u32) -> Self {
        Self {
            cached,
            prompts: Arc::default(),
        }
    }

    fn prompt(&self) -> Vec<u32> {
        let prompts = self.prompts.lock().unwrap();
        assert_eq!(prompts.len(), 1);
        prompts[0].clone()
    }
}

impl Next<EngineRequest, EngineReply> for Paris {
    async fn generate(&self, _: Cx, request: EngineRequest) -> gdl::Result<Items<EngineReply>> {
        assert_eq!(request.0.model, "dynamite");
        let prompt = request.0.token_ids.to_vec();
        let prompt_tokens = prompt.len() as u32;
        self.prompts.lock().unwrap().push(prompt);

        let paris = LLMEngineOutput {
            token_ids: vec![PARIS],
            ..Default::default()
        };
        let mut end = LLMEngineOutput {
            token_ids: vec![IM_END],
            finish_reason: Some(FinishReason::Stop),
            ..Default::default()
        };
        end.completion_usage = Some(
            serde_json::from_value(json!({
                "prompt_tokens": prompt_tokens,
                "completion_tokens": 2,
                "total_tokens": prompt_tokens + 2,
                "prompt_tokens_details": {"cached_tokens": self.cached},
            }))
            .unwrap(),
        );
        Ok(gdl::items(stream::iter([
            Ok(EngineReply(paris)),
            Ok(EngineReply(end)),
        ])))
    }
}

#[derive(Clone)]
struct Below {
    detokenize: Arc<Detokenize>,
    engine: Paris,
}

impl Next<TokenRequest, TokenReply> for Below {
    async fn generate(&self, cx: Cx, request: TokenRequest) -> gdl::Result<Items<TokenReply>> {
        self.detokenize
            .generate(cx, request, self.engine.clone())
            .await
    }
}

fn model_dir() -> String {
    std::env::var("GDL_FRONTEND_MODEL_DIR")
        .expect("set GDL_FRONTEND_MODEL_DIR to a Qwen3-0.6B model directory")
}

async fn chat(payload: &Value, engine: &Paris) -> Items<ChatChunk> {
    let dir = model_dir();
    let preprocess = Preprocess::build(config(&dir), ()).await.unwrap();
    let below = Below {
        detokenize: Arc::new(Detokenize::build(config(&dir), ()).await.unwrap()),
        engine: engine.clone(),
    };
    let request = ChatRequest(serde_json::from_value(payload.clone()).unwrap());
    preprocess
        .generate(Cx::new(), request, below)
        .await
        .unwrap()
}

/// A chat payload whose rendered prompt is `lines` numbered records, `pad`
/// one-token words, and a question. Its records are the same in every
/// payload, so payloads of one size share their whole prompt.
fn payload(lines: usize, pad: usize) -> Value {
    let mut content = String::new();
    for line in 1..=lines {
        writeln!(
            content,
            "Record {line}: the archive keeps this line unchanged so that every request shares a long prefix."
        )
        .unwrap();
    }
    content.push_str(&" ok".repeat(pad));
    content.push_str("\nQuestion: What is the capital of France? Answer with one word.");
    json!({
        "model": "dynamite",
        "max_completion_tokens": 8,
        "chat_template_args": {"enable_thinking": false},
        "messages": [{"role": "user", "content": content}],
    })
}

/// About 4,100 prompt tokens: four full 1,024-token blocks and a few more.
fn payload_4k() -> Value {
    payload(LINES_4K, PAD_4K)
}

/// About 16,390 prompt tokens: sixteen full 1,024-token blocks and a few more.
fn payload_16k() -> Value {
    payload(LINES_16K, PAD_16K)
}

const LINES_4K: usize = 199;
const PAD_4K: usize = 2;
const LINES_16K: usize = 784;
const PAD_16K: usize = 7;

#[tokio::test]
#[ignore = "needs GDL_FRONTEND_MODEL_DIR"]
async fn qwen3_renders_a_chat_and_decodes_the_engines_paris() {
    let engine = Paris::new(4_096);
    let stream = chat(&payload_4k(), &engine)
        .await
        .map(|chunk| Annotated::from_data(chunk.unwrap().0));
    let response =
        NvCreateChatCompletionResponse::from_annotated_stream(stream, ParsingOptions::default())
            .await
            .unwrap();
    let response = serde_json::to_value(response).unwrap();

    let prompt = engine.prompt();
    assert_eq!(&prompt[..3], [151_644, 872, 198], "<|im_start|>user\\n");
    assert_eq!(
        prompt[prompt.len() - NO_THINKING_TAIL.len()..],
        NO_THINKING_TAIL
    );
    assert_eq!(response["model"], "dynamite");
    assert_eq!(response["choices"][0]["message"]["content"], " Paris");
    assert_eq!(response["choices"][0]["finish_reason"], "stop");
    assert_eq!(response["usage"]["prompt_tokens"], prompt.len());
    assert_eq!(response["usage"]["completion_tokens"], 2);
    assert_eq!(
        response["usage"]["prompt_tokens_details"]["cached_tokens"],
        4_096
    );
}

#[tokio::test]
#[ignore = "needs GDL_FRONTEND_MODEL_DIR"]
async fn qwen3_streams_paris_and_a_usage_chunk() {
    let engine = Paris::new(1_024);
    let mut payload = payload_4k();
    payload["stream"] = json!(true);
    payload["stream_options"] = json!({"include_usage": true});
    let chunks: Vec<_> = chat(&payload, &engine).await.try_collect().await.unwrap();
    let chunks: Vec<_> = chunks
        .into_iter()
        .map(|chunk| serde_json::to_value(chunk.0).unwrap())
        .collect();

    let text: String = chunks
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(text, " Paris");
    let finish: Vec<_> = chunks
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["finish_reason"].as_str())
        .collect();
    assert_eq!(finish, ["stop"]);
    let usage = &chunks.last().unwrap()["usage"];
    assert_eq!(usage["prompt_tokens"], engine.prompt().len());
    assert_eq!(usage["completion_tokens"], 2);
    assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], 1_024);
}

#[tokio::test]
#[ignore = "needs GDL_FRONTEND_MODEL_DIR"]
async fn the_long_payloads_render_to_their_token_counts() {
    let out = std::env::var_os("GDL_FRONTEND_PAYLOAD_DIR").map(PathBuf::from);
    for (name, payload, tokens) in [
        ("chat-4100.json", payload_4k(), 4_100),
        ("chat-16390.json", payload_16k(), 16_390),
    ] {
        let engine = Paris::new(0);
        let _: Vec<_> = chat(&payload, &engine).await.try_collect().await.unwrap();
        let prompt = engine.prompt();
        assert_eq!(prompt.len(), tokens, "{name}");

        // Rendering is deterministic: a second render gives the same prompt.
        let again = Paris::new(0);
        let _: Vec<_> = chat(&payload, &again).await.try_collect().await.unwrap();
        assert_eq!(again.prompt(), prompt, "{name}");

        if let Some(out) = &out {
            std::fs::write(out.join(name), serde_json::to_vec_pretty(&payload).unwrap()).unwrap();
        }
    }
}
