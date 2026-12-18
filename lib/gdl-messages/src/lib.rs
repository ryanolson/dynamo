// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_frontend_protocols::{
    openai::chat_completions::{
        NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse,
    },
    worker::{
        llm_backend::{BackendOutput, LLMEngineOutput},
        preprocessor::PreprocessedRequest,
    },
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize, gdl::Message)]
#[serde(transparent)]
#[gdl(codec = "msgpack")]
pub struct ChatRequest(pub NvCreateChatCompletionRequest);

#[derive(Clone, Serialize, Deserialize, gdl::Message)]
#[serde(transparent)]
#[gdl(codec = "msgpack")]
pub struct ChatChunk(pub NvCreateChatCompletionStreamResponse);

/// The tokenized prompt with its sampling and stop settings, between the
/// preprocessor and the detokenizer. Edit the prompt's tokens here: the
/// detokenizer reads its decoding context from the token IDs it receives.
#[derive(Clone, Serialize, Deserialize, gdl::Message)]
#[serde(transparent)]
#[gdl(codec = "msgpack")]
pub struct TokenRequest(pub PreprocessedRequest);

/// One decoded output from the detokenizer: its token IDs, text, finish
/// reason and usage.
#[derive(Clone, Serialize, Deserialize, gdl::Message)]
#[serde(transparent)]
#[gdl(codec = "msgpack")]
pub struct TokenReply(pub BackendOutput);

#[derive(Clone, Serialize, Deserialize, gdl::Message)]
#[serde(transparent)]
#[gdl(codec = "msgpack")]
pub struct EngineRequest(pub PreprocessedRequest);

#[derive(Clone, Serialize, Deserialize, gdl::Message)]
#[serde(transparent)]
#[gdl(codec = "msgpack")]
pub struct EngineReply(pub LLMEngineOutput);

/// A full device block from the CPU engine's native KV publisher.
/// The opaque hash identifies a prefix, so siblings can share one parent.
#[derive(Clone, Serialize, Deserialize, Eq, PartialEq)]
pub struct ResidentBlock {
    pub hash: u64,
    pub parent: Option<u64>,
    /// Exactly one physical block. The destination validates the entire image before import.
    pub tokens: Vec<u32>,
}

/// Private worker control traffic. Only Import crosses the front relay.
#[derive(Clone, Serialize, Deserialize, gdl::Message)]
#[gdl(codec = "msgpack")]
pub enum MockerRequest {
    GetEndpoint,
    Export,
    Import {
        source: String,
        blocks: Vec<ResidentBlock>,
    },
}

#[derive(Clone, Serialize, Deserialize, gdl::Message)]
#[gdl(codec = "msgpack")]
pub enum MockerReply {
    Endpoint(String),
    Exported(Vec<ResidentBlock>),
    /// Unique resident blocks and complete root-to-leaf paths after import.
    Imported {
        blocks: u32,
        sequences: u32,
    },
}
