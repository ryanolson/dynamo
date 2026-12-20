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
    /// This parent was absent or evicted before the image was exported.
    pub detached: bool,
    /// Exactly one physical block. The destination validates the entire image before import.
    pub tokens: Vec<u32>,
}

/// Physical capacity of the Dynamite Mocker and the largest transfer it accepts.
/// The routing index has its own independent bound.
pub const MOCK_CACHE_BLOCKS: usize = 512;

/// The source starts a new attempt for each prepare or leave, even for
/// an unchanged prefix. A delayed response must name that same attempt.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CopyKey {
    pub phase: CopyPhase,
    pub attempt: u64,
}

/// Prepare can warm a peer while serving. Leave verifies the final copy.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum CopyPhase {
    Prepare,
    Leave,
}

impl CopyPhase {
    /// Phase carried in the relay's request metadata.
    pub fn name(self) -> &'static str {
        match self {
            Self::Prepare => "prepare",
            Self::Leave => "leave",
        }
    }
}

/// Private worker control traffic. Only Import crosses the front relay.
#[derive(Clone, Serialize, Deserialize, gdl::Message)]
#[gdl(codec = "msgpack")]
pub enum MockerRequest {
    GetEndpoint,
    Export,
    Import {
        source: String,
        transfer: CopyKey,
        blocks: Vec<ResidentBlock>,
    },
}

#[derive(Clone, Serialize, Deserialize, gdl::Message)]
#[gdl(codec = "msgpack")]
pub enum MockerReply {
    Endpoint(String),
    Exported(Vec<ResidentBlock>),
    /// Covered identities are a subset of the requested image, including
    /// every ancestor. Only an empty result may omit destination evidence.
    Imported {
        transfer: CopyKey,
        observed: Option<gdl_cache::Observation>,
        covered: Vec<u64>,
        sequences: u32,
    },
}
