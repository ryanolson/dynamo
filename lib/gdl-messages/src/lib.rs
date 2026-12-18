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
