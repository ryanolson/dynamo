// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_frontend_protocols::{
    openai::chat_completions::{
        NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse,
    },
    worker::{llm_backend::LLMEngineOutput, preprocessor::PreprocessedRequest},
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

#[derive(Clone, Serialize, Deserialize, gdl::Message)]
#[serde(transparent)]
#[gdl(codec = "msgpack")]
pub struct EngineRequest(pub PreprocessedRequest);

#[derive(Clone, Serialize, Deserialize, gdl::Message)]
#[serde(transparent)]
#[gdl(codec = "msgpack")]
pub struct EngineReply(pub LLMEngineOutput);
