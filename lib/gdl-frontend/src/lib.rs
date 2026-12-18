// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo's chat frontend as two GDL operators.
//!
//! `Preprocess` renders and tokenizes a chat request and turns decoded output
//! into OpenAI chat chunks. `Detokenize` calls the engine and decodes its
//! token IDs. A graph can put its own forward nodes on [`TokenRequest`] and
//! backward nodes on [`TokenReply`] between the two.
//!
//! Both nodes serve one model under the name [`MODEL`]. By default it is a
//! small built-in fixture. Set `model_dir` in a node's configuration to a
//! Hugging Face model directory (`config.json`, `tokenizer.json` and
//! `tokenizer_config.json` with its chat template; no weights) to use that
//! model's tokenizer and chat template instead. Give both nodes the same
//! directory. A `model_dir` that does not hold such a model fails the build.

use std::{collections::BTreeMap, sync::Arc};

use dynamo_preprocessor::{OpenAIPreprocessor, backend::Backend};
use gdl::{Build, Cx, Items, Next, Operator};
use gdl_messages::{ChatChunk, ChatRequest, EngineReply, EngineRequest, TokenReply, TokenRequest};

mod fixture;
mod model;
mod stage;

pub const MODEL: &str = "dynamite";

/// Render and tokenize a chat request, and stream OpenAI chat chunks built
/// from the decoded output.
#[derive(gdl::Node)]
pub struct Preprocess {
    preprocessor: Arc<OpenAIPreprocessor>,
}

impl Build for Preprocess {
    type Config = BTreeMap<String, String>;
    type Metrics = ();

    async fn build(config: Self::Config, (): ()) -> gdl::Result<Self> {
        let preprocessor = model::preprocessor(&config)?;
        Ok(Self { preprocessor })
    }
}

impl Operator for Preprocess {
    type UpReq = ChatRequest;
    type UpItem = ChatChunk;
    type DownReq = TokenRequest;
    type DownItem = TokenReply;

    async fn generate<N: Next<TokenRequest, TokenReply>>(
        &self,
        cx: Cx,
        request: ChatRequest,
        next: N,
    ) -> gdl::Result<Items<ChatChunk>> {
        if request.0.inner.model != MODEL {
            return Err(gdl::Error::node(format!(
                "unknown model `{}`",
                request.0.inner.model
            )));
        }
        stage::generate(self.preprocessor.as_ref(), cx, request, next).await
    }
}

/// Call the engine with the tokenized prompt, and decode its token IDs,
/// applying the request's stop conditions.
#[derive(gdl::Node)]
pub struct Detokenize {
    backend: Arc<Backend>,
}

impl Build for Detokenize {
    type Config = BTreeMap<String, String>;
    type Metrics = ();

    async fn build(config: Self::Config, (): ()) -> gdl::Result<Self> {
        let backend = model::backend(&config)?;
        Ok(Self { backend })
    }
}

impl Operator for Detokenize {
    type UpReq = TokenRequest;
    type UpItem = TokenReply;
    type DownReq = EngineRequest;
    type DownItem = EngineReply;

    async fn generate<N: Next<EngineRequest, EngineReply>>(
        &self,
        cx: Cx,
        request: TokenRequest,
        next: N,
    ) -> gdl::Result<Items<TokenReply>> {
        stage::generate(self.backend.as_ref(), cx, request, next).await
    }
}
