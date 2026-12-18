// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, fs, sync::Arc};

use dynamo_model_card::{
    model_card::{ModelDeploymentCard, ModelInfoType, PromptFormatterArtifact, TokenizerKind},
    model_type::{ModelInput, ModelType},
};
use dynamo_preprocessor::{OpenAIPreprocessor, backend::Backend};
use serde_json::{Value, json};

use crate::MODEL;

const CHAT_TEMPLATE: &str = "{% for message in messages %}{{ message.role }}: {{ message.content }}\n{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}";
const EOS_ID: u32 = 256;
const VOCAB_SIZE: u32 = 32_000;

pub(crate) fn preprocessor() -> anyhow::Result<Arc<OpenAIPreprocessor>> {
    with_card(|card| {
        let tokenizer = card.tokenizer()?;
        OpenAIPreprocessor::new_with_model_formatter(card, tokenizer, None, None)
    })
}

pub(crate) fn backend() -> anyhow::Result<Arc<Backend>> {
    with_card(|card| Ok(Backend::from_tokenizer(card.tokenizer()?)))
}

/// Write the model fixture to a temporary directory and build a stage from
/// it. The stage loads its state before the directory is removed.
fn with_card<T>(stage: impl FnOnce(ModelDeploymentCard) -> anyhow::Result<T>) -> anyhow::Result<T> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    fs::write(
        path.join("config.json"),
        serde_json::to_vec(&json!({
            "architectures": ["DynamiteForCausalLM"],
            "model_type": MODEL,
            "eos_token_id": EOS_ID,
            "vocab_size": VOCAB_SIZE,
            "max_position_embeddings": 65536,
        }))?,
    )?;
    fs::write(
        path.join("tokenizer_config.json"),
        serde_json::to_vec(&json!({"chat_template": CHAT_TEMPLATE, "eos_token": "<eos>"}))?,
    )?;
    fs::write(
        path.join("tokenizer.json"),
        serde_json::to_vec(&tokenizer())?,
    )?;

    let mut card = ModelDeploymentCard::with_name_only(MODEL);
    card.model_info = Some(ModelInfoType::from_disk(path)?);
    card.tokenizer = TokenizerKind::from_disk(path)?;
    card.prompt_formatter = PromptFormatterArtifact::from_disk(path)?;
    card.model_type = ModelType::Chat;
    card.model_input = ModelInput::Tokens;

    stage(card)
}

fn tokenizer() -> Value {
    // ByteLevel BPE with no merges preserves arbitrary UTF-8 user text.
    let mut next = 256;
    let mut vocab: BTreeMap<String, u32> = (0..=255)
        .map(|byte| {
            let point = match byte {
                33..=126 | 161..=172 | 174..=255 => byte,
                _ => {
                    let point = next;
                    next += 1;
                    point
                }
            };
            (char::from_u32(point).unwrap().to_string(), byte)
        })
        .collect();
    vocab.insert("<eos>".to_string(), EOS_ID);

    // The vLLM mocker emits 1000..32000. Each generated ID decodes to a
    // visible piece with a leading space (Ġ in the ByteLevel alphabet).
    vocab.extend((1_000..VOCAB_SIZE).map(|id| (format!("Ġtoken{id}"), id)));
    json!({
        "version": "1.0",
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
        "decoder": {"type": "ByteLevel", "add_prefix_space": false},
        "added_tokens": [{
            "id": EOS_ID, "content": "<eos>", "special": true,
            "single_word": false, "lstrip": false, "rstrip": false, "normalized": false
        }],
        "model": {"type": "BPE", "vocab": vocab, "merges": []}
    })
}
