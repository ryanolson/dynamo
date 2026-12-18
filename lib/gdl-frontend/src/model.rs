// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Choose the model a stage serves from its node configuration.

use std::{collections::BTreeMap, path::Path, sync::Arc};

use anyhow::Context as _;
use dynamo_model_card::{
    model_card::ModelDeploymentCard,
    model_type::{ModelInput, ModelType},
};
use dynamo_preprocessor::{OpenAIPreprocessor, backend::Backend};

use crate::{MODEL, fixture};

/// The configuration key that names a Hugging Face model directory.
const MODEL_DIR: &str = "model_dir";

pub(crate) fn preprocessor(
    config: &BTreeMap<String, String>,
) -> gdl::Result<Arc<OpenAIPreprocessor>> {
    with_card(config, |card| {
        let tokenizer = card.tokenizer()?;
        OpenAIPreprocessor::new_with_model_formatter(card, tokenizer, None, None)
    })
}

pub(crate) fn backend(config: &BTreeMap<String, String>) -> gdl::Result<Arc<Backend>> {
    with_card(config, |card| {
        Ok(Backend::from_tokenizer(card.tokenizer()?))
    })
}

/// Build a stage from the model in `model_dir`, or from the fixture when the
/// key is absent. Other keys are left to other readers of the section.
fn with_card<T>(
    config: &BTreeMap<String, String>,
    stage: impl FnOnce(ModelDeploymentCard) -> anyhow::Result<T>,
) -> gdl::Result<T> {
    let built = match config.get(MODEL_DIR) {
        None => fixture::with_card(stage),
        Some(dir) => from_dir(Path::new(dir))
            .and_then(stage)
            .with_context(|| format!("cannot serve the model in {MODEL_DIR} `{dir}`")),
    };
    // `{:#}` keeps each cause in the message, such as the missing file.
    built.map_err(|error| gdl::Error::node(format!("{error:#}")))
}

fn from_dir(dir: &Path) -> anyhow::Result<ModelDeploymentCard> {
    anyhow::ensure!(dir.is_absolute(), "the path must be absolute");
    let mut card = ModelDeploymentCard::load_from_disk(dir, None)?;
    // The loader skips a missing tokenizer or template. Refuse them here, so
    // that no stage starts with a model it cannot tokenize or render.
    anyhow::ensure!(card.model_info.is_some(), "it has no config.json");
    anyhow::ensure!(card.tokenizer.is_some(), "it has no tokenizer.json");
    anyhow::ensure!(
        card.prompt_formatter.is_some(),
        "it has no chat template in tokenizer_config.json"
    );
    card.set_name(MODEL);
    card.model_type = ModelType::Chat;
    card.model_input = ModelInput::Tokens;
    Ok(card)
}
