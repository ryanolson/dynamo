// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{ResidentChange, ResidentIndex, ResidentRow};
use gdl::{Build, Recover, Result};
use gdl_routing::{Frozen, Rebuild, Restore};
use std::sync::Arc;

/// GDL supplies the state for each publisher. Only the current root is
/// captured under the append lock. Each subscriber traverses it independently.
#[derive(gdl::Node)]
pub struct ResidentStore;

impl Build for ResidentStore {
    type Config = ResidentSettings;
    type Metrics = ();
    async fn build(_: ResidentSettings, (): ()) -> Result<Self> {
        Ok(Self)
    }
}

impl gdl::Resource for ResidentStore {}

impl Rebuild<ResidentChange> for ResidentStore {
    type State = Arc<ResidentIndex>;
    type View = ResidentIndex;

    fn apply(&self, prior: &Self::State, change: &ResidentChange) -> Result<Self::State> {
        let mut next = prior.as_ref().clone();
        change.apply(&mut next)?;
        Ok(Arc::new(next))
    }
    fn freeze(&self, state: &Self::State) -> Result<Frozen<Self::View>> {
        Ok(Frozen::new(state.clone(), state.len()))
    }
    fn restore(&self, view: Arc<Self::View>) -> Result<Restore<ResidentRow>> {
        Ok(Box::new(view.rows().map(Ok)))
    }
    fn retained(&self, state: &Self::State) -> usize {
        state.retained()
    }
}

/// The graph selects the provider. GDL owns its memory and recovery limits.
#[derive(serde::Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct ResidentSettings {}
