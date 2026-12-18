// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-worker cache state exchanged between the GDL sidecar and selector.

use serde::{Deserialize, Serialize};

/// Physical KV block sizes supported by the Dynamite workers and selector.
pub const DEFAULT_BLOCK_SIZE: u32 = 16;
pub const LONG_BLOCK_SIZE: u32 = 1024;

pub fn supported_block_size(size: u32) -> bool {
    matches!(size, DEFAULT_BLOCK_SIZE | LONG_BLOCK_SIZE)
}

/// Latest full replacement for a worker's observed cache and request load.
#[derive(Clone, Debug, Deserialize, Eq, gdl::Message, PartialEq, Serialize)]
pub struct KvSnapshot {
    pub model: String,
    pub block_size: u32,
    pub active_requests: u32,
    /// False if the source's full contents are unknown. Only root-linked paths
    /// of observed blocks can match, regardless of completeness.
    pub complete: bool,
    pub blocks: Vec<KvBlock>,
}

/// A resident block as reported by the engine, identified within its DP rank.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct KvBlock {
    pub dp_rank: u32,
    /// Opaque engine hash used to link blocks.
    pub block_hash: u64,
    /// Opaque engine hash of the parent, or None for the first block.
    pub parent_hash: Option<u64>,
    /// Plain-token local hash from `dynamo_kv_hashing::routing::compute_block_hash_for_seq`.
    pub tokens_hash: u64,
}
