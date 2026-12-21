// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Routing evidence for a single rank-zero Dynamite worker.
//!
//! Publish load on a state subject and each complete native batch on a
//! managed log. [`ResidentChange`] supplies the fold and snapshot rows. A selector
//! receives [`WorkerLoad`] and a recovered log, then uses [`EvidenceReader`]
//! to join them. These ports must use the same wire contract on every segment.
//!
//! ```text
//! state subject worker_load: WorkerLoad on events {
//!     publish node Sidecar.worker_load;
//!     subscribe selector two_tier.worker_load;
//! }
//! log subject resident: ResidentChange on events {
//!     snapshot row ResidentRow;
//!     publish node Sidecar.resident;
//!     subscribe selector two_tier.resident;
//! }
//! ```
//!
//! A reader gap can be repaired from recent changes or a paged root.
//! A source gap invalidates earlier paths. Credit then starts with new
//! observations linked to a root. Only a trusted baseline or a device
//! clear can establish complete coverage. Both load and evidence expire
//! after two seconds. An event-only engine cannot renew idle evidence.

mod index;
mod map;
mod reader;
pub use index::ResidentIndex;
pub use reader::{
    CLOCK_UNCERTAINTY_MS, EvidenceReader, LoadOnlyReason, VerifiedIndex, WorkerEvidence,
};

use gdl::{ChangeKind, Coverage, Error, Recover, Result, Snapshot, Stamp};

use serde::{Deserialize, Serialize};

/// Physical KV block sizes supported by the Dynamite workers and selector.
pub const DEFAULT_BLOCK_SIZE: u32 = 16;
/// Tokens in one long-history routing group.
pub const LONG_BLOCK_SIZE: u32 = 1024;

/// Whether the mocker and selector agree on this unit.
pub fn supported_block_size(size: u32) -> bool {
    matches!(size, DEFAULT_BLOCK_SIZE | LONG_BLOCK_SIZE)
}

/// Only this model, plain tokens, device group and rank zero are supported.
pub const MODEL: &str = "dynamite";

/// The device event stream and prompt polls have separate identity domains.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SourceKind {
    Device,
    Prompts,
}

impl SourceKind {
    /// Separate the engine event domain from observed prompt polls. The
    /// fixed prefix names Dynamite, rank zero, local device and group zero.
    pub const fn scope(self, block_size: u32) -> u64 {
        let tag = match self {
            Self::Device => 0x44594e01_u64,
            Self::Prompts => 0x44594e02_u64,
        };
        tag << 32 | block_size as u64
    }

    /// Reject unknown domains and unsupported block sizes.
    pub fn from_scope(scope: u64) -> Option<Self> {
        let block_size = scope as u32;
        if supported_block_size(block_size) && scope == Self::Device.scope(block_size) {
            Some(Self::Device)
        } else if scope == Self::Prompts.scope(LONG_BLOCK_SIZE) {
            Some(Self::Prompts)
        } else {
            None
        }
    }
}

/// Request load and the minimum completed cache revision. Repeating this
/// value on a broker beat cannot advance either observation clock.
#[derive(Clone, Debug, Deserialize, Eq, gdl::Message, PartialEq, Serialize)]
#[gdl(codec = "msgpack_array")]
pub struct WorkerLoad {
    pub model: String,
    pub block_size: u32,
    pub active_requests: u32,
    pub observation: u64,
    pub sampled_ms: u64,
    pub healthy: bool,
    pub watermark: Stamp,
    pub evidence: Option<Observation>,
}

/// Captured at the writer or native read, then acknowledged by the sidecar.
/// Re-importing unchanged paths produces a distinct observation at the same cut.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct Observation {
    pub id: u64,
    pub captured_ms: u64,
    pub cursor: Option<u64>,
    pub stamp: Stamp,
}

impl Observation {
    /// Check the destination's receipt against the proof in a fresh routing view.
    /// The front must still verify each covered path in that view.
    pub fn includes(self, receipt: Self) -> bool {
        receipt.id != 0
            && receipt.captured_ms != 0
            && self.captured_ms != 0
            && self.stamp.same_source(receipt.stamp)
            && receipt.stamp.coverage != Coverage::Unknown
            && self.stamp.coverage != Coverage::Unknown
            && (self.stamp.coverage == Coverage::Complete
                || receipt.stamp.coverage == Coverage::Observed)
            && (self == receipt
                || self.id > receipt.id
                    && self.cursor >= receipt.cursor
                    && self.stamp.revision >= receipt.stamp.revision)
    }
}

/// Wall time at capture. Zero withholds evidence on a clock error.
pub fn unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .and_then(|age| age.as_millis().try_into().ok())
        .unwrap_or(0)
}

/// A resident block as reported by the engine, identified within its DP rank.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct KvBlock {
    pub dp_rank: u32,
    /// Opaque engine hash used to link blocks.
    pub block_hash: u64,
    /// Opaque engine hash of the parent, or None for the first block.
    pub parent_hash: Option<u64>,
    /// Plain-token local hash from `dynamo_kv_hashing::routing::compute_block_hash_for_seq`.
    pub tokens_hash: u64,
}

/// One atomic native batch. A clear resets the declared scope before its
/// suffix is applied. An invalidation always carries an empty edit list.
#[derive(Clone, Debug, Deserialize, Eq, gdl::Message, PartialEq, Serialize)]
#[gdl(codec = "msgpack_array")]
pub struct ResidentChange {
    pub stamp: Stamp,
    pub kind: ChangeKind,
    pub edits: Vec<Edit>,
}

/// One operation in a batch, in source order.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum Edit {
    Store(KvBlock),
    Remove(u64),
}

/// A detached suffix is preserved for diagnostics and subsequent removals.
/// It cannot be linked to an unrelated re-creation of the same parent.
#[derive(Clone, Copy, Debug, Deserialize, Eq, gdl::Message, PartialEq, Serialize)]
#[gdl(codec = "msgpack_array")]
pub struct ResidentRow {
    pub block: KvBlock,
    pub detached: bool,
}

impl Recover for ResidentChange {
    type Index = ResidentIndex;
    type Record = ResidentRow;
    type Error = Error;
    fn stamp(&self) -> Stamp {
        self.stamp
    }
    fn kind(&self) -> ChangeKind {
        self.kind
    }
    fn apply(&self, index: &mut ResidentIndex) -> Result<()> {
        Self::verify(index, self.stamp)?;
        match self.kind {
            ChangeKind::Invalidate
                if self.stamp.coverage != Coverage::Observed
                    || self.stamp.revision != 0
                    || !self.edits.is_empty() =>
            {
                return Err(Error::node("invalid KV discontinuity"));
            }
            ChangeKind::Clear if self.stamp.coverage != Coverage::Complete => {
                return Err(Error::node("unverified scope clear"));
            }
            ChangeKind::Clear | ChangeKind::Invalidate => *index = ResidentIndex::default(),
            ChangeKind::Update if self.edits.is_empty() => {
                return Err(Error::node("empty KV update"));
            }
            ChangeKind::Update => {}
        }
        for &edit in &self.edits {
            index.edit(edit)?;
        }
        Ok(())
    }
    fn insert(index: &mut ResidentIndex, row: ResidentRow) -> Result<()> {
        index.add_row(row)
    }
    fn verify(index: &ResidentIndex, stamp: Stamp) -> Result<()> {
        if stamp == Stamp::default() && index.is_empty() {
            return Ok(());
        }
        let source =
            SourceKind::from_scope(stamp.scope).ok_or_else(|| Error::node("unknown KV scope"))?;
        if stamp.attachment == 0
            || stamp.generation == 0
            || stamp.coverage == Coverage::Unknown
            || source == SourceKind::Prompts && stamp.coverage != Coverage::Observed
        {
            return Err(Error::node("invalid KV evidence identity"));
        }
        Ok(())
    }
    fn retained_bytes(index: &ResidentIndex) -> usize {
        index.retained_bytes()
    }
}

impl Snapshot for ResidentChange {
    fn row_count(index: &ResidentIndex) -> usize {
        index.len()
    }

    fn snapshot_rows(index: &ResidentIndex) -> impl Iterator<Item = ResidentRow> + Send + 'static {
        index.rows()
    }
}
