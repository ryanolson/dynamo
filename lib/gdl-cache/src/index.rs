// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Two persistent indexes. Links target a specific insertion of a parent.
//! Reusing its native hash after eviction cannot revive a stale suffix.

use crate::{Edit, KvBlock, ResidentRow, map::Map};
use gdl::{Error, Result};

/// A verified prefix index for one source. Forking it shares both roots.
#[derive(Clone, Default)]
pub struct ResidentIndex {
    blocks: Map<u64, Entry>,
    // Parent birth precedes child birth. This puts parents before children
    // on replay while allowing identical token hashes under any parent.
    branches: Map<(u64, u64, u64), u64>,
    size: usize,
    serial: u64,
}

impl ResidentIndex {
    /// Stored identities, including detached entries awaiting removal.
    pub fn len(&self) -> usize {
        self.size
    }

    /// True if this view contains no entries, regardless of coverage.
    pub fn is_empty(&self) -> bool {
        self.size == 0
    }

    /// Follow every matching branch. A child of an unobserved parent never
    /// enters the frontier, even if a parent with that hash appears later.
    pub fn matched(&self, tokens: impl IntoIterator<Item = u64>) -> usize {
        let mut parents = vec![ROOT];
        let mut next = vec![];
        let mut depth = 0;
        for token in tokens {
            next.clear();
            for &parent in &parents {
                self.branches
                    .visit((parent, token, 0), (parent, token, u64::MAX), |_, birth| {
                        next.push(birth)
                    });
            }
            if next.is_empty() {
                break;
            }
            std::mem::swap(&mut parents, &mut next);
            depth += 1;
        }
        depth
    }

    /// Check one exact destination block and all links to its root.
    pub fn contains_path_to(&self, expected: KvBlock) -> bool {
        let Some(mut current) = self.blocks.get(expected.block_hash) else {
            return false;
        };
        if current.block != expected {
            return false;
        }
        while let Some(id) = current.block.parent_hash {
            let Some(parent) = self.blocks.get(id) else {
                return false;
            };
            if current.parent != parent.birth || parent.birth >= current.birth {
                return false;
            }
            current = parent;
        }
        current.parent == ROOT
    }

    /// An owned traversal of one snapshot, without a table of keys or a
    /// mutable iterator shared between subscribers.
    pub fn rows(&self) -> impl Iterator<Item = ResidentRow> + use<> {
        let blocks = self.blocks.clone();
        self.branches.entries().map(move |((_, _, id), _)| {
            let entry = blocks.get(id).expect("branch belongs to the same root");
            let detached = entry
                .block
                .parent_hash
                .is_some_and(|key| blocks.get(key).is_none_or(|p| p.birth != entry.parent));
            ResidentRow {
                block: entry.block,
                detached,
            }
        })
    }

    pub(crate) fn retained_bytes(&self) -> usize {
        // Two nodes per row, including their Arc headers and allocator
        // padding. Count shared nodes in full in each retained version.
        size_of::<Self>() + 64 + self.size * 240
    }

    pub(crate) fn edit(&mut self, edit: Edit) -> Result<()> {
        match edit {
            Edit::Remove(id) => self.remove(id),
            Edit::Store(block) => self.store(block, false, false)?,
        }
        Ok(())
    }

    pub(crate) fn add_row(&mut self, row: ResidentRow) -> Result<()> {
        self.store(row.block, row.detached, true)
    }

    fn remove(&mut self, id: u64) {
        if let Some(entry) = self.blocks.remove(id) {
            self.branches.remove(entry.key());
            self.size -= 1;
        }
    }

    fn store(&mut self, block: KvBlock, detached: bool, restoring: bool) -> Result<()> {
        let id = block.block_hash;
        if block.dp_rank != 0
            || block.parent_hash == Some(id)
            || (detached && block.parent_hash.is_none())
        {
            return Err(Error::node("unsupported KV identity"));
        }
        let parent = match block.parent_hash {
            None => ROOT,
            Some(_) if detached => DETACHED,
            Some(key) => match self.blocks.get(key) {
                Some(p) => p.birth,
                None if restoring => return Err(Error::node("missing image parent")),
                None => DETACHED,
            },
        };
        if let Some(previous) = self.blocks.get(id) {
            if restoring {
                return Err(Error::node("duplicate image block"));
            }
            // With no parent present, its retired birth and the detached
            // marker in an image mean the same thing. Keep the child's
            // birth so that its own links survive a repeated store.
            if previous.block == block && (previous.parent == parent || parent == DETACHED) {
                return Ok(());
            }
            self.remove(id);
        }
        if self.size >= MAX_ROWS {
            return Err(Error::node("KV index row limit"));
        }
        let birth = self
            .serial
            .max(DETACHED)
            .checked_add(1)
            .ok_or_else(|| Error::node("KV link number exhausted"))?;
        self.serial = birth;
        let entry = Entry {
            block,
            birth,
            parent,
        };
        self.blocks.insert(id, entry);
        self.branches.insert(entry.key(), birth);
        self.size += 1;
        Ok(())
    }
}

const MAX_ROWS: usize = 262_144;
const ROOT: u64 = 0;
const DETACHED: u64 = 1;

#[derive(Clone, Copy)]
struct Entry {
    block: KvBlock,
    birth: u64,
    parent: u64,
}

impl Entry {
    fn key(self) -> (u64, u64, u64) {
        (self.parent, self.block.tokens_hash, self.block.block_hash)
    }
}
