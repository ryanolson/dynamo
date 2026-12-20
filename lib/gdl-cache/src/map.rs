// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Persistent ordered pages. Both mutations and readers fork one pointer.
//! AVL height bounds the number of shared nodes copied on each search path,
//! including sorted engine hashes and long chains of sibling prefixes.

use std::{cmp::Ordering, sync::Arc};

#[derive(Clone)]
pub(crate) struct Map<K, V> {
    root: Option<Arc<Node<K, V>>>,
}

impl<K, V> Default for Map<K, V> {
    fn default() -> Self {
        Self { root: None }
    }
}

impl<K: Copy + Ord, V: Copy> Map<K, V> {
    pub(crate) fn get(&self, key: K) -> Option<V> {
        let mut cursor = self.root.as_ref();
        while let Some(node) = cursor {
            let order = key.cmp(&node.pair.0);
            if order == Ordering::Equal {
                return Some(node.pair.1);
            }
            cursor = node.children[usize::from(order == Ordering::Greater)]
                .root
                .as_ref();
        }
        None
    }

    pub(crate) fn insert(&mut self, key: K, value: V) -> Option<V> {
        let Some(root) = self.root.as_mut() else {
            self.root = Some(Arc::new(Node {
                pair: (key, value),
                height: 1,
                children: Default::default(),
            }));
            return None;
        };
        let node = Arc::make_mut(root);
        let order = key.cmp(&node.pair.0);
        if order == Ordering::Equal {
            return Some(std::mem::replace(&mut node.pair.1, value));
        }
        let replaced = node.children[usize::from(order == Ordering::Greater)].insert(key, value);
        self.balance();
        replaced
    }

    pub(crate) fn remove(&mut self, key: K) -> Option<V> {
        let node = Arc::make_mut(self.root.as_mut()?);
        let order = key.cmp(&node.pair.0);
        let removed = if order == Ordering::Equal {
            let value = node.pair.1;
            if node.children[0].root.is_none() || node.children[1].root.is_none() {
                self.root = node.children[0]
                    .root
                    .take()
                    .or_else(|| node.children[1].root.take());
                return Some(value);
            }
            node.pair = node.children[0].pop_last();
            value
        } else {
            node.children[usize::from(order == Ordering::Greater)].remove(key)?
        };
        self.balance();
        Some(removed)
    }

    fn pop_last(&mut self) -> (K, V) {
        let node = Arc::make_mut(self.root.as_mut().expect("nonempty predecessor"));
        if node.children[1].root.is_none() {
            let pair = node.pair;
            self.root = node.children[0].root.take();
            return pair;
        }
        let pair = node.children[1].pop_last();
        self.balance();
        pair
    }

    fn height(&self) -> u8 {
        self.root.as_ref().map_or(0, |node| node.height)
    }

    // Called only after an in-place edit of a nonempty subtree. A
    // height difference of two proves the heavy child exists. The
    // inner rotation likewise requires a positive inner height.
    fn balance(&mut self) {
        let root = Arc::make_mut(self.root.as_mut().expect("nonempty edit"));
        let [left, right] = root.heights();
        if left.abs_diff(right) <= 1 {
            root.height = left.max(right) + 1;
            return;
        }
        let side = usize::from(right > left);
        let child = &mut root.children[side];
        let heights = child.root.as_ref().expect("heavy child").heights();
        // Bend the inner grandchild outwards before promoting the heavy side.
        if heights[1 - side] > heights[side] {
            child.promote(1 - side);
        }
        self.promote(side);
    }

    fn promote(&mut self, side: usize) {
        let mut prior = self.root.take().expect("parent");
        let lower = Arc::make_mut(&mut prior);
        let mut next = lower.children[side].root.take().expect("heavy child");
        let upper = Arc::make_mut(&mut next);
        lower.children[side].root = upper.children[1 - side].root.take();
        lower.resize();
        upper.children[1 - side].root = Some(prior);
        upper.resize();
        self.root = Some(next);
    }

    /// Seek an inclusive slice of the secondary index without materializing it.
    pub(crate) fn visit(&self, lo: K, hi: K, mut emit: impl FnMut(K, V)) {
        self.range(lo, hi, &mut emit);
    }

    fn range(&self, lo: K, hi: K, emit: &mut impl FnMut(K, V)) {
        let Some(node) = self.root.as_ref() else {
            return;
        };
        let (key, value) = node.pair;
        if lo < key {
            node.children[0].range(lo, hi, emit);
        }
        if (lo..=hi).contains(&key) {
            emit(key, value);
        }
        if hi > key {
            node.children[1].range(lo, hi, emit);
        }
    }

    /// Each snapshot cursor owns only its current spine.
    pub(crate) fn entries(&self) -> impl Iterator<Item = (K, V)> + use<K, V> {
        let mut next = self.root.clone();
        let mut stack = Vec::with_capacity(self.height() as usize);
        std::iter::from_fn(move || {
            while let Some(node) = next.take() {
                next = node.children[0].root.clone();
                stack.push(node);
            }
            let node = stack.pop()?;
            next = node.children[1].root.clone();
            Some(node.pair)
        })
    }
}

#[derive(Clone)]
struct Node<K, V> {
    pair: (K, V),
    children: [Map<K, V>; 2],
    height: u8,
}

impl<K: Copy + Ord, V: Copy> Node<K, V> {
    fn heights(&self) -> [u8; 2] {
        [self.children[0].height(), self.children[1].height()]
    }

    fn resize(&mut self) {
        let [left, right] = self.heights();
        self.height = left.max(right) + 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn validate(map: &Map<u32, u32>) -> u8 {
        let Some(node) = map.root.as_ref() else {
            return 0;
        };
        let left = validate(&node.children[0]);
        let right = validate(&node.children[1]);
        assert!(left.abs_diff(right) <= 1, "unbalanced near {}", node.pair.0);
        assert_eq!(node.height, 1 + left.max(right));
        node.height
    }

    #[test]
    fn sorted_and_mixed_edits_preserve_frozen_cursors_and_bounded_paths() {
        let mut tree = Map::default();
        let mut reference = BTreeMap::new();
        for i in 0..8192 {
            assert_eq!(tree.insert(i, i + 9), reference.insert(i, i + 9));
        }
        assert!(validate(&tree) <= 18);
        let frozen = tree.clone();
        let mut cursor = frozen.entries();
        assert_eq!(cursor.next(), Some((0, 9)));
        let mut x = 42u32;
        for i in 0..65_536 {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let k = x >> 19;
            if x & 1 == 0 {
                assert_eq!(tree.insert(k, x), reference.insert(k, x));
            } else {
                assert_eq!(tree.remove(k), reference.remove(&k));
            }
            assert_eq!(tree.get(k), reference.get(&k).copied());
            if i % 1024 == 0 {
                validate(&tree);
                let mut rows = vec![];
                tree.visit(k, k + 32, |key, value| rows.push((key, value)));
                assert!(
                    rows.into_iter()
                        .eq(reference.range(k..=k + 32).map(|(&k, &v)| (k, v)))
                );
            }
        }
        assert!(tree.entries().eq(reference.clone()));
        assert!(cursor.eq((1..8192).map(|n| (n, n + 9))));
        for (k, v) in reference {
            assert_eq!(tree.remove(k), Some(v));
        }
        assert!(tree.root.is_none());
        assert_eq!(frozen.get(8191), Some(8200));
    }
}
