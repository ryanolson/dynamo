// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What this crate links.
//!
//! Two velo sources in one build are two incompatible crates, so this crate
//! must build each velo crate once. gdl's runtime and code generator pin a velo
//! of their own. So this crate may depend on the `gdl` crate, which links no
//! velo, and nothing else from gdl that brings velo.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::Command;

/// Packages this crate must never build, by name, from any source.
const FORBIDDEN: &[&str] = &["gdl-runtime", "gdl-gen"];

/// Whether one line of `cargo tree --prefix none` names a package in
/// `FORBIDDEN`.
fn forbidden(line: &str) -> bool {
    line.split_whitespace()
        .next()
        .is_some_and(|name| FORBIDDEN.contains(&name))
}

/// The builds of velo and of each `velo-*` crate in a `cargo tree --prefix
/// none`, by name. A build is its version and its source. `(*)` marks a
/// package that the tree has printed before, not another build.
fn velo_builds(tree: &str) -> BTreeMap<&str, BTreeSet<&str>> {
    let mut builds = BTreeMap::<_, BTreeSet<_>>::new();
    for line in tree.lines() {
        let line = line.trim_end_matches(" (*)");
        if let Some((name, build)) = line.split_once(' ')
            && (name == "velo" || name.starts_with("velo-"))
        {
            builds.entry(name).or_default().insert(build);
        }
    }
    builds
}

/// The packages `package` builds, one per line, over normal and build edges,
/// on every target and with every feature: a generator enters through
/// `[build-dependencies]`, and a transport may sit behind a `cfg` or an
/// optional dependency. Not `--offline`: a cache filled by a host build lacks
/// the packages only other targets use, and cargo tree must fetch them.
fn tree(package: &str, dir: &Path) -> String {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    let output = Command::new(cargo)
        .args([
            "tree",
            "--package",
            package,
            "--edges",
            "no-dev",
            "--target",
            "all",
            "--all-features",
            "--prefix",
            "none",
            "--locked",
        ])
        .current_dir(dir)
        .output()
        .expect("run cargo tree");
    assert!(
        output.status.success(),
        "cargo tree failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).expect("utf-8")
}

#[test]
fn links_one_velo_and_no_gdl_runtime() {
    let tree = tree("dynamo-gdl-adapters", Path::new(env!("CARGO_MANIFEST_DIR")));
    // An empty or truncated tree would pass the check below.
    assert!(
        tree.lines().any(|line| line.starts_with("gdl v")),
        "cargo tree does not show gdl:\n{tree}"
    );
    let found: Vec<&str> = tree.lines().filter(|line| forbidden(line)).collect();
    assert!(found.is_empty(), "dynamo-gdl-adapters links {found:?}");
    let velo = velo_builds(&tree);
    assert!(velo.contains_key("velo"), "cargo tree does not show velo");
    assert!(
        velo.values().all(|builds| builds.len() == 1),
        "dynamo-gdl-adapters links more than one velo: {velo:?}"
    );
}

/// The fixture reaches a package named `gdl-runtime` only through an optional
/// dependency that no default feature enables.
#[test]
fn tree_sees_optional_dependencies() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/optional-runtime");
    let tree = tree("optional-runtime", &dir);
    assert!(
        tree.lines().any(forbidden),
        "the optional gdl-runtime is not in the tree:\n{tree}"
    );
}

#[test]
fn forbidden_reads_the_package_name() {
    assert!(forbidden(
        "gdl-runtime v0.1.0 (https://github.com/ryanolson/gdl?rev=37864fbb#37864fbb)"
    ));
    assert!(forbidden("gdl-gen v0.1.0"));

    assert!(!forbidden(
        "gdl v0.1.0 (https://github.com/ryanolson/gdl?rev=37864fbb#37864fbb)"
    ));
    assert!(!forbidden(
        "dynamo-runtime v1.7.0 (/src/dynamo/lib/runtime)"
    ));
    assert!(!forbidden(""));
}

#[test]
fn velo_builds_tells_sources_apart() {
    let one = "velo v0.23.0 (https://github.com/ai-dynamo/velo?rev=3ae3bea2#3ae3bea2)\n\
               velo v0.23.0 (https://github.com/ai-dynamo/velo?rev=3ae3bea2#3ae3bea2) (*)\n\
               velocity v1.0.0";
    let builds = velo_builds(one);
    assert_eq!(builds.len(), 1, "{builds:?}");
    assert_eq!(builds["velo"].len(), 1, "{builds:?}");

    // The same version from crates.io and from git, and two versions.
    let sources = format!("{one}\nvelo v0.23.0");
    assert_eq!(velo_builds(&sources)["velo"].len(), 2);
    let versions = "velo-ext v0.5.6\nvelo-ext v0.6.0";
    assert_eq!(velo_builds(versions)["velo-ext"].len(), 2);
}
