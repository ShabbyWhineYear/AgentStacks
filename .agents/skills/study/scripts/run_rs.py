#!/usr/bin/env python3
"""Cargo-backed Rust Script Runner (`run_rs.py`).

Executes any domain Rust script (`wiki/**/scripts/**/*.rs`) via `cargo run --quiet --bin <stem> -- [args...]`
using the unified root `Cargo.toml` workspace (giving full access to external crates like
`serde`, `serde_json`, `hound`, `rustfft`, etc. with incremental compilation).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python3 run_rs.py <path/to/script.rs_or_bin_name> [args...]", file=sys.stderr)
        return 2

    target_arg = sys.argv[1]
    script_stem = Path(target_arg).stem

    repo_root = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from wiki_core import resolve_cargo, rust_subprocess_env

    cargo_cmd = resolve_cargo() or ("cargo.exe" if os.name == "nt" else "cargo")
    env = rust_subprocess_env()

    res = subprocess.run(
        [cargo_cmd, "run", "--quiet", "--bin", script_stem, "--", *sys.argv[2:]],
        cwd=str(repo_root),
        env=env,
    )
    return res.returncode


if __name__ == "__main__":
    sys.exit(main())
