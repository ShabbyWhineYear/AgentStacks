#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

echo "=== [1/4] Rust unit & integration tests (release) ==="
cargo test --release ${CARGO_FLAGS:-}

echo "=== [2/4] Rust release binary build ==="
cargo build --release ${CARGO_FLAGS:-}

echo "=== [3/4] Python exporter self-test + Rust inspect ==="
python3 python/export_t3x.py --self-test
./target/release/t3x inspect /tmp/t3x_python_exporter_selftest.t3x
rm -f /tmp/t3x_python_exporter_selftest.t3x

echo "=== [4/4] Cross-language Python <-> Rust parity & Unix-socket daemon IPC ==="
# Prefer an interpreter with PyTorch + transformers (with PYTHONNOUSERSITE=1 to avoid ~/.local shadowing).
PY_BIN="${T3X_PYTHON:-python3}"
echo "Using Python interpreter: $PY_BIN"
PYTHONNOUSERSITE=1 "$PY_BIN" python/test_parity.py

echo "=== ALL VERIFICATION CHECKS PASSED ==="
