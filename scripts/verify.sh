#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "=== Gate 1: Pinned SHA-256 data integrity verification (read-only) ==="
python3 scripts/prepare_data.py --verify

echo "=== Gate 2: Raw ARM64+NEON Mach-O build & matched C baselines (strict + NEON SIMD) ==="
PYTHONPATH="$ROOT" python3 silicon/build_synthdid.py
clang -O3 -mcpu=native -Wall -Wextra baselines/c/synthdid_c.c -lm -o dist/synthdid_c
clang -O3 -mcpu=native -Wall -Wextra baselines/c/synthdid_c_simd.c -lm -o dist/synthdid_c_simd

echo "=== Gate 3: Binary hygiene, codesign, nm -u, NEON density & privacy ==="
uv run --with pytest pytest -q tests/test_binary_hygiene.py

echo "=== Gate 4: Class A (<1e-8) parity, KKT-verified QP oracle & input-safety tests ==="
uv run --with numpy --with scipy --with pytest pytest -q tests/test_parity.py

echo "=== Gate 5: Ruff lint check ==="
uvx ruff check silicon scripts baselines tests

echo "=== Gate 6: Local-CI cost guard (zero billable GitHub Actions workflows) ==="
if [ -x "$HOME/dotfiles/bin/gh-actions-cost-guard" ]; then
  "$HOME/dotfiles/bin/gh-actions-cost-guard" "$ROOT"
else
  test ! -d "$ROOT/.github/workflows"
  echo "BILLABLE: none (no .github/workflows)"
fi

echo "ALL 6 VERIFICATION GATES PASSED."
