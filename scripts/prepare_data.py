#!/usr/bin/env python3
"""Verify or rebuild canonical California Proposition 99 panel binary against pinned manifest.

Primary source:
  https://raw.githubusercontent.com/synth-inference/synthdid/master/data/california_prop99.csv
  - Abadie, Diamond & Hainmueller (2010), JASA 105(490): 493-505
  - Arkhangelsky, Athey, Hirshberg, Imbens & Wager (2021), AER 111(12): 4088-4118

Default mode (`--verify`) is strictly read-only: it verifies on-disk CSV and `.bin`
SHA-256 digests against the pinned committed `data/manifest.json` and fails on any
mismatch (never overwrites expected hashes).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import struct

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CSV_PATH = DATA_DIR / "california_prop99.csv"
BIN_PATH = DATA_DIR / "california_prop99.bin"
MANIFEST_PATH = DATA_DIR / "manifest.json"

SOURCE_URL = (
    "https://raw.githubusercontent.com/synth-inference/synthdid/master/data/california_prop99.csv"
)
MAGIC_IN = 0x5344494453494C31  # "SDIDSIL1"
DEFAULT_B_PLACEBO = 200
DEFAULT_SEED = 202109901
DEFAULT_FLAGS = 3  # bit 0: exact LOO placebos, bit 1: compute SC & DiD


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    return sha256_bytes(path.read_bytes())


def pack_panel_bytes(
    Y_rows: list[list[float]],
    N0: int,
    T0: int,
    B_placebo: int = DEFAULT_B_PLACEBO,
    seed: int = DEFAULT_SEED,
    flags: int = DEFAULT_FLAGS,
) -> bytes:
    N = len(Y_rows)
    T = len(Y_rows[0])
    for row in Y_rows:
        if len(row) != T:
            raise ValueError("Panel must be rectangular")
    header = struct.pack("<QQQQQQQQ", MAGIC_IN, N, T, N0, T0, B_placebo, seed, flags)
    payload = bytearray(header)
    for row in Y_rows:
        payload.extend(struct.pack(f"<{T}d", *row))
    return bytes(payload)


def pack_panel_bin(
    out_path: pathlib.Path,
    Y_rows: list[list[float]],
    N0: int,
    T0: int,
    B_placebo: int = DEFAULT_B_PLACEBO,
    seed: int = DEFAULT_SEED,
    flags: int = DEFAULT_FLAGS,
) -> dict:
    payload = pack_panel_bytes(Y_rows, N0=N0, T0=T0, B_placebo=B_placebo, seed=seed, flags=flags)
    out_path.write_bytes(payload)
    N = len(Y_rows)
    T = len(Y_rows[0])
    return {
        "N": N,
        "T": T,
        "N0": N0,
        "N1": N - N0,
        "T0": T0,
        "T1": T - T0,
        "B_placebo": B_placebo,
        "seed": seed,
        "flags": flags,
        "bytes": len(payload),
        "sha256": sha256_bytes(payload),
    }


def load_prop99_csv(csv_path: pathlib.Path) -> tuple[list[list[float]], int, int, list[str], list[str], list[int], int]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing primary CSV: {csv_path}")

    records: dict[tuple[str, int], tuple[float, int]] = {}
    states_set: set[str] = set()
    years_set: set[int] = set()
    row_count = 0

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            s = row["State"].strip()
            y = int(row["Year"])
            packs = float(row["PacksPerCapita"])
            tr = int(row["treated"])
            states_set.add(s)
            years_set.add(y)
            records[(s, y)] = (packs, tr)
            row_count += 1

    states = sorted(states_set)
    years = sorted(years_set)
    if len(states) != 39:
        raise ValueError(f"Expected 39 states, got {len(states)}")
    if len(years) != 31:
        raise ValueError(f"Expected 31 years, got {len(years)}")
    if row_count != 39 * 31:
        raise ValueError(f"Expected 1209 rows, got {row_count}")

    treated_states = [s for s in states if any(records[(s, y)][1] == 1 for y in years)]
    control_states = [s for s in states if s not in treated_states]
    ordered_states = control_states + treated_states

    N0 = len(control_states)
    T0 = min(idx for idx, y in enumerate(years) if any(records[(s, y)][1] == 1 for s in ordered_states))
    Y_rows = [[records[(s, y)][0] for y in years] for s in ordered_states]
    return Y_rows, N0, T0, treated_states, control_states, years, row_count


def verify_manifest(
    manifest_path: pathlib.Path = MANIFEST_PATH,
    csv_path: pathlib.Path = CSV_PATH,
    bin_path: pathlib.Path = BIN_PATH,
) -> dict:
    """Strictly verify on-disk CSV and binary hashes against the pinned committed manifest.

    Never writes or mutates any file. Raises ValueError on any digest, size, or repack mismatch.
    """
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing pinned manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if not csv_path.exists():
        raise FileNotFoundError(f"Missing primary CSV: {csv_path}")
    actual_csv_sha = sha256_file(csv_path)
    expected_csv_sha = manifest["csv_sha256"]
    if actual_csv_sha != expected_csv_sha:
        raise ValueError(
            f"CSV SHA-256 mismatch: expected pinned {expected_csv_sha}, got {actual_csv_sha}"
        )

    if not bin_path.exists():
        raise FileNotFoundError(f"Missing binary panel: {bin_path}")
    actual_bin_bytes = bin_path.stat().st_size
    expected_bin_bytes = int(manifest["binary_bytes"])
    if actual_bin_bytes != expected_bin_bytes:
        raise ValueError(
            f"Binary size mismatch: expected {expected_bin_bytes} B, got {actual_bin_bytes} B"
        )
    actual_bin_sha = sha256_file(bin_path)
    expected_bin_sha = manifest["binary_sha256"]
    if actual_bin_sha != expected_bin_sha:
        raise ValueError(
            f"Binary SHA-256 mismatch: expected pinned {expected_bin_sha}, got {actual_bin_sha}"
        )

    # Prove in memory that CSV deterministically repacks to the exact pinned binary digest
    Y_rows, N0, T0, _, _, _, row_count = load_prop99_csv(csv_path)
    if row_count != int(manifest["csv_rows"]):
        raise ValueError(f"CSV row count mismatch: expected {manifest['csv_rows']}, got {row_count}")
    inf = manifest["default_inference"]
    repacked = pack_panel_bytes(
        Y_rows,
        N0=N0,
        T0=T0,
        B_placebo=int(inf["B_placebo"]),
        seed=int(inf["seed"]),
        flags=int(inf["flags"]),
    )
    repacked_sha = sha256_bytes(repacked)
    if repacked_sha != expected_bin_sha:
        raise ValueError(
            f"Repacked binary SHA-256 mismatch: expected {expected_bin_sha}, got {repacked_sha}"
        )

    return {
        "csv_sha256": actual_csv_sha,
        "binary_sha256": actual_bin_sha,
        "binary_bytes": actual_bin_bytes,
    }


def rebuild_binary(
    manifest_path: pathlib.Path = MANIFEST_PATH,
    csv_path: pathlib.Path = CSV_PATH,
    bin_path: pathlib.Path = BIN_PATH,
) -> dict:
    """Rebuild binary panel from pinned CSV after verifying CSV SHA-256 against manifest."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_csv_sha = sha256_file(csv_path)
    if actual_csv_sha != manifest["csv_sha256"]:
        raise ValueError(
            f"Refusing to rebuild from modified CSV: expected {manifest['csv_sha256']}, got {actual_csv_sha}"
        )
    Y_rows, N0, T0, _, _, _, _ = load_prop99_csv(csv_path)
    inf = manifest["default_inference"]
    bin_info = pack_panel_bin(
        bin_path,
        Y_rows,
        N0=N0,
        T0=T0,
        B_placebo=int(inf["B_placebo"]),
        seed=int(inf["seed"]),
        flags=int(inf["flags"]),
    )
    if bin_info["sha256"] != manifest["binary_sha256"]:
        raise ValueError(
            f"Rebuilt binary digest {bin_info['sha256']} != pinned {manifest['binary_sha256']}"
        )
    return bin_info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify",
        action="store_true",
        help="Read-only SHA-256 verification against pinned data/manifest.json (default)",
    )
    mode.add_argument(
        "--rebuild",
        action="store_true",
        help="Regenerate data/california_prop99.bin after verifying pinned CSV SHA-256",
    )
    args = parser.parse_args()

    if args.rebuild:
        info = rebuild_binary()
        print(
            f"Rebuilt {BIN_PATH.name} ({info['bytes']} B, sha256={info['sha256'][:16]}...) "
            "matching pinned data/manifest.json"
        )
    else:
        info = verify_manifest()
        print(
            f"VERIFIED pinned manifest: CSV sha256={info['csv_sha256'][:16]}... | "
            f"BIN {info['binary_bytes']} B sha256={info['binary_sha256'][:16]}..."
        )


if __name__ == "__main__":
    main()
