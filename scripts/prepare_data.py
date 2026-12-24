#!/usr/bin/env python3
"""Prepare canonical California Proposition 99 panel binary and manifest.

Primary source:
  https://raw.githubusercontent.com/synth-inference/synthdid/master/data/california_prop99.csv
  - Abadie, Diamond & Hainmueller (2010), JASA 105(490): 493-505
  - Arkhangelsky, Athey, Hirshberg, Imbens & Wager (2021), AER 111(12): 4088-4118
"""

from __future__ import annotations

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


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pack_panel_bin(
    out_path: pathlib.Path,
    Y_rows: list[list[float]],
    N0: int,
    T0: int,
    B_placebo: int = DEFAULT_B_PLACEBO,
    seed: int = DEFAULT_SEED,
    flags: int = DEFAULT_FLAGS,
) -> dict:
    N = len(Y_rows)
    T = len(Y_rows[0])
    for row in Y_rows:
        if len(row) != T:
            raise ValueError("Panel must be rectangular")
    header = struct.pack("<QQQQQQQQ", MAGIC_IN, N, T, N0, T0, B_placebo, seed, flags)
    payload = bytearray(header)
    for row in Y_rows:
        payload.extend(struct.pack(f"<{T}d", *row))
    out_path.write_bytes(bytes(payload))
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
        "sha256": sha256_file(out_path),
    }


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Missing primary CSV: {CSV_PATH}")

    records: dict[tuple[str, int], tuple[float, int]] = {}
    states_set: set[str] = set()
    years_set: set[int] = set()
    row_count = 0

    with CSV_PATH.open("r", encoding="utf-8", newline="") as f:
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
    assert len(states) == 39, f"Expected 39 states, got {len(states)}"
    assert len(years) == 31, f"Expected 31 years, got {len(years)}"
    assert row_count == 39 * 31 == 1209, f"Expected 1209 rows, got {row_count}"

    treated_states = [s for s in states if any(records[(s, y)][1] == 1 for y in years)]
    control_states = [s for s in states if s not in treated_states]
    ordered_states = control_states + treated_states

    N0 = len(control_states)
    T0 = min(idx for idx, y in enumerate(years) if any(records[(s, y)][1] == 1 for s in ordered_states))

    Y_rows = [[records[(s, y)][0] for y in years] for s in ordered_states]
    bin_info = pack_panel_bin(BIN_PATH, Y_rows, N0=N0, T0=T0)

    manifest = {
        "dataset": "California Proposition 99 Tobacco Control Program (1970-2000)",
        "source_url": SOURCE_URL,
        "csv_file": "data/california_prop99.csv",
        "csv_sha256": sha256_file(CSV_PATH),
        "csv_rows": row_count,
        "binary_file": "data/california_prop99.bin",
        "binary_sha256": bin_info["sha256"],
        "binary_bytes": bin_info["bytes"],
        "binary_header_format": "64B: <8Q (magic, N, T, N0, T0, B_placebo, seed, flags) + N*T row-major FP64",
        "dimensions": {
            "N": bin_info["N"],
            "T": bin_info["T"],
            "N0": N0,
            "N1": bin_info["N1"],
            "T0": T0,
            "T1": bin_info["T1"],
            "pre_years": [years[0], years[T0 - 1]],
            "post_years": [years[T0], years[-1]],
        },
        "treated_states": treated_states,
        "control_states": control_states,
        "years": years,
        "default_inference": {
            "B_placebo": DEFAULT_B_PLACEBO,
            "seed": DEFAULT_SEED,
            "flags": DEFAULT_FLAGS,
        },
        "published_benchmarks": {
            "aer_2021_tau_sdid": -15.60383,
            "aer_2021_tau_sc": -19.61966,
            "aer_2021_tau_did": -27.34911,
            "outcome_unit": "cigarette packs per capita (annual)",
        },
        "citations": [
            "Abadie, Alberto, Alexis Diamond, and Jens Hainmueller (2010). Synthetic Control Methods for Comparative Case Studies: Estimating the Effect of California's Tobacco Control Program. Journal of the American Statistical Association, 105(490), 493-505.",
            "Arkhangelsky, Dmitry, Susan Athey, David A. Hirshberg, Guido W. Imbens, and Stefan Wager (2021). Synthetic Difference-in-Differences. American Economic Review, 111(12), 4088-4118.",
        ],
    }

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"Prepared {BIN_PATH.name} ({bin_info['bytes']} B, sha256={bin_info['sha256'][:16]}...) "
        f"and {MANIFEST_PATH.name}"
    )


if __name__ == "__main__":
    main()
