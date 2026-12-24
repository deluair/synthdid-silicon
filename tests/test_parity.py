"""Class A (<1e-8) parity, KKT-verified QP oracle, manifest tamper & input-safety tests."""

from __future__ import annotations

import math
import pathlib
import shutil
import struct
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from baselines.python.synthdid_ref import (
    MAGIC_IN,
    read_input_bin,
    read_output_bin,
    run_reference,
    scipy_qp_oracle,
)
from scripts.prepare_data import (
    CSV_PATH,
    MANIFEST_PATH,
    pack_panel_bin,
    verify_manifest,
)

DATA_BIN = ROOT / "data" / "california_prop99.bin"
ARM64_BIN = ROOT / "dist" / "synthdid_arm64"
C_BIN = ROOT / "dist" / "synthdid_c"
C_SIMD_BIN = ROOT / "dist" / "synthdid_c_simd"
NATIVE_BINS = [ARM64_BIN, C_BIN, C_SIMD_BIN]


def test_prop99_class_a_parity_and_aer_benchmark(tmp_path: pathlib.Path) -> None:
    out_arm = tmp_path / "arm64.bin"
    out_c = tmp_path / "c.bin"
    out_csimd = tmp_path / "c_simd.bin"

    subprocess.run([str(ARM64_BIN), str(DATA_BIN), str(out_arm)], check=True)
    subprocess.run([str(C_BIN), str(DATA_BIN), str(out_c)], check=True)
    subprocess.run([str(C_SIMD_BIN), str(DATA_BIN), str(out_csimd)], check=True)

    arm = read_output_bin(out_arm)
    c_res = read_output_bin(out_c)
    csimd_res = read_output_bin(out_csimd)
    Y, N0, T0, B, seed, flags = read_input_bin(DATA_BIN)
    py_res, _ = run_reference(Y, N0, T0, B_placebo=B, seed=seed, flags=flags)
    qp = scipy_qp_oracle(Y, N0, T0)

    # 1. Published AER (2021) Table 1 rounded values (-15.6, -19.6, -27.3) and
    #    full-precision synthdid Algorithm 1 replication on pinned Prop 99 CSV
    assert round(arm.tau_sdid, 1) == -15.6
    assert round(arm.tau_sc, 1) == -19.6
    assert round(arm.tau_did, 1) == -27.3
    assert abs(arm.tau_sdid - (-15.60382787273382)) < 1e-10
    assert abs(arm.tau_sc - (-19.61966347094400)) < 1e-10
    assert abs(arm.tau_did - (-27.34911108361489)) < 1e-10

    # 2. Simplex weight validity (non-negative, sum to 1)
    assert (
        np.all(arm.omega_sdid >= 0.0)
        and abs(float(arm.omega_sdid.sum()) - 1.0) < 1e-12
        and np.all(arm.lambda_sdid >= 0.0)
        and abs(float(arm.lambda_sdid.sum()) - 1.0) < 1e-12
        and np.all(arm.omega_sc >= 0.0)
        and abs(float(arm.omega_sc.sum()) - 1.0) < 1e-12
    )

    # 3. Class A (<1e-8) parity vs both strict C -O3 and NEON-SIMD C across all outputs
    for other in (c_res, csimd_res):
        assert (
            abs(arm.tau_sdid - other.tau_sdid) < 1e-10
            and abs(arm.tau_sc - other.tau_sc) < 1e-10
            and abs(arm.tau_did - other.tau_did) < 1e-10
            and abs(arm.noise_level - other.noise_level) < 1e-12
            and abs(arm.zeta_omega - other.zeta_omega) < 1e-12
            and abs(arm.zeta_lambda - other.zeta_lambda) < 1e-12
            and float(np.max(np.abs(arm.omega_sdid - other.omega_sdid))) < 1e-10
            and float(np.max(np.abs(arm.lambda_sdid - other.lambda_sdid))) < 1e-10
            and float(np.max(np.abs(arm.omega_sc - other.omega_sc))) < 1e-10
            and float(np.max(np.abs(arm.exact_taus - other.exact_taus))) < 1e-9
            and float(np.max(np.abs(arm.placebo_taus - other.placebo_taus))) < 1e-9
            and abs(arm.se_exact - other.se_exact) < 1e-10
            and abs(arm.se_placebo - other.se_placebo) < 1e-10
        )

    # 4. Class A (<1e-8) parity vs independent Python NumPy reference
    assert (
        abs(arm.tau_sdid - py_res.tau_sdid) < 1e-10
        and abs(arm.tau_sc - py_res.tau_sc) < 1e-10
        and abs(arm.tau_did - py_res.tau_did) < 1e-10
        and abs(arm.se_exact - py_res.se_exact) < 1e-10
        and abs(arm.se_placebo - py_res.se_placebo) < 1e-10
        and float(np.max(np.abs(arm.exact_taus - py_res.exact_taus))) < 1e-9
        and float(np.max(np.abs(arm.placebo_taus - py_res.placebo_taus))) < 1e-9
    )

    # 5. Independent KKT-certified SciPy SLSQP + active-set QP oracle (100% convergence!)
    #    Unsparsified exact QP differs from AER sparsified FW by 0.00157 packs (SDID) and
    #    0.1060 packs (unregularized SC tail where FW stops at max_iter=10,000 / min_dec_sq).
    assert qp["all_converged"] is True
    assert qp["n_failed"] == 0
    assert float(qp["max_kkt_gap"]) < 1e-10
    assert abs(arm.tau_sdid - float(qp["tau_sdid_qp"])) < 0.002
    assert abs(arm.tau_sc - float(qp["tau_sc_qp"])) < 0.12


def test_multi_treated_and_b_override(tmp_path: pathlib.Path) -> None:
    """Verify general N1 > 1 treated block and CLI B_override parity across native binaries."""
    Y, _N0, _T0, _, seed, _ = read_input_bin(DATA_BIN)
    panel_in = tmp_path / "multi_tr.bin"
    pack_panel_bin(panel_in, Y.tolist(), N0=36, T0=19, B_placebo=10, seed=seed, flags=3)

    out_arm = tmp_path / "arm_mt.bin"
    out_c = tmp_path / "c_mt.bin"
    out_csimd = tmp_path / "csimd_mt.bin"
    subprocess.run([str(ARM64_BIN), str(panel_in), str(out_arm), "25"], check=True)
    subprocess.run([str(C_BIN), str(panel_in), str(out_c), "25"], check=True)
    subprocess.run([str(C_SIMD_BIN), str(panel_in), str(out_csimd), "25"], check=True)

    arm = read_output_bin(out_arm)
    for other in (read_output_bin(out_c), read_output_bin(out_csimd)):
        assert (
            arm.B_placebo == 25
            and arm.n_exact == 0
            and abs(arm.tau_sdid - other.tau_sdid) < 1e-10
            and abs(arm.tau_sc - other.tau_sc) < 1e-10
            and abs(arm.tau_did - other.tau_did) < 1e-10
            and abs(arm.se_placebo - other.se_placebo) < 1e-10
            and float(np.max(np.abs(arm.placebo_taus - other.placebo_taus))) < 1e-9
        )


@pytest.mark.parametrize("bin_path", NATIVE_BINS, ids=["arm64", "c_strict", "c_simd"])
def test_malformed_inputs_and_overflow_b_exit_cleanly(
    bin_path: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """Malformed headers, truncated payloads, huge/overflow B, and NaN/Inf must exit cleanly (never SIGSEGV)."""
    out_path = tmp_path / "out.bin"

    # 1. Huge / 64-bit overflow / invalid B_override CLI arguments
    for bad_b in ["2305843009213693952", "99999999999999999999", "10000001", "-5", "12abc", ""]:
        proc = subprocess.run(
            [str(bin_path), str(DATA_BIN), str(out_path), bad_b],
            capture_output=True,
            timeout=10,
            check=False,
        )
        assert proc.returncode == 2, f"{bin_path.name} B={bad_b!r}: expected rc=2, got {proc.returncode}"

    # 2. Truncated file (< 64B header)
    tiny = tmp_path / "tiny.bin"
    tiny.write_bytes(b"SDIDSIL1" + b"\x00" * 16)
    proc = subprocess.run([str(bin_path), str(tiny), str(out_path)], capture_output=True, timeout=10, check=False)
    assert proc.returncode == 2

    # 3. Valid 64B header claiming 39x31 panel but truncated payload (missing bytes)
    trunc = tmp_path / "trunc.bin"
    trunc.write_bytes(DATA_BIN.read_bytes()[:500])
    proc = subprocess.run([str(bin_path), str(trunc), str(out_path)], capture_output=True, timeout=10, check=False)
    assert proc.returncode == 2

    # 4. Bad magic
    bad_magic = tmp_path / "bad_magic.bin"
    raw = bytearray(DATA_BIN.read_bytes())
    raw[0] ^= 0xFF
    bad_magic.write_bytes(bytes(raw))
    proc = subprocess.run([str(bin_path), str(bad_magic), str(out_path)], capture_output=True, timeout=10, check=False)
    assert proc.returncode == 2

    # 5. Invalid dimension relationships & 64-bit overflow dimensions in header
    bad_headers = [
        (2, 5, 1, 3, 0),            # N < 3
        (5, 2, 3, 1, 0),            # T < 3
        (5, 5, 0, 3, 0),            # N0 == 0
        (5, 5, 5, 3, 0),            # N0 == N
        (5, 5, 3, 1, 0),            # T0 < 2
        (5, 5, 3, 5, 0),            # T0 == T
        (3, 3, 1, 2, 0),            # N0 * (T0 - 1) == 1 (< 2 -> variance div-by-zero)
        (10**9, 10**9, 10**8, 10**8, 0),  # N * T overflow trap
        (4, 4, 2, 2, 10_000_001),   # B_placebo > MAX_B_PLACEBO in header
    ]
    for idx, (N, T, N0, T0, B_hdr) in enumerate(bad_headers):
        f = tmp_path / f"bad_hdr_{idx}.bin"
        hdr = struct.pack("<8Q", MAGIC_IN, N, T, N0, T0, B_hdr, 123, 3)
        f.write_bytes(hdr + struct.pack("<25d", *([1.0] * 25)))
        proc = subprocess.run([str(bin_path), str(f), str(out_path)], capture_output=True, timeout=10, check=False)
        assert proc.returncode == 2, f"{bin_path.name} bad_hdr_{idx}: expected rc=2, got {proc.returncode}"

    # 6. Non-finite NaN / +Inf / -Inf values in Y must exit cleanly with code 6
    Y, N0, T0, _, seed, flags = read_input_bin(DATA_BIN)
    for tag, bad_val in [("nan", math.nan), ("pinf", math.inf), ("ninf", -math.inf)]:
        Y_bad = Y.copy()
        Y_bad[5, 7] = bad_val
        f_nf = tmp_path / f"nonfinite_{tag}.bin"
        pack_panel_bin(f_nf, Y_bad.tolist(), N0=N0, T0=T0, B_placebo=0, seed=seed, flags=flags)
        proc = subprocess.run([str(bin_path), str(f_nf), str(out_path)], capture_output=True, timeout=10, check=False)
        assert proc.returncode == 6, f"{bin_path.name} {tag}: expected rc=6, got {proc.returncode}"


def test_pinned_manifest_detects_tampering(tmp_path: pathlib.Path) -> None:
    """Gate 1 verify_manifest must fail on tampered CSV or binary and never overwrite hashes."""
    csv_copy = tmp_path / "california_prop99.csv"
    bin_copy = tmp_path / "california_prop99.bin"
    man_copy = tmp_path / "manifest.json"
    shutil.copy2(CSV_PATH, csv_copy)
    shutil.copy2(DATA_BIN, bin_copy)
    shutil.copy2(MANIFEST_PATH, man_copy)

    # Clean copy passes
    info = verify_manifest(manifest_path=man_copy, csv_path=csv_copy, bin_path=bin_copy)
    assert info["binary_bytes"] == 9736

    # Tampered CSV fails
    csv_copy.write_bytes(csv_copy.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="CSV SHA-256 mismatch"):
        verify_manifest(manifest_path=man_copy, csv_path=csv_copy, bin_path=bin_copy)

    # Restore CSV, tamper binary -> fails
    shutil.copy2(CSV_PATH, csv_copy)
    b = bytearray(bin_copy.read_bytes())
    b[-1] ^= 0x01
    bin_copy.write_bytes(bytes(b))
    with pytest.raises(ValueError, match="Binary SHA-256 mismatch"):
        verify_manifest(manifest_path=man_copy, csv_path=csv_copy, bin_path=bin_copy)
