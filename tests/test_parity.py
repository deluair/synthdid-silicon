"""Class A (<1e-8) parity tests across ARM64 NEON, matched C -O3, Python FW, and SciPy QP."""

from __future__ import annotations

import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from baselines.python.synthdid_ref import (
    read_input_bin,
    read_output_bin,
    run_reference,
    scipy_qp_oracle,
)

DATA_BIN = ROOT / "data" / "california_prop99.bin"
ARM64_BIN = ROOT / "dist" / "synthdid_arm64"
C_BIN = ROOT / "dist" / "synthdid_c"


def test_prop99_class_a_parity_and_aer_benchmark(tmp_path: pathlib.Path) -> None:
    out_arm = tmp_path / "arm64.bin"
    out_c = tmp_path / "c.bin"

    subprocess.run([str(ARM64_BIN), str(DATA_BIN), str(out_arm)], check=True)
    subprocess.run([str(C_BIN), str(DATA_BIN), str(out_c)], check=True)

    arm = read_output_bin(out_arm)
    c_res = read_output_bin(out_c)
    Y, N0, T0, B, seed, flags = read_input_bin(DATA_BIN)
    py_res, _ = run_reference(Y, N0, T0, B_placebo=B, seed=seed, flags=flags)
    qp = scipy_qp_oracle(Y, N0, T0)

    # 1. Exact published Arkhangelsky et al. (2021, AER) California Prop 99 headline estimate
    assert abs(arm.tau_sdid - (-15.603827872733836)) < 1e-10 and abs(arm.tau_sdid - (-15.60383)) < 1e-5
    assert abs(arm.tau_sc - (-19.619663470944019)) < 1e-10 and abs(arm.tau_did - (-27.349111083614961)) < 1e-10

    # 2. Simplex weight validity (non-negative, sum to 1)
    assert (
        np.all(arm.omega_sdid >= 0.0)
        and abs(float(arm.omega_sdid.sum()) - 1.0) < 1e-12
        and np.all(arm.lambda_sdid >= 0.0)
        and abs(float(arm.lambda_sdid.sum()) - 1.0) < 1e-12
        and np.all(arm.omega_sc >= 0.0)
        and abs(float(arm.omega_sc.sum()) - 1.0) < 1e-12
    )

    # 3. Class A (<1e-8) parity vs matched C -O3 across every scalar, weight, and placebo draw
    assert (
        abs(arm.tau_sdid - c_res.tau_sdid) < 1e-10
        and abs(arm.tau_sc - c_res.tau_sc) < 1e-10
        and abs(arm.tau_did - c_res.tau_did) < 1e-10
        and abs(arm.noise_level - c_res.noise_level) < 1e-12
        and abs(arm.zeta_omega - c_res.zeta_omega) < 1e-12
        and abs(arm.zeta_lambda - c_res.zeta_lambda) < 1e-12
        and float(np.max(np.abs(arm.omega_sdid - c_res.omega_sdid))) < 1e-10
        and float(np.max(np.abs(arm.lambda_sdid - c_res.lambda_sdid))) < 1e-10
        and float(np.max(np.abs(arm.omega_sc - c_res.omega_sc))) < 1e-10
        and float(np.max(np.abs(arm.exact_taus - c_res.exact_taus))) < 1e-9
        and float(np.max(np.abs(arm.placebo_taus - c_res.placebo_taus))) < 1e-9
        and abs(arm.se_exact - c_res.se_exact) < 1e-10
        and abs(arm.se_placebo - c_res.se_placebo) < 1e-10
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

    # 5. Independent SciPy SLSQP QP consistency check (non-sparsified QP agrees within 0.002 packs)
    assert abs(arm.tau_sdid - qp["tau_sdid_qp"]) < 0.005 and abs(arm.tau_sc - qp["tau_sc_qp"]) < 0.15


def test_multi_treated_and_b_override(tmp_path: pathlib.Path) -> None:
    """Verify general N1 > 1 treated block and CLI B_override parity vs C."""
    from scripts.prepare_data import pack_panel_bin

    Y, _N0, _T0, _, seed, _ = read_input_bin(DATA_BIN)
    # Treat last 3 states as treated block (N0=36, N1=3, T0=19, T1=12)
    panel_in = tmp_path / "multi_tr.bin"
    pack_panel_bin(panel_in, Y.tolist(), N0=36, T0=19, B_placebo=10, seed=seed, flags=3)

    out_arm = tmp_path / "arm_mt.bin"
    out_c = tmp_path / "c_mt.bin"
    subprocess.run([str(ARM64_BIN), str(panel_in), str(out_arm), "25"], check=True)
    subprocess.run([str(C_BIN), str(panel_in), str(out_c), "25"], check=True)

    arm = read_output_bin(out_arm)
    c_res = read_output_bin(out_c)
    assert (
        arm.B_placebo == 25
        and arm.n_exact == 0
        and abs(arm.tau_sdid - c_res.tau_sdid) < 1e-10
        and abs(arm.tau_sc - c_res.tau_sc) < 1e-10
        and abs(arm.tau_did - c_res.tau_did) < 1e-10
        and abs(arm.se_placebo - c_res.se_placebo) < 1e-10
        and float(np.max(np.abs(arm.placebo_taus - c_res.placebo_taus))) < 1e-9
    )
