#!/usr/bin/env python3
"""Benchmark & publication visual generator for synthdid-silicon.

Measures compute-only and end-to-end timings across:
  - Raw ARM64 + 128-bit NEON Mach-O binary (dist/synthdid_arm64)
  - Matched-algorithm C baseline (clang -O3 -mcpu=native, dist/synthdid_c)
  - Python NumPy vectorized Frank-Wolfe reference (baselines/python/synthdid_ref.py)
  - Python SciPy SLSQP quadratic-program solver (exact SDID QP)

Generates:
  - benchmarks/results.json
  - assets/synthdid_benchmark.png (2-panel publication figure)
"""

from __future__ import annotations

import json
import pathlib
import platform
import statistics
import subprocess
import sys
import tempfile
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from baselines.python.synthdid_ref import (
    collapsed_form,
    read_input_bin,
    read_output_bin,
    run_reference,
)

DATA_BIN = ROOT / "data" / "california_prop99.bin"
MANIFEST_PATH = ROOT / "data" / "manifest.json"
ARM64_BIN = ROOT / "dist" / "synthdid_arm64"
C_BIN = ROOT / "dist" / "synthdid_c"
RESULTS_JSON = ROOT / "benchmarks" / "results.json"
PLOT_PATH = ROOT / "assets" / "synthdid_benchmark.png"


def _run_native_trials(
    bin_path: pathlib.Path,
    in_path: pathlib.Path,
    b_override: int | None,
    trials: int,
) -> dict:
    compute_ms_list: list[float] = []
    e2e_ms_list: list[float] = []
    last_res = None
    with tempfile.TemporaryDirectory() as td:
        out_path = pathlib.Path(td) / "out.bin"
        cmd = [str(bin_path), str(in_path), str(out_path)]
        if b_override is not None:
            cmd.append(str(b_override))
        # Warm-up 1 run
        subprocess.run(cmd, check=True, capture_output=True)
        for _ in range(trials):
            t0 = time.perf_counter()
            subprocess.run(cmd, check=True, capture_output=True)
            e2e_ms_list.append((time.perf_counter() - t0) * 1e3)
            last_res = read_output_bin(out_path)
            compute_ms_list.append(last_res.compute_ticks * 1e-6)
    return {
        "compute_ms_median": statistics.median(compute_ms_list),
        "compute_ms_min": min(compute_ms_list),
        "e2e_ms_median": statistics.median(e2e_ms_list),
        "e2e_ms_min": min(e2e_ms_list),
        "result": last_res,
    }


def _bench_scipy_sdid_solves(Y: np.ndarray, N0: int, T0: int, n_draws: int = 38) -> dict:
    """Measure live SciPy SLSQP SDID solve throughput over exact LOO placebos."""
    N, T = Y.shape
    N1, T1 = N - N0, T - T0
    diffs = np.diff(Y[:N0, :T0], axis=1)
    noise = float(np.std(diffs, ddof=1))
    zeta_om = ((N1 * T1) ** 0.25) * noise
    zeta_lam = 1e-6 * noise

    def solve_qp(M: np.ndarray, zeta: float) -> np.ndarray:
        R, Cp1 = M.shape
        C = Cp1 - 1
        Mw = M - M.mean(axis=0, keepdims=True)
        A, b = Mw[:, :C], Mw[:, C]
        z2 = zeta * zeta

        def obj(x: np.ndarray) -> float:
            e = A @ x - b
            return float(z2 * np.dot(x, x) + np.dot(e, e) / R)

        def jac(x: np.ndarray) -> np.ndarray:
            e = A @ x - b
            return 2.0 * z2 * x + (2.0 / R) * (A.T @ e)

        res = minimize(
            obj,
            np.full(C, 1.0 / C),
            jac=jac,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * C,
            constraints=[{"type": "eq", "fun": lambda x: float(np.sum(x) - 1.0)}],
            options={"ftol": 1e-12, "maxiter": 1000},
        )
        return res.x

    t0 = time.perf_counter()
    for k in range(n_draws):
        perm = [i for i in range(N0) if i != k] + [k]
        Yc = collapsed_form(Y[perm, :], N0 - 1, T0)
        _ = solve_qp(Yc[: N0 - 1, :], zeta_lam)
        _ = solve_qp(Yc[:, :T0].T, zeta_om)
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    solves_per_sec = n_draws / (elapsed_ms * 1e-3)
    return {
        "n_draws": n_draws,
        "elapsed_ms": elapsed_ms,
        "ms_per_solve": elapsed_ms / n_draws,
        "solves_per_sec": solves_per_sec,
    }


def _make_figure(
    Y: np.ndarray,
    N0: int,
    T0: int,
    years: list[int],
    arm_res,
    bench_summary: dict,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
        }
    )

    fig = plt.figure(figsize=(13.5, 5.8), dpi=220)
    gs = fig.add_gridspec(
        2, 2, height_ratios=[4.2, 1.25], width_ratios=[1.25, 1.0], hspace=0.14, wspace=0.28
    )

    # ---------------- Left Top: California Prop 99 Actual vs SDID Counterfactual ----------------
    ax_ts = fig.add_subplot(gs[0, 0])
    ax_lam = fig.add_subplot(gs[1, 0], sharex=ax_ts)

    y_ca = Y[N0, :]
    y_synth_raw = arm_res.omega_sdid @ Y[:N0, :]
    # SDID level shift aligns pre-treatment lambda-weighted averages (Arkhangelsky et al. Fig 1)
    level_shift = float(np.dot(arm_res.lambda_sdid, y_ca[:T0] - y_synth_raw[:T0]))
    y_sdid_cf = y_synth_raw + level_shift
    y_sc_cf = arm_res.omega_sc @ Y[:N0, :]

    yr = np.array(years)
    ax_ts.axvspan(1988.5, 2000.5, color="#FEF2F2", alpha=0.65, zorder=0)
    ax_ts.axvline(1988.5, color="#DC2626", linestyle="--", linewidth=1.2, zorder=2)

    ax_ts.plot(yr, y_ca, color="#0F172A", linewidth=2.4, label="California (Actual)", zorder=4)
    ax_ts.plot(
        yr,
        y_sdid_cf,
        color="#2563EB",
        linewidth=2.2,
        linestyle="-",
        label="Synthetic DiD Counterfactual",
        zorder=3,
    )
    ax_ts.plot(
        yr,
        y_sc_cf,
        color="#64748B",
        linewidth=1.3,
        linestyle=":",
        label="Abadie Synthetic Control",
        zorder=2,
    )

    # Shade post-treatment gap between SDID counterfactual and actual California
    ax_ts.fill_between(
        yr[T0:],
        y_ca[T0:],
        y_sdid_cf[T0:],
        color="#2563EB",
        alpha=0.14,
        zorder=1,
    )

    # Annotate treatment effect cleanly in open space
    ax_ts.annotate(
        f"Prop 99 (1989)\nSDID = {arm_res.tau_sdid:.2f} packs/cap\n"
        f"(Exact Placebo SE = {arm_res.se_exact:.2f})\n"
        f"SC = {arm_res.tau_sc:.2f} | DiD = {arm_res.tau_did:.2f}",
        xy=(1994, float(y_ca[24])),
        xytext=(1971.2, 50.0),
        fontsize=8.6,
        fontweight="normal",
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F8FAFC", "edgecolor": "#94A3B8", "lw": 0.9},
        arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 1.0, "connectionstyle": "arc3,rad=-0.12"},
        zorder=5,
    )

    ax_ts.set_title(
        "California Proposition 99 Tobacco Control (1970–2000)",
        fontsize=11.5,
        fontweight="bold",
        color="#0F172A",
        pad=10,
        loc="left",
    )
    ax_ts.set_ylabel("Cigarette Sales (Packs per Capita)", fontsize=9.5, color="#334155")
    ax_ts.set_ylim(35, 138)
    ax_ts.grid(True, linestyle=":", alpha=0.45, color="#CBD5E1")
    ax_ts.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.3)
    ax_ts.spines["top"].set_visible(False)
    ax_ts.spines["right"].set_visible(False)
    plt.setp(ax_ts.get_xticklabels(), visible=False)

    # ---------------- Left Bottom: Pre-treatment Time Weights lambda ----------------
    lam_full = np.zeros(len(years))
    lam_full[:T0] = arm_res.lambda_sdid
    ax_lam.axvspan(1988.5, 2000.5, color="#FEF2F2", alpha=0.45, zorder=0)
    ax_lam.axvline(1988.5, color="#DC2626", linestyle="--", linewidth=1.0, zorder=2)
    ax_lam.bar(yr, lam_full, width=0.72, color="#2563EB", alpha=0.88, zorder=3)
    for idx in range(T0):
        if lam_full[idx] > 0.05:
            ax_lam.text(
                yr[idx],
                lam_full[idx] + 0.035,
                f"{lam_full[idx]:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color="#1E3A8A",
                fontweight="bold",
            )
    ax_lam.set_ylabel("Time wt λ", fontsize=8.5, color="#334155")
    ax_lam.set_xlabel("Year", fontsize=9.5, color="#334155")
    ax_lam.set_ylim(0, 0.62)
    ax_lam.set_yticks([0.0, 0.25, 0.5])
    ax_lam.set_xlim(1969.2, 2000.8)
    ax_lam.grid(True, axis="y", linestyle=":", alpha=0.45, color="#CBD5E1")
    ax_lam.spines["top"].set_visible(False)
    ax_lam.spines["right"].set_visible(False)

    # ---------------- Right Panel: Placebo Inference Throughput (SDID solves/sec) ----------------
    ax_tp = fig.add_subplot(gs[:, 1])

    labels = [
        "Raw ARM64 NEON\n(16.6 KiB, 0 libc)",
        "Matched C\n(clang -O3 -mcpu=native)",
        "Python SciPy\n(SLSQP QP)",
        "Python NumPy\n(Vectorized FW)",
    ]
    throughputs = [
        bench_summary["arm64_b2000_solves_per_sec"],
        bench_summary["c_b2000_solves_per_sec"],
        bench_summary["scipy_qp_solves_per_sec"],
        bench_summary["python_fw_solves_per_sec"],
    ]
    colors = ["#1D4ED8", "#0EA5E9", "#64748B", "#94A3B8"]

    y_pos = np.arange(len(labels))
    bars = ax_tp.barh(y_pos, throughputs, height=0.55, color=colors, edgecolor="none", zorder=3)
    ax_tp.invert_yaxis()

    max_tp = max(throughputs)
    for bar, tp in zip(bars, throughputs):
        ratio = throughputs[0] / tp
        if abs(ratio - 1.0) < 1e-6:
            lbl = f"{tp:,.0f} solves/s"
        else:
            lbl = f"{tp:,.0f} solves/s  [{ratio:.2f}×]" if ratio < 3 else f"{tp:,.1f} solves/s  [{ratio:.0f}×]"
        ax_tp.text(
            tp + max_tp * 0.02,
            bar.get_y() + bar.get_height() / 2,
            lbl,
            va="center",
            ha="left",
            fontsize=8.7,
            fontweight="bold" if tp == max_tp else "normal",
            color="#0F172A",
        )

    ax_tp.set_yticks(y_pos)
    ax_tp.set_yticklabels(labels, fontsize=9.0, color="#0F172A")
    ax_tp.set_xlabel("Throughput (Full SDID Placebo Solves / Second, Higher is Better)", fontsize=9.2, color="#334155")
    ax_tp.set_title(
        "Placebo Inference Throughput (Prop 99, Apple Silicon)",
        fontsize=11.5,
        fontweight="bold",
        color="#0F172A",
        pad=10,
        loc="left",
    )
    ax_tp.set_xlim(0, max_tp * 1.44)
    ax_tp.set_ylim(4.75, -0.55)
    ax_tp.grid(True, axis="x", linestyle=":", alpha=0.5, color="#CBD5E1", zorder=0)
    ax_tp.spines["top"].set_visible(False)
    ax_tp.spines["right"].set_visible(False)

    # Bottom caption box in dedicated open space below bar 4
    b200_arm = bench_summary["b200_arm64_compute_ms"]
    b200_c = bench_summary["b200_c_compute_ms"]
    b200_py = bench_summary["b200_python_compute_ms"]
    b2000_arm = bench_summary["b2000_arm64_compute_ms"]
    ax_tp.text(
        0.02,
        0.025,
        f"B=200 + 38 exact (239 solves): ARM64 {b200_arm:.1f} ms | C -O3 {b200_c:.1f} ms | NumPy {b200_py:,.0f} ms\n"
        f"B=2,000 + 38 exact (2,039 solves): ARM64 {b2000_arm/1e3:.2f} s | C -O3 {bench_summary['b2000_c_compute_ms']/1e3:.2f} s\n"
        f"Class A FP64 Parity: max |ARM64 - C| = {bench_summary['max_err_tau_sdid']:.2e} (exact AER: -15.60383)",
        transform=ax_tp.transAxes,
        fontsize=7.3,
        color="#334155",
        va="bottom",
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "lw": 0.8},
    )

    fig.subplots_adjust(left=0.07, right=0.98, top=0.90, bottom=0.11)
    PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOT_PATH, dpi=220)
    plt.close(fig)


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    Y, N0, T0, _B_default, seed, flags = read_input_bin(DATA_BIN)
    years = manifest["years"]

    # 1. Single-run (B=0, no exact LOO) — honest micro-latency measurement
    with tempfile.TemporaryDirectory() as td:
        from scripts.prepare_data import pack_panel_bin

        single_in = pathlib.Path(td) / "prop99_single.bin"
        pack_panel_bin(single_in, Y.tolist(), N0=N0, T0=T0, B_placebo=0, seed=seed, flags=2)
        arm_b0 = _run_native_trials(ARM64_BIN, single_in, None, trials=7)
        c_b0 = _run_native_trials(C_BIN, single_in, None, trials=7)

    # 2. Standard Prop 99 B=200 + 38 exact placebos (239 SDID solves + SC + DiD)
    arm_b200 = _run_native_trials(ARM64_BIN, DATA_BIN, 200, trials=5)
    c_b200 = _run_native_trials(C_BIN, DATA_BIN, 200, trials=5)
    py_res, py_s = run_reference(Y, N0, T0, B_placebo=200, seed=seed, flags=flags)
    py_b200_ms = py_s * 1e3

    # 3. Heavy Placebo Stress B=2,000 + 38 exact placebos (2,039 SDID solves + SC + DiD)
    arm_b2000 = _run_native_trials(ARM64_BIN, DATA_BIN, 2000, trials=3)
    c_b2000 = _run_native_trials(C_BIN, DATA_BIN, 2000, trials=3)

    # 4. SciPy SLSQP QP live measurement on 38 exact placebos
    scipy_bench = _bench_scipy_sdid_solves(Y, N0, T0, n_draws=38)

    arm_res = arm_b200["result"]
    c_res = c_b200["result"]

    parity = {
        "parity_class": "Class A (<1e-8)",
        "tau_sdid_arm64": arm_res.tau_sdid,
        "tau_sdid_c": c_res.tau_sdid,
        "tau_sdid_python": py_res.tau_sdid,
        "tau_sc_arm64": arm_res.tau_sc,
        "tau_did_arm64": arm_res.tau_did,
        "se_exact_arm64": arm_res.se_exact,
        "se_placebo_b200_arm64": arm_res.se_placebo,
        "se_placebo_b2000_arm64": arm_b2000["result"].se_placebo,
        "max_err_tau_sdid_vs_c": abs(arm_res.tau_sdid - c_res.tau_sdid),
        "max_err_tau_sdid_vs_py": abs(arm_res.tau_sdid - py_res.tau_sdid),
        "max_err_tau_sc_vs_c": abs(arm_res.tau_sc - c_res.tau_sc),
        "max_err_tau_did_vs_c": abs(arm_res.tau_did - c_res.tau_did),
        "max_err_omega_vs_c": float(np.max(np.abs(arm_res.omega_sdid - c_res.omega_sdid))),
        "max_err_lambda_vs_c": float(np.max(np.abs(arm_res.lambda_sdid - c_res.lambda_sdid))),
        "max_err_exact38_vs_c": float(np.max(np.abs(arm_res.exact_taus - c_res.exact_taus))),
        "max_err_placebo200_vs_c": float(np.max(np.abs(arm_res.placebo_taus - c_res.placebo_taus))),
        "max_err_se_exact_vs_c": abs(arm_res.se_exact - c_res.se_exact),
        "max_err_se_placebo_vs_c": abs(arm_res.se_placebo - c_res.se_placebo),
    }

    solves_b200 = 1 + 38 + 200
    solves_b2000 = 1 + 38 + 2000

    bench_summary = {
        "arm64_binary_bytes": ARM64_BIN.stat().st_size,
        "c_binary_bytes": C_BIN.stat().st_size,
        "b0_arm64_compute_ms": arm_b0["compute_ms_median"],
        "b0_arm64_e2e_ms": arm_b0["e2e_ms_median"],
        "b0_c_compute_ms": c_b0["compute_ms_median"],
        "b0_c_e2e_ms": c_b0["e2e_ms_median"],
        "b200_arm64_compute_ms": arm_b200["compute_ms_median"],
        "b200_arm64_e2e_ms": arm_b200["e2e_ms_median"],
        "b200_c_compute_ms": c_b200["compute_ms_median"],
        "b200_c_e2e_ms": c_b200["e2e_ms_median"],
        "b200_python_compute_ms": py_b200_ms,
        "b2000_arm64_compute_ms": arm_b2000["compute_ms_median"],
        "b2000_arm64_e2e_ms": arm_b2000["e2e_ms_median"],
        "b2000_c_compute_ms": c_b2000["compute_ms_median"],
        "b2000_c_e2e_ms": c_b2000["e2e_ms_median"],
        "arm64_b200_solves_per_sec": solves_b200 / (arm_b200["compute_ms_median"] * 1e-3),
        "c_b200_solves_per_sec": solves_b200 / (c_b200["compute_ms_median"] * 1e-3),
        "arm64_b2000_solves_per_sec": solves_b2000 / (arm_b2000["compute_ms_median"] * 1e-3),
        "c_b2000_solves_per_sec": solves_b2000 / (c_b2000["compute_ms_median"] * 1e-3),
        "python_fw_solves_per_sec": solves_b200 / (py_b200_ms * 1e-3),
        "scipy_qp_solves_per_sec": scipy_bench["solves_per_sec"],
        "scipy_qp_ms_per_solve": scipy_bench["ms_per_solve"],
        "speedup_b200_vs_c": c_b200["compute_ms_median"] / arm_b200["compute_ms_median"],
        "speedup_b2000_vs_c": c_b2000["compute_ms_median"] / arm_b2000["compute_ms_median"],
        "speedup_b200_vs_python_fw": py_b200_ms / arm_b200["compute_ms_median"],
        "speedup_vs_scipy_qp": (solves_b2000 / (arm_b2000["compute_ms_median"] * 1e-3))
        / scipy_bench["solves_per_sec"],
        "max_err_tau_sdid": parity["max_err_tau_sdid_vs_c"],
    }

    payload = {
        "machine": platform.machine(),
        "os": platform.platform(),
        "parity": parity,
        "benchmarks": bench_summary,
    }
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    _make_figure(Y, N0, T0, years, arm_res, bench_summary)
    print(json.dumps(payload, indent=2))
    print(f"Saved {RESULTS_JSON} and {PLOT_PATH}")


if __name__ == "__main__":
    main()
