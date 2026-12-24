#!/usr/bin/env python3
"""Benchmark & publication visual generator for synthdid-silicon.

Measures compute-only (EL0 hardware counter CNTVCT_EL0 / CNTFRQ_EL0) and end-to-end
timings with interleaved multi-trial execution across matched workloads:
  - Raw ARM64 + 128-bit NEON Mach-O binary (dist/synthdid_arm64)
  - Vectorized C with explicit quad-column 8-accumulator NEON intrinsics (dist/synthdid_c_simd)
  - Reassociated C baseline (clang -O3 -mcpu=native -fassociative-math -fno-trapping-math)
  - Strict IEEE-754 C baseline (clang -O3 -mcpu=native, dist/synthdid_c)
  - Matched Python NumPy vectorized Frank-Wolfe reference (baselines/python/synthdid_ref.py)
  - Independent KKT-verified SciPy SLSQP + active-set QP oracle (non-FW verification only)

Generates:
  - benchmarks/results.json
  - assets/synthdid_benchmark.png (2-panel publication figure)
"""

from __future__ import annotations

import datetime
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

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from baselines.python.synthdid_ref import (
    collapsed_form,
    read_input_bin,
    read_output_bin,
    run_reference,
    scipy_qp_oracle,
    solve_simplex_qp_kkt,
)
from scripts.prepare_data import pack_panel_bin

DATA_BIN = ROOT / "data" / "california_prop99.bin"
MANIFEST_PATH = ROOT / "data" / "manifest.json"
ARM64_BIN = ROOT / "dist" / "synthdid_arm64"
C_STRICT_BIN = ROOT / "dist" / "synthdid_c"
C_SIMD_BIN = ROOT / "dist" / "synthdid_c_simd"
C_SRC = ROOT / "baselines" / "c" / "synthdid_c.c"
RESULTS_JSON = ROOT / "benchmarks" / "results.json"
PLOT_PATH = ROOT / "assets" / "synthdid_benchmark.png"


def _cmd_stdout(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def _run_interleaved_native(
    bins: dict[str, pathlib.Path],
    in_path: pathlib.Path,
    b_override: int | None,
    trials: int,
) -> dict[str, dict]:
    """Run interleaved multi-trial benchmarks across all native engines to minimize drift."""
    names = list(bins.keys())
    compute_ms: dict[str, list[float]] = {k: [] for k in names}
    e2e_ms: dict[str, list[float]] = {k: [] for k in names}
    last_res: dict[str, object] = {}

    with tempfile.TemporaryDirectory() as td:
        out_paths = {k: pathlib.Path(td) / f"{k}.bin" for k in names}
        cmds = {}
        for k, bpath in bins.items():
            cmd = [str(bpath), str(in_path), str(out_paths[k])]
            if b_override is not None:
                cmd.append(str(b_override))
            cmds[k] = cmd

        # 1 warm-up pass per engine
        for k in names:
            subprocess.run(cmds[k], check=True, capture_output=True)

        # Interleaved trials with rotating start offset
        for t in range(trials):
            order = names[t % len(names) :] + names[: t % len(names)]
            for k in order:
                t0 = time.perf_counter()
                subprocess.run(cmds[k], check=True, capture_output=True)
                e2e_ms[k].append((time.perf_counter() - t0) * 1e3)
                res = read_output_bin(out_paths[k])
                last_res[k] = res
                compute_ms[k].append(res.compute_ticks * 1e-6)

    out: dict[str, dict] = {}
    for k in names:
        out[k] = {
            "compute_ms_median": statistics.median(compute_ms[k]),
            "compute_ms_min": min(compute_ms[k]),
            "compute_ms_trials": [round(v, 4) for v in compute_ms[k]],
            "e2e_ms_median": statistics.median(e2e_ms[k]),
            "e2e_ms_min": min(e2e_ms[k]),
            "result": last_res[k],
        }
    return out


def _verify_scipy_qp_oracle(Y: np.ndarray, N0: int, T0: int) -> dict:
    """Run independent KKT-verified SciPy SLSQP + active-set QP on primary + 38 exact LOO draws.

    Computes full treatment effects tau_sdid (not just weights) and verifies 100% convergence.
    """
    primary = scipy_qp_oracle(Y, N0, T0)

    N, T = Y.shape
    N1, T1 = N - N0, T - T0
    diffs = np.diff(Y[:N0, :T0], axis=1)
    noise = float(np.std(diffs, ddof=1))
    zeta_om = ((N1 * T1) ** 0.25) * noise
    zeta_lam = 1e-6 * noise

    t0 = time.perf_counter()
    loo_taus = np.zeros(N0, dtype=np.float64)
    max_kkt = float(primary["max_kkt_gap"])
    n_solves = int(primary["n_solves"])
    n_failed = int(primary["n_failed"])

    for k in range(N0):
        perm = [i for i in range(N0) if i != k] + [k]
        Yc = collapsed_form(Y[perm, :], N0 - 1, T0)
        lam, ok_l, kkt_l = solve_simplex_qp_kkt(Yc[: N0 - 1, :], zeta_lam, True)
        om, ok_o, kkt_o = solve_simplex_qp_kkt(Yc[:, :T0].T, zeta_om, True)
        n_solves += 2
        if not ok_l:
            n_failed += 1
        if not ok_o:
            n_failed += 1
        max_kkt = max(max_kkt, kkt_l, kkt_o)
        loo_taus[k] = float(
            (Yc[N0 - 1, T0] - np.dot(Yc[N0 - 1, :T0], lam))
            - np.dot(om, Yc[: N0 - 1, T0] - Yc[: N0 - 1, :T0] @ lam)
        )

    elapsed_ms = (time.perf_counter() - t0) * 1e3
    loo_mean = float(loo_taus.mean())
    loo_se = float(np.sqrt(np.mean((loo_taus - loo_mean) ** 2)))
    assert n_failed == 0 and max_kkt < 1e-10

    return {
        "tau_sdid_qp": float(primary["tau_sdid_qp"]),
        "tau_sc_qp": float(primary["tau_sc_qp"]),
        "se_exact_38_qp": loo_se,
        "all_converged": n_failed == 0,
        "n_total_qp_solves": n_solves,
        "n_failed": n_failed,
        "max_kkt_gap": max_kkt,
        "loo_38_elapsed_ms": elapsed_ms,
        "loo_38_ms_per_sdid_draw": elapsed_ms / N0,
    }


def _make_figure(
    Y: np.ndarray,
    N0: int,
    T0: int,
    years: list[int],
    arm_res,
    parity: dict,
    bench_summary: dict,
    env_meta: dict,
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

    fig = plt.figure(figsize=(13.8, 6.0), dpi=220)
    gs = fig.add_gridspec(
        2, 2, height_ratios=[4.2, 1.25], width_ratios=[1.22, 1.05], hspace=0.14, wspace=0.29
    )

    # ---------------- Left Top: California Prop 99 Actual vs SDID Counterfactual ----------------
    ax_ts = fig.add_subplot(gs[0, 0])
    ax_lam = fig.add_subplot(gs[1, 0], sharex=ax_ts)

    y_ca = Y[N0, :]
    y_synth_raw = arm_res.omega_sdid @ Y[:N0, :]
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
    ax_ts.fill_between(yr[T0:], y_ca[T0:], y_sdid_cf[T0:], color="#2563EB", alpha=0.14, zorder=1)

    ax_ts.annotate(
        f"Prop 99 (1989)\nSDID = {arm_res.tau_sdid:.2f} packs/cap (AER Table 1: -15.6)\n"
        f"Exact 38-LOO SE = {arm_res.se_exact:.2f}\n"
        f"SC = {arm_res.tau_sc:.2f} | DiD = {arm_res.tau_did:.2f}",
        xy=(1994, float(y_ca[24])),
        xytext=(1970.8, 48.0),
        fontsize=8.3,
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F8FAFC", "edgecolor": "#94A3B8", "lw": 0.9},
        arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 1.0, "connectionstyle": "arc3,rad=-0.12"},
        zorder=5,
    )

    ax_ts.set_title(
        "California Proposition 99 Tobacco Control (1970–2000)",
        fontsize=11.4,
        fontweight="bold",
        color="#0F172A",
        pad=10,
        loc="left",
    )
    ax_ts.set_ylabel("Cigarette Sales (Packs per Capita)", fontsize=9.5, color="#334155")
    ax_ts.set_ylim(35, 138)
    ax_ts.grid(True, linestyle=":", alpha=0.45, color="#CBD5E1")
    ax_ts.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.2)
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

    # ---------------- Right Panel: Matched B=200 + 38 Exact (239 Solves) Throughput ----------------
    ax_tp = fig.add_subplot(gs[:, 1])

    arm_kib = bench_summary["arm64_binary_bytes"] / 1024.0
    csimd_kib = bench_summary["c_simd_binary_bytes"] / 1024.0
    cstrict_kib = bench_summary["c_strict_binary_bytes"] / 1024.0

    labels = [
        f"C NEON Intrinsics\n(quad-col, {csimd_kib:.2f} KiB)",
        f"Raw ARM64 NEON\n(0 syms, {arm_kib:.2f} KiB)",
        "C Reassociated\n(-fassociative-math)",
        f"C Strict IEEE-754\n(clang -O3, {cstrict_kib:.2f} KiB)",
        "Python NumPy\n(Matched Vectorized FW)",
    ]
    throughputs = [
        bench_summary["c_simd_b200_solves_per_sec"],
        bench_summary["arm64_b200_solves_per_sec"],
        bench_summary["c_reassoc_b200_solves_per_sec"],
        bench_summary["c_strict_b200_solves_per_sec"],
        bench_summary["python_fw_b200_solves_per_sec"],
    ]
    colors = ["#0284C7", "#1D4ED8", "#38BDF8", "#64748B", "#94A3B8"]

    y_pos = np.arange(len(labels))
    bars = ax_tp.barh(y_pos, throughputs, height=0.56, color=colors, edgecolor="none", zorder=3)
    ax_tp.invert_yaxis()

    arm_tp = throughputs[1]
    max_tp = max(throughputs)
    for idx, (bar, tp) in enumerate(zip(bars, throughputs)):
        if idx == 1:
            lbl = f"{tp:,.0f} solves/s  (baseline)"
        else:
            ratio = arm_tp / tp
            if ratio >= 1.0:
                lbl = (
                    f"{tp:,.0f} solves/s  [ARM64 {ratio:.2f}×]"
                    if ratio < 5.0
                    else f"{tp:,.1f} solves/s  [ARM64 {ratio:.1f}×]"
                )
            else:
                lbl = f"{tp:,.0f} solves/s  [{1.0 / ratio:.2f}× faster]"
        ax_tp.text(
            tp + max_tp * 0.02,
            bar.get_y() + bar.get_height() / 2,
            lbl,
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold" if idx == 1 else "normal",
            color="#0F172A",
        )

    ax_tp.set_yticks(y_pos)
    ax_tp.set_yticklabels(labels, fontsize=8.6, color="#0F172A")
    ax_tp.set_xlabel("Throughput (Matched B=200 + 38 Exact = 239 Solves / s)", fontsize=9.0, color="#334155")
    ax_tp.set_title(
        f"Matched-Workload Throughput ({env_meta['cpu_brand']}, Interleaved)",
        fontsize=11.0,
        fontweight="bold",
        color="#0F172A",
        pad=10,
        loc="left",
    )
    ax_tp.set_xlim(0, max_tp * 1.56)
    ax_tp.set_ylim(5.85, -0.55)
    ax_tp.grid(True, axis="x", linestyle=":", alpha=0.5, color="#CBD5E1", zorder=0)
    ax_tp.spines["top"].set_visible(False)
    ax_tp.spines["right"].set_visible(False)

    b200_arm = bench_summary["b200_arm64_compute_ms"]
    b200_csimd = bench_summary["b200_c_simd_compute_ms"]
    b200_c = bench_summary["b200_c_strict_compute_ms"]
    b200_py = bench_summary["b200_python_compute_ms"]
    b2000_arm = bench_summary["b2000_arm64_compute_ms"]
    b2000_csimd = bench_summary["b2000_c_simd_compute_ms"]
    b2000_c = bench_summary["b2000_c_strict_compute_ms"]
    ax_tp.text(
        0.015,
        0.02,
        f"B=200 + 38 exact (239 solves): C NEON {b200_csimd:.1f} ms | ARM64 {b200_arm:.1f} ms | "
        f"C -O3 {b200_c:.1f} ms | NumPy {b200_py/1e3:.2f} s\n"
        f"B=2,000 + 38 exact (2,039 solves): C NEON {b2000_csimd/1e3:.2f} s | ARM64 {b2000_arm/1e3:.2f} s | "
        f"C -O3 {b2000_c/1e3:.2f} s\n"
        f"Parity vs C: tau_sdid {parity['max_err_tau_sdid_vs_c_strict']:.2e} | "
        f"200-placebo max {parity['max_err_placebo200_vs_c_strict']:.2e} | "
        f"QP oracle {parity['qp_oracle_n_solves']}/{parity['qp_oracle_n_solves']} ok",
        transform=ax_tp.transAxes,
        fontsize=6.9,
        color="#334155",
        va="bottom",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "lw": 0.8},
    )

    fig.subplots_adjust(left=0.065, right=0.975, top=0.90, bottom=0.105)
    PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOT_PATH, dpi=220)
    plt.close(fig)


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    Y, N0, T0, _B_default, seed, flags = read_input_bin(DATA_BIN)
    years = manifest["years"]

    cpu_brand = _cmd_stdout(["sysctl", "-n", "machdep.cpu.brand_string"])
    clang_ver = _cmd_stdout(["clang", "--version"]).splitlines()[0]
    env_meta = {
        "cpu_brand": cpu_brand,
        "clang_version": clang_ver,
        "machine": platform.machine(),
        "os": platform.platform(),
        "timer": "CNTVCT_EL0 / CNTFRQ_EL0 (24 MHz hardware counter, ~41.7 ns tick resolution)",
        "methodology": "Interleaved multi-trial median compute-only & end-to-end timings",
        "timestamp_utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    with tempfile.TemporaryDirectory() as td:
        c_reassoc_bin = pathlib.Path(td) / "synthdid_c_reassoc"
        subprocess.run(
            [
                "clang",
                "-O3",
                "-mcpu=native",
                "-fassociative-math",
                "-fno-trapping-math",
                "-Wall",
                "-Wextra",
                str(C_SRC),
                "-lm",
                "-o",
                str(c_reassoc_bin),
            ],
            check=True,
        )

        native_bins = {
            "arm64": ARM64_BIN,
            "c_simd": C_SIMD_BIN,
            "c_reassoc": c_reassoc_bin,
            "c_strict": C_STRICT_BIN,
        }

        # 1. Single-run (B=0, no exact LOO) — interleaved 9 trials
        single_in = pathlib.Path(td) / "prop99_single.bin"
        pack_panel_bin(single_in, Y.tolist(), N0=N0, T0=T0, B_placebo=0, seed=seed, flags=2)
        b0 = _run_interleaved_native(native_bins, single_in, None, trials=9)

        # 2. Standard Prop 99 B=200 + 38 exact placebos (239 SDID solves + SC + DiD) — interleaved 7 trials
        b200 = _run_interleaved_native(native_bins, DATA_BIN, 200, trials=7)

        # 3. Heavy Placebo Stress B=2,000 + 38 exact placebos (2,039 SDID solves + SC + DiD) — interleaved 5 trials
        b2000 = _run_interleaved_native(native_bins, DATA_BIN, 2000, trials=5)

    # 4. Matched B=200 + 38 exact in Python NumPy reference
    py_res, py_s = run_reference(Y, N0, T0, B_placebo=200, seed=seed, flags=flags)
    py_b200_ms = py_s * 1e3

    # 5. Independent KKT-verified SciPy SLSQP + active-set QP oracle (non-FW verification)
    qp_verify = _verify_scipy_qp_oracle(Y, N0, T0)

    arm_res = b200["arm64"]["result"]
    c_strict_res = b200["c_strict"]["result"]
    c_simd_res = b200["c_simd"]["result"]
    arm_b2000_res = b2000["arm64"]["result"]
    c_strict_b2000_res = b2000["c_strict"]["result"]

    def _max_diffs(a, b) -> dict[str, float]:
        return {
            "tau_sdid": abs(a.tau_sdid - b.tau_sdid),
            "tau_sc": abs(a.tau_sc - b.tau_sc),
            "tau_did": abs(a.tau_did - b.tau_did),
            "omega": float(np.max(np.abs(a.omega_sdid - b.omega_sdid))),
            "lambda": float(np.max(np.abs(a.lambda_sdid - b.lambda_sdid))),
            "exact38": float(np.max(np.abs(a.exact_taus - b.exact_taus))),
            "placebo200": float(np.max(np.abs(a.placebo_taus - b.placebo_taus))),
            "se_exact": abs(a.se_exact - b.se_exact),
            "se_placebo": abs(a.se_placebo - b.se_placebo),
        }

    d_strict = _max_diffs(arm_res, c_strict_res)
    d_simd = _max_diffs(arm_res, c_simd_res)
    d_py = _max_diffs(arm_res, py_res)
    max_err_b2000_vs_c_strict = float(np.max(np.abs(arm_b2000_res.placebo_taus - c_strict_b2000_res.placebo_taus)))

    overall_max_err = max(
        max(d_strict.values()),
        max(d_simd.values()),
        max(d_py.values()),
        max_err_b2000_vs_c_strict,
    )
    parity_class = "Class A (<1e-8)" if overall_max_err < 1e-8 else f"FAIL ({overall_max_err:.3e})"
    assert overall_max_err < 1e-8, f"Parity check failed: overall_max_err={overall_max_err:.3e}"

    parity = {
        "parity_class": parity_class,
        "overall_max_err_all_engines": overall_max_err,
        "tau_sdid_arm64": arm_res.tau_sdid,
        "tau_sdid_c_strict": c_strict_res.tau_sdid,
        "tau_sdid_c_simd": c_simd_res.tau_sdid,
        "tau_sdid_python": py_res.tau_sdid,
        "tau_sc_arm64": arm_res.tau_sc,
        "tau_did_arm64": arm_res.tau_did,
        "se_exact_arm64": arm_res.se_exact,
        "se_placebo_b200_arm64": arm_res.se_placebo,
        "se_placebo_b2000_arm64": arm_b2000_res.se_placebo,
        "max_err_tau_sdid_vs_c_strict": d_strict["tau_sdid"],
        "max_err_tau_sdid_vs_c_simd": d_simd["tau_sdid"],
        "max_err_tau_sdid_vs_py": d_py["tau_sdid"],
        "max_err_tau_sc_vs_c_strict": d_strict["tau_sc"],
        "max_err_tau_did_vs_c_strict": d_strict["tau_did"],
        "max_err_omega_vs_c_strict": d_strict["omega"],
        "max_err_lambda_vs_c_strict": d_strict["lambda"],
        "max_err_exact38_vs_c_strict": d_strict["exact38"],
        "max_err_placebo200_vs_c_strict": d_strict["placebo200"],
        "max_err_placebo2000_vs_c_strict": max_err_b2000_vs_c_strict,
        "max_err_se_exact_vs_c_strict": d_strict["se_exact"],
        "max_err_se_placebo_vs_c_strict": d_strict["se_placebo"],
        "qp_oracle_tau_sdid": qp_verify["tau_sdid_qp"],
        "qp_oracle_tau_sc": qp_verify["tau_sc_qp"],
        "qp_oracle_se_exact_38": qp_verify["se_exact_38_qp"],
        "qp_oracle_all_converged": qp_verify["all_converged"],
        "qp_oracle_n_solves": qp_verify["n_total_qp_solves"],
        "qp_oracle_n_failed": qp_verify["n_failed"],
        "qp_oracle_max_kkt_gap": qp_verify["max_kkt_gap"],
    }

    solves_b200 = 1 + 38 + 200
    solves_b2000 = 1 + 38 + 2000

    bench_summary = {
        "arm64_binary_bytes": ARM64_BIN.stat().st_size,
        "arm64_binary_kib": round(ARM64_BIN.stat().st_size / 1024.0, 2),
        "c_strict_binary_bytes": C_STRICT_BIN.stat().st_size,
        "c_strict_binary_kib": round(C_STRICT_BIN.stat().st_size / 1024.0, 2),
        "c_simd_binary_bytes": C_SIMD_BIN.stat().st_size,
        "c_simd_binary_kib": round(C_SIMD_BIN.stat().st_size / 1024.0, 2),
        # B=0 single fit
        "b0_arm64_compute_ms": b0["arm64"]["compute_ms_median"],
        "b0_arm64_e2e_ms": b0["arm64"]["e2e_ms_median"],
        "b0_c_simd_compute_ms": b0["c_simd"]["compute_ms_median"],
        "b0_c_simd_e2e_ms": b0["c_simd"]["e2e_ms_median"],
        "b0_c_reassoc_compute_ms": b0["c_reassoc"]["compute_ms_median"],
        "b0_c_strict_compute_ms": b0["c_strict"]["compute_ms_median"],
        "b0_c_strict_e2e_ms": b0["c_strict"]["e2e_ms_median"],
        # B=200 + 38 exact (239 solves — matched across all 5 engines!)
        "b200_arm64_compute_ms": b200["arm64"]["compute_ms_median"],
        "b200_arm64_e2e_ms": b200["arm64"]["e2e_ms_median"],
        "b200_c_simd_compute_ms": b200["c_simd"]["compute_ms_median"],
        "b200_c_simd_e2e_ms": b200["c_simd"]["e2e_ms_median"],
        "b200_c_reassoc_compute_ms": b200["c_reassoc"]["compute_ms_median"],
        "b200_c_strict_compute_ms": b200["c_strict"]["compute_ms_median"],
        "b200_c_strict_e2e_ms": b200["c_strict"]["e2e_ms_median"],
        "b200_python_compute_ms": py_b200_ms,
        # B=2,000 + 38 exact (2,039 solves)
        "b2000_arm64_compute_ms": b2000["arm64"]["compute_ms_median"],
        "b2000_arm64_e2e_ms": b2000["arm64"]["e2e_ms_median"],
        "b2000_c_simd_compute_ms": b2000["c_simd"]["compute_ms_median"],
        "b2000_c_simd_e2e_ms": b2000["c_simd"]["e2e_ms_median"],
        "b2000_c_reassoc_compute_ms": b2000["c_reassoc"]["compute_ms_median"],
        "b2000_c_strict_compute_ms": b2000["c_strict"]["compute_ms_median"],
        "b2000_c_strict_e2e_ms": b2000["c_strict"]["e2e_ms_median"],
        # Matched B=200 throughputs
        "arm64_b200_solves_per_sec": solves_b200 / (b200["arm64"]["compute_ms_median"] * 1e-3),
        "c_simd_b200_solves_per_sec": solves_b200 / (b200["c_simd"]["compute_ms_median"] * 1e-3),
        "c_reassoc_b200_solves_per_sec": solves_b200 / (b200["c_reassoc"]["compute_ms_median"] * 1e-3),
        "c_strict_b200_solves_per_sec": solves_b200 / (b200["c_strict"]["compute_ms_median"] * 1e-3),
        "python_fw_b200_solves_per_sec": solves_b200 / (py_b200_ms * 1e-3),
        # Matched B=2,000 throughputs
        "arm64_b2000_solves_per_sec": solves_b2000 / (b2000["arm64"]["compute_ms_median"] * 1e-3),
        "c_simd_b2000_solves_per_sec": solves_b2000 / (b2000["c_simd"]["compute_ms_median"] * 1e-3),
        "c_reassoc_b2000_solves_per_sec": solves_b2000 / (b2000["c_reassoc"]["compute_ms_median"] * 1e-3),
        "c_strict_b2000_solves_per_sec": solves_b2000 / (b2000["c_strict"]["compute_ms_median"] * 1e-3),
        # Matched ratios (always same workload!)
        "speedup_b200_arm64_vs_c_strict": b200["c_strict"]["compute_ms_median"] / b200["arm64"]["compute_ms_median"],
        "speedup_b200_arm64_vs_c_reassoc": b200["c_reassoc"]["compute_ms_median"] / b200["arm64"]["compute_ms_median"],
        "speedup_b200_arm64_vs_c_simd": b200["c_simd"]["compute_ms_median"] / b200["arm64"]["compute_ms_median"],
        "speedup_b200_arm64_vs_python_fw": py_b200_ms / b200["arm64"]["compute_ms_median"],
        "speedup_b2000_arm64_vs_c_strict": b2000["c_strict"]["compute_ms_median"] / b2000["arm64"]["compute_ms_median"],
        "speedup_b2000_arm64_vs_c_reassoc": b2000["c_reassoc"]["compute_ms_median"] / b2000["arm64"]["compute_ms_median"],
        "speedup_b2000_arm64_vs_c_simd": b2000["c_simd"]["compute_ms_median"] / b2000["arm64"]["compute_ms_median"],
        # Separate cold-start KKT QP oracle timing (not directly compared as a warm-start placebo ratio)
        "qp_oracle_loo38_elapsed_ms": qp_verify["loo_38_elapsed_ms"],
        "qp_oracle_loo38_ms_per_draw": qp_verify["loo_38_ms_per_sdid_draw"],
    }

    payload = {
        "environment": env_meta,
        "parity": parity,
        "benchmarks": bench_summary,
    }
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    _make_figure(Y, N0, T0, years, arm_res, parity, bench_summary, env_meta)
    print(json.dumps(payload, indent=2))
    print(f"Saved {RESULTS_JSON} and {PLOT_PATH}")


if __name__ == "__main__":
    main()
