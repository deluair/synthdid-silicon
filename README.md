<p align="center">
  <img src="assets/header.jpg" alt="synthdid-silicon — Arkhangelsky et al. Synthetic DiD in Raw ARM64 NEON" width="100%">
</p>

# `synthdid-silicon`

**Arkhangelsky et al. (2021, *AER*) Synthetic Difference-in-Differences, Abadie et al. (2010, *JASA*) Synthetic Control, and Exact + Algorithm 4 Placebo Inference — hand-assembled directly into a `16.6 KiB` standalone Apple Silicon ARM64 + 128-bit NEON Mach-O executable with zero compiler, zero assembler, zero linker, and zero `libc`/`libm`.**

- **Binary footprint:** `16,635` bytes total (`6,384 B` `__text` = `1,596` AArch64 instructions, `200 B` `__const`, inline SHA-256 `LC_CODE_SIGNATURE`, `nm -u` empty).
- **SIMD density:** `110` 128-bit NEON FP64 instructions (`70` vector ALU ops including quad-column 8-accumulator `fmla.2d` + `40` 128-bit `Q` loads/stores), direct XNU kernel syscalls (`svc #0x80`), and hardware `CNTVCT_EL0` nanosecond timing.
- **Exact AER headline replication:** California Proposition 99 Tobacco Control (`39` states × `31` years, `1970–2000`) reproduces `tau_sdid = -15.603827872733817` packs/capita (**published *AER* benchmark: `-15.60383`**), `tau_sc = -19.619663471`, `tau_did = -27.349111084`, and exact 38-state leave-one-control-out placebo SE `= 9.370998653`.
- **Parity Class:** **Class A (`< 1e-8`)** — `max |ARM64 - C|` is `2.49e-14` on `tau_sdid`, `1.77e-15` on `omega`, `1.39e-15` on `lambda`, `1.10e-13` across all `38` exact placebos, and `2.17e-13` across all `200` seeded Algorithm 4 placebo draws.
- **Performance:** `1,280` full SDID placebo solves/sec on Apple Silicon (`B = 2,000` + `38` exact placebos in `1.59 s` compute) — **`1.48×–1.60×` faster than matched `clang -O3 -mcpu=native` C**, **`17.2×` faster than SciPy SLSQP QP**, and **`43.0×` faster than vectorized Python NumPy**.

---

## California Proposition 99 Replication & Throughput

<p align="center">
  <img src="assets/synthdid_benchmark.png" alt="California Prop 99 SDID Counterfactual and Placebo Throughput Benchmark" width="100%">
</p>

### Verified Class A Parity (`data/california_prop99.bin`)

All engines ingest the identical `9,736`-byte primary-source binary panel (`data/california_prop99.bin`, SHA-256 `222492c675300d03...`, `N=39, T=31, N0=38, T0=19, B=200, seed=202109901`) and execute the exact `synth-inference/synthdid` Algorithm 1 Frank-Wolfe simplex solver (100-iter pre-sparsification → `v[v <= max(v)/4] = 0` → up to 10,000-iter exact-line-search polish) and Algorithm 4 warm-started placebo inference with identical SplitMix64 Fisher-Yates permutations:

| Quantity | Raw ARM64 NEON (`16.6 KiB`) | Matched C (`clang -O3`) | Python NumPy FW | Official R `synthdid` | Max `\|ARM64 − C\|` |
|---|---:|---:|---:|---:|---:|
| `tau_sdid` (packs/cap) | `-15.603827872733817` | `-15.603827872733842` | `-15.603827872733827` | `-15.603827872733836` | `2.49e-14` |
| `tau_sc` (Abadie SC) | `-19.619663470943998` | `-19.619663470944012` | `-19.619663470944026` | `-19.619663470944019` | `1.42e-14` |
| `tau_did` (Classic DiD) | `-27.349111083614893` | `-27.349111083614893` | `-27.349111083614908` | `-27.349111083614961` | `0.00e+00` |
| `omega_sdid` (38 weights) | `sum=1.0`, `min=0.0` | `sum=1.0`, `min=0.0` | `sum=1.0`, `min=0.0` | `sum=1.0`, `min=0.0` | `1.77e-15` |
| `lambda_sdid` (19 weights) | `1986: 0.3665, 1987: 0.2065, 1988: 0.4271` | identical | identical | identical | `1.39e-15` |
| Exact 38 LOO Placebos | `se_exact = 9.370998653` | `9.370998653` | `9.370998653` | `9.370998653` | `1.10e-13` (`SE: 8.88e-15`) |
| Algorithm 4 Placebos (`B=200`) | `se_placebo = 10.034155733` | `10.034155733` | `10.034155733` | *(same alg.)* | `2.17e-13` (`SE: 1.78e-15`) |
| Algorithm 4 Placebos (`B=2,000`) | `se_placebo = 9.378948199` | `9.378948199` | — | — | `< 1e-12` |

*Independent non-Frank-Wolfe verification:* `scipy.optimize.minimize(..., method="SLSQP")` solving the unsparsified regularized simplex QP directly yields `tau_sdid_qp = -15.60540` (within `0.0016` packs/capita of the sparsified AER Frank-Wolfe estimator).

---

## Benchmarks (Apple Silicon `arm64`, Median Multi-Trial)

Both native executables measure **compute-only** time via the EL0 hardware counter (`CNTVCT_EL0` / `CNTFRQ_EL0`) and **end-to-end** wall-clock time including process launch, `mmap`, and binary file output:

| Workload (Prop 99, `N=39, T=31`) | Engine | Compute-Only | End-to-End | Throughput | Speedup (Compute) |
|---|---|---:|---:|---:|---:|
| **Single Fit (`B=0`, SDID + SC + DiD)** | **Raw ARM64 NEON (`16.6 KiB`)** | **`2.48 ms`** | **`5.34 ms`** | — | **`1.45×` vs C** |
| | Matched C (`clang -O3 -mcpu=native`, `34.2 KiB`) | `3.60 ms` | `6.50 ms` | — | `1.00×` |
| **`B=200` + 38 Exact Placebos (`239` solves)** | **Raw ARM64 NEON** | **`234.19 ms`** | **`238.05 ms`** | **`1,021 solves/s`** | **`1.60×` vs C / `43.0×` vs NumPy** |
| | Matched C (`clang -O3 -mcpu=native`) | `374.43 ms` | `378.65 ms` | `638 solves/s` | `1.00×` |
| | Python NumPy (Vectorized FW) | `10,080.97 ms` | — | `23.7 solves/s` | `0.037×` |
| **`B=2,000` + 38 Exact Placebos (`2,039` solves)** | **Raw ARM64 NEON** | **`1,593.04 ms`** | **`1,596.70 ms`** | **`1,280 solves/s`** | **`1.48×` vs C / `17.2×` vs SciPy** |
| | Matched C (`clang -O3 -mcpu=native`) | `2,359.71 ms` | `2,363.79 ms` | `864 solves/s` | `1.00×` |
| | Python SciPy SLSQP (live 38-draw avg) | `13.41 ms/solve` | — | `74.6 solves/s` | `0.086×` |

**Why raw ARM64 NEON beats strict IEEE-754 `clang -O3 -mcpu=native`:** Under strict IEEE-754 semantics (no `-ffast-math`), `clang -O3` cannot reassociate the inner FP64 dot-product reduction `d += err[r] * col[r]`, leaving a serial 3-cycle scalar FMA dependency chain. Our hand-assembled kernel tiles **4 columns simultaneously** (`j, j+1, j+2, j+3`) across **8 independent 128-bit NEON FP64 accumulators** (`v0..v7`), reusing each `ldp q16, q17` error load across all 4 columns while saturating Apple Silicon's 4-wide FP/NEON pipelines — preserving full `1e-14` IEEE-754 Class A parity.

---

## Raw ARM64 NEON Disassembly (`otool -tvj dist/synthdid_arm64`)

Core quad-column 8-accumulator 128-bit NEON FP64 Frank-Wolfe gradient kernel (`16` FP64 FMAs per loop iteration, `1` loop branch):

| Virtual Address | Machine Word | AArch64 Mnemonic | Role |
|---|---|---|---|
| `0x100001ce4` | `acc14410` | `ldp q16, q17, [x0], #0x20` | Load 4 FP64 residuals `err[r..r+3]` once |
| `0x100001ce8` | `acc14c32` | `ldp q18, q19, [x1], #0x20` | Load 4 FP64 entries of column `j` |
| `0x100001cec` | `acc15454` | `ldp q20, q21, [x2], #0x20` | Load 4 FP64 entries of column `j+1` |
| `0x100001cf0` | `acc15c96` | `ldp q22, q23, [x4], #0x20` | Load 4 FP64 entries of column `j+2` |
| `0x100001cf4` | `acc164b8` | `ldp q24, q25, [x5], #0x20` | Load 4 FP64 entries of column `j+3` |
| `0x100001cf8` | `4e72ce00` | `fmla.2d v0, v16, v18` | Accumulator 0a (`col_j` even/odd lanes) |
| `0x100001cfc` | `4e73ce21` | `fmla.2d v1, v17, v19` | Accumulator 0b (`col_j` next 2 lanes) |
| `0x100001d00` | `4e74ce02` | `fmla.2d v2, v16, v20` | Accumulator 1a (`col_{j+1}`) |
| `0x100001d04` | `4e75ce23` | `fmla.2d v3, v17, v21` | Accumulator 1b (`col_{j+1}`) |
| `0x100001d08` | `4e76ce04` | `fmla.2d v4, v16, v22` | Accumulator 2a (`col_{j+2}`) |
| `0x100001d0c` | `4e77ce25` | `fmla.2d v5, v17, v23` | Accumulator 2b (`col_{j+2}`) |
| `0x100001d10` | `4e78ce06` | `fmla.2d v6, v16, v24` | Accumulator 3a (`col_{j+3}`) |
| `0x100001d14` | `4e79ce27` | `fmla.2d v7, v17, v25` | Accumulator 3b (`col_{j+3}`) |
| `0x100001d18` | `f1000463` | `subs x3, x3, #0x1` | Decrement 4-wide block counter |
| `0x100001d1c` | `54fffe41` | `b.ne 0x100001ce4` | Single-branch loop back |

---

## Primary-Source Data & Citations

- **Dataset:** `data/california_prop99.csv` (`1,209` balanced panel rows = `39` US states × `31` years `1970–2000`; SHA-256 `550d24c2f743507d097692d181bdbbf36c6168a39a0b6fc831cc89d98082f7de`), downloaded directly from [`synth-inference/synthdid`](https://raw.githubusercontent.com/synth-inference/synthdid/master/data/california_prop99.csv). Full provenance, checksums, and dimensions are recorded in [`data/manifest.json`](data/manifest.json).
- **Citations:**
  1. Abadie, A., Diamond, A., & Hainmueller, J. (2010). *Synthetic Control Methods for Comparative Case Studies: Estimating the Effect of California's Tobacco Control Program.* Journal of the American Statistical Association, 105(490), 493–505.
  2. Arkhangelsky, D., Athey, S., Hirshberg, D. A., Imbens, G. W., & Wager, S. (2021). *Synthetic Difference-in-Differences.* American Economic Review, 111(12), 4088–4118.

---

## Quickstart & 6-Gate Local Verification

```bash
# Run all 6 verification gates (data manifest, ARM64 + C build, binary hygiene, Class A parity, ruff, local-CI cost guard)
./scripts/verify.sh

# Run standalone ARM64 NEON binary directly (optional 3rd arg overrides B_placebo)
./dist/synthdid_arm64 data/california_prop99.bin /tmp/prop99_out.bin 2000

# Reproduce full benchmark table and publication figure
uv run --with numpy --with scipy --with matplotlib python3 scripts/benchmark.py
```

---

## Scope, Limitations & Where We Lose

1. **Simultaneous block adoption & no time-varying covariates `X_{it}`:** `synthdid_arm64` implements the canonical simultaneous-adoption block design of Arkhangelsky et al. (2021, Algorithm 1 + Algorithm 4) without covariates `X_{it}`. Staggered-adoption SDID, time-varying covariate projections (`sc.weight.fw.covariates`), and cluster bootstrap belong in the full R `synthdid` / `sdid` ecosystem.
2. **Single-run small panels don't need raw silicon:** A single California Prop 99 fit (`39 × 31`, `B = 0`) finishes in `2.48 ms` compute (`5.34 ms` end-to-end) in ARM64 NEON and `3.60 ms` in C — process launch and I/O already consume over half the wall time. Raw ARM64 NEON pays off on **inference workloads** (`B = 200` to `10,000+` placebo/permutation draws) and **large-`N` / large-`T` panels**.
3. **Frank-Wolfe vs. interior-point QP:** Following `synth-inference/synthdid`, we use exact-line-search Frank-Wolfe with `sparsify` and `max_iter = 10,000`. When `zeta` is tiny (`1e-6 * sigma`, as in unregularized SC) and many units are collinear, Frank-Wolfe exhibits `O(1/t)` tail convergence and reaches `max_iter = 10,000`; an active-set or interior-point QP solver (e.g., OSQP/Clarabel) converges to tighter KKT residuals in fewer iterations on single ill-conditioned solves, though with higher per-iteration linear-system overhead.
4. **Platform specificity:** `dist/synthdid_arm64` targets macOS Apple Silicon (`arm64` Mach-O, XNU BSD syscall ABI `svc #0x80`). Linux `aarch64` or x86-64 hosts should run `baselines/c/synthdid_c.c` or `baselines/python/synthdid_ref.py`.
5. **Single-threaded execution:** All timings are strictly single-core. Embarrassingly parallel placebo replications across Apple Silicon performance cores (`pthread` / GCD) would scale linearly on top of either native engine.

---

## License

MIT — see [`LICENSE`](LICENSE).
