<p align="center">
  <img src="assets/header.jpg" alt="synthdid-silicon — Arkhangelsky et al. Synthetic DiD in Raw ARM64 NEON" width="100%">
</p>

# `synthdid-silicon`

**Arkhangelsky et al. (2021, *AER*) Synthetic Difference-in-Differences, Abadie et al. (2010, *JASA*) Synthetic Control, and Exact + Algorithm 4 Placebo Inference — hand-assembled directly into a `16.25 KiB` standalone Apple Silicon ARM64 + 128-bit NEON Mach-O executable with zero compiler, zero assembler, zero linker, and zero `libc`/`libm` function calls.**

- **Binary footprint:** `16,635` bytes (`16.25 KiB`) total (`6,832 B` `__text` = `1,708` AArch64 instructions, `208 B` `__const`, inline SHA-256 `LC_CODE_SIGNATURE`). `nm -u` is empty (`0` imported symbols; all I/O and memory allocation use direct XNU `svc #0x80` traps; the Mach-O header retains only the minimal `LC_LOAD_DYLIB /usr/lib/libSystem.B.dylib` command required by macOS `dyld`).
- **SIMD density & timing:** `174` 128-bit NEON FP64 instructions (`117` vector ALU ops including `27 × movi.2d #0` zero-cycle idioms, quad-column 8-accumulator `fmla.2d`, pairwise `faddp.2d`, and indexed `fmla.2d`/`fmul.2d` + `57` 128-bit `Q` loads/stores), strict bounds/overflow/NaN/Inf input validation, and hardware `CNTVCT_EL0` / `CNTFRQ_EL0` compute-only cycle timing (`24 MHz` counter, `~41.7 ns` tick resolution).
- **California Proposition 99 replication:** On the pinned `39` states × `31` years (`1970–2000`) panel, `synthdid_arm64` reproduces full-precision `tau_sdid = -15.603827872733799`, `tau_sc = -19.619663470944012`, and `tau_did = -27.349111083614893` packs/capita (**published *AER* 2021 Table 1 rounded values: `-15.6`, `-19.6`, `-27.3`**), with exact 38-state leave-one-control-out placebo SE `= 9.3710` and `B = 2,000` seeded SplitMix64 placebo SE `= 9.3789` (Table 1 reports `8.4` under the paper's `B = 200` RNG seed).
- **Parity Class:** **Class A (`< 1e-8`)** dynamically verified across every engine and draw — `max |ARM64 − C|` is `4.26e-14` on `tau_sdid`, `0.00e+00` on `tau_sc` and `tau_did`, `2.52e-15` on `omega`, `1.11e-15` on `lambda`, `2.31e-13` across all `38` exact placebos, `3.61e-13` across all `200` seeded placebo draws, and `3.94e-13` across all `2,000` placebo draws.
- **Controlled Apple M5 Max performance (interleaved trials, matched `B = 200` + `38` exact = `239` solves):** `1,787` solves/s (`133.77 ms`) in raw ARM64 NEON — **`1.17×` faster than C written with explicit quad-column `<arm_neon.h>` intrinsics** (`1,523` solves/s, `156.93 ms`, `33.38 KiB`, strict IEEE-754), **`2.02×` faster than strict IEEE-754 `clang -O3 -mcpu=native` C** (`886` solves/s, `269.71 ms`), **`2.04×` faster than `-fassociative-math` single-column C** (`877` solves/s), and **`46.5×` faster than matched Python NumPy** (`38.4` solves/s).

---

## California Proposition 99 Replication & Matched-Workload Throughput

<p align="center">
  <img src="assets/synthdid_benchmark.png" alt="California Prop 99 SDID Counterfactual and Matched-Workload Throughput Benchmark" width="100%">
</p>

### Verified Class A Parity (`data/california_prop99.bin`)

All Frank-Wolfe engines ingest the identical `9,736`-byte primary-source binary panel (`data/california_prop99.bin`, pinned SHA-256 `222492c675300d03...`, `N=39, T=31, N0=38, T0=19, B=200, seed=202109901`) and execute the exact `synth-inference/synthdid` Algorithm 1 simplex solver (100-iter pre-sparsification → `v[v <= max(v)/4] = 0` → up to 10,000-iter exact-line-search polish) and Algorithm 4 warm-started placebo inference with identical SplitMix64 Fisher-Yates permutations:

| Quantity | Raw ARM64 NEON (`16.25 KiB`) | C Strict IEEE-754 (`33.37 KiB`) | C NEON Intrinsics (`33.38 KiB`) | Python NumPy FW | KKT-Verified SciPy QP *(unsparsified)* | Max `\|ARM64 − C strict\|` |
|---|---:|---:|---:|---:|---:|---:|
| `tau_sdid` (packs/cap; *AER* Table 1: `-15.6`) | `-15.603827872733799` | `-15.603827872733842` | `-15.603827872733874` | `-15.603827872733827` | `-15.605397916` | `4.26e-14` |
| `tau_sc` (Abadie SC; *AER* Table 1: `-19.6`) | `-19.619663470944012` | `-19.619663470944012` | `-19.619663470944012` | `-19.619663470944026` | `-19.513629768` | `0.00e+00` |
| `tau_did` (Classic DiD; *AER* Table 1: `-27.3`) | `-27.349111083614893` | `-27.349111083614893` | `-27.349111083614893` | `-27.349111083614908` | — | `0.00e+00` |
| `omega_sdid` (38 weights) | `sum=1.0`, `min=0.0` | `sum=1.0`, `min=0.0` | `sum=1.0`, `min=0.0` | `sum=1.0`, `min=0.0` | `sum=1.0`, `min=0.0` | `2.52e-15` |
| `lambda_sdid` (19 weights) | `1986: 0.3665, 1987: 0.2065, 1988: 0.4271` | identical | identical | identical | `max \|Δλ\| = 1.24e-7` | `1.11e-15` |
| Exact 38 LOO Placebos | `se_exact = 9.370998653` | `9.370998653` | `9.370998653` | `9.370998653` | `9.371180003` | `2.31e-13` (`SE: 1.24e-14`) |
| Algorithm 4 Placebos (`B=200`) | `se_placebo = 10.034155733` | `10.034155733` | `10.034155733` | `10.034155733` | — | `3.61e-13` (`SE: 8.88e-15`) |
| Algorithm 4 Placebos (`B=2,000`) | `se_placebo = 9.378948199` | `9.378948199` | `9.378948199` | — | — | `3.94e-13` |

*Independent non-Frank-Wolfe QP verification:* `baselines/python/synthdid_ref.py:solve_simplex_qp_kkt` solves the unsparsified regularized simplex QP via Frobenius-scaled SciPy `SLSQP` (analytical objective and equality-constraint Jacobians) followed by exact active-set KKT linear-system polishing across all `79` optimizations (`3` primary + `76` for the `38` exact LOO placebos): **`79 / 79` converged (`success=True`, `0` failures, `max KKT duality gap = 4.76e-14`)**. Relative to this unsparsified KKT optimum, the AER sparsified Frank-Wolfe estimator differs by `0.00157` packs/capita on `tau_sdid` (from `sparsify` + `min_dec_sq`) and `0.1060` packs/capita on unregularized `tau_sc` (where tiny `zeta = 1e-6 * sigma` causes Frank-Wolfe's `O(1/t)` tail to hit `max_iter = 10,000`).

---

## Benchmarks (Apple M5 Max, `Apple clang 21.0.0`, Interleaved Multi-Trial)

All native binaries are timed in **interleaved rotating trials** (`9` trials for `B=0`, `7` for `B=200`, `5` for `B=2,000`) on `Apple M5 Max` (`macOS 27.3.1`, `arm64`, `Apple clang version 21.0.0`), recording **compute-only** time via `CNTVCT_EL0` / `CNTFRQ_EL0` (`24 MHz`, `~41.7 ns` ticks) and **end-to-end** wall time including process launch, `mmap`, and binary output. Every ratio compares **identical workloads**:

| Workload (Prop 99, `N=39, T=31`) | Engine | Compute-Only | End-to-End | Throughput | ARM64 Ratio (Compute) |
|---|---|---:|---:|---:|---:|
| **Single Fit (`B=0`, SDID + SC + DiD)** | **Raw ARM64 NEON (`16.25 KiB`, `0` syms)** | **`1.63 ms`** | **`4.41 ms`** | — | **`1.00×` (baseline)** |
| | C NEON Intrinsics (`quad-col`, `33.38 KiB`) | `1.89 ms` | `4.58 ms` | — | `1.16×` faster |
| | C Strict IEEE-754 (`clang -O3 -mcpu=native`, `33.37 KiB`) | `3.29 ms` | `5.88 ms` | — | `2.02×` faster |
| | C Reassociated (`-fassociative-math`) | `3.30 ms` | — | — | `2.02×` faster |
| **`B=200` + 38 Exact (`239` solves)** | **Raw ARM64 NEON (`16.25 KiB`, `0` syms)** | **`133.77 ms`** | **`137.73 ms`** | **`1,787 solves/s`** | **`1.00×` (baseline)** |
| | C NEON Intrinsics (`quad-col`, `33.38 KiB`) | `156.93 ms` | `160.37 ms` | `1,523 solves/s` | `1.17×` faster |
| | C Strict IEEE-754 (`clang -O3 -mcpu=native`, `33.37 KiB`) | `269.71 ms` | `272.86 ms` | `886 solves/s` | `2.02×` faster |
| | C Reassociated (`-fassociative-math`) | `272.54 ms` | — | `877 solves/s` | `2.04×` faster |
| | Python NumPy (Matched Vectorized FW) | `6,226.55 ms` | — | `38.4 solves/s` | `46.5×` faster |
| **`B=2,000` + 38 Exact (`2,039` solves)** | **Raw ARM64 NEON (`16.25 KiB`, `0` syms)** | **`1,089.78 ms`** | **`1,093.11 ms`** | **`1,871 solves/s`** | **`1.00×` (baseline)** |
| | C NEON Intrinsics (`quad-col`, `33.38 KiB`) | `1,256.71 ms` | `1,260.76 ms` | `1,622 solves/s` | `1.15×` faster |
| | C Strict IEEE-754 (`clang -O3 -mcpu=native`, `33.37 KiB`) | `2,205.76 ms` | `2,209.09 ms` | `924 solves/s` | `2.02×` faster |
| | C Reassociated (`-fassociative-math`) | `2,207.20 ms` | — | `924 solves/s` | `2.03×` faster |

*(Separate non-FW verification timing, not compared as a warm-started placebo ratio: the cold-started unsparsified KKT-verified SciPy QP oracle completes all `38` exact LOO draws = `76` QP solves + treatment effects in `143.9 ms`, or `3.79 ms/draw`.)*

### Isolating the Speedup (Disassembly & Controlled C Baselines)

Disassembling `dist/synthdid_c` (`otool -tvj dist/synthdid_c`) shows that under strict IEEE-754, `clang -O3 -mcpu=native` vectorizes the inner dot-product multiplies (`4 × fmul.2d`) and then emits **eight ordered scalar `fadd` instructions** per 8-element block on a single column. Controlled experiments isolate each factor cleanly:

1. **Reassociation alone does not close the gap:** Recompiling unmodified `baselines/c/synthdid_c.c` with `-fassociative-math -fno-trapping-math` yields `272.54 ms` at `B=200` (`877 solves/s`) vs strict C's `269.71 ms` (`886 solves/s`) — still `2.02×–2.04×` slower than `dist/synthdid_arm64`.
2. **Quad-column 8-accumulator NEON blocking drives the `2.02×` win over single-column C:** Our hand-assembled kernel tiles `4` columns simultaneously (`j..j+3`) across `8` independent 128-bit NEON FP64 accumulators (`v0..v7`), reusing each `ldp q16, q17` residual load across all four columns.
3. **Eliminating Apple Silicon assembly handicaps flips matched NEON-C from `0.80×` to `1.17×`:** Disassembling the original `synthdid_arm64` against `synthdid_c_simd` revealed `17 × eor.16b vN, vN, vN` zeroing instructions (`8` per quad-column tile) that create false read-after-write stalls on Apple Silicon (unlike `movi.2d vN, #0`), plus top-tested 2-branch inner loops, a branching `cbnz` on `j==0`, 4-deep serial `fmadd` chains, and single-accumulator helper loops. Replacing `eor.16b` with `movi.2d #0` alone cut `B=200` runtime by `-29.5%` (`185.67 ms -> 130.93 ms`, flipping the ratio to `1.08×`); fixing the remaining loop/reduction handicaps lifted the matched win to **`1.17×` (`B=200`) / `1.15×` (`B=2,000`)** over `synthdid_c_simd` (where Clang still recomputes column-pointer offsets inside the quad-column inner loop and keeps 2-wide helper loops).

### Lower-Tail Two-Sided Audit Receipt (Apple M5 Max, Dec 25, 2026)

| Audit Field | Verified Value |
|---|---|
| `arm64_ms` (`B=200` + 38 exact, median) | `133.77 ms` *(pre-fix live M5 Max: `185.67 ms`; `movi.2d #0`-only ablation: `130.93 ms` vs `141.24 ms` C-SIMD = `1.079×`)* |
| `fair_c_ms` (`synthdid_c_simd`, strict IEEE-754) | `156.93 ms` *(compiled with `clang -O3 -mcpu=native -Wall -Wextra`, zero `-ffast-math`)* |
| `live_ratio` (`fair_c_ms / arm64_ms`) | **`1.173×`** *(`B=0`: `1.160×`; `B=2,000`: `1.153×`; vs strict scalar C: `2.016×`)* |
| `prior_ratio` | `0.804×` *(prior Apple M5 audit; `0.806×` pre-fix live on Apple M5 Max)* |
| `asm_handicap_found` | **YES** — `17 × eor.16b vN, vN, vN` Apple Silicon false-dependency stalls (replaced with `movi.2d vN, #0`), top-tested 2-branch loops (`cbz`+`sub`+`b` -> bottom-tested `subs`+`b.ne`), branching `cbnz x10` + 4-deep serial `fcmp/fcsel` & `fmadd` chains (replaced with `+inf`-init tournament min + pairwise `faddp.2d` / NEON accumulators), and single-accumulator 2-wide helper loops (upgraded to 4-wide 2-accumulator NEON + indexed `fmla.2d`/`fmul.2d`). |
| `c_ffast_math_check` | **CLEAN** — `dist/synthdid_c` and `dist/synthdid_c_simd` both use strict IEEE-754 `clang -O3 -mcpu=native -Wall -Wextra` with zero `-ffast-math` (confirmed in `scripts/verify.sh` and `otool -tvj`). |
| `verdict` | **HANDICAP_FIXED -> ARM64_WINS_MODEST (`1.17×` vs matched NEON-C)** — Class A parity (`max |Δ| = 3.94e-13`), `16,635 B` footprint, `0` imported symbols, 6/6 gates PASS. |

---

## Raw ARM64 NEON Disassembly (`otool -tvj dist/synthdid_arm64`)

Core quad-column 8-accumulator 128-bit NEON FP64 Frank-Wolfe gradient kernel (`16` FP64 FMAs per loop iteration, `1` loop branch):

| Virtual Address | Machine Word | AArch64 Mnemonic | Role |
|---|---|---|---|
| `0x100001dec` | `acc14410` | `ldp q16, q17, [x0], #0x20` | Load 4 FP64 residuals `err[r..r+3]` once |
| `0x100001df0` | `acc14c32` | `ldp q18, q19, [x1], #0x20` | Load 4 FP64 entries of column `j` |
| `0x100001df4` | `acc15454` | `ldp q20, q21, [x2], #0x20` | Load 4 FP64 entries of column `j+1` |
| `0x100001df8` | `acc15c96` | `ldp q22, q23, [x4], #0x20` | Load 4 FP64 entries of column `j+2` |
| `0x100001dfc` | `acc164b8` | `ldp q24, q25, [x5], #0x20` | Load 4 FP64 entries of column `j+3` |
| `0x100001e00` | `4e72ce00` | `fmla.2d v0, v16, v18` | Accumulator 0a (`col_j` lanes 0–1) |
| `0x100001e04` | `4e73ce21` | `fmla.2d v1, v17, v19` | Accumulator 0b (`col_j` lanes 2–3) |
| `0x100001e08` | `4e74ce02` | `fmla.2d v2, v16, v20` | Accumulator 1a (`col_{j+1}`) |
| `0x100001e0c` | `4e75ce23` | `fmla.2d v3, v17, v21` | Accumulator 1b (`col_{j+1}`) |
| `0x100001e10` | `4e76ce04` | `fmla.2d v4, v16, v22` | Accumulator 2a (`col_{j+2}`) |
| `0x100001e14` | `4e77ce25` | `fmla.2d v5, v17, v23` | Accumulator 2b (`col_{j+2}`) |
| `0x100001e18` | `4e78ce06` | `fmla.2d v6, v16, v24` | Accumulator 3a (`col_{j+3}`) |
| `0x100001e1c` | `4e79ce27` | `fmla.2d v7, v17, v25` | Accumulator 3b (`col_{j+3}`) |
| `0x100001e20` | `f1000463` | `subs x3, x3, #0x1` | Decrement 4-wide block counter |
| `0x100001e24` | `54fffe41` | `b.ne 0x100001dec` | Single-branch loop back |

---

## Primary-Source Data & Citations

- **Dataset:** `data/california_prop99.csv` (`1,209` balanced panel rows = `39` US states × `31` years `1970–2000`; pinned SHA-256 `550d24c2f743507d097692d181bdbbf36c6168a39a0b6fc831cc89d98082f7de`), downloaded directly from [`synth-inference/synthdid`](https://raw.githubusercontent.com/synth-inference/synthdid/master/data/california_prop99.csv). Gate 1 (`scripts/prepare_data.py --verify`) performs read-only SHA-256 verification of both the CSV and `data/california_prop99.bin` against the pinned [`data/manifest.json`](data/manifest.json) and fails on any mismatch.
- **Citations:**
  1. Abadie, A., Diamond, A., & Hainmueller, J. (2010). *Synthetic Control Methods for Comparative Case Studies: Estimating the Effect of California's Tobacco Control Program.* Journal of the American Statistical Association, 105(490), 493–505.
  2. Arkhangelsky, D., Athey, S., Hirshberg, D. A., Imbens, G. W., & Wager, S. (2021). *Synthetic Difference-in-Differences.* American Economic Review, 111(12), 4088–4118.

---

## Quickstart & 6-Gate Local Verification

```bash
# Run all 6 verification gates (pinned SHA-256 manifest, ARM64 + C builds, hygiene, Class A parity + input safety, ruff, local-CI cost guard)
./scripts/verify.sh

# Run standalone ARM64 NEON binary directly (optional 3rd arg overrides B_placebo, <= 10,000,000)
./dist/synthdid_arm64 data/california_prop99.bin /tmp/prop99_out.bin 2000

# Reproduce full interleaved benchmark table, KKT QP verification, and publication figure
uv run --with numpy --with scipy --with matplotlib python3 scripts/benchmark.py
```

---

## Scope, Limitations & Where We Lose

1. **Modest single-core edge vs. full toolchain tradeoffs:** After fixing the Apple Silicon `eor.16b` false-dependency stalls and loop/reduction handicaps, `dist/synthdid_arm64` leads matched quad-column NEON-intrinsics C (`baselines/c/synthdid_c_simd.c`) by **`1.17×` at `B=200`** (`133.8 ms` vs `156.9 ms`) and **`1.15×` at `B=2,000`** (`1.09 s` vs `1.26 s`). That `15%–17%` edge comes at the cost of macOS Apple Silicon lock-in, single-core execution, and manual ABI/bounds verification — whereas C/Rust with `<arm_neon.h>` / `std::arch::aarch64` remains cross-platform and trivially multi-core (`pthread`/`rayon`).
2. **Single-dataset benchmark evidence & single-run overhead:** All timing numbers above are measured on a single small panel (California Prop 99, `39 × 31`) on one Apple M5 Max host. On a single fit (`B = 0`), process launch and I/O (`~2.8 ms`) exceed compute time (`1.63 ms` compute vs `4.41 ms` e2e). Behavior on much larger `N × T` panels or multi-core parallelization is not benchmarked in this repository.
3. **Econometric scope & placebo variance assumptions:** `synthdid_arm64` implements simultaneous block adoption without time-varying covariates `X_{it}` (no staggered adoption or `sc.weight.fw.covariates`). Algorithm 4 placebo variance relies on unit-level exchangeability and homoskedasticity across control units (and finite-`B` placebo SE varies with RNG seed: *AER* Table 1 reports `8.4`, whereas our exact 38-state LOO SE is `9.37` and `B = 2,000` SplitMix64 SE is `9.38`).
4. **Frank-Wolfe vs. active-set/interior-point QP & diagnostics:** Following `synth-inference/synthdid`, the solver runs 100-iter FW → `sparsify` → up to 10,000-iter FW without returning per-iteration iteration counts or KKT residuals in the binary output. On nearly unregularized SC (`zeta = 1e-6 * sigma`), Frank-Wolfe's `O(1/t)` tail hits `max_iter = 10,000`, producing a `0.106` packs/capita gap vs. the exact unsparsified KKT QP (`-19.62` vs `-19.51`).
5. **Input bounds & binary constraints:** All native binaries enforce `3 <= N, T <= 100,000`, `1 <= N0 < N`, `2 <= T0 < T`, `N0*(T0-1) >= 2`, `N*T <= 100,000,000`, `B <= 10,000,000`, payload length `>= 64 + 8*N*T`, and reject non-finite (`NaN`/`Inf`) entries cleanly with non-zero exit codes. `dist/synthdid_arm64` targets macOS Apple Silicon (`arm64` Mach-O, XNU `svc #0x80`, minimal `LC_LOAD_DYLIB libSystem.B.dylib` header with `0` imported symbols); Linux `aarch64` or x86-64 hosts should compile `baselines/c/synthdid_c_simd.c` or `baselines/c/synthdid_c.c`.

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (synthdid-silicon):** **Modest single-core win (`1.17×` vs matched NEON-C / LLVM; `2.02×` vs strict scalar C), but Rust / C with explicit NEON intrinsics remains the pragmatic default for production.** After eliminating the Apple Silicon `eor.16b` zero-idiom false dependencies and loop/reduction handicaps (which previously held raw ARM64 at `0.80×`), raw ARM64+NEON beats matched quad-column NEON-C by `1.17×` on `B=200` (`1.15×` on `B=2,000`, `1.16×` on `B=0`) via post-indexed 5-pointer `ldp q` scheduling, pairwise `faddp.2d` reductions, and 4-wide 2-accumulator updates in `16.25 KiB` with `0` imports. Even so, `85%+` of the total `46.5×` speedup over Python comes from native compilation + quad-column NEON blocking, and Rust/C (`rustc -C opt-level=3 -C target-cpu=native` / `clang -O3 -mcpu=native`) adds compile-time safety, `x86_64`/Linux portability, and trivial multi-core placebo scaling.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | C Strict IEEE-754 (`-O3 -mcpu=native`) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`Prop 99 SDID B=200 + 38 Exact Placebos (239 solves)`) | **`133.77 ms (1.63 ms B=0)`** (`1.00×`) | `156.93 ms (1.89 ms B=0)` (**`1.17×`** slower) | `269.71 ms (3.29 ms B=0)` (`2.02×` slower) | Python NumPy FW: `6,226.55 ms` (`46.5×` slower) |
| **Binary Footprint & Imports** | **`16,635 B`**, `174` NEON/Q ops, **`0` libc/libm imports** | `34,176 B` (`clang`/LLVM; same backend as `rustc`) | `34,168 B` (`33.37 KiB`, `libc`/`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.

---

## License

MIT — see [`LICENSE`](LICENSE).
