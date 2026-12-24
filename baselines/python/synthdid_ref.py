"""Independent Python reference & SciPy QP oracle for Synthetic DiD / SC / DiD + Placebo Inference."""

from __future__ import annotations

import math
import pathlib
import struct
import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

MAGIC_IN = 0x5344494453494C31
MAGIC_OUT = 0x53444F5554303031
MASK64 = (1 << 64) - 1


@dataclass
class SynthdidResult:
    N0: int
    T0: int
    B_placebo: int
    n_exact: int
    tau_sdid: float
    tau_sc: float
    tau_did: float
    noise_level: float
    zeta_omega: float
    zeta_lambda: float
    se_exact: float
    se_placebo: float
    exact_mean: float
    placebo_mean: float
    compute_ticks: int
    omega_sdid: np.ndarray
    lambda_sdid: np.ndarray
    omega_sc: np.ndarray
    exact_taus: np.ndarray
    placebo_taus: np.ndarray


def read_input_bin(path: pathlib.Path) -> tuple[np.ndarray, int, int, int, int, int]:
    raw = path.read_bytes()
    magic, N, T, N0, T0, B_placebo, seed, flags = struct.unpack_from("<8Q", raw, 0)
    if magic != MAGIC_IN:
        raise ValueError(f"Bad input magic: {hex(magic)}")
    Y = np.frombuffer(raw, dtype="<f8", offset=64, count=N * T).reshape(N, T).copy()
    return Y, N0, T0, B_placebo, seed, flags


def read_output_bin(path: pathlib.Path) -> SynthdidResult:
    raw = path.read_bytes()
    (
        magic,
        N0,
        T0,
        B_run,
        n_exact,
        tau_sdid,
        tau_sc,
        tau_did,
        noise_level,
        zeta_omega,
        zeta_lambda,
        se_exact,
        se_placebo,
        exact_mean,
        placebo_mean,
        compute_ticks,
    ) = struct.unpack_from("<5Q10dQ", raw, 0)
    if magic != MAGIC_OUT:
        raise ValueError(f"Bad output magic: {hex(magic)}")
    off = 128

    def take(count: int) -> np.ndarray:
        nonlocal off
        arr = np.frombuffer(raw, dtype="<f8", offset=off, count=count).copy()
        off += count * 8
        return arr

    omega_sdid = take(N0)
    lambda_sdid = take(T0)
    omega_sc = take(N0)
    exact_taus = take(n_exact)
    placebo_taus = take(B_run)
    return SynthdidResult(
        N0=N0,
        T0=T0,
        B_placebo=B_run,
        n_exact=n_exact,
        tau_sdid=tau_sdid,
        tau_sc=tau_sc,
        tau_did=tau_did,
        noise_level=noise_level,
        zeta_omega=zeta_omega,
        zeta_lambda=zeta_lambda,
        se_exact=se_exact,
        se_placebo=se_placebo,
        exact_mean=exact_mean,
        placebo_mean=placebo_mean,
        compute_ticks=compute_ticks,
        omega_sdid=omega_sdid,
        lambda_sdid=lambda_sdid,
        omega_sc=omega_sc,
        exact_taus=exact_taus,
        placebo_taus=placebo_taus,
    )


def splitmix64_next(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    z = (z ^ (z >> 31)) & MASK64
    return state, z


def collapsed_form(Y: np.ndarray, N0: int, T0: int) -> np.ndarray:
    Yc = np.empty((N0 + 1, T0 + 1), dtype=np.float64)
    Yc[:N0, :T0] = Y[:N0, :T0]
    Yc[:N0, T0] = Y[:N0, T0:].mean(axis=1)
    Yc[N0, :T0] = Y[N0:, :T0].mean(axis=0)
    Yc[N0, T0] = Y[N0:, T0:].mean()
    return Yc


def sparsify(v: np.ndarray) -> np.ndarray:
    out = v.copy()
    out[out <= out.max() * 0.25] = 0.0
    s = float(out.sum())
    if s > 0.0:
        out /= s
    return out


def fw_solve(
    M: np.ndarray,
    zeta: float,
    intercept: bool,
    x_init: np.ndarray | None,
    min_dec_sq: float,
    max_iter: int,
) -> np.ndarray:
    R, Cp1 = M.shape
    C = Cp1 - 1
    Mw = M - M.mean(axis=0, keepdims=True) if intercept else M.copy()
    A = Mw[:, :C]
    b = Mw[:, C]
    x = np.full(C, 1.0 / C, dtype=np.float64) if x_init is None else x_init.copy()
    zeta2 = zeta * zeta
    eta = R * zeta2
    Ax = A @ x
    prev_val = 0.0
    for t in range(max_iter):
        err = Ax - b
        half_grad = A.T @ err + eta * x
        i = int(np.argmin(half_grad))
        dot_gx = float(np.dot(half_grad, x))
        sum_x2 = float(np.dot(x, x))
        d_err = A[:, i] - Ax
        sum_derr2 = float(np.dot(d_err, d_err))
        sum_dx2 = sum_x2 + 1.0 - 2.0 * float(x[i])
        denom = sum_derr2 + eta * sum_dx2
        if denom > 0.0:
            step = (dot_gx - float(half_grad[i])) / denom
            if step < 0.0:
                step = 0.0
            elif step > 1.0:
                step = 1.0
            x *= 1.0 - step
            x[i] += step
            if (t & 63) != 63:
                Ax = Ax + step * d_err
            else:
                Ax = A @ x
        err2 = Ax - b
        val = zeta2 * float(np.dot(x, x)) + float(np.dot(err2, err2)) / R
        if t >= 1 and (prev_val - val) <= min_dec_sq:
            break
        prev_val = val
    return x


def fit_sdid_core(
    Y: np.ndarray,
    N0: int,
    T0: int,
    zeta_omega: float,
    zeta_lambda: float,
    min_dec_sq: float,
    warm_om: np.ndarray | None = None,
    warm_lam: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    Yc = collapsed_form(Y, N0, T0)
    lam = fw_solve(Yc[:N0, :], zeta_lambda, True, warm_lam, min_dec_sq, 100)
    lam = fw_solve(Yc[:N0, :], zeta_lambda, True, sparsify(lam), min_dec_sq, 10000)
    om = fw_solve(Yc[:, :T0].T, zeta_omega, True, warm_om, min_dec_sq, 100)
    om = fw_solve(Yc[:, :T0].T, zeta_omega, True, sparsify(om), min_dec_sq, 10000)

    treated_diff = float(Yc[N0, T0] - np.dot(Yc[N0, :T0], lam))
    ctrl_diffs = Yc[:N0, T0] - Yc[:N0, :T0] @ lam
    tau = treated_diff - float(np.dot(om, ctrl_diffs))
    return tau, om, lam


def sum_normalize(v: np.ndarray) -> np.ndarray:
    s = float(v.sum())
    if s > 0.0:
        return v / s
    return np.full_like(v, 1.0 / len(v))


def run_reference(
    Y: np.ndarray,
    N0: int,
    T0: int,
    B_placebo: int = 200,
    seed: int = 202109901,
    flags: int = 3,
) -> tuple[SynthdidResult, float]:
    N, T = Y.shape
    N1, T1 = N - N0, T - T0
    t0 = time.perf_counter()

    diffs = np.diff(Y[:N0, :T0], axis=1)
    noise_level = float(np.std(diffs, ddof=1))
    zeta_omega = math.sqrt(math.sqrt(float(N1 * T1))) * noise_level
    zeta_lambda = 1e-6 * noise_level
    min_dec = 1e-5 * noise_level
    min_dec_sq = min_dec * min_dec

    tau_sdid, omega_sdid, lambda_sdid = fit_sdid_core(
        Y, N0, T0, zeta_omega, zeta_lambda, min_dec_sq
    )

    tau_sc = 0.0
    tau_did = 0.0
    omega_sc = np.zeros(N0, dtype=np.float64)
    if flags & 2:
        Yc = collapsed_form(Y, N0, T0)
        tau_did = float(
            (Yc[N0, T0] - Yc[N0, :T0].mean()) - (Yc[:N0, T0].mean() - Yc[:N0, :T0].mean())
        )
        om_sc = fw_solve(Yc[:, :T0].T, zeta_lambda, False, None, min_dec_sq, 100)
        omega_sc = fw_solve(Yc[:, :T0].T, zeta_lambda, False, sparsify(om_sc), min_dec_sq, 10000)
        tau_sc = float(Yc[N0, T0] - np.dot(omega_sc, Yc[:N0, T0]))

    n_exact = N0 if ((flags & 1) and N1 == 1 and N0 > 1) else 0
    exact_taus = np.zeros(n_exact, dtype=np.float64)
    exact_mean = 0.0
    se_exact = 0.0
    if n_exact > 0:
        for k in range(N0):
            perm = [i for i in range(N0) if i != k] + [k]
            warm_om = sum_normalize(omega_sdid[perm[:-1]])
            exact_taus[k], _, _ = fit_sdid_core(
                Y[perm, :], N0 - 1, T0, zeta_omega, zeta_lambda, min_dec_sq, warm_om, lambda_sdid
            )
        exact_mean = float(exact_taus.mean())
        se_exact = float(np.sqrt(np.mean((exact_taus - exact_mean) ** 2)))

    B_run = B_placebo if (B_placebo > 0 and N0 > N1) else 0
    placebo_taus = np.zeros(B_run, dtype=np.float64)
    placebo_mean = 0.0
    se_placebo = 0.0
    if B_run > 0:
        rng = seed & MASK64
        N0_p = N0 - N1
        for b in range(B_run):
            perm = list(range(N0))
            for k in range(N0 - 1, 0, -1):
                rng, r = splitmix64_next(rng)
                j = r % (k + 1)
                perm[k], perm[j] = perm[j], perm[k]
            warm_om = sum_normalize(omega_sdid[perm[:N0_p]])
            placebo_taus[b], _, _ = fit_sdid_core(
                Y[perm, :], N0_p, T0, zeta_omega, zeta_lambda, min_dec_sq, warm_om, lambda_sdid
            )
        placebo_mean = float(placebo_taus.mean())
        se_placebo = float(np.sqrt(np.mean((placebo_taus - placebo_mean) ** 2)))

    elapsed_s = time.perf_counter() - t0
    res = SynthdidResult(
        N0=N0,
        T0=T0,
        B_placebo=B_run,
        n_exact=n_exact,
        tau_sdid=tau_sdid,
        tau_sc=tau_sc,
        tau_did=tau_did,
        noise_level=noise_level,
        zeta_omega=zeta_omega,
        zeta_lambda=zeta_lambda,
        se_exact=se_exact,
        se_placebo=se_placebo,
        exact_mean=exact_mean,
        placebo_mean=placebo_mean,
        compute_ticks=int(elapsed_s * 1e9),
        omega_sdid=omega_sdid,
        lambda_sdid=lambda_sdid,
        omega_sc=omega_sc,
        exact_taus=exact_taus,
        placebo_taus=placebo_taus,
    )
    return res, elapsed_s


def solve_simplex_qp_kkt(
    M: np.ndarray,
    zeta: float,
    intercept: bool,
    ftol: float = 1e-13,
    kkt_tol: float = 1e-10,
) -> tuple[np.ndarray, bool, float]:
    """Solve min_{x in Delta_C} (1/R)||A x - b||_2^2 + zeta^2 ||x||_2^2 independently of FW.

    Uses Frobenius-scaled SciPy SLSQP (with analytical objective and simplex-constraint
    Jacobians) followed by exact active-set KKT linear-system polishing so every solve
    returns `success=True` and a certified simplex KKT duality gap `< kkt_tol`.
    """
    R, Cp1 = M.shape
    C = Cp1 - 1
    Mw = M - M.mean(axis=0, keepdims=True) if intercept else M.copy()
    A, b = Mw[:, :C], Mw[:, C]

    scale = float(np.linalg.norm(A, "fro")) / math.sqrt(float(R))
    if scale == 0.0:
        scale = 1.0
    As, bs, zs = A / scale, b / scale, zeta / scale

    H = (2.0 / R) * (As.T @ As) + 2.0 * (zs * zs) * np.eye(C)
    c = -(2.0 / R) * (As.T @ bs)
    b2 = float(np.dot(bs, bs)) / R

    def obj(x: np.ndarray) -> float:
        return 0.5 * float(x @ (H @ x)) + float(c @ x) + b2

    def jac(x: np.ndarray) -> np.ndarray:
        return H @ x + c

    ones_c = np.ones(C, dtype=np.float64)
    res = minimize(
        obj,
        np.full(C, 1.0 / C, dtype=np.float64),
        jac=jac,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * C,
        constraints=[
            {"type": "eq", "fun": lambda x: float(np.sum(x) - 1.0), "jac": lambda _x: ones_c}
        ],
        options={"ftol": ftol, "maxiter": 2000},
    )
    if not res.success:
        raise RuntimeError(f"SciPy SLSQP failed to converge: {res.message}")

    x = np.clip(res.x, 0.0, 1.0)
    x /= float(x.sum())

    # Exact active-set KKT polish on the scaled quadratic program
    for _ in range(64):
        g = H @ x + c
        kkt_gap = float(np.dot(g, x) - np.min(g))
        if kkt_gap < 1e-13:
            break
        active = x > 1e-14
        inactive = ~active
        if np.any(inactive):
            nu_est = float(np.dot(g[active], x[active])) if np.any(active) else float(np.min(g))
            inact_idx = np.where(inactive)[0]
            min_inact = int(inact_idx[int(np.argmin(g[inact_idx]))])
            if g[min_inact] < nu_est - 1e-13:
                active[min_inact] = True
        idx = np.where(active)[0]
        k = len(idx)
        kkt_mat = np.zeros((k + 1, k + 1), dtype=np.float64)
        kkt_mat[:k, :k] = H[np.ix_(idx, idx)]
        kkt_mat[:k, k] = 1.0
        kkt_mat[k, :k] = 1.0
        rhs = np.zeros(k + 1, dtype=np.float64)
        rhs[:k] = -c[idx]
        rhs[k] = 1.0
        sol = np.linalg.solve(kkt_mat, rhs)
        x_cand = np.zeros(C, dtype=np.float64)
        x_cand[idx] = sol[:k]
        if np.all(x_cand >= -1e-15):
            x = np.maximum(x_cand, 0.0)
            x /= float(x.sum())
        else:
            d = x_cand - x
            neg = (d < 0.0) & (x > 0.0)
            alpha = float(np.min(-x[neg] / d[neg]))
            x = x + alpha * d
            x[x < 1e-15] = 0.0
            x /= float(x.sum())

    g_final = H @ x + c
    kkt_gap = float(np.dot(g_final, x) - np.min(g_final))
    if kkt_gap > kkt_tol:
        raise RuntimeError(f"Simplex QP KKT gap {kkt_gap:.3e} exceeds tolerance {kkt_tol:.3e}")
    return x, bool(res.success), kkt_gap


def scipy_qp_oracle(Y: np.ndarray, N0: int, T0: int) -> dict[str, float | bool | int]:
    """Independent KKT-certified SciPy SLSQP + active-set QP oracle (non-Frank-Wolfe)."""
    N, T = Y.shape
    N1, T1 = N - N0, T - T0
    diffs = np.diff(Y[:N0, :T0], axis=1)
    noise_level = float(np.std(diffs, ddof=1))
    zeta_omega = ((N1 * T1) ** 0.25) * noise_level
    zeta_lambda = 1e-6 * noise_level
    Yc = collapsed_form(Y, N0, T0)

    lam, ok_lam, kkt_lam = solve_simplex_qp_kkt(Yc[:N0, :], zeta_lambda, True)
    om, ok_om, kkt_om = solve_simplex_qp_kkt(Yc[:, :T0].T, zeta_omega, True)
    tau_sdid = float(
        (Yc[N0, T0] - np.dot(Yc[N0, :T0], lam))
        - np.dot(om, Yc[:N0, T0] - Yc[:N0, :T0] @ lam)
    )
    om_sc, ok_sc, kkt_sc = solve_simplex_qp_kkt(Yc[:, :T0].T, zeta_lambda, False)
    tau_sc = float(Yc[N0, T0] - np.dot(om_sc, Yc[:N0, T0]))
    all_ok = ok_lam and ok_om and ok_sc
    return {
        "tau_sdid_qp": tau_sdid,
        "tau_sc_qp": tau_sc,
        "all_converged": all_ok,
        "n_solves": 3,
        "n_failed": 0 if all_ok else int(not ok_lam) + int(not ok_om) + int(not ok_sc),
        "max_kkt_gap": max(kkt_lam, kkt_om, kkt_sc),
        "lam_kkt_gap": kkt_lam,
        "om_kkt_gap": kkt_om,
        "sc_kkt_gap": kkt_sc,
    }
