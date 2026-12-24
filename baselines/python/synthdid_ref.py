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


def scipy_qp_oracle(Y: np.ndarray, N0: int, T0: int) -> dict[str, float]:
    """Independent SciPy SLSQP quadratic-program solver (non-FW independent oracle)."""
    N, T = Y.shape
    N1, T1 = N - N0, T - T0
    diffs = np.diff(Y[:N0, :T0], axis=1)
    noise_level = float(np.std(diffs, ddof=1))
    zeta_omega = ((N1 * T1) ** 0.25) * noise_level
    zeta_lambda = 1e-6 * noise_level
    Yc = collapsed_form(Y, N0, T0)

    def solve_qp(M: np.ndarray, zeta: float, intercept: bool) -> np.ndarray:
        R, Cp1 = M.shape
        C = Cp1 - 1
        Mw = M - M.mean(axis=0, keepdims=True) if intercept else M.copy()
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
            options={"ftol": 1e-15, "maxiter": 2000},
        )
        return res.x

    lam = solve_qp(Yc[:N0, :], zeta_lambda, True)
    om = solve_qp(Yc[:, :T0].T, zeta_omega, True)
    tau_sdid = float(
        (Yc[N0, T0] - np.dot(Yc[N0, :T0], lam))
        - np.dot(om, Yc[:N0, T0] - Yc[:N0, :T0] @ lam)
    )
    om_sc = solve_qp(Yc[:, :T0].T, zeta_lambda, False)
    tau_sc = float(Yc[N0, T0] - np.dot(om_sc, Yc[:N0, T0]))
    return {"tau_sdid_qp": tau_sdid, "tau_sc_qp": tau_sc}
