#!/usr/bin/env python3
"""Raw ARM64 + 128-bit NEON FP64 Mach-O executable generator for Synthetic DiD & Placebo Inference.

Emits dist/synthdid_arm64 directly from 32-bit AArch64 machine-code words:
  - Zero clang, zero as, zero ld, zero libc/libm function calls (direct XNU svc #0x80)
  - Quad-column 8-accumulator 128-bit NEON FP64 Frank-Wolfe simplex solver
  - Exact Arkhangelsky et al. (2021, AER) SDID + Abadie SC + Classic DiD
  - Exact leave-one-control-in-space placebos + seeded SplitMix64 Algorithm 4 Placebo SE
  - Hardware CNTVCT_EL0 compute-only cycle timing (~41.7 ns tick resolution at 24 MHz)
"""

from __future__ import annotations

import pathlib

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    emit_exit,
    emit_mmap_anon,
    emit_open_lseek_mmap_ro_subroutine,
    emit_print_f64_subroutine,
    emit_print_newline,
    emit_print_u64_subroutine,
    emit_write_file_subroutine,
    emit_write_literal,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_BIN = ROOT / "dist" / "synthdid_arm64"

MAGIC_IN = 0x5344494453494C31  # "SDIDSIL1"
MAGIC_OUT = 0x53444F5554303031  # "SDOUT001"
MAX_PANEL_DIM = 100_000
MAX_PANEL_CELLS = 100_000_000
MAX_B_PLACEBO = 10_000_000

# Context struct offsets from x19 (all 8-byte aligned)
CTX_Y_PTR = 0
CTX_N = 8
CTX_T = 16
CTX_N0 = 24
CTX_T0 = 32
CTX_N1 = 40
CTX_T1 = 48
CTX_B_RUN = 56
CTX_SEED = 64
CTX_FLAGS = 72
CTX_N_EXACT = 80
CTX_OUT_PATH = 88
CTX_NOISE = 96
CTX_ZETA_OM = 104
CTX_ZETA_LAM = 112
CTX_MIN_DEC_SQ = 120
CTX_TAU_SDID = 128
CTX_TAU_SC = 136
CTX_TAU_DID = 144
CTX_SE_EXACT = 152
CTX_SE_PLACEBO = 160
CTX_EXACT_MEAN = 168
CTX_PLACEBO_MEAN = 176
CTX_T_START = 184
CTX_COMPUTE_TICKS = 192
CTX_YC_PTR = 200
CTX_A_PTR = 208
CTX_B_PTR = 216
CTX_AX_PTR = 224
CTX_ERR_PTR = 232
CTX_OM_TMP = 240
CTX_LAM_TMP = 248
CTX_PERM_PTR = 256
CTX_WARM_OM = 264
CTX_OUT_BUF = 272
CTX_OUT_BYTES = 280
CTX_OMEGA_SDID = 288
CTX_LAMBDA_SDID = 296
CTX_OMEGA_SC = 304
CTX_EXACT_TAUS = 312
CTX_PLACEBO_TAUS = 320
CTX_HEADER_SIZE = 512


def _save_regs(asm: Arm64Asm, pairs: list[tuple[int, int]]) -> None:
    for r1, r2 in pairs:
        asm.stp_pre(r1, r2, SP, -16)


def _restore_regs(asm: Arm64Asm, pairs: list[tuple[int, int]]) -> None:
    for r1, r2 in reversed(pairs):
        asm.ldp_post(r1, r2, SP, 16)


def emit_parse_u64(asm: Arm64Asm) -> None:
    """Strictly parse ASCII decimal uint64 in x0 (<= MAX_B_PLACEBO) -> x0.

    Exits with code 2 on empty string, non-digit character, or value > MAX_B_PLACEBO.
    Clobbers x1-x4.
    """
    asm.label("_parse_u64")
    asm.mov(1, 0)  # ptr
    asm.movz(0, 0)  # acc = 0
    asm.movz(3, 10)
    asm.mov_imm64(4, MAX_B_PLACEBO)
    # Must have at least one digit
    asm.ldrb(2, 1, 0)
    asm.cbz(2, "_parse_u64_err")
    asm.label("_parse_u64_loop")
    asm.ldrb(2, 1, 0)
    asm.cbz(2, "_parse_u64_done")
    asm.sub_imm(2, 2, 48)
    asm.cmp_imm(2, 9)
    asm.b_cond("hi", "_parse_u64_err")
    asm.madd(0, 0, 3, 2)  # acc = acc * 10 + digit (cannot overflow since prev acc <= 1e7)
    asm.cmp(0, 4)
    asm.b_cond("hi", "_parse_u64_err")
    asm.add_imm(1, 1, 1)
    asm.b("_parse_u64_loop")
    asm.label("_parse_u64_err")
    emit_exit(asm, 2)
    asm.label("_parse_u64_done")
    asm.ret()


def emit_sparsify(asm: Arm64Asm) -> None:
    """In-place sparsify(v, n): zero entries <= max(v)/4, renormalize to sum=1.

    Input: x0 = v_ptr, x1 = n. Clobbers x2-x4, d0-d4.
    """
    asm.label("_sparsify")
    asm.cbz(1, "_sparsify_ret")
    # Pass 1: find max
    asm.ldr_d(0, 0, 0)  # d0 = mx
    asm.movz(2, 1)  # i = 1
    asm.label("_sp_max_loop")
    asm.cmp(2, 1)
    asm.b_cond("hs", "_sp_max_done")
    asm.ldr_d_reg_lsl3(1, 0, 2)
    asm.fcmp_d(1, 0)
    asm.fcsel_d(0, 1, 0, "gt")
    asm.add_imm(2, 2, 1)
    asm.b("_sp_max_loop")
    asm.label("_sp_max_done")

    # thresh = mx * 0.25
    asm.ldr_d_lit(2, "c_quarter")
    asm.fmul_d(0, 0, 2)  # d0 = thresh
    asm.ldr_d_lit(3, "c_zero")  # d3 = 0.0
    asm.fmov_d(4, 3)  # d4 = sum = 0.0

    # Pass 2: zero <= thresh, accumulate sum
    asm.movz(2, 0)
    asm.label("_sp_zero_loop")
    asm.cmp(2, 1)
    asm.b_cond("hs", "_sp_zero_done")
    asm.ldr_d_reg_lsl3(1, 0, 2)
    asm.fcmp_d(1, 0)
    asm.b_cond("gt", "_sp_keep")
    asm.str_d_reg_lsl3(3, 0, 2)
    asm.b("_sp_zero_next")
    asm.label("_sp_keep")
    asm.fadd_d(4, 4, 1)
    asm.label("_sp_zero_next")
    asm.add_imm(2, 2, 1)
    asm.b("_sp_zero_loop")
    asm.label("_sp_zero_done")

    # Pass 3: divide by sum if sum > 0
    asm.fcmp_d_zero(4)
    asm.b_cond("le", "_sparsify_ret")
    asm.ldr_d_lit(2, "c_one")
    asm.fdiv_d(4, 2, 4)  # d4 = 1.0 / sum
    asm.movz(2, 0)
    asm.label("_sp_norm_loop")
    asm.cmp(2, 1)
    asm.b_cond("hs", "_sparsify_ret")
    asm.ldr_d_reg_lsl3(1, 0, 2)
    asm.fmul_d(1, 1, 4)
    asm.str_d_reg_lsl3(1, 0, 2)
    asm.add_imm(2, 2, 1)
    asm.b("_sp_norm_loop")
    asm.label("_sparsify_ret")
    asm.ret()


def emit_compute_Ax(asm: Arm64Asm) -> None:
    """Compute Ax = A @ x using 128-bit NEON FP64 SIMD (column-major A, even R_pad).

    Input: x0 = A_ptr, x1 = x_ptr, x2 = Ax_ptr, x3 = R_pad (even), x4 = C.
    Preserves x19-x28, d8-d15. Clobbers x5-x10, v0-v5.
    """
    asm.label("_compute_Ax")
    # Zero Ax[0..R_pad-1] via 128-bit NEON (bottom-tested)
    asm.movi_2d_zero(0)
    asm.mov(5, 2)  # ptr = Ax
    asm.lsr_imm(6, 3, 1)  # n_vec2 = R_pad / 2
    asm.cbz(6, "_cax_zero_done")
    asm.label("_cax_zero_loop")
    asm.str_q_post(0, 5, 16)
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", "_cax_zero_loop")
    asm.label("_cax_zero_done")

    asm.cbz(4, "_cax_done")
    # Column stride in bytes = R_pad * 8
    asm.lsl_imm(7, 3, 3)  # x7 = col_stride_bytes
    asm.mov(8, 0)  # x8 = col_ptr
    asm.movz(9, 0)  # j = 0
    asm.label("_cax_col_loop")
    asm.ldr_d_reg_lsl3(1, 1, 9)  # d1 = x[j]
    asm.fcmp_d_zero(1)
    asm.b_cond("eq", "_cax_col_next")

    asm.mov(5, 2)  # ax_p = Ax
    asm.mov(10, 8)  # c_p = col_ptr
    asm.lsr_imm(6, 3, 2)  # n_vec4 = R_pad / 4
    asm.cbz(6, "_cax_v4_done")
    asm.label("_cax_v4_loop")
    asm.ldp_q(2, 3, 5, 0)
    asm.ldp_q_post(4, 5, 10, 32)
    asm.fmla_2d_elem0(2, 4, 1)
    asm.fmla_2d_elem0(3, 5, 1)
    asm.stp_q_post(2, 3, 5, 32)
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", "_cax_v4_loop")
    asm.label("_cax_v4_done")

    asm.tbz(3, 1, "_cax_col_next")  # if (R_pad & 2) == 0, done
    asm.ldr_q(2, 5, 0)
    asm.ldr_q(4, 10, 0)
    asm.fmla_2d_elem0(2, 4, 1)
    asm.str_q(2, 5, 0)

    asm.label("_cax_col_next")
    asm.add(8, 8, 7)
    asm.add_imm(9, 9, 1)
    asm.cmp(9, 4)
    asm.b_cond("lo", "_cax_col_loop")
    asm.label("_cax_done")
    asm.ret()


def emit_demean_col(asm: Arm64Asm) -> None:
    """Demean a 16B-aligned padded column col[0..R-1] in place via NEON, keeping col[R]=0 if odd.

    Input: x0 = col_ptr, x1 = R, x2 = R_pad (even), d0 = inv_R.
    Clobbers x3-x5, v1-v4.
    """
    asm.label("_demean_col")
    asm.movi_2d_zero(1)  # sum_v = 0
    asm.mov(3, 0)
    asm.lsr_imm(4, 2, 1)  # R_pad / 2
    asm.cbz(4, "_dm_sum_done")
    asm.label("_dm_sum_loop")
    asm.ldr_q_post(2, 3, 16)
    asm.fadd_2d(1, 1, 2)
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", "_dm_sum_loop")
    asm.label("_dm_sum_done")
    asm.faddp_d(1, 1)  # d1 = total sum
    asm.fmul_d(1, 1, 0)  # d1 = mu = sum * inv_R
    asm.dup_2d_elem0(1, 1)  # v1.2d = [mu, mu]

    asm.mov(3, 0)
    asm.lsr_imm(4, 2, 1)
    asm.cbz(4, "_dm_sub_done")
    asm.label("_dm_sub_loop")
    asm.ldr_q(2, 3, 0)
    asm.fsub_2d(2, 2, 1)
    asm.str_q_post(2, 3, 16)
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", "_dm_sub_loop")
    asm.label("_dm_sub_done")

    asm.cmp(2, 1)
    asm.b_cond("eq", "_dm_ret")
    asm.str_reg_lsl3(31, 0, 1)  # col[R] = 0.0 (XZR)
    asm.label("_dm_ret")
    asm.ret()


def emit_fw_solve(asm: Arm64Asm) -> None:
    """Frank-Wolfe simplex solver with exact line search in quad-column 8-accumulator NEON FP64.

    Input:
      x0 = R, x1 = R_pad (even), x2 = C, x3 = C_pad (even),
      x4 = intercept (0|1), x5 = x_ptr, x6 = max_iter, d0 = zeta.
    Reads ctx (x19): A_ptr, b_ptr, Ax_ptr, err_ptr, min_dec_sq.
    """
    asm.label("_fw_solve")
    _save_regs(asm, [(FP, LR), (20, 21), (22, 23), (24, 25), (26, 27), (19, 28)])
    asm.sub_imm(SP, SP, 64)
    asm.stp_d(8, 9, SP, 0)
    asm.stp_d(10, 11, SP, 16)
    asm.stp_d(12, 13, SP, 32)
    asm.stp_d(14, 15, SP, 48)

    # Callee-saved assignments:
    # x20 = R, x21 = R_pad, x22 = C, x23 = C_pad, x24 = x_ptr, x25 = max_iter
    # x26 = A_ptr, x27 = col_stride (R_pad * 8), x28 = iter t
    # d8  = zeta2, d9 = eta (R * zeta2), d10 = inv_R, d11 = prev_val, d12 = min_dec_sq
    asm.mov(20, 0)
    asm.mov(21, 1)
    asm.mov(22, 2)
    asm.mov(23, 3)
    asm.mov(24, 5)
    asm.mov(25, 6)
    asm.ldr(26, 19, CTX_A_PTR)
    asm.lsl_imm(27, 21, 3)  # col_stride = R_pad * 8

    asm.fmul_d(8, 0, 0)  # d8 = zeta^2
    asm.ucvtf_d_x(13, 20)  # d13 = (double)R
    asm.fmul_d(9, 13, 8)  # d9 = eta = R * zeta^2
    asm.ldr_d_lit(14, "c_one")
    asm.fdiv_d(10, 14, 13)  # d10 = inv_R = 1.0 / R
    asm.ldr_d(12, 19, CTX_MIN_DEC_SQ)  # d12 = min_dec_sq
    asm.ldr_d_lit(11, "c_zero")  # d11 = prev_val = 0.0

    # Optional column demeaning when intercept != 0
    asm.cbz(4, "_fw_no_intercept")
    asm.mov(28, 26)  # col_ptr
    asm.movz(15, 0)  # j = 0 (use x15 across _demean_col? Wait _demean_col clobbers x3-x5 only!)
    asm.label("_fw_dm_loop")
    asm.cmp(15, 22)
    asm.b_cond("hs", "_fw_dm_b")
    asm.mov(0, 28)
    asm.mov(1, 20)
    asm.mov(2, 21)
    asm.fmov_d(0, 10)
    asm.bl("_demean_col")
    asm.add(28, 28, 27)
    asm.add_imm(15, 15, 1)
    asm.b("_fw_dm_loop")
    asm.label("_fw_dm_b")
    asm.ldr(0, 19, CTX_B_PTR)
    asm.mov(1, 20)
    asm.mov(2, 21)
    asm.fmov_d(0, 10)
    asm.bl("_demean_col")
    asm.label("_fw_no_intercept")

    # Zero x[C] if C_pad > C
    asm.cmp(23, 22)
    asm.b_cond("eq", "_fw_xpad_ok")
    asm.ldr_d_lit(0, "c_zero")
    asm.str_d_reg_lsl3(0, 24, 22)
    asm.label("_fw_xpad_ok")

    # Initial Ax = A @ x
    asm.mov(0, 26)
    asm.mov(1, 24)
    asm.ldr(2, 19, CTX_AX_PTR)
    asm.mov(3, 21)
    asm.mov(4, 22)
    asm.bl("_compute_Ax")

    # Main FW loop: x28 = t = 0 .. max_iter - 1 (bottom-tested)
    asm.cbz(25, "_fw_done")
    asm.movz(28, 0)
    asm.label("_fw_iter_loop")

    # 1. err[r] = Ax[r] - b[r] (4-wide NEON 2D, bottom-tested)
    asm.ldr(0, 19, CTX_AX_PTR)
    asm.ldr(1, 19, CTX_B_PTR)
    asm.ldr(2, 19, CTX_ERR_PTR)
    asm.lsr_imm(3, 21, 2)  # R_pad / 4
    asm.cbz(3, "_fw_err_tail")
    asm.label("_fw_err_v4")
    asm.ldp_q_post(0, 1, 0, 32)
    asm.ldp_q_post(2, 3, 1, 32)
    asm.fsub_2d(0, 0, 2)
    asm.fsub_2d(1, 1, 3)
    asm.stp_q_post(0, 1, 2, 32)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_fw_err_v4")
    asm.label("_fw_err_tail")
    asm.tbz(21, 1, "_fw_err_done")
    asm.ldr_q(0, 0, 0)
    asm.ldr_q(2, 1, 0)
    asm.fsub_2d(0, 0, 2)
    asm.str_q(0, 2, 0)
    asm.label("_fw_err_done")

    # 2. Quad-column 8-accumulator NEON gradient scan over j = 0..C-1
    # d13 = min_g (+inf init -> branchless j==0!), x9 = best_i,
    # v26/v27 = vector dot_gx, v28/v29 = vector sum_x2, v30 = [eta, eta]
    asm.ldr_d_lit(13, "c_pos_inf")
    asm.movi_2d_zero(26)
    asm.movi_2d_zero(27)
    asm.movi_2d_zero(28)
    asm.movi_2d_zero(29)
    asm.dup_2d_elem0(30, 9)  # v30.2d = [eta, eta]
    asm.movz(9, 0)  # best_i = 0
    asm.movz(10, 0)  # j = 0
    asm.mov(11, 26)  # col_ptr = A
    asm.ldr(12, 19, CTX_ERR_PTR)  # err_base
    asm.lsl_imm(13, 27, 2)  # 4 * col_stride
    asm.lsr_imm(8, 22, 2)  # n_quad = C / 4
    asm.cbz(8, "_fw_grad_quad_done")

    # 4-column tile loop (bottom-tested)
    asm.label("_fw_grad_quad")
    asm.mov(0, 12)  # err_p
    asm.mov(1, 11)  # col0_p
    asm.add(2, 11, 27)  # col1_p
    asm.add(4, 2, 27)  # col2_p
    asm.add(5, 4, 27)  # col3_p
    asm.movi_2d_zero(0)  # acc0a
    asm.movi_2d_zero(1)  # acc0b
    asm.movi_2d_zero(2)  # acc1a
    asm.movi_2d_zero(3)  # acc1b
    asm.movi_2d_zero(4)  # acc2a
    asm.movi_2d_zero(5)  # acc2b
    asm.movi_2d_zero(6)  # acc3a
    asm.movi_2d_zero(7)  # acc3b

    asm.lsr_imm(3, 21, 2)  # R_pad / 4
    asm.cbz(3, "_fw_gq_v4_done")
    asm.label("_fw_gq_v4")
    asm.ldp_q_post(16, 17, 0, 32)  # err[r..r+3]
    asm.ldp_q_post(18, 19, 1, 32)  # col0[r..r+3]
    asm.ldp_q_post(20, 21, 2, 32)  # col1[r..r+3]
    asm.ldp_q_post(22, 23, 4, 32)  # col2[r..r+3]
    asm.ldp_q_post(24, 25, 5, 32)  # col3[r..r+3]
    asm.fmla_2d(0, 16, 18)
    asm.fmla_2d(1, 17, 19)
    asm.fmla_2d(2, 16, 20)
    asm.fmla_2d(3, 17, 21)
    asm.fmla_2d(4, 16, 22)
    asm.fmla_2d(5, 17, 23)
    asm.fmla_2d(6, 16, 24)
    asm.fmla_2d(7, 17, 25)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_fw_gq_v4")
    asm.label("_fw_gq_v4_done")

    asm.tbz(21, 1, "_fw_gq_red")
    asm.ldr_q(16, 0, 0)
    asm.ldr_q(18, 1, 0)
    asm.ldr_q(20, 2, 0)
    asm.ldr_q(22, 4, 0)
    asm.ldr_q(24, 5, 0)
    asm.fmla_2d(0, 16, 18)
    asm.fmla_2d(2, 16, 20)
    asm.fmla_2d(4, 16, 22)
    asm.fmla_2d(6, 16, 24)

    asm.label("_fw_gq_red")
    # Vector pairwise reduction + NEON dot_gx / sum_x2 accumulation (no 4-deep serial chain!)
    asm.fadd_2d(0, 0, 1)
    asm.fadd_2d(2, 2, 3)
    asm.fadd_2d(4, 4, 5)
    asm.fadd_2d(6, 6, 7)
    asm.faddp_2d(0, 0, 2)  # v0 = [dot0, dot1]
    asm.faddp_2d(4, 4, 6)  # v4 = [dot2, dot3]

    asm.add(6, 24, 10, shift_lsl=3)
    asm.ldp_q(16, 17, 6, 0)  # v16 = [x[j], x[j+1]], v17 = [x[j+2], x[j+3]]
    asm.fmla_2d(0, 16, 30)  # v0 = [g0, g1]
    asm.fmla_2d(4, 17, 30)  # v4 = [g2, g3]
    asm.fmla_2d(26, 0, 16)  # acc_gx_0 += [g0*x0, g1*x1]
    asm.fmla_2d(27, 4, 17)  # acc_gx_1 += [g2*x2, g3*x3]
    asm.fmla_2d(28, 16, 16)  # acc_x2_0 += [x0^2, x1^2]
    asm.fmla_2d(29, 17, 17)  # acc_x2_1 += [x2^2, x3^2]

    # Branchless 2-deep tournament min reduction (preserves lowest index on exact ties)
    asm.dup_d_elem1(2, 0)  # d2 = g1
    asm.dup_d_elem1(6, 4)  # d6 = g3
    asm.add_imm(14, 10, 1)  # j + 1
    asm.fcmp_d(2, 0)
    asm.fcsel_d(0, 2, 0, "lt")  # d0 = min(g0, g1)
    asm.csel(14, 14, 10, "lt")  # x14 = argmin(g0, g1)

    asm.add_imm(6, 10, 2)  # j + 2
    asm.add_imm(15, 10, 3)  # j + 3
    asm.fcmp_d(6, 4)
    asm.fcsel_d(4, 6, 4, "lt")  # d4 = min(g2, g3)
    asm.csel(15, 15, 6, "lt")  # x15 = argmin(g2, g3)

    asm.fcmp_d(4, 0)
    asm.fcsel_d(0, 4, 0, "lt")  # d0 = tile min
    asm.csel(14, 15, 14, "lt")  # x14 = tile argmin

    asm.fcmp_d(0, 13)
    asm.fcsel_d(13, 0, 13, "lt")  # global min_g
    asm.csel(9, 14, 9, "lt")  # global best_i

    asm.add_imm(10, 10, 4)
    asm.add(11, 11, 13)  # col_ptr += 4 * col_stride
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", "_fw_grad_quad")

    asm.label("_fw_grad_quad_done")
    asm.fadd_2d(26, 26, 27)
    asm.faddp_d(14, 26)  # d14 = dot_gx
    asm.fadd_2d(28, 28, 29)
    asm.faddp_d(15, 28)  # d15 = sum_x2

    # Remaining 0..3 columns: single-column loop (bottom-tested, branchless min)
    asm.sub(8, 22, 10)  # rem = C - j
    asm.cbz(8, "_fw_grad_done")
    asm.label("_fw_grad_single")
    asm.mov(0, 12)  # err_p
    asm.mov(1, 11)  # col_p
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(1)
    asm.lsr_imm(3, 21, 2)
    asm.cbz(3, "_fw_gt_v4_done")
    asm.label("_fw_gt_v4")
    asm.ldp_q_post(4, 5, 0, 32)
    asm.ldp_q_post(6, 7, 1, 32)
    asm.fmla_2d(0, 4, 6)
    asm.fmla_2d(1, 5, 7)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_fw_gt_v4")
    asm.label("_fw_gt_v4_done")
    asm.tbz(21, 1, "_fw_gt_red")
    asm.ldr_q(4, 0, 0)
    asm.ldr_q(6, 1, 0)
    asm.fmla_2d(0, 4, 6)
    asm.label("_fw_gt_red")
    asm.fadd_2d(0, 0, 1)
    asm.faddp_d(0, 0)
    asm.ldr_d_reg_lsl3(4, 24, 10)
    asm.fmadd_d(0, 9, 4, 0)
    asm.fmadd_d(14, 0, 4, 14)
    asm.fmadd_d(15, 4, 4, 15)
    asm.fcmp_d(0, 13)
    asm.fcsel_d(13, 0, 13, "lt")
    asm.csel(9, 10, 9, "lt")
    asm.add_imm(10, 10, 1)
    asm.add(11, 11, 27)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", "_fw_grad_single")

    asm.label("_fw_grad_done")
    # 3. Line search: sum_derr2 = sum((A[:, best_i] - Ax)^2) (4-wide 2-acc NEON, bottom-tested)
    asm.mul(10, 9, 27)
    asm.add(10, 26, 10)  # x10 = best_col_ptr
    asm.mov(0, 10)
    asm.ldr(1, 19, CTX_AX_PTR)
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(1)
    asm.lsr_imm(3, 21, 2)  # R_pad / 4
    asm.cbz(3, "_fw_derr_tail")
    asm.label("_fw_derr_v4")
    asm.ldp_q_post(2, 3, 0, 32)
    asm.ldp_q_post(4, 5, 1, 32)
    asm.fsub_2d(2, 2, 4)
    asm.fsub_2d(3, 3, 5)
    asm.fmla_2d(0, 2, 2)
    asm.fmla_2d(1, 3, 3)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_fw_derr_v4")
    asm.label("_fw_derr_tail")
    asm.tbz(21, 1, "_fw_derr_done")
    asm.ldr_q(2, 0, 0)
    asm.ldr_q(4, 1, 0)
    asm.fsub_2d(2, 2, 4)
    asm.fmla_2d(0, 2, 2)
    asm.label("_fw_derr_done")
    asm.fadd_2d(0, 0, 1)
    asm.faddp_d(0, 0)  # d0 = sum_derr2

    # sum_dx2 = sum_x2 + 1.0 - 2.0 * x[best_i]
    asm.ldr_d_reg_lsl3(1, 24, 9)  # d1 = x[best_i]
    asm.fmov_d_imm1(2)  # d2 = 1.0
    asm.fadd_d(3, 15, 2)  # sum_x2 + 1.0
    asm.fadd_d(4, 1, 1)  # 2.0 * x[best_i]
    asm.fsub_d(3, 3, 4)  # d3 = sum_dx2
    asm.fmadd_d(4, 9, 3, 0)  # d4 = denom = sum_derr2 + eta * sum_dx2

    asm.fcmp_d_zero(4)
    asm.b_cond("le", "_fw_denom_zero")

    # step = clamp((dot_gx - min_g) / denom, 0.0, 1.0)
    asm.fsub_d(5, 14, 13)
    asm.fdiv_d(5, 5, 4)  # d5 = step
    asm.movi_2d_zero(6)  # d6 = 0.0
    asm.fcmp_d(5, 6)
    asm.fcsel_d(5, 6, 5, "lt")  # max(0.0, step)
    asm.fcmp_d(5, 2)  # d2 = 1.0
    asm.fcsel_d(5, 2, 5, "gt")  # min(1.0, step)

    # Update x: x *= (1 - step); x[best_i] += step (4-wide NEON, bottom-tested)
    asm.fsub_d(6, 2, 5)  # d6 = 1.0 - step
    asm.mov(0, 24)
    asm.lsr_imm(3, 23, 2)  # C_pad / 4
    asm.cbz(3, "_fw_xupd_tail")
    asm.label("_fw_xupd_v4")
    asm.ldp_q(0, 1, 0, 0)
    asm.fmul_2d_elem0(0, 0, 6)
    asm.fmul_2d_elem0(1, 1, 6)
    asm.stp_q_post(0, 1, 0, 32)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_fw_xupd_v4")
    asm.label("_fw_xupd_tail")
    asm.tbz(23, 1, "_fw_xupd_done")
    asm.ldr_q(0, 0, 0)
    asm.fmul_2d_elem0(0, 0, 6)
    asm.str_q(0, 0, 0)
    asm.label("_fw_xupd_done")
    asm.ldr_d_reg_lsl3(0, 24, 9)
    asm.fadd_d(0, 0, 5)
    asm.str_d_reg_lsl3(0, 24, 9)

    # Check (t & 63) == 63 -> periodic exact Ax refresh
    asm.movz(11, 63)
    asm.and_reg(12, 28, 11)
    asm.cmp_imm(12, 63)
    asm.b_cond("eq", "_fw_refresh_Ax")

    # Incremental Ax + fused sum_err2 (4-wide 2-acc NEON, bottom-tested)
    asm.mov(0, 10)  # best_col
    asm.ldr(1, 19, CTX_AX_PTR)
    asm.ldr(2, 19, CTX_B_PTR)
    asm.movi_2d_zero(0)  # sum_err2_a = 0
    asm.movi_2d_zero(1)  # sum_err2_b = 0
    asm.lsr_imm(3, 21, 2)  # R_pad / 4
    asm.cbz(3, "_fw_inc_ax_tail")
    asm.label("_fw_inc_ax_v4")
    asm.ldp_q_post(2, 3, 0, 32)  # best_col
    asm.ldp_q(4, 6, 1, 0)  # Ax (preserve d5 = step)
    asm.ldp_q_post(16, 17, 2, 32)  # b
    asm.fsub_2d(2, 2, 4)  # d_err0 = best_col0 - Ax0
    asm.fsub_2d(3, 3, 6)  # d_err1 = best_col1 - Ax1
    asm.fmla_2d_elem0(4, 2, 5)  # Ax_new0
    asm.fmla_2d_elem0(6, 3, 5)  # Ax_new1
    asm.stp_q_post(4, 6, 1, 32)
    asm.fsub_2d(4, 4, 16)  # err_new0
    asm.fsub_2d(6, 6, 17)  # err_new1
    asm.fmla_2d(0, 4, 4)
    asm.fmla_2d(1, 6, 6)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_fw_inc_ax_v4")
    asm.label("_fw_inc_ax_tail")
    asm.tbz(21, 1, "_fw_inc_ax_done")
    asm.ldr_q(2, 0, 0)
    asm.ldr_q(4, 1, 0)
    asm.ldr_q(16, 2, 0)
    asm.fsub_2d(2, 2, 4)
    asm.fmla_2d_elem0(4, 2, 5)
    asm.str_q(4, 1, 0)
    asm.fsub_2d(4, 4, 16)
    asm.fmla_2d(0, 4, 4)
    asm.label("_fw_inc_ax_done")
    asm.fadd_2d(0, 0, 1)
    asm.faddp_d(0, 0)  # d0 = sum_err2
    asm.b("_fw_compute_sumx2")

    asm.label("_fw_refresh_Ax")
    asm.mov(0, 26)
    asm.mov(1, 24)
    asm.ldr(2, 19, CTX_AX_PTR)
    asm.mov(3, 21)
    asm.mov(4, 22)
    asm.bl("_compute_Ax")
    # Compute sum_err2 = sum((Ax - b)^2) (4-wide 2-acc NEON, bottom-tested)
    asm.ldr(1, 19, CTX_AX_PTR)
    asm.ldr(2, 19, CTX_B_PTR)
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(1)
    asm.lsr_imm(3, 21, 2)
    asm.cbz(3, "_fw_ref_err_tail")
    asm.label("_fw_ref_err_v4")
    asm.ldp_q_post(2, 3, 1, 32)
    asm.ldp_q_post(4, 5, 2, 32)
    asm.fsub_2d(2, 2, 4)
    asm.fsub_2d(3, 3, 5)
    asm.fmla_2d(0, 2, 2)
    asm.fmla_2d(1, 3, 3)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_fw_ref_err_v4")
    asm.label("_fw_ref_err_tail")
    asm.tbz(21, 1, "_fw_ref_err_done")
    asm.ldr_q(2, 1, 0)
    asm.ldr_q(4, 2, 0)
    asm.fsub_2d(2, 2, 4)
    asm.fmla_2d(0, 2, 2)
    asm.label("_fw_ref_err_done")
    asm.fadd_2d(0, 0, 1)
    asm.faddp_d(0, 0)  # d0 = sum_err2

    # Compute sum_x2_new via 4-wide 2-acc NEON over C_pad -> d1 (preserves d0 = sum_err2)
    asm.label("_fw_compute_sumx2")
    asm.mov(1, 24)
    asm.movi_2d_zero(1)
    asm.movi_2d_zero(6)
    asm.lsr_imm(3, 23, 2)
    asm.cbz(3, "_fw_sx2_tail")
    asm.label("_fw_sx2_v4")
    asm.ldp_q_post(2, 3, 1, 32)
    asm.fmla_2d(1, 2, 2)
    asm.fmla_2d(6, 3, 3)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_fw_sx2_v4")
    asm.label("_fw_sx2_tail")
    asm.tbz(23, 1, "_fw_sx2_done")
    asm.ldr_q(2, 1, 0)
    asm.fmla_2d(1, 2, 2)
    asm.label("_fw_sx2_done")
    asm.fadd_2d(1, 1, 6)
    asm.faddp_d(1, 1)  # d1 = sum_x2_new
    asm.b("_fw_eval_obj")

    # denom <= 0: sum_err2 from current Ax - b, sum_x2_new = sum_x2 (d15)
    asm.label("_fw_denom_zero")
    asm.ldr(1, 19, CTX_AX_PTR)
    asm.ldr(2, 19, CTX_B_PTR)
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(1)
    asm.lsr_imm(3, 21, 2)
    asm.cbz(3, "_fw_dz_tail")
    asm.label("_fw_dz_v4")
    asm.ldp_q_post(2, 3, 1, 32)
    asm.ldp_q_post(4, 5, 2, 32)
    asm.fsub_2d(2, 2, 4)
    asm.fsub_2d(3, 3, 5)
    asm.fmla_2d(0, 2, 2)
    asm.fmla_2d(1, 3, 3)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_fw_dz_v4")
    asm.label("_fw_dz_tail")
    asm.tbz(21, 1, "_fw_dz_done")
    asm.ldr_q(2, 1, 0)
    asm.ldr_q(4, 2, 0)
    asm.fsub_2d(2, 2, 4)
    asm.fmla_2d(0, 2, 2)
    asm.label("_fw_dz_done")
    asm.fadd_2d(0, 0, 1)
    asm.faddp_d(0, 0)
    asm.fmov_d(1, 15)

    # 4. Objective & stopping check: val = zeta2 * sum_x2_new + sum_err2 * inv_R
    asm.label("_fw_eval_obj")
    asm.fmul_d(2, 8, 1)
    asm.fmadd_d(2, 0, 10, 2)  # d2 = val
    asm.cbz(28, "_fw_store_prev")
    asm.fsub_d(3, 11, 2)  # prev_val - val
    asm.fcmp_d(3, 12)  # compare against min_dec_sq
    asm.b_cond("le", "_fw_done")
    asm.label("_fw_store_prev")
    asm.fmov_d(11, 2)
    asm.add_imm(28, 28, 1)
    asm.cmp(28, 25)
    asm.b_cond("lo", "_fw_iter_loop")

    asm.label("_fw_done")
    asm.ldp_d(8, 9, SP, 0)
    asm.ldp_d(10, 11, SP, 16)
    asm.ldp_d(12, 13, SP, 32)
    asm.ldp_d(14, 15, SP, 48)
    asm.add_imm(SP, SP, 64)
    _restore_regs(asm, [(FP, LR), (20, 21), (22, 23), (24, 25), (26, 27), (19, 28)])
    asm.ret()


def emit_build_collapsed(asm: Arm64Asm) -> None:
    """Build collapsed (N0_cur + 1) x (T0 + 1) matrix into ctx->Yc_ptr.

    Input: x0 = perm_or_null, x1 = N0_cur, x2 = N1_cur.
    Clobbers x3-x15, d0-d4.
    """
    asm.label("_build_collapsed")
    asm.ldr(3, 19, CTX_Y_PTR)  # Y
    asm.ldr(4, 19, CTX_T)  # T
    asm.ldr(5, 19, CTX_T0)  # T0
    asm.ldr(6, 19, CTX_T1)  # T1
    asm.ldr(7, 19, CTX_YC_PTR)  # Yc
    asm.add_imm(8, 5, 1)  # stride = T0 + 1

    asm.ldr_d_lit(3, "c_one")
    asm.ucvtf_d_x(0, 6)
    asm.fdiv_d(0, 3, 0)  # d0 = inv_T1
    asm.ucvtf_d_x(1, 2)
    asm.fdiv_d(1, 3, 1)  # d1 = inv_N1

    # Control rows i = 0 .. N0_cur - 1
    asm.movz(9, 0)  # i = 0
    asm.label("_bc_ctrl_i")
    asm.cmp(9, 1)
    asm.b_cond("hs", "_bc_treated_init")
    asm.cbz(0, "_bc_ctrl_noperm")
    asm.ldr_reg_lsl3(10, 0, 9)  # row_id = perm[i]
    asm.b("_bc_ctrl_have_id")
    asm.label("_bc_ctrl_noperm")
    asm.mov(10, 9)
    asm.label("_bc_ctrl_have_id")
    asm.mul(10, 10, 4)
    asm.add(10, 3, 10, shift_lsl=3)  # yrow = Y + row_id*T*8
    asm.mul(11, 9, 8)
    asm.add(11, 7, 11, shift_lsl=3)  # crow = Yc + i*stride*8

    # Copy pre periods 0..T0-1
    asm.movz(12, 0)
    asm.label("_bc_cpre")
    asm.cmp(12, 5)
    asm.b_cond("hs", "_bc_cpost_init")
    asm.ldr_d_reg_lsl3(2, 10, 12)
    asm.str_d_reg_lsl3(2, 11, 12)
    asm.add_imm(12, 12, 1)
    asm.b("_bc_cpre")

    # Mean post periods T0..T-1
    asm.label("_bc_cpost_init")
    asm.ldr_d_lit(2, "c_zero")
    asm.mov(12, 5)
    asm.label("_bc_cpost")
    asm.cmp(12, 4)
    asm.b_cond("hs", "_bc_cpost_done")
    asm.ldr_d_reg_lsl3(4, 10, 12)
    asm.fadd_d(2, 2, 4)
    asm.add_imm(12, 12, 1)
    asm.b("_bc_cpost")
    asm.label("_bc_cpost_done")
    asm.fmul_d(2, 2, 0)  # * inv_T1
    asm.str_d_reg_lsl3(2, 11, 5)  # crow[T0]
    asm.add_imm(9, 9, 1)
    asm.b("_bc_ctrl_i")

    # Treated mean row trow = Yc + N0_cur * stride * 8
    asm.label("_bc_treated_init")
    asm.mul(11, 1, 8)
    asm.add(11, 7, 11, shift_lsl=3)  # trow
    asm.ldr_d_lit(2, "c_zero")
    asm.movz(12, 0)
    asm.label("_bc_tzero")
    asm.cmp(12, 8)
    asm.b_cond("hs", "_bc_tzero_done")
    asm.str_d_reg_lsl3(2, 11, 12)
    asm.add_imm(12, 12, 1)
    asm.b("_bc_tzero")
    asm.label("_bc_tzero_done")

    asm.movz(9, 0)  # k = 0 .. N1_cur - 1
    asm.label("_bc_tk_loop")
    asm.cmp(9, 2)
    asm.b_cond("hs", "_bc_tscale")
    asm.add(13, 1, 9)  # N0_cur + k
    asm.cbz(0, "_bc_tk_noperm")
    asm.ldr_reg_lsl3(10, 0, 13)
    asm.b("_bc_tk_have_id")
    asm.label("_bc_tk_noperm")
    asm.mov(10, 13)
    asm.label("_bc_tk_have_id")
    asm.mul(10, 10, 4)
    asm.add(10, 3, 10, shift_lsl=3)  # yrow

    asm.movz(12, 0)
    asm.label("_bc_tpre")
    asm.cmp(12, 5)
    asm.b_cond("hs", "_bc_tpost_init")
    asm.ldr_d_reg_lsl3(2, 11, 12)
    asm.ldr_d_reg_lsl3(4, 10, 12)
    asm.fadd_d(2, 2, 4)
    asm.str_d_reg_lsl3(2, 11, 12)
    asm.add_imm(12, 12, 1)
    asm.b("_bc_tpre")

    asm.label("_bc_tpost_init")
    asm.ldr_d_lit(2, "c_zero")
    asm.mov(12, 5)
    asm.label("_bc_tpost")
    asm.cmp(12, 4)
    asm.b_cond("hs", "_bc_tpost_done")
    asm.ldr_d_reg_lsl3(4, 10, 12)
    asm.fadd_d(2, 2, 4)
    asm.add_imm(12, 12, 1)
    asm.b("_bc_tpost")
    asm.label("_bc_tpost_done")
    asm.fmul_d(2, 2, 0)
    asm.ldr_d_reg_lsl3(4, 11, 5)
    asm.fadd_d(4, 4, 2)
    asm.str_d_reg_lsl3(4, 11, 5)
    asm.add_imm(9, 9, 1)
    asm.b("_bc_tk_loop")

    # Scale trow[0..T0] by inv_N1
    asm.label("_bc_tscale")
    asm.movz(12, 0)
    asm.label("_bc_ts_loop")
    asm.cmp(12, 8)
    asm.b_cond("hs", "_bc_ret")
    asm.ldr_d_reg_lsl3(2, 11, 12)
    asm.fmul_d(2, 2, 1)
    asm.str_d_reg_lsl3(2, 11, 12)
    asm.add_imm(12, 12, 1)
    asm.b("_bc_ts_loop")
    asm.label("_bc_ret")
    asm.ret()


def emit_fit_sdid_core(asm: Arm64Asm) -> None:
    """Fit full SDID estimator (lambda + omega + tau) for sample or permutation.

    Input:
      x0 = perm_or_null, x1 = N0_cur, x2 = N1_cur,
      x3 = warm_om_or_null, x4 = warm_lam_or_null,
      x5 = out_om_or_null, x6 = out_lam_or_null.
    Output: d0 = tau_sdid.
    """
    asm.label("_fit_sdid_core")
    _save_regs(asm, [(FP, LR), (20, 21), (22, 23), (24, 25), (26, 27), (19, 28)])
    # x20 = N0_cur, x21 = N0_pad, x22 = T0, x23 = T0_pad
    # x24 = warm_om, x25 = warm_lam, x26 = out_om, x27 = out_lam, x28 = stride (T0+1)
    asm.mov(20, 1)
    asm.add_imm(21, 20, 1)
    asm.movz(9, 1)
    asm.neg(9, 9)
    asm.sub_imm(9, 9, 1)  # ~1 = -2
    asm.and_reg(21, 21, 9)  # N0_pad = (N0_cur + 1) & ~1

    asm.ldr(22, 19, CTX_T0)
    asm.add_imm(23, 22, 1)
    asm.and_reg(23, 23, 9)  # T0_pad = (T0 + 1) & ~1
    asm.add_imm(28, 22, 1)  # stride = T0 + 1

    asm.mov(24, 3)
    asm.mov(25, 4)
    asm.mov(26, 5)
    asm.mov(27, 6)

    # 0. Build collapsed Yc
    asm.bl("_build_collapsed")

    # 1. Pack A_lam (T0 cols of length N0_pad) + b_lam from Yc[0..N0_cur-1, 0..T0]
    asm.ldr(7, 19, CTX_YC_PTR)
    asm.ldr(8, 19, CTX_A_PTR)
    asm.ldr_d_lit(3, "c_zero")
    asm.movz(9, 0)  # j = 0 .. T0 - 1
    asm.label("_fsc_alam_j")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_fsc_blam")
    asm.mul(10, 9, 21)
    asm.add(10, 8, 10, shift_lsl=3)  # col = A + j * N0_pad * 8
    asm.movz(11, 0)  # i = 0 .. N0_cur - 1
    asm.label("_fsc_alam_i")
    asm.cmp(11, 20)
    asm.b_cond("hs", "_fsc_alam_pad")
    asm.mul(12, 11, 28)
    asm.add(12, 12, 9)
    asm.ldr_d_reg_lsl3(0, 7, 12)  # Yc[i*stride + j]
    asm.str_d_reg_lsl3(0, 10, 11)
    asm.add_imm(11, 11, 1)
    asm.b("_fsc_alam_i")
    asm.label("_fsc_alam_pad")
    asm.cmp(21, 20)
    asm.b_cond("eq", "_fsc_alam_jnext")
    asm.str_d_reg_lsl3(3, 10, 20)
    asm.label("_fsc_alam_jnext")
    asm.add_imm(9, 9, 1)
    asm.b("_fsc_alam_j")

    asm.label("_fsc_blam")
    asm.ldr(8, 19, CTX_B_PTR)
    asm.movz(11, 0)
    asm.label("_fsc_blam_i")
    asm.cmp(11, 20)
    asm.b_cond("hs", "_fsc_blam_pad")
    asm.mul(12, 11, 28)
    asm.add(12, 12, 22)
    asm.ldr_d_reg_lsl3(0, 7, 12)
    asm.str_d_reg_lsl3(0, 8, 11)
    asm.add_imm(11, 11, 1)
    asm.b("_fsc_blam_i")
    asm.label("_fsc_blam_pad")
    asm.cmp(21, 20)
    asm.b_cond("eq", "_fsc_init_lam")
    asm.str_d_reg_lsl3(3, 8, 20)

    # Init lam_tmp from warm_lam or uniform 1/T0
    asm.label("_fsc_init_lam")
    asm.ldr(8, 19, CTX_LAM_TMP)
    asm.cbz(25, "_fsc_lam_unif")
    asm.movz(9, 0)
    asm.label("_fsc_lam_warm_loop")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_fsc_lam_pad")
    asm.ldr_d_reg_lsl3(0, 25, 9)
    asm.str_d_reg_lsl3(0, 8, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_fsc_lam_warm_loop")
    asm.label("_fsc_lam_unif")
    asm.ldr_d_lit(1, "c_one")
    asm.ucvtf_d_x(2, 22)
    asm.fdiv_d(0, 1, 2)
    asm.movz(9, 0)
    asm.label("_fsc_lam_unif_loop")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_fsc_lam_pad")
    asm.str_d_reg_lsl3(0, 8, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_fsc_lam_unif_loop")
    asm.label("_fsc_lam_pad")
    asm.cmp(23, 22)
    asm.b_cond("eq", "_fsc_solve_lam")
    asm.str_d_reg_lsl3(3, 8, 22)

    # Solve lambda: FW(100, intercept=1) -> sparsify -> FW(10000, intercept=0)
    asm.label("_fsc_solve_lam")
    asm.mov(0, 20)  # R = N0_cur
    asm.mov(1, 21)  # R_pad = N0_pad
    asm.mov(2, 22)  # C = T0
    asm.mov(3, 23)  # C_pad = T0_pad
    asm.movz(4, 1)  # intercept = 1
    asm.ldr(5, 19, CTX_LAM_TMP)
    asm.movz(6, 100)
    asm.ldr_d(0, 19, CTX_ZETA_LAM)
    asm.bl("_fw_solve")

    asm.ldr(0, 19, CTX_LAM_TMP)
    asm.mov(1, 22)
    asm.bl("_sparsify")

    asm.mov(0, 20)
    asm.mov(1, 21)
    asm.mov(2, 22)
    asm.mov(3, 23)
    asm.movz(4, 0)  # already demeaned!
    asm.ldr(5, 19, CTX_LAM_TMP)
    asm.movz(6, 10000)
    asm.ldr_d(0, 19, CTX_ZETA_LAM)
    asm.bl("_fw_solve")

    # 2. Pack A_om (N0_cur cols of length T0_pad) + b_om from Yc rows
    asm.ldr(7, 19, CTX_YC_PTR)
    asm.ldr(8, 19, CTX_A_PTR)
    asm.ldr_d_lit(3, "c_zero")
    asm.movz(9, 0)  # j = 0 .. N0_cur - 1
    asm.label("_fsc_aom_j")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_fsc_bom")
    asm.mul(10, 9, 23)
    asm.add(10, 8, 10, shift_lsl=3)  # col = A + j * T0_pad * 8
    asm.mul(12, 9, 28)
    asm.add(12, 7, 12, shift_lsl=3)  # crow = Yc + j * stride * 8
    asm.movz(11, 0)
    asm.label("_fsc_aom_t")
    asm.cmp(11, 22)
    asm.b_cond("hs", "_fsc_aom_pad")
    asm.ldr_d_reg_lsl3(0, 12, 11)
    asm.str_d_reg_lsl3(0, 10, 11)
    asm.add_imm(11, 11, 1)
    asm.b("_fsc_aom_t")
    asm.label("_fsc_aom_pad")
    asm.cmp(23, 22)
    asm.b_cond("eq", "_fsc_aom_jnext")
    asm.str_d_reg_lsl3(3, 10, 22)
    asm.label("_fsc_aom_jnext")
    asm.add_imm(9, 9, 1)
    asm.b("_fsc_aom_j")

    asm.label("_fsc_bom")
    asm.ldr(8, 19, CTX_B_PTR)
    asm.mul(12, 20, 28)
    asm.add(12, 7, 12, shift_lsl=3)  # trow = Yc + N0_cur * stride * 8
    asm.movz(11, 0)
    asm.label("_fsc_bom_t")
    asm.cmp(11, 22)
    asm.b_cond("hs", "_fsc_bom_pad")
    asm.ldr_d_reg_lsl3(0, 12, 11)
    asm.str_d_reg_lsl3(0, 8, 11)
    asm.add_imm(11, 11, 1)
    asm.b("_fsc_bom_t")
    asm.label("_fsc_bom_pad")
    asm.cmp(23, 22)
    asm.b_cond("eq", "_fsc_init_om")
    asm.str_d_reg_lsl3(3, 8, 22)

    # Init om_tmp from warm_om or uniform 1/N0_cur
    asm.label("_fsc_init_om")
    asm.ldr(8, 19, CTX_OM_TMP)
    asm.cbz(24, "_fsc_om_unif")
    asm.movz(9, 0)
    asm.label("_fsc_om_warm_loop")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_fsc_om_pad")
    asm.ldr_d_reg_lsl3(0, 24, 9)
    asm.str_d_reg_lsl3(0, 8, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_fsc_om_warm_loop")
    asm.label("_fsc_om_unif")
    asm.ldr_d_lit(1, "c_one")
    asm.ucvtf_d_x(2, 20)
    asm.fdiv_d(0, 1, 2)
    asm.movz(9, 0)
    asm.label("_fsc_om_unif_loop")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_fsc_om_pad")
    asm.str_d_reg_lsl3(0, 8, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_fsc_om_unif_loop")
    asm.label("_fsc_om_pad")
    asm.cmp(21, 20)
    asm.b_cond("eq", "_fsc_solve_om")
    asm.str_d_reg_lsl3(3, 8, 20)

    # Solve omega: FW(100, intercept=1) -> sparsify -> FW(10000, intercept=0)
    asm.label("_fsc_solve_om")
    asm.mov(0, 22)  # R = T0
    asm.mov(1, 23)  # R_pad = T0_pad
    asm.mov(2, 20)  # C = N0_cur
    asm.mov(3, 21)  # C_pad = N0_pad
    asm.movz(4, 1)
    asm.ldr(5, 19, CTX_OM_TMP)
    asm.movz(6, 100)
    asm.ldr_d(0, 19, CTX_ZETA_OM)
    asm.bl("_fw_solve")

    asm.ldr(0, 19, CTX_OM_TMP)
    asm.mov(1, 20)
    asm.bl("_sparsify")

    asm.mov(0, 22)
    asm.mov(1, 23)
    asm.mov(2, 20)
    asm.mov(3, 21)
    asm.movz(4, 0)
    asm.ldr(5, 19, CTX_OM_TMP)
    asm.movz(6, 10000)
    asm.ldr_d(0, 19, CTX_ZETA_OM)
    asm.bl("_fw_solve")

    # Optional copy out_om, out_lam
    asm.cbz(26, "_fsc_copy_lam")
    asm.ldr(8, 19, CTX_OM_TMP)
    asm.movz(9, 0)
    asm.label("_fsc_cp_om")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_fsc_copy_lam")
    asm.ldr_d_reg_lsl3(0, 8, 9)
    asm.str_d_reg_lsl3(0, 26, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_fsc_cp_om")

    asm.label("_fsc_copy_lam")
    asm.cbz(27, "_fsc_tau")
    asm.ldr(8, 19, CTX_LAM_TMP)
    asm.movz(9, 0)
    asm.label("_fsc_cp_lam")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_fsc_tau")
    asm.ldr_d_reg_lsl3(0, 8, 9)
    asm.str_d_reg_lsl3(0, 27, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_fsc_cp_lam")

    # 3. Compute tau = [-om, 1]^T Yc [-lam, 1] -> d0
    asm.label("_fsc_tau")
    asm.ldr(7, 19, CTX_YC_PTR)
    asm.ldr(8, 19, CTX_OM_TMP)
    asm.ldr(9, 19, CTX_LAM_TMP)
    asm.mul(10, 20, 28)
    asm.add(10, 7, 10, shift_lsl=3)  # trow
    asm.ldr_d_reg_lsl3(0, 10, 22)  # d0 = trow[T0]
    asm.movz(11, 0)
    asm.label("_fsc_tau_tr")
    asm.cmp(11, 22)
    asm.b_cond("hs", "_fsc_tau_ctrl_init")
    asm.ldr_d_reg_lsl3(1, 10, 11)
    asm.ldr_d_reg_lsl3(2, 9, 11)
    asm.fmsub_d(0, 1, 2, 0)  # d0 -= trow[t] * lam[t]
    asm.add_imm(11, 11, 1)
    asm.b("_fsc_tau_tr")

    asm.label("_fsc_tau_ctrl_init")
    asm.ldr_d_lit(3, "c_zero")  # d3 = ctrl_diff = 0.0
    asm.movz(12, 0)  # i = 0 .. N0_cur - 1
    asm.label("_fsc_tau_ci")
    asm.cmp(12, 20)
    asm.b_cond("hs", "_fsc_tau_done")
    asm.mul(10, 12, 28)
    asm.add(10, 7, 10, shift_lsl=3)  # crow
    asm.ldr_d_reg_lsl3(4, 10, 22)  # d4 = crow[T0]
    asm.movz(11, 0)
    asm.label("_fsc_tau_ct")
    asm.cmp(11, 22)
    asm.b_cond("hs", "_fsc_tau_ci_acc")
    asm.ldr_d_reg_lsl3(1, 10, 11)
    asm.ldr_d_reg_lsl3(2, 9, 11)
    asm.fmsub_d(4, 1, 2, 4)
    asm.add_imm(11, 11, 1)
    asm.b("_fsc_tau_ct")
    asm.label("_fsc_tau_ci_acc")
    asm.ldr_d_reg_lsl3(5, 8, 12)  # om[i]
    asm.fmadd_d(3, 5, 4, 3)  # ctrl_diff += om[i] * d
    asm.add_imm(12, 12, 1)
    asm.b("_fsc_tau_ci")

    asm.label("_fsc_tau_done")
    asm.fsub_d(0, 0, 3)  # tau = treated_diff - ctrl_diff
    _restore_regs(asm, [(FP, LR), (20, 21), (22, 23), (24, 25), (26, 27), (19, 28)])
    asm.ret()


def emit_sum_normalize_perm(asm: Arm64Asm) -> None:
    """dst[i] = src_om[perm[i]] normalized to sum=1 (or uniform 1/n if sum==0).

    Input: x0 = src_om, x1 = perm, x2 = n, x3 = dst. Clobbers x4-x5, d0-d3.
    """
    asm.label("_sum_norm_perm")
    asm.ldr_d_lit(0, "c_zero")  # sum = 0.0
    asm.movz(4, 0)
    asm.label("_snp_gather")
    asm.cmp(4, 2)
    asm.b_cond("hs", "_snp_norm")
    asm.ldr_reg_lsl3(5, 1, 4)  # idx = perm[i]
    asm.ldr_d_reg_lsl3(1, 0, 5)  # v = src_om[idx]
    asm.str_d_reg_lsl3(1, 3, 4)
    asm.fadd_d(0, 0, 1)
    asm.add_imm(4, 4, 1)
    asm.b("_snp_gather")

    asm.label("_snp_norm")
    asm.ldr_d_lit(2, "c_one")
    asm.fcmp_d_zero(0)
    asm.b_cond("le", "_snp_unif")
    asm.fdiv_d(2, 2, 0)  # inv_s
    asm.movz(4, 0)
    asm.label("_snp_mul")
    asm.cmp(4, 2)
    asm.b_cond("hs", "_snp_ret")
    asm.ldr_d_reg_lsl3(1, 3, 4)
    asm.fmul_d(1, 1, 2)
    asm.str_d_reg_lsl3(1, 3, 4)
    asm.add_imm(4, 4, 1)
    asm.b("_snp_mul")

    asm.label("_snp_unif")
    asm.ucvtf_d_x(3, 2)
    asm.fdiv_d(2, 2, 3)
    asm.movz(4, 0)
    asm.label("_snp_setu")
    asm.cmp(4, 2)
    asm.b_cond("hs", "_snp_ret")
    asm.str_d_reg_lsl3(2, 3, 4)
    asm.add_imm(4, 4, 1)
    asm.b("_snp_setu")
    asm.label("_snp_ret")
    asm.ret()


def emit_mean_and_pop_sd(asm: Arm64Asm) -> None:
    """Compute mean (d0) and population std sqrt(mean((x-mean)^2)) (d1).

    Input: x0 = arr, x1 = n. Clobbers x2, d2-d4.
    """
    asm.label("_mean_pop_sd")
    asm.ldr_d_lit(0, "c_zero")
    asm.fmov_d(1, 0)
    asm.cbz(1, "_mps_ret")
    asm.movz(2, 0)
    asm.label("_mps_sum")
    asm.cmp(2, 1)
    asm.b_cond("hs", "_mps_mean")
    asm.ldr_d_reg_lsl3(2, 0, 2)
    asm.fadd_d(0, 0, 2)
    asm.add_imm(2, 2, 1)
    asm.b("_mps_sum")
    asm.label("_mps_mean")
    asm.ucvtf_d_x(3, 1)
    asm.fdiv_d(0, 0, 3)  # d0 = mean
    asm.ldr_d_lit(1, "c_zero")  # ss = 0.0
    asm.movz(2, 0)
    asm.label("_mps_ss")
    asm.cmp(2, 1)
    asm.b_cond("hs", "_mps_sd")
    asm.ldr_d_reg_lsl3(2, 0, 2)
    asm.fsub_d(2, 2, 0)
    asm.fmadd_d(1, 2, 2, 1)
    asm.add_imm(2, 2, 1)
    asm.b("_mps_ss")
    asm.label("_mps_sd")
    asm.fdiv_d(1, 1, 3)
    asm.fsqrt_d(1, 1)
    asm.label("_mps_ret")
    asm.ret()


def emit_main(asm: Arm64Asm) -> None:
    """Entry point: parse args, mmap panel, run SDID/SC/DiD/Exact/Placebo, emit output."""
    asm.label("_start")
    # macOS LC_MAIN enters with x0 = argc, x1 = argv
    asm.cmp_imm(0, 3)
    asm.b_cond("ge", "_args_ok")
    emit_write_literal(asm, "str_usage", b"Usage: synthdid_arm64 <input.bin> <output.bin> [B_override]\n")
    emit_exit(asm, 1)

    asm.label("_args_ok")
    asm.mov(20, 0)  # x20 = argc
    asm.mov(21, 1)  # x21 = argv
    asm.ldr(0, 21, 8)  # argv[1] = input path
    asm.movz(1, 64)  # min_size = 64
    asm.bl("_open_mmap_ro")  # returns x0 = mapped_ptr, x1 = file_size
    asm.mov(22, 0)  # x22 = mapped_ptr
    asm.mov(28, 1)  # x28 = file_size

    # Verify magic == MAGIC_IN
    asm.ldr(2, 22, 0)
    asm.mov_imm64(3, MAGIC_IN)
    asm.cmp(2, 3)
    asm.b_cond("eq", "_magic_ok")
    asm.label("_bad_input")
    emit_exit(asm, 2)
    asm.label("_nonfinite_input")
    emit_exit(asm, 6)

    asm.label("_magic_ok")
    # Load header fields and validate bounds before any multiplication or allocation
    asm.ldr(23, 22, 8)  # N
    asm.ldr(24, 22, 16)  # T
    asm.ldr(25, 22, 24)  # N0
    asm.ldr(26, 22, 32)  # T0
    asm.ldr(27, 22, 40)  # B_placebo

    # Require 3 <= N <= MAX_PANEL_DIM and 3 <= T <= MAX_PANEL_DIM
    asm.mov_imm64(4, MAX_PANEL_DIM)
    asm.cmp_imm(23, 3)
    asm.b_cond("lo", "_bad_input")
    asm.cmp(23, 4)
    asm.b_cond("hi", "_bad_input")
    asm.cmp_imm(24, 3)
    asm.b_cond("lo", "_bad_input")
    asm.cmp(24, 4)
    asm.b_cond("hi", "_bad_input")

    # Require 1 <= N0 < N and 2 <= T0 < T
    asm.cbz(25, "_bad_input")
    asm.cmp(25, 23)
    asm.b_cond("hs", "_bad_input")
    asm.cmp_imm(26, 2)
    asm.b_cond("lo", "_bad_input")
    asm.cmp(26, 24)
    asm.b_cond("hs", "_bad_input")

    # Require M_diff = N0 * (T0 - 1) >= 2 (avoid div-by-zero in sample variance)
    asm.sub_imm(5, 26, 1)
    asm.mul(5, 25, 5)
    asm.cmp_imm(5, 2)
    asm.b_cond("lo", "_bad_input")

    # Require N * T <= MAX_PANEL_CELLS (cannot overflow since N, T <= 1e5) and file_size >= 64 + 8*N*T
    asm.mul(5, 23, 24)  # x5 = N * T
    asm.mov_imm64(6, MAX_PANEL_CELLS)
    asm.cmp(5, 6)
    asm.b_cond("hi", "_bad_input")
    asm.lsl_imm(6, 5, 3)  # 8 * N * T
    asm.add_imm(6, 6, 64)  # 64 + 8 * N * T
    asm.cmp(28, 6)
    asm.b_cond("lo", "_bad_input")

    # Optional B_override from argv[3], then validate B_placebo <= MAX_B_PLACEBO
    asm.cmp_imm(20, 4)
    asm.b_cond("lt", "_no_b_override")
    asm.ldr(0, 21, 24)  # argv[3]
    asm.bl("_parse_u64")
    asm.mov(27, 0)
    asm.label("_no_b_override")
    asm.mov_imm64(6, MAX_B_PLACEBO)
    asm.cmp(27, 6)
    asm.b_cond("hi", "_bad_input")

    # Reject any non-finite (NaN or +/-Inf) FP64 entry in Y[0 .. N*T - 1]:
    # IEEE-754 binary64 exponent bits [62:52] == 0x7FF (2047) iff NaN or Inf
    asm.mul(5, 23, 24)
    asm.add_imm(6, 22, 64)
    asm.label("_chk_fin_loop")
    asm.ldr(7, 6, 0)
    asm.ubfx(8, 7, 52, 11)
    asm.cmp_imm(8, 2047)
    asm.b_cond("eq", "_nonfinite_input")
    asm.add_imm(6, 6, 8)
    asm.subs_imm(5, 5, 1)
    asm.b_cond("ne", "_chk_fin_loop")

    # Compute sizes for single anonymous mmap:
    # N1 = N - N0, T1 = T - T0
    asm.sub(9, 23, 25)  # x9 = N1
    asm.sub(10, 24, 26)  # x10 = T1
    asm.ldr(11, 22, 56)  # x11 = flags

    # n_exact = ((flags & 1) && N1 == 1 && N0 > 1) ? N0 : 0
    asm.movz(12, 0)  # x12 = n_exact
    asm.tbz(11, 0, "_no_exact_cfg")
    asm.cmp_imm(9, 1)
    asm.b_cond("ne", "_no_exact_cfg")
    asm.cmp_imm(25, 1)
    asm.b_cond("ls", "_no_exact_cfg")
    asm.mov(12, 25)
    asm.label("_no_exact_cfg")

    # B_run = (B_placebo > 0 && N0 > N1) ? B_placebo : 0
    asm.movz(13, 0)  # x13 = B_run
    asm.cbz(27, "_no_b_cfg")
    asm.cmp(25, 9)
    asm.b_cond("ls", "_no_b_cfg")
    asm.mov(13, 27)
    asm.label("_no_b_cfg")

    # Compute N0_pad, T0_pad, max_RC, A_cap
    asm.movz(6, 1)
    asm.neg(6, 6)
    asm.sub_imm(6, 6, 1)  # ~1
    asm.add_imm(14, 25, 1)
    asm.and_reg(14, 14, 6)  # x14 = N0_pad
    asm.add_imm(15, 26, 1)
    asm.and_reg(15, 15, 6)  # x15 = T0_pad

    # max_RC = max(N0_pad, T0_pad) -> x7
    asm.cmp(14, 15)
    asm.csel(7, 14, 15, "hi")
    # A_cap = max(T0 * N0_pad, N0 * T0_pad) -> x8
    asm.mul(4, 26, 14)
    asm.mul(5, 25, 15)
    asm.cmp(4, 5)
    asm.csel(8, 4, 5, "hi")

    # out_bytes = 128 + (N0 + T0 + N0 + n_exact + B_run) * 8 -> x28
    asm.add(28, 25, 26)
    asm.add(28, 28, 25)
    asm.add(28, 28, 12)
    asm.add(28, 28, 13)
    asm.lsl_imm(28, 28, 3)
    asm.add_imm(28, 28, 128)

    # Total workspace bytes (generous 16B alignment per block):
    # 512 + (N0+1)*(T0+1)*8 + A_cap*8 + 3*max_RC*8 + 3*N0_pad*8 + T0_pad*8 + N0*8 + out_bytes + 4096
    asm.add_imm(0, 25, 1)
    asm.add_imm(1, 26, 1)
    asm.mul(0, 0, 1)
    asm.add(0, 0, 8)  # + A_cap
    asm.add(0, 0, 7)
    asm.add(0, 0, 7)
    asm.add(0, 0, 7)  # + 3*max_RC
    asm.add(0, 0, 14)
    asm.add(0, 0, 14)
    asm.add(0, 0, 14)  # + 3*N0_pad
    asm.add(0, 0, 15)  # + T0_pad
    asm.add(0, 0, 25)  # + N0 (perm)
    asm.lsl_imm(0, 0, 3)  # * 8 bytes
    asm.add(0, 0, 28)  # + out_bytes
    asm.mov_imm64(1, 16384 + CTX_HEADER_SIZE)
    asm.add(1, 0, 1)  # len in x1 (must NOT be x0 since emit_mmap_anon zeroes x0 first!)

    # Save x7..x15 across mmap via stack!
    _save_regs(asm, [(7, 8), (9, 10), (11, 12), (13, 14), (15, 28)])
    emit_mmap_anon(asm, 1, 19)  # x19 = ctx base!
    _restore_regs(asm, [(7, 8), (9, 10), (11, 12), (13, 14), (15, 28)])

    # Populate ctx header fields
    asm.add_imm(0, 22, 64)
    asm.str(0, 19, CTX_Y_PTR)
    asm.str(23, 19, CTX_N)
    asm.str(24, 19, CTX_T)
    asm.str(25, 19, CTX_N0)
    asm.str(26, 19, CTX_T0)
    asm.str(9, 19, CTX_N1)
    asm.str(10, 19, CTX_T1)
    asm.str(13, 19, CTX_B_RUN)
    asm.ldr(0, 22, 48)  # seed
    asm.str(0, 19, CTX_SEED)
    asm.str(11, 19, CTX_FLAGS)
    asm.str(12, 19, CTX_N_EXACT)
    asm.ldr(0, 21, 16)  # argv[2] = output path
    asm.str(0, 19, CTX_OUT_PATH)
    asm.str(28, 19, CTX_OUT_BYTES)

    # Carve 16-byte-aligned sub-buffers inside ctx region starting at x19 + 512
    asm.add_imm(0, 19, CTX_HEADER_SIZE)
    asm.mov_imm64(6, ~15)

    def _alloc_buf(ctx_off: int, byte_len_reg: int) -> None:
        asm.str(0, 19, ctx_off)
        asm.add(0, 0, byte_len_reg)
        asm.add_imm(0, 0, 15)
        asm.and_reg(0, 0, 6)

    # Yc: (N0+1)*(T0+1)*8
    asm.add_imm(1, 25, 1)
    asm.add_imm(2, 26, 1)
    asm.mul(1, 1, 2)
    asm.lsl_imm(1, 1, 3)
    _alloc_buf(CTX_YC_PTR, 1)

    # A_buf: (A_cap + 4) * 8
    asm.add_imm(1, 8, 4)
    asm.lsl_imm(1, 1, 3)
    _alloc_buf(CTX_A_PTR, 1)

    # b, Ax, err: (max_RC + 4) * 8 each
    asm.add_imm(1, 7, 4)
    asm.lsl_imm(1, 1, 3)
    _alloc_buf(CTX_B_PTR, 1)
    _alloc_buf(CTX_AX_PTR, 1)
    _alloc_buf(CTX_ERR_PTR, 1)

    # om_tmp, warm_om: (N0_pad + 4) * 8 each
    asm.add_imm(1, 14, 4)
    asm.lsl_imm(1, 1, 3)
    _alloc_buf(CTX_OM_TMP, 1)
    _alloc_buf(CTX_WARM_OM, 1)

    # lam_tmp: (T0_pad + 4) * 8
    asm.add_imm(1, 15, 4)
    asm.lsl_imm(1, 1, 3)
    _alloc_buf(CTX_LAM_TMP, 1)

    # perm: (N0 + 4) * 8
    asm.add_imm(1, 25, 4)
    asm.lsl_imm(1, 1, 3)
    _alloc_buf(CTX_PERM_PTR, 1)

    # out_buf: out_bytes
    asm.str(0, 19, CTX_OUT_BUF)
    # Direct sub-pointers inside out_buf (+128):
    asm.add_imm(1, 0, 128)
    asm.str(1, 19, CTX_OMEGA_SDID)
    asm.add(1, 1, 25, shift_lsl=3)  # + N0*8
    asm.str(1, 19, CTX_LAMBDA_SDID)
    asm.add(1, 1, 26, shift_lsl=3)  # + T0*8
    asm.str(1, 19, CTX_OMEGA_SC)
    asm.add(1, 1, 25, shift_lsl=3)  # + N0*8
    asm.str(1, 19, CTX_EXACT_TAUS)
    asm.add(1, 1, 12, shift_lsl=3)  # + n_exact*8
    asm.str(1, 19, CTX_PLACEBO_TAUS)

    # =================== START COMPUTE TIMER ===================
    asm.mrs_cntvct(0)
    asm.str(0, 19, CTX_T_START)

    # 1. Noise level from first differences of Y[0:N0, 0:T0]
    asm.ldr(0, 19, CTX_Y_PTR)
    asm.ldr(1, 19, CTX_T)
    asm.ldr(2, 19, CTX_N0)
    asm.ldr(3, 19, CTX_T0)
    asm.sub_imm(4, 3, 1)  # T0 - 1
    asm.mul(5, 2, 4)  # M_diff = N0 * (T0 - 1)

    asm.ldr_d_lit(0, "c_zero")  # sum_d = 0.0
    asm.movz(6, 0)  # i
    asm.label("_nl_p1_i")
    asm.cmp(6, 2)
    asm.b_cond("hs", "_nl_p1_done")
    asm.mul(7, 6, 1)
    asm.add(7, 0, 7, shift_lsl=3)  # row
    asm.movz(8, 0)
    asm.label("_nl_p1_t")
    asm.cmp(8, 4)
    asm.b_cond("hs", "_nl_p1_inext")
    asm.ldr_d_reg_lsl3(1, 7, 8)
    asm.add_imm(9, 8, 1)
    asm.ldr_d_reg_lsl3(2, 7, 9)
    asm.fsub_d(2, 2, 1)
    asm.fadd_d(0, 0, 2)
    asm.mov(8, 9)
    asm.b("_nl_p1_t")
    asm.label("_nl_p1_inext")
    asm.add_imm(6, 6, 1)
    asm.b("_nl_p1_i")

    asm.label("_nl_p1_done")
    asm.ucvtf_d_x(3, 5)  # (double)M_diff
    asm.fdiv_d(0, 0, 3)  # d0 = mean_d
    asm.ldr_d_lit(4, "c_zero")  # d4 = ss_d = 0.0
    asm.movz(6, 0)
    asm.label("_nl_p2_i")
    asm.cmp(6, 2)
    asm.b_cond("hs", "_nl_p2_done")
    asm.mul(7, 6, 1)
    asm.add(7, 0, 7, shift_lsl=3)
    asm.movz(8, 0)
    asm.label("_nl_p2_t")
    asm.cmp(8, 4)
    asm.b_cond("hs", "_nl_p2_inext")
    asm.ldr_d_reg_lsl3(1, 7, 8)
    asm.add_imm(9, 8, 1)
    asm.ldr_d_reg_lsl3(2, 7, 9)
    asm.fsub_d(2, 2, 1)
    asm.fsub_d(2, 2, 0)  # d - mean_d
    asm.fmadd_d(4, 2, 2, 4)
    asm.mov(8, 9)
    asm.b("_nl_p2_t")
    asm.label("_nl_p2_inext")
    asm.add_imm(6, 6, 1)
    asm.b("_nl_p2_i")

    asm.label("_nl_p2_done")
    asm.sub_imm(5, 5, 1)  # M_diff - 1
    asm.ucvtf_d_x(3, 5)
    asm.fdiv_d(4, 4, 3)
    asm.fsqrt_d(4, 4)  # d4 = noise_level
    asm.str_d(4, 19, CTX_NOISE)

    # zeta_omega = sqrt(sqrt(N1 * T1)) * noise_level
    asm.ldr(6, 19, CTX_N1)
    asm.ldr(7, 19, CTX_T1)
    asm.mul(6, 6, 7)
    asm.ucvtf_d_x(5, 6)
    asm.fsqrt_d(5, 5)
    asm.fsqrt_d(5, 5)
    asm.fmul_d(5, 5, 4)
    asm.str_d(5, 19, CTX_ZETA_OM)

    # zeta_lambda = 1e-6 * noise_level
    asm.ldr_d_lit(6, "c_1e_6")
    asm.fmul_d(6, 6, 4)
    asm.str_d(6, 19, CTX_ZETA_LAM)

    # min_dec_sq = (1e-5 * noise_level)^2
    asm.ldr_d_lit(7, "c_1e_5")
    asm.fmul_d(7, 7, 4)
    asm.fmul_d(7, 7, 7)
    asm.str_d(7, 19, CTX_MIN_DEC_SQ)

    # 2. Primary SDID fit
    asm.movz(0, 0)  # perm = NULL
    asm.ldr(1, 19, CTX_N0)
    asm.ldr(2, 19, CTX_N1)
    asm.movz(3, 0)  # warm_om = NULL
    asm.movz(4, 0)  # warm_lam = NULL
    asm.ldr(5, 19, CTX_OMEGA_SDID)
    asm.ldr(6, 19, CTX_LAMBDA_SDID)
    asm.bl("_fit_sdid_core")
    asm.str_d(0, 19, CTX_TAU_SDID)

    # 3. SC & DiD if flags & 2
    asm.ldr(0, 19, CTX_FLAGS)
    asm.tbz(0, 1, "_skip_sc_did")

    # DiD directly from ctx->Yc_ptr (still holds full collapsed matrix!)
    asm.ldr(7, 19, CTX_YC_PTR)
    asm.ldr(20, 19, CTX_N0)
    asm.ldr(22, 19, CTX_T0)
    asm.add_imm(28, 22, 1)  # stride
    asm.ldr_d_lit(0, "c_zero")  # sum_ctrl_pre
    asm.fmov_d(1, 0)  # sum_ctrl_post
    asm.ucvtf_d_x(6, 22)  # (double)T0
    asm.ucvtf_d_x(7, 20)  # (double)N0

    asm.movz(9, 0)
    asm.label("_did_ci")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_did_ctrl_done")
    asm.mul(10, 9, 28)
    asm.add(10, 7, 10, shift_lsl=3)  # crow
    asm.ldr_d_lit(2, "c_zero")
    asm.movz(11, 0)
    asm.label("_did_ct")
    asm.cmp(11, 22)
    asm.b_cond("hs", "_did_ct_done")
    asm.ldr_d_reg_lsl3(3, 10, 11)
    asm.fadd_d(2, 2, 3)
    asm.add_imm(11, 11, 1)
    asm.b("_did_ct")
    asm.label("_did_ct_done")
    asm.fdiv_d(2, 2, 6)
    asm.fadd_d(0, 0, 2)
    asm.ldr_d_reg_lsl3(3, 10, 22)
    asm.fadd_d(1, 1, 3)
    asm.add_imm(9, 9, 1)
    asm.b("_did_ci")
    asm.label("_did_ctrl_done")
    asm.fdiv_d(0, 0, 7)  # mean_ctrl_pre
    asm.fdiv_d(1, 1, 7)  # mean_ctrl_post

    asm.mul(10, 20, 28)
    asm.add(10, 7, 10, shift_lsl=3)  # trow
    asm.ldr_d_lit(2, "c_zero")
    asm.movz(11, 0)
    asm.label("_did_tt")
    asm.cmp(11, 22)
    asm.b_cond("hs", "_did_tt_done")
    asm.ldr_d_reg_lsl3(3, 10, 11)
    asm.fadd_d(2, 2, 3)
    asm.add_imm(11, 11, 1)
    asm.b("_did_tt")
    asm.label("_did_tt_done")
    asm.fdiv_d(2, 2, 6)  # mean_tr_pre
    asm.ldr_d_reg_lsl3(3, 10, 22)  # mean_tr_post
    asm.fsub_d(4, 3, 2)
    asm.fsub_d(5, 1, 0)
    asm.fsub_d(4, 4, 5)
    asm.str_d(4, 19, CTX_TAU_DID)

    # SC: undemeaned A_om, b_om, zeta = zeta_lambda, intercept = 0, lambda = 0
    asm.movz(6, 1)
    asm.neg(6, 6)
    asm.sub_imm(6, 6, 1)
    asm.add_imm(21, 20, 1)
    asm.and_reg(21, 21, 6)  # N0_pad
    asm.add_imm(23, 22, 1)
    asm.and_reg(23, 23, 6)  # T0_pad
    asm.ldr(8, 19, CTX_A_PTR)
    asm.ldr_d_lit(3, "c_zero")

    asm.movz(9, 0)
    asm.label("_sc_aom_j")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_sc_bom")
    asm.mul(10, 9, 23)
    asm.add(10, 8, 10, shift_lsl=3)
    asm.mul(12, 9, 28)
    asm.add(12, 7, 12, shift_lsl=3)
    asm.movz(11, 0)
    asm.label("_sc_aom_t")
    asm.cmp(11, 22)
    asm.b_cond("hs", "_sc_aom_pad")
    asm.ldr_d_reg_lsl3(0, 12, 11)
    asm.str_d_reg_lsl3(0, 10, 11)
    asm.add_imm(11, 11, 1)
    asm.b("_sc_aom_t")
    asm.label("_sc_aom_pad")
    asm.cmp(23, 22)
    asm.b_cond("eq", "_sc_aom_jnext")
    asm.str_d_reg_lsl3(3, 10, 22)
    asm.label("_sc_aom_jnext")
    asm.add_imm(9, 9, 1)
    asm.b("_sc_aom_j")

    asm.label("_sc_bom")
    asm.ldr(8, 19, CTX_B_PTR)
    asm.mul(12, 20, 28)
    asm.add(12, 7, 12, shift_lsl=3)
    asm.movz(11, 0)
    asm.label("_sc_bom_t")
    asm.cmp(11, 22)
    asm.b_cond("hs", "_sc_bom_pad")
    asm.ldr_d_reg_lsl3(0, 12, 11)
    asm.str_d_reg_lsl3(0, 8, 11)
    asm.add_imm(11, 11, 1)
    asm.b("_sc_bom_t")
    asm.label("_sc_bom_pad")
    asm.cmp(23, 22)
    asm.b_cond("eq", "_sc_init_om")
    asm.str_d_reg_lsl3(3, 8, 22)

    asm.label("_sc_init_om")
    asm.ldr(8, 19, CTX_OM_TMP)
    asm.ldr_d_lit(1, "c_one")
    asm.ucvtf_d_x(2, 20)
    asm.fdiv_d(0, 1, 2)
    asm.movz(9, 0)
    asm.label("_sc_om_u")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_sc_om_pad")
    asm.str_d_reg_lsl3(0, 8, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_sc_om_u")
    asm.label("_sc_om_pad")
    asm.cmp(21, 20)
    asm.b_cond("eq", "_sc_solve")
    asm.str_d_reg_lsl3(3, 8, 20)

    asm.label("_sc_solve")
    asm.mov(0, 22)
    asm.mov(1, 23)
    asm.mov(2, 20)
    asm.mov(3, 21)
    asm.movz(4, 0)  # no intercept
    asm.ldr(5, 19, CTX_OM_TMP)
    asm.movz(6, 100)
    asm.ldr_d(0, 19, CTX_ZETA_LAM)
    asm.bl("_fw_solve")

    asm.ldr(0, 19, CTX_OM_TMP)
    asm.mov(1, 20)
    asm.bl("_sparsify")

    asm.mov(0, 22)
    asm.mov(1, 23)
    asm.mov(2, 20)
    asm.mov(3, 21)
    asm.movz(4, 0)
    asm.ldr(5, 19, CTX_OM_TMP)
    asm.movz(6, 10000)
    asm.ldr_d(0, 19, CTX_ZETA_LAM)
    asm.bl("_fw_solve")

    # Copy omega_sc & compute tau_sc = Yc[N0, T0] - dot(omega_sc, Yc[0:N0, T0])
    asm.ldr(7, 19, CTX_YC_PTR)
    asm.ldr(8, 19, CTX_OM_TMP)
    asm.ldr(13, 19, CTX_OMEGA_SC)
    asm.ldr_d_lit(0, "c_zero")  # ctrl_post_sc
    asm.movz(9, 0)
    asm.label("_sc_tau_loop")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_sc_tau_done")
    asm.ldr_d_reg_lsl3(1, 8, 9)
    asm.str_d_reg_lsl3(1, 13, 9)
    asm.mul(10, 9, 28)
    asm.add(10, 10, 22)
    asm.ldr_d_reg_lsl3(2, 7, 10)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(9, 9, 1)
    asm.b("_sc_tau_loop")
    asm.label("_sc_tau_done")
    asm.mul(10, 20, 28)
    asm.add(10, 10, 22)
    asm.ldr_d_reg_lsl3(3, 7, 10)
    asm.fsub_d(3, 3, 0)
    asm.str_d(3, 19, CTX_TAU_SC)

    asm.label("_skip_sc_did")

    # 4. Exact leave-one-control-in-space placebos (n_exact == N0 when N1 == 1)
    asm.ldr(20, 19, CTX_N_EXACT)
    asm.cbz(20, "_skip_exact")
    asm.sub_imm(21, 20, 1)  # N0_p = N0 - 1
    asm.movz(22, 0)  # k = 0 .. N0 - 1
    asm.label("_ex_loop")
    asm.cmp(22, 20)
    asm.b_cond("hs", "_ex_done")
    asm.ldr(7, 19, CTX_PERM_PTR)
    asm.movz(8, 0)  # idx = 0
    asm.movz(9, 0)  # i = 0
    asm.label("_ex_perm_i")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_ex_perm_end")
    asm.cmp(9, 22)
    asm.b_cond("eq", "_ex_perm_skip")
    asm.str_reg_lsl3(9, 7, 8)
    asm.add_imm(8, 8, 1)
    asm.label("_ex_perm_skip")
    asm.add_imm(9, 9, 1)
    asm.b("_ex_perm_i")
    asm.label("_ex_perm_end")
    asm.str_reg_lsl3(22, 7, 21)  # perm[N0-1] = k

    # warm_om = sum_normalize(omega_sdid[perm[0..N0_p-1]])
    asm.ldr(0, 19, CTX_OMEGA_SDID)
    asm.mov(1, 7)
    asm.mov(2, 21)
    asm.ldr(3, 19, CTX_WARM_OM)
    asm.bl("_sum_norm_perm")

    asm.ldr(0, 19, CTX_PERM_PTR)
    asm.mov(1, 21)  # N0_p
    asm.movz(2, 1)  # N1_p = 1
    asm.ldr(3, 19, CTX_WARM_OM)
    asm.ldr(4, 19, CTX_LAMBDA_SDID)
    asm.movz(5, 0)
    asm.movz(6, 0)
    asm.bl("_fit_sdid_core")
    asm.ldr(7, 19, CTX_EXACT_TAUS)
    asm.str_d_reg_lsl3(0, 7, 22)
    asm.add_imm(22, 22, 1)
    asm.b("_ex_loop")

    asm.label("_ex_done")
    asm.ldr(0, 19, CTX_EXACT_TAUS)
    asm.mov(1, 20)
    asm.bl("_mean_pop_sd")
    asm.str_d(0, 19, CTX_EXACT_MEAN)
    asm.str_d(1, 19, CTX_SE_EXACT)
    asm.label("_skip_exact")

    # 5. Seeded SplitMix64 Algorithm 4 Placebo Engine (b = 0 .. B_run - 1)
    asm.ldr(20, 19, CTX_B_RUN)
    asm.cbz(20, "_skip_placebo")
    asm.ldr(21, 19, CTX_N0)
    asm.ldr(22, 19, CTX_N1)
    asm.sub(23, 21, 22)  # N0_p = N0 - N1
    asm.ldr(24, 19, CTX_SEED)  # x24 = rng_state
    asm.mov_imm64(25, 0x9E3779B97F4A7C15)
    asm.mov_imm64(26, 0xBF58476D1CE4E5B9)
    asm.mov_imm64(27, 0x94D049BB133111EB)
    asm.movz(28, 0)  # b = 0

    asm.label("_pl_loop")
    asm.cmp(28, 20)
    asm.b_cond("hs", "_pl_done")
    # Fill perm[k] = k
    asm.ldr(7, 19, CTX_PERM_PTR)
    asm.movz(8, 0)
    asm.label("_pl_fill")
    asm.cmp(8, 21)
    asm.b_cond("hs", "_pl_fy_init")
    asm.str_reg_lsl3(8, 7, 8)
    asm.add_imm(8, 8, 1)
    asm.b("_pl_fill")

    # Fisher-Yates shuffle k = N0-1 down to 1
    asm.label("_pl_fy_init")
    asm.sub_imm(8, 21, 1)
    asm.label("_pl_fy_loop")
    asm.cbz(8, "_pl_fy_done")
    # SplitMix64 step on x24
    asm.add(24, 24, 25)
    asm.eor_reg_lsr(9, 24, 24, 30)
    asm.mul(9, 9, 26)
    asm.eor_reg_lsr(9, 9, 9, 27)
    asm.mul(9, 9, 27)
    asm.eor_reg_lsr(9, 9, 9, 31)  # r
    asm.add_imm(10, 8, 1)  # k + 1
    asm.udiv(11, 9, 10)
    asm.msub(12, 11, 10, 9)  # j = r % (k + 1)
    # swap perm[k] and perm[j]
    asm.ldr_reg_lsl3(13, 7, 8)
    asm.ldr_reg_lsl3(14, 7, 12)
    asm.str_reg_lsl3(14, 7, 8)
    asm.str_reg_lsl3(13, 7, 12)
    asm.sub_imm(8, 8, 1)
    asm.b("_pl_fy_loop")

    asm.label("_pl_fy_done")
    asm.ldr(0, 19, CTX_OMEGA_SDID)
    asm.mov(1, 7)
    asm.mov(2, 23)
    asm.ldr(3, 19, CTX_WARM_OM)
    asm.bl("_sum_norm_perm")

    asm.ldr(0, 19, CTX_PERM_PTR)
    asm.mov(1, 23)  # N0_p
    asm.mov(2, 22)  # N1
    asm.ldr(3, 19, CTX_WARM_OM)
    asm.ldr(4, 19, CTX_LAMBDA_SDID)
    asm.movz(5, 0)
    asm.movz(6, 0)
    asm.bl("_fit_sdid_core")
    asm.ldr(7, 19, CTX_PLACEBO_TAUS)
    asm.str_d_reg_lsl3(0, 7, 28)
    asm.add_imm(28, 28, 1)
    asm.b("_pl_loop")

    asm.label("_pl_done")
    asm.ldr(0, 19, CTX_PLACEBO_TAUS)
    asm.mov(1, 20)
    asm.bl("_mean_pop_sd")
    asm.str_d(0, 19, CTX_PLACEBO_MEAN)
    asm.str_d(1, 19, CTX_SE_PLACEBO)
    asm.label("_skip_placebo")

    # =================== STOP COMPUTE TIMER ===================
    # Convert raw ticks to exact nanoseconds using CNTFRQ_EL0:
    # compute_ns = (uint64)((double)ticks * 1e9 / (double)cntfrq_el0)
    asm.mrs_cntvct(0)
    asm.ldr(1, 19, CTX_T_START)
    asm.sub(0, 0, 1)
    asm.ucvtf_d_x(0, 0)
    asm.mrs_cntfrq(1)
    asm.ucvtf_d_x(1, 1)
    asm.ldr_d_lit(2, "c_1e9")
    asm.fmul_d(0, 0, 2)
    asm.fdiv_d(0, 0, 1)
    asm.fcvtns_x_d(0, 0)
    asm.str(0, 19, CTX_COMPUTE_TICKS)

    # Populate 128-byte output binary header at ctx->out_buf
    asm.ldr(7, 19, CTX_OUT_BUF)
    asm.mov_imm64(0, MAGIC_OUT)
    asm.str(0, 7, 0)
    for src_off, dst_off in [
        (CTX_N0, 8),
        (CTX_T0, 16),
        (CTX_B_RUN, 24),
        (CTX_N_EXACT, 32),
        (CTX_TAU_SDID, 40),
        (CTX_TAU_SC, 48),
        (CTX_TAU_DID, 56),
        (CTX_NOISE, 64),
        (CTX_ZETA_OM, 72),
        (CTX_ZETA_LAM, 80),
        (CTX_SE_EXACT, 88),
        (CTX_SE_PLACEBO, 96),
        (CTX_EXACT_MEAN, 104),
        (CTX_PLACEBO_MEAN, 112),
        (CTX_COMPUTE_TICKS, 120),
    ]:
        asm.ldr(0, 19, src_off)
        asm.str(0, 7, dst_off)

    # Write output file via direct XNU SYS_open + SYS_write + SYS_close
    asm.ldr(0, 19, CTX_OUT_PATH)
    asm.ldr(1, 19, CTX_OUT_BUF)
    asm.ldr(2, 19, CTX_OUT_BYTES)
    asm.bl("_write_file")

    # Print compact summary to stdout (zero libc printf!)
    emit_write_literal(asm, "str_sdid", b"tau_sdid=")
    asm.ldr_d(0, 19, CTX_TAU_SDID)
    asm.bl("_print_f64")
    emit_write_literal(asm, "str_sc", b" tau_sc=")
    asm.ldr_d(0, 19, CTX_TAU_SC)
    asm.bl("_print_f64")
    emit_write_literal(asm, "str_did", b" tau_did=")
    asm.ldr_d(0, 19, CTX_TAU_DID)
    asm.bl("_print_f64")
    emit_write_literal(asm, "str_se_ex", b" se_exact=")
    asm.ldr_d(0, 19, CTX_SE_EXACT)
    asm.bl("_print_f64")
    emit_write_literal(asm, "str_se_pl", b" se_placebo=")
    asm.ldr_d(0, 19, CTX_SE_PLACEBO)
    asm.bl("_print_f64")
    emit_write_literal(asm, "str_b", b" B=")
    asm.ldr(0, 19, CTX_B_RUN)
    asm.bl("_print_u64")
    emit_write_literal(asm, "str_ms", b" compute_ms=")
    asm.ldr(0, 19, CTX_COMPUTE_TICKS)
    asm.ucvtf_d_x(0, 0)
    asm.ldr_d_lit(1, "c_1e_6")
    asm.fmul_d(0, 0, 1)
    asm.bl("_print_f64")
    emit_print_newline(asm, "str_nl")

    emit_exit(asm, 0)


def build_synthdid_binary(out_path: pathlib.Path = OUT_BIN) -> dict:
    asm = Arm64Asm()

    # FP64 constants in rodata
    asm.add_f64_const("c_zero", 0.0)
    asm.add_f64_const("c_one", 1.0)
    asm.add_f64_const("c_quarter", 0.25)
    asm.add_f64_const("c_1e_6", 1e-6)
    asm.add_f64_const("c_1e_5", 1e-5)
    asm.add_f64_const("c_1e9", 1e9)
    asm.add_f64_const("c_pos_inf", float("inf"))

    # Entry point MUST be first instruction (LC_MAIN entryoff == code_file_off)
    emit_main(asm)

    # Core numerical & SIMD routines
    emit_parse_u64(asm)
    emit_sparsify(asm)
    emit_compute_Ax(asm)
    emit_demean_col(asm)
    emit_fw_solve(asm)
    emit_build_collapsed(asm)
    emit_fit_sdid_core(asm)
    emit_sum_normalize_perm(asm)
    emit_mean_and_pop_sd(asm)

    # Direct XNU syscall runtime helpers (zero libc)
    emit_open_lseek_mmap_ro_subroutine(asm)
    emit_write_file_subroutine(asm)
    emit_print_f64_subroutine(asm)
    emit_print_u64_subroutine(asm)

    machine_bytes, code_len = asm.assemble()
    return emit_macho_arm64(machine_bytes, code_len, out_path, identifier="synthdid_arm64")


if __name__ == "__main__":
    info = build_synthdid_binary()
    print(
        f"Built {info['binary']} | {info['total_bytes']} B total | "
        f"{info['code_bytes']} B code ({info['instruction_count']} insns) | "
        f"{info['rodata_bytes']} B rodata | sha256={info['sha256'][:16]}..."
    )
