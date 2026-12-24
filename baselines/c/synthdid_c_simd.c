/*
 * synthdid_c_simd.c — Matched Vectorized/Reassociated C Baseline (Explicit ARM64 NEON Intrinsics)
 *
 * Implements the exact same quad-column 8-accumulator 128-bit NEON FP64 Frank-Wolfe
 * gradient kernel, NEON Ax/err/update kernels, safe input validation, and SplitMix64
 * Algorithm 4 Placebo Variance Engine as dist/synthdid_arm64 — compiled with clang -O3 -mcpu=native.
 *
 * Purpose: Isolates hand-assembled raw ARM64 Mach-O against an equally vectorized,
 * quad-column-blocked, reassociated C baseline (answering the Opus 5.6 + Astra 6.3
 * requirement to separate IEEE-754 non-reassociation from manual SIMD blocking).
 */

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define MAGIC_IN        0x5344494453494C31ULL
#define MAGIC_OUT       0x53444F5554303031ULL
#define MAX_PANEL_DIM   100000ULL
#define MAX_PANEL_CELLS 100000000ULL
#define MAX_B_PLACEBO   10000000ULL

static inline uint64_t read_cntvct(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v));
    return v;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static inline uint64_t read_cntfrq(void) {
#if defined(__aarch64__)
    uint64_t f;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
    return f;
#else
    return 1000000000ULL;
#endif
}

static int parse_u64_strict(const char *s, uint64_t max_val, uint64_t *out) {
    if (!s || *s == '\0') return 0;
    uint64_t acc = 0;
    for (const unsigned char *p = (const unsigned char *)s; *p != '\0'; p++) {
        if (*p < '0' || *p > '9') return 0;
        acc = acc * 10ULL + (uint64_t)(*p - '0');
        if (acc > max_val) return 0;
    }
    *out = acc;
    return 1;
}

static inline uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void sparsify_vec(double *v, uint64_t n) {
    double mx = v[0];
    for (uint64_t i = 1; i < n; i++) {
        if (v[i] > mx) mx = v[i];
    }
    double thresh = mx * 0.25;
    double s = 0.0;
    for (uint64_t i = 0; i < n; i++) {
        if (v[i] <= thresh) {
            v[i] = 0.0;
        } else {
            s += v[i];
        }
    }
    if (s > 0.0) {
        double inv = 1.0 / s;
        for (uint64_t i = 0; i < n; i++) v[i] *= inv;
    }
}

static void compute_Ax(const double * restrict A, const double * restrict x,
                       double * restrict Ax, uint64_t R_pad, uint64_t C) {
    for (uint64_t r = 0; r < R_pad; r++) Ax[r] = 0.0;
    for (uint64_t j = 0; j < C; j++) {
        double xj = x[j];
        if (xj == 0.0) continue;
        const double *col = A + j * R_pad;
#if defined(__aarch64__)
        float64x2_t vx = vdupq_n_f64(xj);
        uint64_t r = 0;
        for (; r + 3 < R_pad; r += 4) {
            float64x2_t a0 = vld1q_f64(Ax + r);
            float64x2_t a1 = vld1q_f64(Ax + r + 2);
            float64x2_t c0 = vld1q_f64(col + r);
            float64x2_t c1 = vld1q_f64(col + r + 2);
            vst1q_f64(Ax + r, vfmaq_f64(a0, c0, vx));
            vst1q_f64(Ax + r + 2, vfmaq_f64(a1, c1, vx));
        }
        if (r < R_pad) {
            float64x2_t a0 = vld1q_f64(Ax + r);
            float64x2_t c0 = vld1q_f64(col + r);
            vst1q_f64(Ax + r, vfmaq_f64(a0, c0, vx));
        }
#else
        for (uint64_t r = 0; r < R_pad; r++) Ax[r] += xj * col[r];
#endif
    }
}

static void fw_solve(double * restrict A, double * restrict b,
                     uint64_t R, uint64_t R_pad,
                     uint64_t C, uint64_t C_pad, double zeta, int intercept,
                     double * restrict x, double min_dec_sq, uint64_t max_iter,
                     double * restrict Ax, double * restrict err) {
    if (intercept) {
        double inv_R = 1.0 / (double)R;
        for (uint64_t j = 0; j < C; j++) {
            double *col = A + j * R_pad;
            double s = 0.0;
            for (uint64_t r = 0; r < R; r++) s += col[r];
            double mu = s * inv_R;
            for (uint64_t r = 0; r < R; r++) col[r] -= mu;
            if (R_pad > R) col[R] = 0.0;
        }
        double sb = 0.0;
        for (uint64_t r = 0; r < R; r++) sb += b[r];
        double mub = sb * inv_R;
        for (uint64_t r = 0; r < R; r++) b[r] -= mub;
        if (R_pad > R) b[R] = 0.0;
    }

    if (C_pad > C) x[C] = 0.0;
    double zeta2 = zeta * zeta;
    double eta = (double)R * zeta2;
    double inv_R = 1.0 / (double)R;

    compute_Ax(A, x, Ax, R_pad, C);

    double prev_val = 0.0;
    for (uint64_t t = 0; t < max_iter; t++) {
#if defined(__aarch64__)
        for (uint64_t r = 0; r < R_pad; r += 2) {
            vst1q_f64(err + r, vsubq_f64(vld1q_f64(Ax + r), vld1q_f64(b + r)));
        }
#else
        for (uint64_t r = 0; r < R_pad; r++) err[r] = Ax[r] - b[r];
#endif

        double min_g = 0.0;
        uint64_t best_i = 0;
        double dot_gx = 0.0;
        double sum_x2 = 0.0;

        uint64_t j = 0;
#if defined(__aarch64__)
        /* Quad-column 8-accumulator 128-bit NEON FP64 gradient scan matching synthdid_arm64 */
        for (; j + 3 < C; j += 4) {
            const double *c0 = A + j * R_pad;
            const double *c1 = c0 + R_pad;
            const double *c2 = c1 + R_pad;
            const double *c3 = c2 + R_pad;

            float64x2_t a0a = vdupq_n_f64(0.0), a0b = vdupq_n_f64(0.0);
            float64x2_t a1a = vdupq_n_f64(0.0), a1b = vdupq_n_f64(0.0);
            float64x2_t a2a = vdupq_n_f64(0.0), a2b = vdupq_n_f64(0.0);
            float64x2_t a3a = vdupq_n_f64(0.0), a3b = vdupq_n_f64(0.0);

            uint64_t r = 0;
            for (; r + 3 < R_pad; r += 4) {
                float64x2_t e0 = vld1q_f64(err + r);
                float64x2_t e1 = vld1q_f64(err + r + 2);
                a0a = vfmaq_f64(a0a, e0, vld1q_f64(c0 + r));
                a0b = vfmaq_f64(a0b, e1, vld1q_f64(c0 + r + 2));
                a1a = vfmaq_f64(a1a, e0, vld1q_f64(c1 + r));
                a1b = vfmaq_f64(a1b, e1, vld1q_f64(c1 + r + 2));
                a2a = vfmaq_f64(a2a, e0, vld1q_f64(c2 + r));
                a2b = vfmaq_f64(a2b, e1, vld1q_f64(c2 + r + 2));
                a3a = vfmaq_f64(a3a, e0, vld1q_f64(c3 + r));
                a3b = vfmaq_f64(a3b, e1, vld1q_f64(c3 + r + 2));
            }
            if (r < R_pad) {
                float64x2_t e0 = vld1q_f64(err + r);
                a0a = vfmaq_f64(a0a, e0, vld1q_f64(c0 + r));
                a1a = vfmaq_f64(a1a, e0, vld1q_f64(c1 + r));
                a2a = vfmaq_f64(a2a, e0, vld1q_f64(c2 + r));
                a3a = vfmaq_f64(a3a, e0, vld1q_f64(c3 + r));
            }

            double d0 = vaddvq_f64(vaddq_f64(a0a, a0b));
            double d1 = vaddvq_f64(vaddq_f64(a1a, a1b));
            double d2 = vaddvq_f64(vaddq_f64(a2a, a2b));
            double d3 = vaddvq_f64(vaddq_f64(a3a, a3b));

            double x0 = x[j], x1 = x[j + 1], x2 = x[j + 2], x3 = x[j + 3];
            double g0 = d0 + eta * x0;
            double g1 = d1 + eta * x1;
            double g2 = d2 + eta * x2;
            double g3 = d3 + eta * x3;

            dot_gx += g0 * x0 + g1 * x1 + g2 * x2 + g3 * x3;
            sum_x2 += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;

            if (j == 0 || g0 < min_g) { min_g = g0; best_i = j; }
            if (g1 < min_g) { min_g = g1; best_i = j + 1; }
            if (g2 < min_g) { min_g = g2; best_i = j + 2; }
            if (g3 < min_g) { min_g = g3; best_i = j + 3; }
        }
#endif
        for (; j < C; j++) {
            const double *col = A + j * R_pad;
#if defined(__aarch64__)
            float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
            uint64_t r = 0;
            for (; r + 3 < R_pad; r += 4) {
                a0 = vfmaq_f64(a0, vld1q_f64(err + r), vld1q_f64(col + r));
                a1 = vfmaq_f64(a1, vld1q_f64(err + r + 2), vld1q_f64(col + r + 2));
            }
            if (r < R_pad) {
                a0 = vfmaq_f64(a0, vld1q_f64(err + r), vld1q_f64(col + r));
            }
            double d = vaddvq_f64(vaddq_f64(a0, a1));
#else
            double d = 0.0;
            for (uint64_t r = 0; r < R_pad; r++) d += err[r] * col[r];
#endif
            double xj = x[j];
            double g = d + eta * xj;
            dot_gx += g * xj;
            sum_x2 += xj * xj;
            if (j == 0 || g < min_g) {
                min_g = g;
                best_i = j;
            }
        }

        const double *best_col = A + best_i * R_pad;
#if defined(__aarch64__)
        float64x2_t v_derr2 = vdupq_n_f64(0.0);
        for (uint64_t r = 0; r < R_pad; r += 2) {
            float64x2_t de = vsubq_f64(vld1q_f64(best_col + r), vld1q_f64(Ax + r));
            v_derr2 = vfmaq_f64(v_derr2, de, de);
        }
        double sum_derr2 = vaddvq_f64(v_derr2);
#else
        double sum_derr2 = 0.0;
        for (uint64_t r = 0; r < R_pad; r++) {
            double de = best_col[r] - Ax[r];
            sum_derr2 += de * de;
        }
#endif
        double xi = x[best_i];
        double sum_dx2 = sum_x2 + 1.0 - 2.0 * xi;
        double denom = sum_derr2 + eta * sum_dx2;

        double sum_err2 = 0.0;
        double sum_x2_new = 0.0;
        if (denom > 0.0) {
            double step = (dot_gx - min_g) / denom;
            if (step < 0.0) step = 0.0;
            if (step > 1.0) step = 1.0;
            double one_minus = 1.0 - step;
#if defined(__aarch64__)
            float64x2_t vom = vdupq_n_f64(one_minus);
            for (uint64_t jj = 0; jj < C_pad; jj += 2) {
                vst1q_f64(x + jj, vmulq_f64(vld1q_f64(x + jj), vom));
            }
            x[best_i] += step;

            if ((t & 63ULL) != 63ULL) {
                float64x2_t vs = vdupq_n_f64(step);
                float64x2_t verr2 = vdupq_n_f64(0.0);
                for (uint64_t r = 0; r < R_pad; r += 2) {
                    float64x2_t axv = vld1q_f64(Ax + r);
                    float64x2_t bcv = vld1q_f64(best_col + r);
                    float64x2_t axn = vfmaq_f64(axv, vsubq_f64(bcv, axv), vs);
                    vst1q_f64(Ax + r, axn);
                    float64x2_t ev = vsubq_f64(axn, vld1q_f64(b + r));
                    verr2 = vfmaq_f64(verr2, ev, ev);
                }
                sum_err2 = vaddvq_f64(verr2);
            } else {
                compute_Ax(A, x, Ax, R_pad, C);
                float64x2_t verr2 = vdupq_n_f64(0.0);
                for (uint64_t r = 0; r < R_pad; r += 2) {
                    float64x2_t ev = vsubq_f64(vld1q_f64(Ax + r), vld1q_f64(b + r));
                    verr2 = vfmaq_f64(verr2, ev, ev);
                }
                sum_err2 = vaddvq_f64(verr2);
            }
            float64x2_t vx2 = vdupq_n_f64(0.0);
            for (uint64_t jj = 0; jj < C_pad; jj += 2) {
                float64x2_t xv = vld1q_f64(x + jj);
                vx2 = vfmaq_f64(vx2, xv, xv);
            }
            sum_x2_new = vaddvq_f64(vx2);
#else
            for (uint64_t jj = 0; jj < C_pad; jj++) x[jj] *= one_minus;
            x[best_i] += step;
            if ((t & 63ULL) != 63ULL) {
                for (uint64_t r = 0; r < R_pad; r++) {
                    double axn = Ax[r] + step * (best_col[r] - Ax[r]);
                    Ax[r] = axn;
                    double e = axn - b[r];
                    sum_err2 += e * e;
                }
            } else {
                compute_Ax(A, x, Ax, R_pad, C);
                for (uint64_t r = 0; r < R_pad; r++) {
                    double e = Ax[r] - b[r];
                    sum_err2 += e * e;
                }
            }
            for (uint64_t jj = 0; jj < C_pad; jj++) sum_x2_new += x[jj] * x[jj];
#endif
        } else {
            for (uint64_t r = 0; r < R_pad; r++) {
                double e = Ax[r] - b[r];
                sum_err2 += e * e;
            }
            sum_x2_new = sum_x2;
        }

        double val = zeta2 * sum_x2_new + sum_err2 * inv_R;
        if (t >= 1 && (prev_val - val) <= min_dec_sq) {
            break;
        }
        prev_val = val;
    }
}

typedef struct {
    double *Yc;
    double *A_buf;
    double *b_buf;
    double *Ax_buf;
    double *err_buf;
    double *om_tmp;
    double *lam_tmp;
    uint64_t *perm;
} Workspace;

static void build_collapsed(const double *Y, const uint64_t *perm,
                            uint64_t N0_cur, uint64_t N1_cur,
                            uint64_t T, uint64_t T0, uint64_t T1,
                            double *Yc) {
    uint64_t stride = T0 + 1;
    double inv_T1 = 1.0 / (double)T1;
    double inv_N1 = 1.0 / (double)N1_cur;

    for (uint64_t i = 0; i < N0_cur; i++) {
        uint64_t row_id = perm ? perm[i] : i;
        const double *yrow = Y + row_id * T;
        double *crow = Yc + i * stride;
        for (uint64_t t = 0; t < T0; t++) crow[t] = yrow[t];
        double s = 0.0;
        for (uint64_t t = T0; t < T; t++) s += yrow[t];
        crow[T0] = s * inv_T1;
    }

    double *trow = Yc + N0_cur * stride;
    for (uint64_t t = 0; t <= T0; t++) trow[t] = 0.0;

    for (uint64_t k = 0; k < N1_cur; k++) {
        uint64_t row_id = perm ? perm[N0_cur + k] : (N0_cur + k);
        const double *yrow = Y + row_id * T;
        for (uint64_t t = 0; t < T0; t++) trow[t] += yrow[t];
        double s = 0.0;
        for (uint64_t t = T0; t < T; t++) s += yrow[t];
        trow[T0] += s * inv_T1;
    }
    for (uint64_t t = 0; t <= T0; t++) trow[t] *= inv_N1;
}

static double fit_sdid_core(const double *Y, const uint64_t *perm,
                            uint64_t N0_cur, uint64_t N1_cur,
                            uint64_t T, uint64_t T0, uint64_t T1,
                            double zeta_om, double zeta_lam, double min_dec_sq,
                            const double *warm_om, const double *warm_lam,
                            double *out_om, double *out_lam,
                            Workspace *ws) {
    uint64_t stride = T0 + 1;
    uint64_t N0_pad = (N0_cur + 1ULL) & ~1ULL;
    uint64_t T0_pad = (T0 + 1ULL) & ~1ULL;

    build_collapsed(Y, perm, N0_cur, N1_cur, T, T0, T1, ws->Yc);

    for (uint64_t j = 0; j < T0; j++) {
        double *col = ws->A_buf + j * N0_pad;
        for (uint64_t i = 0; i < N0_cur; i++) col[i] = ws->Yc[i * stride + j];
        if (N0_pad > N0_cur) col[N0_cur] = 0.0;
    }
    for (uint64_t i = 0; i < N0_cur; i++) ws->b_buf[i] = ws->Yc[i * stride + T0];
    if (N0_pad > N0_cur) ws->b_buf[N0_cur] = 0.0;

    if (warm_lam) {
        for (uint64_t j = 0; j < T0; j++) ws->lam_tmp[j] = warm_lam[j];
    } else {
        double u = 1.0 / (double)T0;
        for (uint64_t j = 0; j < T0; j++) ws->lam_tmp[j] = u;
    }
    if (T0_pad > T0) ws->lam_tmp[T0] = 0.0;

    fw_solve(ws->A_buf, ws->b_buf, N0_cur, N0_pad, T0, T0_pad,
             zeta_lam, 1, ws->lam_tmp, min_dec_sq, 100, ws->Ax_buf, ws->err_buf);
    sparsify_vec(ws->lam_tmp, T0);
    fw_solve(ws->A_buf, ws->b_buf, N0_cur, N0_pad, T0, T0_pad,
             zeta_lam, 0, ws->lam_tmp, min_dec_sq, 10000, ws->Ax_buf, ws->err_buf);

    for (uint64_t j = 0; j < N0_cur; j++) {
        double *col = ws->A_buf + j * T0_pad;
        const double *crow = ws->Yc + j * stride;
        for (uint64_t t = 0; t < T0; t++) col[t] = crow[t];
        if (T0_pad > T0) col[T0] = 0.0;
    }
    const double *trow = ws->Yc + N0_cur * stride;
    for (uint64_t t = 0; t < T0; t++) ws->b_buf[t] = trow[t];
    if (T0_pad > T0) ws->b_buf[T0] = 0.0;

    if (warm_om) {
        for (uint64_t j = 0; j < N0_cur; j++) ws->om_tmp[j] = warm_om[j];
    } else {
        double u = 1.0 / (double)N0_cur;
        for (uint64_t j = 0; j < N0_cur; j++) ws->om_tmp[j] = u;
    }
    if (N0_pad > N0_cur) ws->om_tmp[N0_cur] = 0.0;

    fw_solve(ws->A_buf, ws->b_buf, T0, T0_pad, N0_cur, N0_pad,
             zeta_om, 1, ws->om_tmp, min_dec_sq, 100, ws->Ax_buf, ws->err_buf);
    sparsify_vec(ws->om_tmp, N0_cur);
    fw_solve(ws->A_buf, ws->b_buf, T0, T0_pad, N0_cur, N0_pad,
             zeta_om, 0, ws->om_tmp, min_dec_sq, 10000, ws->Ax_buf, ws->err_buf);

    if (out_om) memcpy(out_om, ws->om_tmp, N0_cur * sizeof(double));
    if (out_lam) memcpy(out_lam, ws->lam_tmp, T0 * sizeof(double));

    double treated_diff = trow[T0];
    for (uint64_t t = 0; t < T0; t++) treated_diff -= trow[t] * ws->lam_tmp[t];

    double ctrl_diff = 0.0;
    for (uint64_t i = 0; i < N0_cur; i++) {
        const double *crow = ws->Yc + i * stride;
        double d = crow[T0];
        for (uint64_t t = 0; t < T0; t++) d -= crow[t] * ws->lam_tmp[t];
        ctrl_diff += ws->om_tmp[i] * d;
    }
    return treated_diff - ctrl_diff;
}

static void sum_normalize_perm(const double *src_om, const uint64_t *perm,
                               uint64_t n, double *dst) {
    double s = 0.0;
    for (uint64_t i = 0; i < n; i++) {
        double v = src_om[perm[i]];
        dst[i] = v;
        s += v;
    }
    if (s > 0.0) {
        double inv = 1.0 / s;
        for (uint64_t i = 0; i < n; i++) dst[i] *= inv;
    } else {
        double u = 1.0 / (double)n;
        for (uint64_t i = 0; i < n; i++) dst[i] = u;
    }
}

static void mean_and_pop_sd(const double *arr, uint64_t n, double *out_mean, double *out_sd) {
    if (n == 0) {
        *out_mean = 0.0;
        *out_sd = 0.0;
        return;
    }
    double s = 0.0;
    for (uint64_t i = 0; i < n; i++) s += arr[i];
    double mu = s / (double)n;
    double ss = 0.0;
    for (uint64_t i = 0; i < n; i++) {
        double d = arr[i] - mu;
        ss += d * d;
    }
    *out_mean = mu;
    *out_sd = sqrt(ss / (double)n);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <input.bin> <output.bin> [B_override]\n", argv[0]);
        return 1;
    }
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) {
        perror("open");
        return 2;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 64) {
        close(fd);
        return 2;
    }
    void *mapped = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) return 3;

    const uint64_t *hdr = (const uint64_t *)mapped;
    if (hdr[0] != MAGIC_IN) {
        fprintf(stderr, "Bad magic\n");
        return 2;
    }
    uint64_t N = hdr[1], T = hdr[2], N0 = hdr[3], T0 = hdr[4];
    uint64_t B_placebo = hdr[5], seed = hdr[6], flags = hdr[7];
    if (N < 3 || N > MAX_PANEL_DIM || T < 3 || T > MAX_PANEL_DIM) {
        fprintf(stderr, "Invalid panel dimensions N=%llu T=%llu\n",
                (unsigned long long)N, (unsigned long long)T);
        return 2;
    }
    if (N0 < 1 || N0 >= N || T0 < 2 || T0 >= T || N0 * (T0 - 1) < 2) {
        fprintf(stderr, "Invalid split N0=%llu T0=%llu\n",
                (unsigned long long)N0, (unsigned long long)T0);
        return 2;
    }
    uint64_t n_cells = N * T;
    if (n_cells > MAX_PANEL_CELLS || (uint64_t)st.st_size < 64ULL + 8ULL * n_cells) {
        fprintf(stderr, "Truncated or oversized panel payload\n");
        return 2;
    }
    if (argc >= 4) {
        if (!parse_u64_strict(argv[3], MAX_B_PLACEBO, &B_placebo)) {
            fprintf(stderr, "Invalid B_override: %s\n", argv[3]);
            return 2;
        }
    } else if (B_placebo > MAX_B_PLACEBO) {
        fprintf(stderr, "Invalid B_placebo=%llu\n", (unsigned long long)B_placebo);
        return 2;
    }
    uint64_t N1 = N - N0;
    uint64_t T1 = T - T0;
    const double *Y = (const double *)((const uint8_t *)mapped + 64);
    for (uint64_t k = 0; k < n_cells; k++) {
        if (!isfinite(Y[k])) {
            fprintf(stderr, "Non-finite value in Y at index %llu\n", (unsigned long long)k);
            return 6;
        }
    }

    uint64_t N0_pad = (N0 + 1ULL) & ~1ULL;
    uint64_t T0_pad = (T0 + 1ULL) & ~1ULL;
    uint64_t max_RC = N0_pad > T0_pad ? N0_pad : T0_pad;
    uint64_t A_cap = (T0 * N0_pad > N0 * T0_pad) ? (T0 * N0_pad) : (N0 * T0_pad);

    Workspace ws;
    ws.Yc = (double *)calloc((N0 + 1) * (T0 + 1), sizeof(double));
    ws.A_buf = (double *)calloc(A_cap + 4, sizeof(double));
    ws.b_buf = (double *)calloc(max_RC + 4, sizeof(double));
    ws.Ax_buf = (double *)calloc(max_RC + 4, sizeof(double));
    ws.err_buf = (double *)calloc(max_RC + 4, sizeof(double));
    ws.om_tmp = (double *)calloc(N0_pad + 4, sizeof(double));
    ws.lam_tmp = (double *)calloc(T0_pad + 4, sizeof(double));
    ws.perm = (uint64_t *)calloc(N0 + 4, sizeof(uint64_t));

    double *omega_sdid = (double *)calloc(N0_pad + 4, sizeof(double));
    double *lambda_sdid = (double *)calloc(T0_pad + 4, sizeof(double));
    double *omega_sc = (double *)calloc(N0_pad + 4, sizeof(double));
    double *warm_om = (double *)calloc(N0_pad + 4, sizeof(double));

    uint64_t n_exact = ((flags & 1ULL) && N1 == 1 && N0 > 1) ? N0 : 0;
    uint64_t B_run = (B_placebo > 0 && N0 > N1) ? B_placebo : 0;
    double *exact_taus = (double *)calloc(n_exact + 1, sizeof(double));
    double *placebo_taus = (double *)calloc(B_run + 1, sizeof(double));

    if (!ws.Yc || !ws.A_buf || !ws.b_buf || !ws.Ax_buf || !ws.err_buf ||
        !ws.om_tmp || !ws.lam_tmp || !ws.perm || !omega_sdid || !lambda_sdid ||
        !omega_sc || !warm_om || !exact_taus || !placebo_taus) {
        fprintf(stderr, "Allocation failure\n");
        return 3;
    }

    uint64_t t_start = read_cntvct();

    uint64_t M_diff = N0 * (T0 - 1);
    double sum_d = 0.0;
    for (uint64_t i = 0; i < N0; i++) {
        const double *row = Y + i * T;
        for (uint64_t t = 0; t + 1 < T0; t++) sum_d += (row[t + 1] - row[t]);
    }
    double mean_d = sum_d / (double)M_diff;
    double ss_d = 0.0;
    for (uint64_t i = 0; i < N0; i++) {
        const double *row = Y + i * T;
        for (uint64_t t = 0; t + 1 < T0; t++) {
            double d = (row[t + 1] - row[t]) - mean_d;
            ss_d += d * d;
        }
    }
    double noise_level = sqrt(ss_d / (double)(M_diff - 1));
    double zeta_omega = sqrt(sqrt((double)(N1 * T1))) * noise_level;
    double zeta_lambda = 1e-6 * noise_level;
    double min_dec = 1e-5 * noise_level;
    double min_dec_sq = min_dec * min_dec;

    double tau_sdid = fit_sdid_core(Y, NULL, N0, N1, T, T0, T1,
                                    zeta_omega, zeta_lambda, min_dec_sq,
                                    NULL, NULL, omega_sdid, lambda_sdid, &ws);

    double tau_sc = 0.0;
    double tau_did = 0.0;
    if (flags & 2ULL) {
        uint64_t stride = T0 + 1;
        double mean_ctrl_pre = 0.0, mean_ctrl_post = 0.0;
        for (uint64_t i = 0; i < N0; i++) {
            const double *crow = ws.Yc + i * stride;
            double s = 0.0;
            for (uint64_t t = 0; t < T0; t++) s += crow[t];
            mean_ctrl_pre += s / (double)T0;
            mean_ctrl_post += crow[T0];
        }
        mean_ctrl_pre /= (double)N0;
        mean_ctrl_post /= (double)N0;
        const double *trow = ws.Yc + N0 * stride;
        double mean_tr_pre = 0.0;
        for (uint64_t t = 0; t < T0; t++) mean_tr_pre += trow[t];
        mean_tr_pre /= (double)T0;
        double mean_tr_post = trow[T0];
        tau_did = (mean_tr_post - mean_tr_pre) - (mean_ctrl_post - mean_ctrl_pre);

        for (uint64_t j = 0; j < N0; j++) {
            double *col = ws.A_buf + j * T0_pad;
            const double *crow = ws.Yc + j * stride;
            for (uint64_t t = 0; t < T0; t++) col[t] = crow[t];
            if (T0_pad > T0) col[T0] = 0.0;
        }
        for (uint64_t t = 0; t < T0; t++) ws.b_buf[t] = trow[t];
        if (T0_pad > T0) ws.b_buf[T0] = 0.0;

        double u = 1.0 / (double)N0;
        for (uint64_t j = 0; j < N0; j++) omega_sc[j] = u;
        if (N0_pad > N0) omega_sc[N0] = 0.0;

        fw_solve(ws.A_buf, ws.b_buf, T0, T0_pad, N0, N0_pad,
                 zeta_lambda, 0, omega_sc, min_dec_sq, 100, ws.Ax_buf, ws.err_buf);
        sparsify_vec(omega_sc, N0);
        fw_solve(ws.A_buf, ws.b_buf, T0, T0_pad, N0, N0_pad,
                 zeta_lambda, 0, omega_sc, min_dec_sq, 10000, ws.Ax_buf, ws.err_buf);

        double ctrl_post_sc = 0.0;
        for (uint64_t i = 0; i < N0; i++) ctrl_post_sc += omega_sc[i] * ws.Yc[i * stride + T0];
        tau_sc = mean_tr_post - ctrl_post_sc;
    }

    double exact_mean = 0.0, se_exact = 0.0;
    if (n_exact > 0) {
        uint64_t N0_p = N0 - 1;
        for (uint64_t k = 0; k < N0; k++) {
            uint64_t idx = 0;
            for (uint64_t i = 0; i < N0; i++) {
                if (i != k) ws.perm[idx++] = i;
            }
            ws.perm[N0_p] = k;
            sum_normalize_perm(omega_sdid, ws.perm, N0_p, warm_om);
            exact_taus[k] = fit_sdid_core(Y, ws.perm, N0_p, 1, T, T0, T1,
                                          zeta_omega, zeta_lambda, min_dec_sq,
                                          warm_om, lambda_sdid, NULL, NULL, &ws);
        }
        mean_and_pop_sd(exact_taus, n_exact, &exact_mean, &se_exact);
    }

    double placebo_mean = 0.0, se_placebo = 0.0;
    if (B_run > 0) {
        uint64_t rng = seed;
        uint64_t N0_p = N0 - N1;
        for (uint64_t b = 0; b < B_run; b++) {
            for (uint64_t k = 0; k < N0; k++) ws.perm[k] = k;
            for (uint64_t k = N0 - 1; k > 0; k--) {
                uint64_t r = splitmix64(&rng);
                uint64_t j = r % (k + 1);
                uint64_t tmp = ws.perm[k];
                ws.perm[k] = ws.perm[j];
                ws.perm[j] = tmp;
            }
            sum_normalize_perm(omega_sdid, ws.perm, N0_p, warm_om);
            placebo_taus[b] = fit_sdid_core(Y, ws.perm, N0_p, N1, T, T0, T1,
                                            zeta_omega, zeta_lambda, min_dec_sq,
                                            warm_om, lambda_sdid, NULL, NULL, &ws);
        }
        mean_and_pop_sd(placebo_taus, B_run, &placebo_mean, &se_placebo);
    }

    uint64_t t_end = read_cntvct();
    uint64_t compute_ticks = t_end - t_start;
    uint64_t freq = read_cntfrq();
    uint64_t compute_ns = (uint64_t)((__uint128_t)compute_ticks * 1000000000ULL / freq);

    size_t out_bytes = 128 + (N0 + T0 + N0 + n_exact + B_run) * sizeof(double);
    uint8_t *out_buf = (uint8_t *)calloc(1, out_bytes);
    if (!out_buf) {
        fprintf(stderr, "Allocation failure for output buffer\n");
        return 3;
    }
    uint64_t *oh = (uint64_t *)out_buf;
    double *od = (double *)out_buf;
    oh[0] = MAGIC_OUT;
    oh[1] = N0;
    oh[2] = T0;
    oh[3] = B_run;
    oh[4] = n_exact;
    od[5] = tau_sdid;
    od[6] = tau_sc;
    od[7] = tau_did;
    od[8] = noise_level;
    od[9] = zeta_omega;
    od[10] = zeta_lambda;
    od[11] = se_exact;
    od[12] = se_placebo;
    od[13] = exact_mean;
    od[14] = placebo_mean;
    oh[15] = compute_ns;

    double *p = (double *)(out_buf + 128);
    memcpy(p, omega_sdid, N0 * sizeof(double)); p += N0;
    memcpy(p, lambda_sdid, T0 * sizeof(double)); p += T0;
    memcpy(p, omega_sc, N0 * sizeof(double)); p += N0;
    if (n_exact) { memcpy(p, exact_taus, n_exact * sizeof(double)); p += n_exact; }
    if (B_run)   { memcpy(p, placebo_taus, B_run * sizeof(double)); }

    FILE *fp = fopen(argv[2], "wb");
    if (!fp) {
        perror("fopen");
        return 4;
    }
    if (fwrite(out_buf, 1, out_bytes, fp) != out_bytes) {
        fclose(fp);
        return 5;
    }
    fclose(fp);

    double ms = (double)compute_ns * 1e-6;
    printf("tau_sdid=%.9f tau_sc=%.9f tau_did=%.9f se_exact=%.9f se_placebo=%.9f B=%llu compute_ms=%.3f\n",
           tau_sdid, tau_sc, tau_did, se_exact, se_placebo, (unsigned long long)B_run, ms);
    return 0;
}
