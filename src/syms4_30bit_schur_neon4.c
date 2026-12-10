/*
 * syms4_30bit_schur_neon4.c
 *
 * Hakem-Zirhli Zirve Laboratuvari - Cephe 1 (Acik 2):
 *   Gerçek 30-Bit Crossover Rejimi (q < 2^30, q in {2^24-3, 2^28+3, 2^29-43, 2^30-105})
 *   Uzerinde %100 Tasmasiz 12x12 Pfaffian-Schur + int32x4_t NEON4x Motorlari:
 *     - Motor A (barrett_neon4): 32-bit Signed Barrett NEON4x (vqdmulhq_s32) + 64-bit/u128 guvenli ara toplamlar
 *     - Motor B (mont_neon4):    32-bit Signed Montgomery NEON4x (Seiler-style vqdmulhq_s32 + vhsubq_s32,
 *                                5-komutluk 32-bit carpma, simetrik [-q/2, q/2], 64-bit lazy 12x12 Gauss
 *                                SIFIR ara indirgeme, %100 NEON64 indirgeme, SIFIR bolme/tasma!)
 *     - Referans (scalar20):     %100 tasmasiz 64-bit/u128 20x20 KSY Dixon referansi
 *     - bench_rho:               Gercek 30-bit q=2^30-105 uzerinde E(F_{q^3}): y^2=x^3+7 6-katli
 *                                batch-affine (K=64) Pollard Rho 1c / 8c donanim olcumu
 *     - bench_wied:              Gercek 90-bit grup mertebesi r ~ 2^90 uzerinde u128 mod r
 *                                CSR Wiedemann SpMV 1c / 8c donanim olcumu
 *
 * Derleme:
 *   /usr/bin/clang -O3 -mcpu=apple-m1 -pthread -std=c11 -Wall -Wextra -o syms4_30bit_schur_neon4 syms4_30bit_schur_neon4.c
 */

#define _POSIX_C_SOURCE 200809L

/* Portability note: the 30-bit Seiler-style Signed Montgomery & Signed Barrett
 * SIMD backends use ARM64 (AArch64) NEON intrinsics (vqdmulhq_s32, vhsubq_s32,
 * vmull_u32, vmull_high_u32). Build on Apple Silicon or AArch64 Linux, or pass
 * an aarch64 cross-compiler. On x86_64, only the scalar20 reference path is
 * architecture-independent; an AVX2 port requires replacing vqdmulhq_s32 +
 * vhsubq_s32 with signed 32x32->64 Montgomery widening multiplies. */
#if !defined(__aarch64__) && !defined(_M_ARM64)
#error "syms4_30bit_schur_neon4.c requires ARM64 (AArch64) with NEON (<arm_neon.h>)."
#endif

#include <arm_neon.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef unsigned __int128 u128;
typedef __int128          i128;

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

/* ============================================================================
 * 1. Tasmasiz 30-Bit F_q Aritmetigi: Skaler u64/u128 + Barrett NEON4 + Montgomery NEON4
 * ============================================================================ */

#define INV_TBL_LIMIT 65536u

typedef struct {
    uint32_t q;
    int32_t  q_s32;
    int32_t  q_half;           /* (q - 1) / 2 */
    int      q_bits;           /* 2^(k-1) < q < 2^k, k <= 30 */
    int      barrett_shift;    /* k - 1 */
    int32_t  mu_barrett;       /* floor(2^(30 + k) / q) < 2^31 -> vqdmulhq_s32 Barrett! */
    uint64_t mu64;             /* floor(2^64 / q) -> u128 exact Barrett */
    uint64_t q2;               /* q * q */
    /* Signed Montgomery sabitleri (R = 2^32, q < 2^30, q tek) */
    int32_t  qinv;             /* q^{-1} mod 2^32 (signed int32_t) */
    int32_t  R_mod_q_sym;      /* 2^32 mod q in [-q/2, q/2] */
    uint32_t R_mod_q;          /* 2^32 mod q in [0, q-1] */
    uint32_t R2_mod_q;         /* 2^64 mod q in [0, q-1] */
    int32_t  R2_mod_q_sym;     /* 2^64 mod q in [-q/2, q/2] */
    uint32_t inv_small[65];    /* k^{-1} mod q */
    int32_t  inv_small_m[65];  /* (k^{-1} * R) mod q in [-q/2, q/2] */
    int32_t  small_m[65];      /* (k * R) mod q in [-q/2, q/2] */
    uint32_t *inv_tbl;         /* yalnizca q <= 65536 icin */
} FqCtx;

static inline uint32_t barrett_mod64(uint64_t x, const FqCtx *ctx) {
    uint64_t quot = (uint64_t)(((u128)x * (u128)ctx->mu64) >> 64);
    uint64_t r = x - quot * (uint64_t)ctx->q;
    if (r >= ctx->q) r -= ctx->q;
    if (r >= ctx->q) r -= ctx->q;
    return (uint32_t)r;
}

static inline uint32_t fq_add(uint32_t a, uint32_t b, uint32_t q) {
    uint32_t s = a + b;
    return s >= q ? s - q : s;
}

static inline uint32_t fq_sub(uint32_t a, uint32_t b, uint32_t q) {
    return a >= b ? a - b : a + q - b;
}

static inline uint32_t fq_neg(uint32_t a, uint32_t q) {
    return a == 0 ? 0 : q - a;
}

static inline uint32_t fq_mul(uint32_t a, uint32_t b, const FqCtx *ctx) {
    return barrett_mod64((uint64_t)a * (uint64_t)b, ctx);
}

static inline uint32_t fq_from_i64(int64_t v, uint32_t q) {
    int64_t r = v % (int64_t)q;
    return (uint32_t)(r < 0 ? r + (int64_t)q : r);
}

static inline int32_t to_sym_s32(uint32_t a, const FqCtx *ctx) {
    int32_t x = (int32_t)a;
    return (x > ctx->q_half) ? (x - ctx->q_s32) : x;
}

static inline uint32_t from_sym_s32(int32_t a, const FqCtx *ctx) {
    int32_t x = a;
    if (x < 0) x += ctx->q_s32;
    if (x < 0) x += ctx->q_s32;
    if (x >= ctx->q_s32) x -= ctx->q_s32;
    return (uint32_t)x;
}

/* Skaler 32-bit Signed Montgomery carpma: (a * b * 2^{-32}) mod q, |a|<2q, |b|<q => |res|<q */
static inline int32_t mont_mul_sc(int32_t a, int32_t b, const FqCtx *ctx) {
    int64_t prod = (int64_t)a * (int64_t)b;
    int32_t t = (int32_t)((uint32_t)prod * (uint32_t)ctx->qinv);
    int64_t res = (prod - (int64_t)t * (int64_t)ctx->q_s32) >> 32;
    int32_t r = (int32_t)res;
    if (r > ctx->q_half) r -= ctx->q_s32;
    else if (r < -ctx->q_half) r += ctx->q_s32;
    return r;
}

static inline int32_t to_mont_sc(uint32_t a, const FqCtx *ctx) {
    return mont_mul_sc(to_sym_s32(a, ctx), ctx->R2_mod_q_sym, ctx);
}

/* Hizli Genisletilmis Oklid (30-bit tam kesin, int32_t tasmasiz: |quot*newt| <= q < 2^30!) */
static uint32_t fq_inv_euclid(uint32_t a, uint32_t q) {
    if (a == 0) return 0;
    int32_t t = 0, newt = 1;
    int32_t r = (int32_t)q, newr = (int32_t)a;
    while (newr != 0) {
        int32_t quot = r / newr;
        int32_t tmp = t - quot * newt;
        t = newt; newt = tmp;
        tmp = r - quot * newr;
        r = newr; newr = tmp;
    }
    if (t < 0) t += (int32_t)q;
    return (uint32_t)t;
}

static inline uint32_t fq_inv_fast(uint32_t a, const FqCtx *ctx) {
    if (ctx->inv_tbl != NULL) return ctx->inv_tbl[a];
    return fq_inv_euclid(a, ctx->q);
}

/* 4-elemanli Montgomery toplu tersleme (standart [0,q-1] alani): 1 Oklid + 9 carpma! */
static inline void batch_inv4_std(uint32_t out[4], const uint32_t in[4], const int dead[4], const FqCtx *ctx) {
    if (ctx->inv_tbl != NULL) {
        for (int l = 0; l < 4; l++) out[l] = dead[l] ? 0u : ctx->inv_tbl[in[l]];
        return;
    }
    uint32_t a[4];
    for (int l = 0; l < 4; l++) a[l] = (dead[l] || in[l] == 0u) ? 1u : in[l];
    uint32_t p0 = a[0];
    uint32_t p1 = fq_mul(p0, a[1], ctx);
    uint32_t p2 = fq_mul(p1, a[2], ctx);
    uint32_t p3 = fq_mul(p2, a[3], ctx);
    uint32_t inv_all = fq_inv_euclid(p3, ctx->q);
    out[3] = dead[3] ? 0u : fq_mul(inv_all, p2, ctx);
    inv_all = fq_mul(inv_all, a[3], ctx);
    out[2] = dead[2] ? 0u : fq_mul(inv_all, p1, ctx);
    inv_all = fq_mul(inv_all, a[2], ctx);
    out[1] = dead[1] ? 0u : fq_mul(inv_all, p0, ctx);
    out[0] = dead[0] ? 0u : fq_mul(inv_all, a[1], ctx);
}

/* 4-elemanli Montgomery toplu tersleme (Signed Montgomery alani!): 1 Oklid + 9 mont_mul! */
static inline void batch_inv4_mont(int32_t out[4], const int32_t in[4], const int dead[4], const FqCtx *ctx) {
    int32_t one_m = ctx->R_mod_q_sym;
    int32_t a[4];
    for (int l = 0; l < 4; l++) a[l] = (dead[l] || in[l] == 0) ? one_m : in[l];
    int32_t p0 = a[0];
    int32_t p1 = mont_mul_sc(p0, a[1], ctx);
    int32_t p2 = mont_mul_sc(p1, a[2], ctx);
    int32_t p3 = mont_mul_sc(p2, a[3], ctx);
    uint32_t p3_std = from_sym_s32(p3, ctx);
    /* p3_std == (x0*x1*x2*x3 * R) mod q -> inv(p3_std) * R^2 == (x0*x1*x2*x3)^{-1} * R mod q! */
    uint32_t inv_std = fq_inv_fast(p3_std, ctx);
    int32_t inv_all = to_sym_s32(fq_mul(inv_std, ctx->R2_mod_q, ctx), ctx);
    out[3] = dead[3] ? 0 : mont_mul_sc(inv_all, p2, ctx);
    inv_all = mont_mul_sc(inv_all, a[3], ctx);
    out[2] = dead[2] ? 0 : mont_mul_sc(inv_all, p1, ctx);
    inv_all = mont_mul_sc(inv_all, a[2], ctx);
    out[1] = dead[1] ? 0 : mont_mul_sc(inv_all, p0, ctx);
    out[0] = dead[0] ? 0 : mont_mul_sc(inv_all, a[1], ctx);
}

static uint32_t inv_mod_2_32(uint32_t q) {
    uint32_t x = q;
    for (int i = 0; i < 5; i++) x *= 2u - q * x;
    return x;
}

static void fq_ctx_free(FqCtx *ctx) {
    free(ctx->inv_tbl);
    ctx->inv_tbl = NULL;
}

static void fq_ctx_init(FqCtx *ctx, uint32_t q) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->q = q;
    ctx->q_s32 = (int32_t)q;
    ctx->q_half = (int32_t)(q >> 1);
    int k = 0;
    uint32_t tmp = q;
    while (tmp > 0) { k++; tmp >>= 1; }
    ctx->q_bits = k;
    ctx->barrett_shift = k - 1;
    ctx->mu_barrett = (int32_t)((1ULL << (30 + k)) / (uint64_t)q);
    ctx->mu64 = (uint64_t)((((u128)1) << 64) / (uint64_t)q);
    ctx->q2 = (uint64_t)q * (uint64_t)q;

    ctx->qinv = (int32_t)inv_mod_2_32(q);
    ctx->R_mod_q = (uint32_t)((1ULL << 32) % (uint64_t)q);
    ctx->R2_mod_q = (uint32_t)((((u128)1) << 64) % (uint64_t)q);
    ctx->R_mod_q_sym = to_sym_s32(ctx->R_mod_q, ctx);
    ctx->R2_mod_q_sym = to_sym_s32(ctx->R2_mod_q, ctx);

    ctx->inv_small[0] = 0;
    ctx->inv_small_m[0] = 0;
    ctx->small_m[0] = 0;
    for (uint32_t i = 1; i <= 64; i++) {
        uint32_t im = i % q;
        ctx->inv_small[i] = fq_inv_euclid(im, q);
        ctx->inv_small_m[i] = to_mont_sc(ctx->inv_small[i], ctx);
        ctx->small_m[i] = to_mont_sc(im, ctx);
    }
    if (q <= INV_TBL_LIMIT) {
        ctx->inv_tbl = (uint32_t *)malloc((size_t)q * sizeof(uint32_t));
        ctx->inv_tbl[0] = 0;
        ctx->inv_tbl[1] = 1;
        for (uint32_t i = 2; i < q; i++) {
            uint64_t prod = (uint64_t)(q - q / i) * (uint64_t)ctx->inv_tbl[q % i];
            ctx->inv_tbl[i] = barrett_mod64(prod, ctx);
        }
    }
}

/* ============================================================================
 * 1B. NEON4x Primitifleri:
 *     (A) 32-Bit Signed Barrett NEON4x (vqdmulhq_s32) + 64-bit/u128 akumuator
 *     (B) 32-Bit Signed Montgomery NEON4x (vqdmulhq_s32 + vhsubq_s32) + NEON64 indirgeme
 * ============================================================================ */

/* --- (A) Barrett NEON4x ([0, q-1] araligi, q < 2^30) --- */
static inline uint32x4_t vadd_mod_u32(uint32x4_t a, uint32x4_t b, uint32x4_t vq) {
    uint32x4_t s = vaddq_u32(a, b);
    return vsubq_u32(s, vandq_u32(vcgeq_u32(s, vq), vq));
}

static inline uint32x4_t vsub_mod_u32(uint32x4_t a, uint32x4_t b, uint32x4_t vq) {
    uint32x4_t d = vsubq_u32(a, b);
    return vaddq_u32(d, vandq_u32(vcltq_u32(a, b), vq));
}

static inline uint32x4_t vneg_mod_u32(uint32x4_t a, uint32x4_t vq) {
    return vandq_u32(vtstq_u32(a, a), vsubq_u32(vq, a));
}

/* 30-bit Signed Barrett NEON4x carpma (vqdmulhq_s32): 0 <= a, b < q < 2^30 -> TAM KESIN (a*b) mod q */
static inline uint32x4_t vmul_barrett_u32(uint32x4_t a, uint32x4_t b,
                                          uint32x4_t vq, int32x4_t vmu_b, int64x2_t vneg_sh) {
    uint64x2_t lo = vmull_u32(vget_low_u32(a), vget_low_u32(b));
    uint64x2_t hi = vmull_high_u32(a, b);
    uint32x4_t x_lo32 = vcombine_u32(vmovn_u64(lo), vmovn_u64(hi));
    uint32x4_t x_sh_u = vcombine_u32(vmovn_u64(vshlq_u64(lo, vneg_sh)),
                                     vmovn_u64(vshlq_u64(hi, vneg_sh)));
    int32x4_t quot = vqdmulhq_s32(vreinterpretq_s32_u32(x_sh_u), vmu_b);
    uint32x4_t r = vsubq_u32(x_lo32, vmulq_u32(vreinterpretq_u32_s32(quot), vq));
    r = vsubq_u32(r, vandq_u32(vcgeq_u32(r, vq), vq));
    r = vsubq_u32(r, vandq_u32(vcgeq_u32(r, vq), vq));
    return r;
}

/* 64-bit birikimli akumuator indirgeme (0 <= x < 2^64, u128 guvenli Barrett) */
static inline uint32x4_t vbarrett_u64x2_to_u32(uint64x2_t lo, uint64x2_t hi, const FqCtx *ctx) {
    uint32_t out[4];
    out[0] = barrett_mod64(vgetq_lane_u64(lo, 0), ctx);
    out[1] = barrett_mod64(vgetq_lane_u64(lo, 1), ctx);
    out[2] = barrett_mod64(vgetq_lane_u64(hi, 0), ctx);
    out[3] = barrett_mod64(vgetq_lane_u64(hi, 1), ctx);
    return vld1q_u32(out);
}

/* --- (B) Signed Montgomery NEON4x (simetrik [-q/2, q/2], q < 2^30) --- */

/* 1-gecisli simetrik indirgeme: |x| <= q + q_half => [-q_half, q_half] */
static inline int32x4_t vsym_red1_s32(int32x4_t x, int32x4_t vq, int32x4_t vqh, int32x4_t vnqh) {
    int32x4_t gt = vreinterpretq_s32_u32(vcgtq_s32(x, vqh));
    int32x4_t lt = vreinterpretq_s32_u32(vcltq_s32(x, vnqh));
    x = vsubq_s32(x, vandq_s32(gt, vq));
    x = vaddq_s32(x, vandq_s32(lt, vq));
    return x;
}

/* 2-gecisli simetrik indirgeme: |x| < 2*q => [-q_half, q_half] */
static inline int32x4_t vsym_red2_s32(int32x4_t x, int32x4_t vq, int32x4_t vqh, int32x4_t vnqh) {
    x = vsym_red1_s32(x, vq, vqh, vnqh);
    return vsym_red1_s32(x, vq, vqh, vnqh);
}

static inline int32x4_t vadd_sym_s32(int32x4_t a, int32x4_t b, int32x4_t vq, int32x4_t vqh, int32x4_t vnqh) {
    return vsym_red1_s32(vaddq_s32(a, b), vq, vqh, vnqh);
}

static inline int32x4_t vsub_sym_s32(int32x4_t a, int32x4_t b, int32x4_t vq, int32x4_t vqh, int32x4_t vnqh) {
    return vsym_red1_s32(vsubq_s32(a, b), vq, vqh, vnqh);
}

/* 5-komutluk 32-bit Signed Montgomery NEON4x carpma (Seiler-style vqdmulhq_s32 + vhsubq_s32)!
 * |a| < 2q, |b| < q, q < 2^30 => |out| < q, EXACT (a*b*2^{-32}) mod q, SIFIR 64-bit, SIFIR bolme! */
static inline int32x4_t vmont_mul_s32_raw(int32x4_t a, int32x4_t b, int32x4_t vq, int32x4_t vqinv) {
    int32x4_t lo = vmulq_s32(a, b);
    int32x4_t t  = vmulq_s32(lo, vqinv);
    int32x4_t h1 = vqdmulhq_s32(a, b);
    int32x4_t h2 = vqdmulhq_s32(t, vq);
    return vhsubq_s32(h1, h2);
}

static inline int32x4_t vmont_mul_s32_sym(int32x4_t a, int32x4_t b,
                                          int32x4_t vq, int32x4_t vqinv,
                                          int32x4_t vqh, int32x4_t vnqh) {
    return vsym_red1_s32(vmont_mul_s32_raw(a, b, vq, vqinv), vq, vqh, vnqh);
}

static inline int32x4_t vmont_red_s64x2_sym1(int64x2_t lo, int64x2_t hi,
                                             int32x4_t vq, int32x4_t vqinv,
                                             int32x4_t vqh, int32x4_t vnqh) {
    int32x4_t x_lo32 = vcombine_s32(vmovn_s64(lo), vmovn_s64(hi));
    int32x4_t t = vmulq_s32(x_lo32, vqinv);
    int64x2_t tq_lo = vmull_s32(vget_low_s32(t), vget_low_s32(vq));
    int64x2_t tq_hi = vmull_high_s32(t, vq);
    int64x2_t d_lo = vsubq_s64(lo, tq_lo);
    int64x2_t d_hi = vsubq_s64(hi, tq_hi);
    int32x4_t r = vcombine_s32(vshrn_n_s64(d_lo, 32), vshrn_n_s64(d_hi, 32));
    return vsym_red1_s32(r, vq, vqh, vnqh);
}

/* %100 NEON 64-bit -> 32-bit Signed Montgomery indirgeme (SIFIR skaler / SIFIR u128!):
 * |x| < 6 * 2^60 => |x - t*q| < 2^63 (tasmasiz!) ve |(x-t*q)/2^32| < 2*q => vsym_red2 -> [-q/2, q/2] */
static inline int32x4_t vmont_red_s64x2_sym(int64x2_t lo, int64x2_t hi,
                                            int32x4_t vq, int32x4_t vqinv,
                                            int32x4_t vqh, int32x4_t vnqh) {
    int32x4_t x_lo32 = vcombine_s32(vmovn_s64(lo), vmovn_s64(hi));
    int32x4_t t = vmulq_s32(x_lo32, vqinv);
    int64x2_t tq_lo = vmull_s32(vget_low_s32(t), vget_low_s32(vq));
    int64x2_t tq_hi = vmull_high_s32(t, vq);
    int64x2_t d_lo = vsubq_s64(lo, tq_lo);
    int64x2_t d_hi = vsubq_s64(hi, tq_hi);
    int32x4_t r = vcombine_s32(vshrn_n_s64(d_lo, 32), vshrn_n_s64(d_hi, 32));
    return vsym_red2_s32(r, vq, vqh, vnqh);
}

/* ============================================================================
 * 2. F_{q^3} = F_q[u] / (u^3 - delta) ve 35-Monomlu j=0 SymS_4 Sistemi
 * ============================================================================ */

typedef struct { uint32_t c0, c1, c2; } Fq3;

static inline Fq3 fq3_add(Fq3 a, Fq3 b, uint32_t q) {
    Fq3 r = { fq_add(a.c0, b.c0, q), fq_add(a.c1, b.c1, q), fq_add(a.c2, b.c2, q) };
    return r;
}

static inline Fq3 fq3_scale(Fq3 a, uint32_t s, const FqCtx *ctx) {
    Fq3 r = { fq_mul(a.c0, s, ctx), fq_mul(a.c1, s, ctx), fq_mul(a.c2, s, ctx) };
    return r;
}

static inline Fq3 fq3_scale_i32(Fq3 a, int32_t k, const FqCtx *ctx) {
    return fq3_scale(a, fq_from_i64((int64_t)k, ctx->q), ctx);
}

static inline Fq3 fq3_mul(Fq3 a, Fq3 b, uint32_t delta, const FqCtx *ctx) {
    uint64_t t0 = (uint64_t)a.c0 * b.c0;
    uint64_t t1 = (uint64_t)a.c0 * b.c1 + (uint64_t)a.c1 * b.c0;
    uint64_t t2 = (uint64_t)a.c0 * b.c2 + (uint64_t)a.c1 * b.c1 + (uint64_t)a.c2 * b.c0;
    uint64_t t3 = (uint64_t)a.c1 * b.c2 + (uint64_t)a.c2 * b.c1;
    uint64_t t4 = (uint64_t)a.c2 * b.c2;
    uint32_t r3 = barrett_mod64(t3, ctx);
    uint32_t r4 = barrett_mod64(t4, ctx);
    Fq3 r = {
        barrett_mod64(t0 + (uint64_t)delta * r3, ctx),
        barrett_mod64(t1 + (uint64_t)delta * r4, ctx),
        barrett_mod64(t2, ctx)
    };
    return r;
}

typedef struct { uint32_t c[3][5][5][5]; } SymS4System;

static inline void set_sym_term(SymS4System *sys, int i, int j, int k, Fq3 val) {
    sys->c[0][i][j][k] = val.c0;
    sys->c[1][i][j][k] = val.c1;
    sys->c[2][i][j][k] = val.c2;
}

static void build_syms4_system(SymS4System *sys, Fq3 B, Fq3 xr, uint32_t delta, const FqCtx *ctx) {
    memset(sys, 0, sizeof(*sys));
    uint32_t q = ctx->q;
    Fq3 b2 = fq3_mul(B, B, delta, ctx);
    Fq3 b3 = fq3_mul(b2, B, delta, ctx);
    Fq3 xr2 = fq3_mul(xr, xr, delta, ctx);
    Fq3 xr3 = fq3_mul(xr2, xr, delta, ctx);
    Fq3 xr4 = fq3_mul(xr3, xr, delta, ctx);
    Fq3 xr_b   = fq3_mul(xr, B, delta, ctx);
    Fq3 xr2_b  = fq3_mul(xr2, B, delta, ctx);
    Fq3 xr3_b  = fq3_mul(xr3, B, delta, ctx);
    Fq3 xr4_b  = fq3_mul(xr4, B, delta, ctx);
    Fq3 xr_b2  = fq3_mul(xr, b2, delta, ctx);
    Fq3 xr2_b2 = fq3_mul(xr2, b2, delta, ctx);
    Fq3 xr3_b2 = fq3_mul(xr3, b2, delta, ctx);
    Fq3 xr4_b2 = fq3_mul(xr4, b2, delta, ctx);
    Fq3 xr_b3  = fq3_mul(xr, b3, delta, ctx);
    Fq3 xr2_b3 = fq3_mul(xr2, b3, delta, ctx);
    Fq3 xr3_b3 = fq3_mul(xr3, b3, delta, ctx);
    Fq3 one = { 1u % q, 0u, 0u };

    set_sym_term(sys, 0, 4, 0, xr4);
    set_sym_term(sys, 1, 2, 1, fq3_add(fq3_scale_i32(xr4, -8, ctx), fq3_scale_i32(xr_b, 16, ctx), q));
    set_sym_term(sys, 2, 0, 2, fq3_add(fq3_scale_i32(xr4, 16, ctx), fq3_scale_i32(xr_b, -8, ctx), q));
    set_sym_term(sys, 2, 2, 0, fq3_add(fq3_scale_i32(xr3_b, -8, ctx), fq3_scale_i32(b2, 16, ctx), q));
    set_sym_term(sys, 3, 0, 1, fq3_scale_i32(xr3_b, 32, ctx));
    set_sym_term(sys, 1, 2, 0, fq3_add(fq3_scale_i32(xr4_b, -8, ctx), fq3_scale_i32(xr_b2, -128, ctx), q));
    set_sym_term(sys, 2, 0, 1, fq3_add(fq3_scale_i32(xr4_b, 32, ctx), fq3_scale_i32(xr_b2, -160, ctx), q));
    set_sym_term(sys, 4, 0, 0, fq3_scale_i32(xr2_b2, 16, ctx));
    set_sym_term(sys, 3, 0, 0, fq3_add(fq3_scale_i32(xr3_b2, -32, ctx), fq3_scale_i32(b3, -64, ctx), q));
    set_sym_term(sys, 2, 0, 0, fq3_add(fq3_scale_i32(xr4_b2, 16, ctx), fq3_scale_i32(xr_b3, 64, ctx), q));
    set_sym_term(sys, 0, 3, 1, fq3_scale_i32(xr3, -4, ctx));
    set_sym_term(sys, 1, 1, 2, fq3_add(fq3_scale_i32(xr3, 16, ctx), fq3_scale_i32(B, -8, ctx), q));
    set_sym_term(sys, 1, 3, 0, fq3_scale_i32(xr2_b, -8, ctx));
    set_sym_term(sys, 2, 1, 1, fq3_scale_i32(xr2_b, 48, ctx));
    set_sym_term(sys, 0, 3, 0, fq3_add(fq3_scale_i32(xr3_b, -32, ctx), fq3_scale_i32(b2, -64, ctx), q));
    set_sym_term(sys, 1, 1, 1, fq3_add(fq3_scale_i32(xr3_b, 80, ctx), fq3_scale_i32(b2, 32, ctx), q));
    set_sym_term(sys, 3, 1, 0, fq3_scale_i32(xr_b2, 32, ctx));
    set_sym_term(sys, 2, 1, 0, fq3_scale_i32(xr2_b2, -96, ctx));
    set_sym_term(sys, 1, 1, 0, fq3_add(fq3_scale_i32(xr3_b2, 64, ctx), fq3_scale_i32(b3, 256, ctx), q));
    set_sym_term(sys, 0, 2, 2, fq3_scale_i32(xr2, 6, ctx));
    set_sym_term(sys, 1, 0, 3, fq3_scale_i32(xr2, -8, ctx));
    set_sym_term(sys, 0, 0, 3, fq3_add(fq3_scale_i32(xr3, -64, ctx), fq3_scale_i32(B, -24, ctx), q));
    set_sym_term(sys, 0, 2, 1, fq3_scale_i32(xr2_b, -24, ctx));
    set_sym_term(sys, 1, 0, 2, fq3_scale_i32(xr2_b, -168, ctx));
    set_sym_term(sys, 0, 0, 2, fq3_add(fq3_scale_i32(xr3_b, -192, ctx), fq3_scale_i32(b2, 192, ctx), q));
    set_sym_term(sys, 0, 2, 0, fq3_scale_i32(xr2_b2, 240, ctx));
    set_sym_term(sys, 1, 0, 1, fq3_scale_i32(xr2_b2, -96, ctx));
    set_sym_term(sys, 0, 0, 1, fq3_add(fq3_scale_i32(xr3_b2, -192, ctx), fq3_scale_i32(b3, -512, ctx), q));
    set_sym_term(sys, 1, 0, 0, fq3_scale_i32(xr2_b3, 64, ctx));
    set_sym_term(sys, 0, 0, 0, fq3_scale_i32(xr3_b3, -64, ctx));
    set_sym_term(sys, 0, 1, 3, fq3_scale_i32(xr, -4, ctx));
    set_sym_term(sys, 0, 1, 2, fq3_scale_i32(xr_b, -48, ctx));
    set_sym_term(sys, 0, 1, 1, fq3_scale_i32(xr_b2, 672, ctx));
    set_sym_term(sys, 0, 1, 0, fq3_scale_i32(xr_b3, -256, ctx));
    set_sym_term(sys, 0, 0, 4, one);
}

static int verify_syms4_root(const SymS4System *sys, uint32_t e1, uint32_t e2, uint32_t e3, const FqCtx *ctx) {
    uint32_t p1[5] = { 1, e1, 0, 0, 0 };
    uint32_t p2[5] = { 1, e2, 0, 0, 0 };
    uint32_t p3[5] = { 1, e3, 0, 0, 0 };
    for (int d = 2; d <= 4; d++) {
        p1[d] = fq_mul(p1[d - 1], e1, ctx);
        p2[d] = fq_mul(p2[d - 1], e2, ctx);
        p3[d] = fq_mul(p3[d - 1], e3, ctx);
    }
    for (int comp = 0; comp < 3; comp++) {
        u128 sum = 0;
        for (int i = 0; i <= 4; i++) {
            for (int j = 0; j <= 4 - i; j++) {
                uint32_t p12 = fq_mul(p1[i], p2[j], ctx);
                for (int k = 0; k <= 4 - i - j; k++) {
                    uint32_t coeff = sys->c[comp][i][j][k];
                    if (coeff) {
                        uint32_t mon = fq_mul(p12, p3[k], ctx);
                        sum += (u128)coeff * (u128)mon;
                    }
                }
            }
        }
        if ((uint32_t)(sum % (u128)ctx->q) != 0) return 0;
    }
    return 1;
}

/* ============================================================================
 * 3. Evrensel 20x20 KSY Dixon-Plucker Tablosu + 12x12 Schur Tablolari
 * ============================================================================ */

#define N_PLUCKER_TRIPLES 422
#define N_PLUCKER_POS     510
#define N_PLUCKER_NEG     855

typedef struct { uint8_t a, b, c, plen, nlen; uint16_t poff, noff; } PluckerTriple;
static const PluckerTriple PLUCKER_TRIPLES[N_PLUCKER_TRIPLES] = {
  {0,1,2,0,1,0,0},  {0,1,4,0,1,0,1},  {0,1,5,0,2,0,2},  {0,1,7,0,1,0,4},  {0,1,8,0,2,0,5},
  {0,1,9,0,3,0,7},  {0,1,11,0,1,0,10},  {0,1,12,0,2,0,11},  {0,1,13,0,3,0,13},  {0,1,14,0,4,0,16},
  {0,2,3,2,0,0,20},  {0,2,4,1,0,2,20},  {0,2,6,3,0,3,20},  {0,2,7,2,0,6,20},  {0,2,8,1,0,8,20},
  {0,2,10,4,0,9,20},  {0,2,11,3,0,13,20},  {0,2,12,2,0,16,20},  {0,2,13,1,0,18,20},  {0,3,4,0,2,19,20},
  {0,3,5,0,4,19,22},  {0,3,7,0,2,19,26},  {0,3,8,0,4,19,28},  {0,3,9,0,6,19,32},  {0,3,11,0,2,19,38},
  {0,3,12,0,4,19,40},  {0,3,13,0,6,19,44},  {0,3,14,0,8,19,50},  {0,4,5,0,2,19,58},  {0,4,6,3,0,19,60},
  {0,4,7,1,0,22,60},  {0,4,8,0,1,23,60},  {0,4,9,0,3,23,61},  {0,4,10,4,0,23,64},  {0,4,11,2,0,27,64},
  {0,4,12,1,1,29,64},  {0,4,13,0,2,30,65},  {0,4,14,0,4,30,67},  {0,5,6,6,0,30,71},  {0,5,7,4,0,36,71},
  {0,5,8,2,0,40,71},  {0,5,10,8,0,42,71},  {0,5,11,6,0,50,71},  {0,5,12,4,0,56,71},  {0,5,13,2,0,60,71},
  {0,6,7,0,3,62,71},  {0,6,8,0,6,62,74},  {0,6,9,0,9,62,80},  {0,6,11,0,3,62,89},  {0,6,12,0,6,62,92},
  {0,6,13,0,9,62,98},  {0,6,14,0,12,62,107},  {0,7,8,0,3,62,119},  {0,7,9,0,6,62,122},  {0,7,10,4,0,62,128},
  {0,7,11,1,0,66,128},  {0,7,12,0,2,67,128},  {0,7,13,0,5,67,130},  {0,7,14,0,8,67,135},  {0,8,9,0,3,67,143},
  {0,8,10,8,0,67,146},  {0,8,11,5,0,75,146},  {0,8,12,2,0,80,146},  {0,8,13,0,1,82,146},  {0,8,14,0,4,82,147},
  {0,9,10,12,0,82,151},  {0,9,11,9,0,94,151},  {0,9,12,6,0,103,151},  {0,9,13,3,0,109,151},  {0,10,11,0,4,112,151},
  {0,10,12,0,8,112,155},  {0,10,13,0,11,112,163},  {0,10,14,0,15,112,174},  {0,11,12,0,4,112,189},  {0,11,13,0,8,112,193},
  {0,11,14,0,12,112,201},  {0,12,13,0,4,112,213},  {0,12,14,0,7,112,217},  {0,13,14,0,3,112,224},  {1,2,3,1,0,112,227},
  {1,2,4,1,0,113,227},  {1,2,5,1,0,114,227},  {1,2,6,2,0,115,227},  {1,2,7,2,0,117,227},  {1,2,8,2,0,119,227},
  {1,2,9,2,0,121,227},  {1,2,10,3,0,123,227},  {1,2,11,3,0,126,227},  {1,2,12,3,0,129,227},  {1,2,13,3,0,132,227},
  {1,2,14,3,0,135,227},  {1,3,4,0,1,138,227},  {1,3,5,0,2,138,228},  {1,3,7,0,1,138,230},  {1,3,8,0,2,138,231},
  {1,3,9,0,3,138,233},  {1,3,11,0,1,138,236},  {1,3,12,0,2,138,237},  {1,3,13,0,3,138,239},  {1,3,14,0,4,138,242},
  {1,4,5,0,1,138,246},  {1,4,6,2,0,138,247},  {1,4,7,1,0,140,247},  {1,4,9,0,1,141,247},  {1,4,10,3,0,141,248},
  {1,4,11,2,0,144,248},  {1,4,12,1,0,146,248},  {1,4,14,0,1,147,248},  {1,5,6,4,0,147,249},  {1,5,7,3,0,151,249},
  {1,5,8,2,0,154,249},  {1,5,9,1,0,156,249},  {1,5,10,6,0,157,249},  {1,5,11,5,0,163,249},  {1,5,12,4,0,168,249},
  {1,5,13,3,0,172,249},  {1,5,14,2,0,175,249},  {1,6,7,0,2,177,249},  {1,6,8,0,4,177,251},  {1,6,9,0,6,177,255},
  {1,6,11,0,2,177,261},  {1,6,12,0,4,177,263},  {1,6,13,0,6,177,267},  {1,6,14,0,8,177,273},  {1,7,8,0,2,177,281},
  {1,7,9,0,4,177,283},  {1,7,10,3,0,177,287},  {1,7,11,1,0,180,287},  {1,7,12,0,1,181,287},  {1,7,13,0,3,181,288},
  {1,7,14,0,5,181,291},  {1,8,9,0,2,181,296},  {1,8,10,6,0,181,298},  {1,8,11,4,0,187,298},  {1,8,12,2,0,191,298},
  {1,8,14,0,2,193,298},  {1,9,10,9,0,193,300},  {1,9,11,7,0,202,300},  {1,9,12,5,0,209,300},  {1,9,13,3,0,214,300},
  {1,9,14,1,0,217,300},  {1,10,11,0,3,218,300},  {1,10,12,0,6,218,303},  {1,10,13,0,8,218,309},  {1,10,14,0,11,218,317},
  {1,11,12,0,3,218,328},  {1,11,13,0,6,218,331},  {1,11,14,0,9,218,337},  {1,12,13,0,3,218,346},  {1,12,14,0,5,218,349},
  {1,13,14,0,2,218,354},  {2,3,4,0,1,218,356},  {2,3,5,0,2,218,357},  {2,3,6,0,1,218,359},  {2,3,7,0,2,218,360},
  {2,3,8,0,3,218,362},  {2,3,9,0,4,218,365},  {2,3,10,0,2,218,369},  {2,3,11,0,3,218,371},  {2,3,12,0,4,218,374},
  {2,3,13,0,5,218,378},  {2,3,14,0,6,218,383},  {2,4,5,0,1,218,389},  {2,4,6,1,0,218,390},  {2,4,8,0,1,219,390},
  {2,4,9,0,2,219,391},  {2,4,10,1,0,219,393},  {2,4,12,0,1,220,393},  {2,4,13,0,2,220,394},  {2,4,14,0,3,220,396},
  {2,5,6,3,0,220,399},  {2,5,7,2,0,223,399},  {2,5,8,1,0,225,399},  {2,5,10,4,0,226,399},  {2,5,11,3,0,230,399},
  {2,5,12,2,0,233,399},  {2,5,13,1,0,235,399},  {2,6,7,0,2,236,399},  {2,6,8,0,4,236,401},  {2,6,9,0,6,236,405},
  {2,6,10,0,1,236,411},  {2,6,11,0,3,236,412},  {2,6,12,0,5,236,415},  {2,6,13,0,7,236,420},  {2,6,14,0,9,236,427},
  {2,7,8,0,2,236,436},  {2,7,9,0,4,236,438},  {2,7,10,2,0,236,442},  {2,7,12,0,2,238,442},  {2,7,13,0,4,238,444},
  {2,7,14,0,6,238,448},  {2,8,9,0,2,238,454},  {2,8,10,5,0,238,456},  {2,8,11,3,0,243,456},  {2,8,12,1,0,246,456},
  {2,8,13,0,1,247,456},  {2,8,14,0,3,247,457},  {2,9,10,8,0,247,460},  {2,9,11,6,0,255,460},  {2,9,12,4,0,261,460},
  {2,9,13,2,0,265,460},  {2,10,11,0,3,267,460},  {2,10,12,0,6,267,463},  {2,10,13,0,8,267,469},  {2,10,14,0,11,267,477},
  {2,11,12,0,3,267,488},  {2,11,13,0,6,267,491},  {2,11,14,0,9,267,497},  {2,12,13,0,3,267,506},  {2,12,14,0,5,267,509},
  {2,13,14,0,2,267,514},  {3,4,5,1,1,267,516},  {3,4,6,1,0,268,517},  {3,4,7,1,0,269,517},  {3,4,8,1,0,270,517},
  {3,4,9,2,1,271,517},  {3,4,10,2,0,273,518},  {3,4,11,2,0,275,518},  {3,4,12,2,0,277,518},  {3,4,13,2,0,279,518},
  {3,4,14,3,1,281,518},  {3,5,6,2,0,284,519},  {3,5,7,2,0,286,519},  {3,5,8,2,0,288,519},  {3,5,9,2,0,290,519},
  {3,5,10,4,0,292,519},  {3,5,11,4,0,296,519},  {3,5,12,4,0,300,519},  {3,5,13,4,0,304,519},  {3,5,14,4,0,308,519},
  {3,6,7,0,1,312,519},  {3,6,8,0,2,312,520},  {3,6,9,0,3,312,522},  {3,6,11,0,1,312,525},  {3,6,12,0,2,312,526},
  {3,6,13,0,3,312,528},  {3,6,14,0,4,312,531},  {3,7,8,0,1,312,535},  {3,7,9,0,2,312,536},  {3,7,10,2,0,312,538},
  {3,7,11,1,0,314,538},  {3,7,13,0,1,315,538},  {3,7,14,0,2,315,539},  {3,8,9,1,2,315,541},  {3,8,10,4,0,316,543},
  {3,8,11,3,0,320,543},  {3,8,12,2,0,323,543},  {3,8,13,1,0,325,543},  {3,8,14,2,2,326,543},  {3,9,10,6,0,328,545},
  {3,9,11,5,0,334,545},  {3,9,12,4,0,339,545},  {3,9,13,3,0,343,545},  {3,9,14,2,0,346,545},  {3,10,11,0,2,348,545},
  {3,10,12,0,4,348,547},  {3,10,13,0,5,348,551},  {3,10,14,0,7,348,556},  {3,11,12,0,2,348,563},  {3,11,13,0,4,348,565},
  {3,11,14,0,6,348,569},  {3,12,13,0,2,348,575},  {3,12,14,0,3,348,577},  {3,13,14,1,2,348,580},  {4,5,6,2,1,349,582},
  {4,5,7,1,0,351,583},  {4,5,8,1,0,352,583},  {4,5,9,1,0,353,583},  {4,5,10,3,1,354,583},  {4,5,11,2,0,357,584},
  {4,5,12,2,0,359,584},  {4,5,13,2,0,361,584},  {4,5,14,2,0,363,584},  {4,6,7,0,1,365,584},  {4,6,8,0,2,365,585},
  {4,6,9,1,4,365,587},  {4,6,10,0,1,366,591},  {4,6,11,0,2,366,592},  {4,6,12,0,3,366,594},  {4,6,13,0,4,366,597},
  {4,6,14,1,6,366,601},  {4,7,8,0,1,367,607},  {4,7,9,0,2,367,608},  {4,7,10,1,0,367,610},  {4,7,12,0,1,368,610},
  {4,7,13,0,2,368,611},  {4,7,14,0,3,368,613},  {4,8,9,0,1,368,616},  {4,8,10,3,0,368,617},  {4,8,11,2,0,371,617},
  {4,8,12,1,0,373,617},  {4,8,14,0,1,374,617},  {4,9,10,6,1,374,618},  {4,9,11,4,0,380,619},  {4,9,12,3,0,384,619},
  {4,9,13,2,0,387,619},  {4,9,14,1,0,389,619},  {4,10,11,0,2,390,619},  {4,10,12,0,4,390,621},  {4,10,13,0,5,390,625},
  {4,10,14,1,8,390,630},  {4,11,12,0,2,391,638},  {4,11,13,0,4,391,640},  {4,11,14,0,6,391,644},  {4,12,13,0,2,391,650},
  {4,12,14,0,3,391,652},  {4,13,14,0,1,391,655},  {5,6,7,1,2,391,656},  {5,6,8,0,2,392,658},  {5,6,9,0,3,392,660},
  {5,6,10,0,2,392,663},  {5,6,11,0,3,392,665},  {5,6,12,0,4,392,668},  {5,6,13,0,5,392,672},  {5,6,14,0,6,392,677},
  {5,7,8,0,1,392,683},  {5,7,9,0,2,392,684},  {5,7,10,2,2,392,686},  {5,7,11,0,1,394,688},  {5,7,12,0,2,394,689},
  {5,7,13,0,3,394,691},  {5,7,14,0,4,394,694},  {5,8,9,0,1,394,698},  {5,8,10,2,0,394,699},  {5,8,11,1,0,396,699},
  {5,8,13,0,1,397,699},  {5,8,14,0,2,397,700},  {5,9,10,4,0,397,702},  {5,9,11,3,0,401,702},  {5,9,12,2,0,404,702},
  {5,9,13,1,0,406,702},  {5,10,11,1,3,407,702},  {5,10,12,0,4,408,705},  {5,10,13,0,5,408,709},  {5,10,14,0,7,408,714},
  {5,11,12,0,2,408,721},  {5,11,13,0,4,408,723},  {5,11,14,0,6,408,727},  {5,12,13,0,2,408,733},  {5,12,14,0,3,408,735},
  {5,13,14,0,1,408,738},  {6,7,8,1,1,408,739},  {6,7,9,2,2,409,740},  {6,7,10,1,0,411,742},  {6,7,11,1,0,412,742},
  {6,7,12,1,0,413,742},  {6,7,13,2,1,414,742},  {6,7,14,3,2,416,743},  {6,8,9,2,2,419,745},  {6,8,10,2,0,421,747},
  {6,8,11,2,0,423,747},  {6,8,12,2,0,425,747},  {6,8,13,2,0,427,747},  {6,8,14,4,2,429,747},  {6,9,10,3,0,433,749},
  {6,9,11,3,0,436,749},  {6,9,12,4,1,439,749},  {6,9,13,3,0,443,750},  {6,9,14,3,0,446,750},  {6,10,11,0,1,449,750},
  {6,10,12,0,2,449,751},  {6,10,13,0,2,449,753},  {6,10,14,0,3,449,755},  {6,11,12,0,1,449,758},  {6,11,13,0,2,449,759},
  {6,11,14,0,3,449,761},  {6,12,13,1,2,449,764},  {6,12,14,2,3,450,766},  {6,13,14,2,2,452,769},  {7,8,9,1,1,454,771},
  {7,8,10,2,1,455,772},  {7,8,11,1,0,457,773},  {7,8,12,1,0,458,773},  {7,8,13,1,0,459,773},  {7,8,14,2,1,460,773},
  {7,9,10,4,2,462,774},  {7,9,11,2,0,466,776},  {7,9,12,2,0,468,776},  {7,9,13,2,0,470,776},  {7,9,14,2,0,472,776},
  {7,10,11,0,1,474,776},  {7,10,12,0,2,474,777},  {7,10,13,1,3,474,779},  {7,10,14,2,5,475,782},  {7,11,12,0,1,477,787},
  {7,11,13,0,2,477,788},  {7,11,14,0,3,477,790},  {7,12,13,0,1,477,793},  {7,12,14,0,1,477,794},  {7,13,14,1,1,477,795},
  {8,9,10,3,2,478,796},  {8,9,11,2,1,481,798},  {8,9,12,1,0,483,799},  {8,9,13,1,0,484,799},  {8,9,14,1,0,485,799},
  {8,10,11,1,2,486,799},  {8,10,12,0,2,487,801},  {8,10,13,0,2,487,803},  {8,10,14,2,5,487,805},  {8,11,12,0,1,489,810},
  {8,11,13,0,2,489,811},  {8,11,14,1,4,489,813},  {8,12,13,0,1,490,817},  {8,12,14,0,1,490,818},  {9,10,11,2,3,490,819},
  {9,10,12,2,4,492,822},  {9,10,13,0,2,494,826},  {9,10,14,0,3,494,828},  {9,11,12,1,2,494,831},  {9,11,13,0,2,495,833},
  {9,11,14,0,3,495,835},  {9,12,13,0,1,495,838},  {9,12,14,0,1,495,839},  {10,11,12,1,1,495,840},  {10,11,13,1,2,496,841},
  {10,11,14,2,3,497,843},  {10,12,13,1,2,499,846},  {10,12,14,3,3,500,848},  {10,13,14,2,1,503,851},  {11,12,13,1,1,505,852},
  {11,12,14,2,1,506,853},  {11,13,14,2,1,508,854},
};
static const uint16_t PLUCKER_POS[N_PLUCKER_POS] = {
 20, 1, 80, 40, 21, 2, 100, 81, 160, 60, 41, 22, 3, 120, 101, 82, 180, 161,
 240, 41, 22, 3, 101, 61, 42, 23, 4, 121, 102, 181, 120, 101, 82, 47, 28, 9,
 180, 161, 107, 88, 240, 167, 140, 121, 102, 83, 67, 48, 29, 10, 200, 181, 162, 127,
 108, 89, 260, 241, 187, 168, 320, 247, 62, 43, 24, 5, 122, 141, 122, 103, 84, 68,
 49, 30, 11, 201, 182, 128, 109, 90, 261, 188, 220, 201, 182, 163, 147, 128, 109, 90,
 73, 54, 35, 16, 280, 261, 242, 207, 188, 169, 133, 114, 95, 340, 321, 267, 248, 193,
 174, 380, 327, 253, 21, 81, 87, 41, 22, 101, 82, 161, 88, 167, 93, 61, 42, 23,
 121, 102, 83, 181, 162, 89, 241, 168, 94, 247, 173, 97, 42, 23, 102, 62, 43, 24,
 122, 103, 182, 121, 102, 48, 29, 181, 162, 108, 241, 168, 173, 141, 122, 103, 68, 49,
 30, 201, 182, 163, 128, 109, 261, 242, 188, 169, 321, 248, 174, 253, 177, 63, 44, 25,
 123, 142, 123, 104, 69, 50, 31, 202, 183, 129, 110, 262, 189, 221, 202, 183, 148, 129,
 110, 74, 55, 36, 281, 262, 243, 208, 189, 134, 115, 341, 322, 268, 249, 194, 381, 328,
 254, 257, 83, 84, 127, 108, 89, 187, 168, 247, 147, 128, 109, 90, 207, 188, 169, 267,
 248, 327, 104, 85, 164, 148, 129, 110, 91, 208, 189, 170, 268, 227, 208, 189, 170, 153,
 134, 115, 96, 287, 268, 249, 213, 194, 175, 347, 328, 273, 254, 387, 333, 108, 43, 103,
 109, 188, 114, 63, 44, 123, 104, 183, 110, 189, 115, 268, 194, 118, 122, 49, 182, 163,
 242, 169, 193, 174, 142, 123, 69, 50, 202, 183, 164, 129, 262, 243, 189, 170, 322, 249,
 194, 175, 273, 254, 197, 178, 64, 45, 124, 194, 143, 124, 70, 51, 203, 184, 130, 263,
 190, 195, 274, 198, 222, 203, 149, 130, 75, 56, 282, 263, 244, 209, 135, 342, 323, 269,
 250, 382, 329, 255, 277, 258, 278, 128, 109, 188, 248, 253, 148, 129, 110, 208, 189, 268,
 249, 328, 254, 333, 257, 243, 323, 105, 149, 130, 111, 209, 190, 269, 228, 209, 190, 154,
 135, 116, 288, 269, 214, 195, 348, 329, 274, 388, 334, 337, 324, 129, 184, 165, 244, 171,
 250, 233, 214, 195, 176, 293, 274, 255, 353, 334, 393, 150, 130, 209, 135, 65, 125, 131,
 210, 136, 289, 215, 139, 214, 195, 144, 71, 204, 185, 264, 191, 215, 196, 294, 275, 218,
 199, 223, 150, 76, 283, 264, 245, 343, 324, 270, 251, 383, 330, 256, 297, 278, 259, 216,
 295, 219, 298, 279, 274, 150, 131, 210, 270, 275, 354, 278, 229, 210, 155, 136, 289, 215,
 349, 330, 389, 335, 357, 338, 265, 344, 325, 358, 234, 215, 196, 294, 275, 354, 394, 397,
 151, 384, 331, 390, 230, 156, 235, 216, 295, 152, 231, 310, 236, 236, 315, 296, 239, 318,
 299, 296, 375, 299, 378, 359,
};
static const uint16_t PLUCKER_NEG[N_PLUCKER_NEG] = {
 0, 1, 80, 7, 2, 81, 8, 160, 87, 13, 3, 82, 9, 161, 88, 14, 240, 167,
 93, 17, 21, 2, 100, 81, 27, 8, 22, 3, 101, 82, 28, 9, 180, 161, 107, 88,
 33, 14, 23, 4, 102, 83, 29, 10, 181, 162, 108, 89, 34, 15, 260, 241, 187, 168,
 113, 94, 37, 18, 160, 87, 88, 240, 167, 93, 89, 168, 94, 320, 247, 173, 97, 42,
 23, 4, 121, 102, 83, 48, 29, 10, 200, 181, 162, 127, 108, 89, 53, 34, 15, 43,
 24, 5, 122, 103, 84, 49, 30, 11, 201, 182, 163, 128, 109, 90, 54, 35, 16, 280,
 261, 242, 207, 188, 169, 133, 114, 95, 57, 38, 19, 181, 108, 89, 260, 241, 187, 168,
 113, 94, 109, 90, 261, 188, 169, 114, 95, 340, 321, 267, 248, 193, 174, 117, 98, 320,
 247, 173, 174, 380, 327, 253, 177, 63, 44, 25, 6, 142, 123, 104, 85, 69, 50, 31,
 12, 221, 202, 183, 164, 148, 129, 110, 91, 74, 55, 36, 300, 281, 262, 243, 227, 208,
 189, 170, 153, 134, 115, 96, 77, 58, 39, 202, 129, 110, 91, 281, 262, 208, 189, 170,
 134, 115, 96, 360, 341, 322, 287, 268, 249, 213, 194, 175, 137, 118, 99, 341, 268, 194,
 175, 381, 347, 328, 273, 254, 197, 178, 387, 333, 257, 22, 101, 28, 23, 102, 29, 181,
 108, 34, 24, 103, 30, 182, 109, 35, 261, 188, 114, 38, 161, 241, 321, 43, 24, 122,
 103, 49, 30, 201, 182, 128, 109, 54, 35, 44, 25, 123, 104, 50, 31, 202, 183, 129,
 110, 55, 36, 281, 262, 208, 189, 134, 115, 58, 39, 182, 109, 261, 242, 188, 114, 110,
 262, 189, 115, 341, 322, 268, 194, 118, 321, 248, 381, 328, 64, 45, 26, 143, 124, 105,
 70, 51, 32, 222, 203, 184, 149, 130, 111, 75, 56, 301, 282, 263, 228, 209, 190, 154,
 135, 116, 78, 59, 203, 130, 111, 282, 263, 209, 190, 135, 116, 361, 342, 323, 288, 269,
 214, 195, 138, 119, 342, 269, 195, 382, 348, 329, 274, 198, 388, 334, 82, 107, 88, 42,
 102, 83, 162, 108, 89, 187, 168, 113, 94, 62, 43, 122, 103, 84, 182, 163, 109, 90,
 242, 188, 169, 114, 95, 267, 248, 193, 174, 117, 98, 167, 168, 247, 173, 169, 248, 174,
 327, 253, 177, 103, 84, 163, 128, 109, 90, 207, 188, 169, 133, 114, 95, 63, 123, 104,
 85, 183, 164, 129, 110, 91, 243, 208, 189, 170, 134, 115, 96, 287, 268, 249, 213, 194,
 175, 137, 118, 99, 188, 169, 267, 248, 193, 174, 189, 170, 268, 249, 194, 175, 347, 328,
 273, 254, 197, 178, 327, 253, 254, 387, 333, 257, 124, 105, 86, 184, 165, 149, 130, 111,
 92, 244, 228, 209, 190, 171, 154, 135, 116, 307, 288, 269, 250, 233, 214, 195, 176, 157,
 138, 119, 209, 190, 171, 288, 269, 250, 214, 195, 176, 367, 348, 329, 293, 274, 255, 217,
 198, 179, 348, 274, 255, 388, 353, 334, 277, 258, 393, 337, 162, 242, 322, 44, 123, 50,
 202, 129, 55, 45, 124, 51, 203, 130, 56, 282, 209, 135, 59, 183, 262, 243, 263, 342,
 323, 322, 249, 382, 329, 65, 46, 144, 125, 71, 52, 223, 204, 150, 131, 76, 302, 283,
 229, 210, 155, 136, 79, 204, 131, 283, 264, 210, 136, 362, 343, 324, 289, 215, 139, 343,
 270, 383, 349, 330, 389, 335, 163, 164, 104, 129, 110, 208, 189, 134, 115, 64, 124, 105,
 184, 130, 111, 209, 190, 135, 116, 288, 269, 214, 195, 138, 119, 189, 268, 194, 190, 269,
 195, 348, 274, 198, 328, 388, 244, 125, 106, 185, 150, 131, 112, 229, 210, 191, 155, 136,
 308, 289, 270, 234, 215, 196, 158, 139, 210, 191, 289, 270, 215, 196, 368, 349, 294, 275,
 218, 199, 349, 275, 389, 354, 278, 394, 183, 164, 243, 170, 213, 194, 175, 143, 70, 203,
 184, 165, 263, 244, 190, 171, 323, 250, 214, 195, 176, 293, 274, 255, 217, 198, 179, 249,
 273, 254, 149, 130, 209, 269, 250, 329, 274, 255, 353, 334, 277, 258, 333, 334, 393, 337,
 204, 185, 166, 264, 245, 191, 172, 324, 251, 234, 215, 196, 313, 294, 275, 256, 237, 218,
 199, 270, 251, 330, 294, 275, 256, 373, 354, 335, 297, 278, 259, 354, 335, 394, 357, 338,
 397, 184, 263, 244, 264, 343, 324, 323, 250, 383, 330, 215, 66, 145, 72, 224, 151, 303,
 230, 156, 205, 284, 265, 363, 344, 325, 344, 271, 384, 350, 331, 390, 336, 329, 185, 389,
 264, 245, 126, 151, 132, 230, 211, 156, 309, 290, 235, 216, 159, 211, 290, 216, 369, 295,
 219, 350, 390, 395, 324, 251, 330, 205, 186, 265, 192, 235, 216, 314, 295, 276, 238, 219,
 271, 295, 276, 374, 355, 298, 279, 355, 358, 284, 265, 246, 344, 325, 271, 252, 384, 331,
 317, 298, 279, 350, 331, 390, 336, 377, 358, 339, 395, 398, 206, 285, 266, 364, 345, 326,
 345, 272, 385, 351, 332, 391, 351, 391, 396,
};

/* 20x20 derece onek tablosu (referans 20x20 kiyaslamasi icin) */
static const int DEG20_PREFIX_LEN[11] = { 372, 348, 300, 240, 176, 116, 68, 35, 15, 5, 1 };
static const uint16_t DEG20_PERM_CELL[400] = {
 0, 1, 7, 20, 80, 2, 8, 13, 21, 27, 40, 81, 87, 100, 160, 3, 9, 14, 17, 22,
 28, 33, 41, 47, 60, 82, 88, 93, 101, 107, 120, 161, 167, 180, 240, 4, 10, 15, 18, 23,
 29, 34, 37, 42, 48, 53, 61, 67, 83, 89, 94, 97, 102, 108, 113, 121, 127, 140, 162, 168,
 173, 181, 187, 200, 241, 247, 260, 320, 5, 11, 16, 19, 24, 30, 35, 38, 43, 49, 54, 57,
 62, 68, 73, 84, 90, 95, 98, 103, 109, 114, 117, 122, 128, 133, 141, 147, 163, 169, 174, 177,
 182, 188, 193, 201, 207, 220, 242, 248, 253, 261, 267, 280, 321, 327, 340, 380, 6, 12, 25, 31,
 36, 39, 44, 50, 55, 58, 63, 69, 74, 77, 85, 91, 96, 99, 104, 110, 115, 118, 123, 129,
 134, 137, 142, 148, 153, 164, 170, 175, 178, 183, 189, 194, 197, 202, 208, 213, 221, 227, 243, 249,
 254, 257, 262, 268, 273, 281, 287, 300, 322, 328, 333, 341, 347, 360, 381, 387, 26, 32, 45, 51,
 56, 59, 64, 70, 75, 78, 86, 92, 105, 111, 116, 119, 124, 130, 135, 138, 143, 149, 154, 157,
 165, 171, 176, 179, 184, 190, 195, 198, 203, 209, 214, 217, 222, 228, 233, 244, 250, 255, 258, 263,
 269, 274, 277, 282, 288, 293, 301, 307, 323, 329, 334, 337, 342, 348, 353, 361, 367, 382, 388, 393,
 46, 52, 65, 71, 76, 79, 106, 112, 125, 131, 136, 139, 144, 150, 155, 158, 166, 172, 185, 191,
 196, 199, 204, 210, 215, 218, 223, 229, 234, 237, 245, 251, 256, 259, 264, 270, 275, 278, 283, 289,
 294, 297, 302, 308, 313, 324, 330, 335, 338, 343, 349, 354, 357, 362, 368, 373, 383, 389, 394, 397,
 66, 72, 126, 132, 145, 151, 156, 159, 186, 192, 205, 211, 216, 219, 224, 230, 235, 238, 246, 252,
 265, 271, 276, 279, 284, 290, 295, 298, 303, 309, 314, 317, 325, 331, 336, 339, 344, 350, 355, 358,
 363, 369, 374, 377, 384, 390, 395, 398, 152, 206, 231, 236, 239, 266, 272, 285, 296, 299, 310, 315,
 318, 326, 332, 345, 351, 359, 364, 375, 378, 385, 391, 396, 146, 212, 225, 226, 232, 286, 291, 292,
 304, 305, 306, 311, 312, 316, 319, 346, 352, 356, 365, 366, 370, 371, 372, 376, 379, 386, 392, 399,
};

/* 12x12 Blok-Ucgensel Ters-Simetrik Schur Indeksleri ve Derece Permutasyonu (sum_deg = 768!) */
static const uint8_t SCHUR_R_EL[8]  = { 15, 18,  11, 14, 17, 19,  7, 10 };
static const uint8_t SCHUR_C_EL[8]  = {  4, 10,   5, 11, 16, 19,  6, 12 };
static const uint8_t SCHUR_R_KP[12] = {  0,  1,  2,  3,  4,  5,  6,  8,  9, 12, 13, 16 };
static const uint8_t SCHUR_C_KP[12] = {  0,  1,  2,  3,  7,  8,  9, 13, 14, 15, 17, 18 };

static const int S12_DEG_PREFIX[11] = { 144, 144, 144, 140, 124, 96, 64, 35, 15, 5, 1 };
static const uint8_t S12_DEG_PERM[144] = {
   0,   1,   4,  12,  48,   2,   5,   7,  13,  16,  24,  49,  52,  60,  84,   3,
   6,   8,  10,  14,  17,  19,  25,  28,  36,  50,  53,  55,  61,  64,  72,  85,
  88,  96, 108,   9,  11,  15,  18,  20,  22,  26,  29,  31,  37,  40,  51,  54,
  56,  58,  62,  65,  67,  73,  76,  86,  89,  91,  97, 100, 109, 112, 120, 132,
  21,  23,  27,  30,  32,  34,  38,  41,  43,  57,  59,  63,  66,  68,  70,  74,
  77,  79,  87,  90,  92,  94,  98, 101, 103, 110, 113, 115, 121, 124, 133, 136,
  33,  35,  39,  42,  44,  46,  69,  71,  75,  78,  80,  82,  93,  95,  99, 102,
 104, 106, 111, 114, 116, 118, 122, 125, 127, 134, 137, 139,  45,  47,  81,  83,
 105, 107, 117, 119, 123, 126, 128, 130, 135, 138, 140, 142, 129, 131, 141, 143,
};

static const uint8_t MON_UV_U[15]    = { 0, 0, 1, 0, 1, 2, 0, 1, 2, 3, 0, 1, 2, 3, 4 };
static const uint8_t MON_UV_V[15]    = { 0, 1, 0, 2, 1, 0, 3, 2, 1, 0, 4, 3, 2, 1, 0 };
static const uint8_t MON_UV_TDEG[15] = { 4, 3, 3, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0 };

static void pack_hidden_polys(uint32_t poly_t[3][15][5], const SymS4System *sys, int mode) {
    memset(poly_t, 0, sizeof(uint32_t) * 3 * 15 * 5);
    for (int comp = 0; comp < 3; comp++) {
        for (int m = 0; m < 15; m++) {
            int iu = MON_UV_U[m];
            int iv = MON_UV_V[m];
            int max_it = MON_UV_TDEG[m];
            for (int it = 0; it <= max_it; it++) {
                int i1, i2, i3;
                if (mode == 0)      { i1 = iu; i2 = iv; i3 = it; }
                else if (mode == 1) { i1 = it; i2 = iu; i3 = iv; }
                else                { i1 = iv; i2 = it; i3 = iu; }
                poly_t[comp][m][it] = sys->c[comp][i1][i2][i3];
            }
        }
    }
}

static inline void map_tuv_to_e123(int mode, uint32_t t, uint32_t u, uint32_t v,
                                   uint32_t *e1, uint32_t *e2, uint32_t *e3) {
    if (mode == 0)      { *e1 = u; *e2 = v; *e3 = t; }
    else if (mode == 1) { *e1 = t; *e2 = u; *e3 = v; }
    else                { *e1 = v; *e2 = t; *e3 = u; }
}

/* ============================================================================
 * 4. %100 Tasmasiz 30-Bit Polinom Aritmetigi, Cantor-Zassenhaus & Fiber Cozucu
 * ============================================================================ */

#define MAX_PDEG 132

typedef struct { int deg; uint32_t c[MAX_PDEG + 4]; } Poly;
typedef struct { uint32_t e1, e2, e3; } RootTriple;
typedef struct { uint32_t x1, x2, x3; } SplitTriple;

typedef struct {
    int n_roots;
    RootTriple roots[64];
    int n_splits;
    SplitTriple splits[64];
    int det_deg;
    int mode_used;
    int fiber_fallbacks;
    int schur_used;
} SolveResult;

static inline void poly_trim(Poly *p) {
    while (p->deg >= 0 && p->c[p->deg] == 0) p->deg--;
}

static void poly_monic(Poly *p, const FqCtx *ctx) {
    poly_trim(p);
    if (p->deg < 0) return;
    uint32_t lc = p->c[p->deg];
    if (lc == 1) return;
    uint32_t inv = fq_inv_fast(lc, ctx);
    for (int i = 0; i <= p->deg; i++) p->c[i] = fq_mul(p->c[i], inv, ctx);
}

/* u128-guvenli skaler poly_mod (tüm q < 2^30 icin %100 tasmasiz!) */
static void poly_mod(Poly *rem, const Poly *a, const Poly *b, const FqCtx *ctx) {
    int da = a->deg;
    while (da >= 0 && a->c[da] == 0) da--;
    int db = b->deg;
    if (da < db) {
        rem->deg = da;
        if (da >= 0) memcpy(rem->c, a->c, sizeof(uint32_t) * (size_t)(da + 1));
        return;
    }
    uint32_t inv_lb = (b->c[db] == 1) ? 1 : fq_inv_fast(b->c[db], ctx);
    uint32_t q = ctx->q;
    uint64_t r[MAX_PDEG + 4];
    for (int i = 0; i <= da; i++) r[i] = a->c[i];
    int step = 0;
    for (int top = da; top >= db; top--) {
        uint32_t lead = barrett_mod64(r[top], ctx);
        r[top] = 0;
        if (lead == 0) continue;
        uint32_t coef = (inv_lb == 1) ? lead : fq_mul(lead, inv_lb, ctx);
        uint64_t neg = q - coef;
        int sh = top - db;
        for (int i = 0; i < db; i++) r[sh + i] += neg * (uint64_t)b->c[i];
        if (++step == 12) {
            for (int i = 0; i < top; i++) r[i] = barrett_mod64(r[i], ctx);
            step = 0;
        }
    }
    rem->deg = db - 1;
    for (int i = 0; i < db; i++) rem->c[i] = barrett_mod64(r[i], ctx);
    poly_trim(rem);
}

static void poly_mulmod(Poly *out, const Poly *a, const Poly *b, const Poly *modp, const FqCtx *ctx) {
    if (a->deg < 0 || b->deg < 0) { out->deg = -1; return; }
    int d = a->deg + b->deg;
    int nb = b->deg + 1;
    int db = modp->deg;
    uint32_t inv_lb = (modp->c[db] == 1) ? 1 : fq_inv_fast(modp->c[db], ctx);
    uint32_t q = ctx->q;
    uint64_t tmp[MAX_PDEG + 4];
    memset(tmp, 0, sizeof(uint64_t) * (size_t)(d + 1));
    int acc_cnt = 0;
    for (int i = 0; i <= a->deg; i++) {
        uint64_t ai = a->c[i];
        if (!ai) continue;
        for (int j = 0; j < nb; j++) tmp[i + j] += ai * (uint64_t)b->c[j];
        if (++acc_cnt == 12) {
            for (int k = 0; k <= d; k++) tmp[k] = barrett_mod64(tmp[k], ctx);
            acc_cnt = 0;
        }
    }
    if (acc_cnt > 0) for (int k = 0; k <= d; k++) tmp[k] = barrett_mod64(tmp[k], ctx);
    int step = 0;
    for (int top = d; top >= db; top--) {
        uint32_t lead = barrett_mod64(tmp[top], ctx);
        tmp[top] = 0;
        if (lead == 0) continue;
        uint32_t coef = (inv_lb == 1) ? lead : fq_mul(lead, inv_lb, ctx);
        uint64_t neg = q - coef;
        int sh = top - db;
        for (int i = 0; i < db; i++) tmp[sh + i] += neg * (uint64_t)modp->c[i];
        if (++step == 12) {
            for (int k = 0; k < top; k++) tmp[k] = barrett_mod64(tmp[k], ctx);
            step = 0;
        }
    }
    int out_d = (d < db) ? d : (db - 1);
    out->deg = out_d;
    for (int i = 0; i <= out_d; i++) out->c[i] = barrett_mod64(tmp[i], ctx);
    poly_trim(out);
}

static void poly_sqrmod(Poly *out, const Poly *a, const Poly *modp, const FqCtx *ctx) {
    poly_mulmod(out, a, a, modp, ctx);
}

static void poly_mulx_mod_monic(Poly *p, const Poly *f, const FqCtx *ctx) {
    if (p->deg < 0) return;
    int df = f->deg;
    uint32_t q = ctx->q;
    for (int i = p->deg; i >= 0; i--) p->c[i + 1] = p->c[i];
    p->c[0] = 0;
    p->deg++;
    if (p->deg >= df) {
        uint32_t lead = p->c[df];
        p->c[df] = 0;
        if (lead != 0) {
            uint64_t neg_lead = q - lead;
            for (int i = 0; i < df; i++)
                p->c[i] = barrett_mod64((uint64_t)p->c[i] + neg_lead * (uint64_t)f->c[i], ctx);
        }
        p->deg = df - 1;
        poly_trim(p);
    }
}

static void poly_powmod_x(Poly *out, uint32_t exp, const Poly *f, const FqCtx *ctx) {
    int df = f->deg;
    if (exp == 0) { out->deg = 0; out->c[0] = 1; return; }
    int msb = 31;
    while (msb > 0 && ((exp >> msb) & 1u) == 0) msb--;
    uint32_t e = 0;
    int bit = msb;
    while (bit >= 0) {
        uint32_t next_e = (e << 1) | ((exp >> bit) & 1u);
        if ((int)next_e < df) { e = next_e; bit--; } else break;
    }
    Poly cur;
    cur.deg = (int)e;
    memset(cur.c, 0, sizeof(uint32_t) * (size_t)(e + 1));
    cur.c[e] = 1;
    for (; bit >= 0; bit--) {
        Poly t;
        poly_sqrmod(&t, &cur, f, ctx);
        cur = t;
        if ((exp >> bit) & 1u) poly_mulx_mod_monic(&cur, f, ctx);
    }
    *out = cur;
}

static void poly_gcd(Poly *out, const Poly *a_in, const Poly *b_in, const FqCtx *ctx) {
    Poly buf0 = *a_in, buf1 = *b_in, rem;
    Poly *a = &buf0, *b = &buf1;
    poly_trim(a); poly_trim(b);
    while (b->deg >= 0) {
        poly_mod(&rem, a, b, ctx);
        *a = *b; *b = rem;
    }
    poly_monic(a, ctx);
    *out = *a;
}

static void poly_div_exact(Poly *quo, const Poly *a, const Poly *b, const FqCtx *ctx) {
    Poly r = *a;
    poly_trim(&r);
    int db = b->deg;
    uint32_t inv_lb = fq_inv_fast(b->c[db], ctx);
    uint32_t q = ctx->q;
    quo->deg = (r.deg >= db) ? (r.deg - db) : -1;
    if (quo->deg >= 0) memset(quo->c, 0, sizeof(uint32_t) * (size_t)(quo->deg + 1));
    while (r.deg >= db) {
        int shift = r.deg - db;
        uint32_t coef = fq_mul(r.c[r.deg], inv_lb, ctx);
        quo->c[shift] = coef;
        uint32_t neg_coef = fq_neg(coef, q);
        for (int i = 0; i <= db; i++)
            r.c[i + shift] = barrett_mod64((uint64_t)r.c[i + shift] + (uint64_t)neg_coef * b->c[i], ctx);
        r.c[r.deg] = 0;
        poly_trim(&r);
    }
    poly_trim(quo);
}

static void poly_powmod(Poly *out, const Poly *base, uint32_t exp, const Poly *modp, const FqCtx *ctx) {
    Poly res, cur;
    res.deg = 0; res.c[0] = 1;
    poly_mod(&cur, base, modp, ctx);
    while (exp > 0) {
        if (exp & 1u) { Poly t; poly_mulmod(&t, &res, &cur, modp, ctx); res = t; }
        exp >>= 1;
        if (exp > 0) { Poly t; poly_sqrmod(&t, &cur, modp, ctx); cur = t; }
    }
    *out = res;
}

static inline uint32_t cz_next_u32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *state = x;
    return x;
}

static void cz_split(const Poly *g, uint32_t *roots, int *n_roots, uint32_t *rng, const FqCtx *ctx) {
    if (g->deg <= 0) return;
    if (g->deg == 1) {
        uint32_t r = fq_neg(fq_mul(g->c[0], fq_inv_fast(g->c[1], ctx), ctx), ctx->q);
        roots[(*n_roots)++] = r;
        return;
    }
    uint32_t q = ctx->q;
    uint32_t half = (q - 1) >> 1;
    Poly lin, pw, d, qpoly;
    while (1) {
        uint32_t a = cz_next_u32(rng) % q;
        lin.deg = 1; lin.c[0] = a; lin.c[1] = 1;
        poly_powmod(&pw, &lin, half, g, ctx);
        if (pw.deg < 0) { pw.deg = 0; pw.c[0] = q - 1; }
        else { pw.c[0] = fq_sub(pw.c[0], 1, q); poly_trim(&pw); }
        poly_gcd(&d, &pw, g, ctx);
        if (d.deg > 0 && d.deg < g->deg) {
            poly_div_exact(&qpoly, g, &d, ctx);
            cz_split(&d, roots, n_roots, rng, ctx);
            cz_split(&qpoly, roots, n_roots, rng, ctx);
            return;
        }
    }
}

static int poly_distinct_roots_fq(const Poly *f_in, uint32_t *roots, uint32_t *rng, const FqCtx *ctx) {
    Poly f = *f_in;
    poly_trim(&f);
    if (f.deg <= 0) return 0;
    if (f.deg == 1) {
        roots[0] = fq_neg(fq_mul(f.c[0], fq_inv_fast(f.c[1], ctx), ctx), ctx->q);
        return 1;
    }
    poly_monic(&f, ctx);
    Poly xq, g;
    poly_powmod_x(&xq, ctx->q, &f, ctx);
    if (xq.deg < 1) {
        if (xq.deg < 0) xq.c[0] = 0;
        xq.c[1] = ctx->q - 1; xq.deg = 1;
    } else {
        xq.c[1] = fq_sub(xq.c[1], 1, ctx->q); poly_trim(&xq);
    }
    poly_gcd(&g, &xq, &f, ctx);
    if (g.deg <= 0) return 0;
    int n_roots = 0;
    cz_split(&g, roots, &n_roots, rng, ctx);
    return n_roots;
}

static void newton_interpolate_0_to_N(Poly *out, const uint32_t *y_in, int N, const FqCtx *ctx) {
    uint32_t dd[72];
    uint32_t q = ctx->q;
    for (int i = 0; i <= N; i++) dd[i] = y_in[i];
    for (int k = 1; k <= N; k++) {
        uint32_t inv_k = ctx->inv_small[k];
        for (int i = N; i >= k; i--) dd[i] = fq_mul(fq_sub(dd[i], dd[i - 1], q), inv_k, ctx);
    }
    uint32_t c[72];
    memset(c, 0, sizeof(uint32_t) * (size_t)(N + 1));
    c[0] = dd[N];
    for (int k = N - 1; k >= 0; k--) {
        uint32_t km = (uint32_t)k % q;
        for (int j = N - k; j >= 1; j--) c[j] = fq_sub(c[j - 1], fq_mul(c[j], km, ctx), q);
        c[0] = fq_sub(dd[k], fq_mul(c[0], km, ctx), q);
    }
    out->deg = N;
    for (int i = 0; i <= N; i++) out->c[i] = c[i];
    poly_trim(out);
}

static void add_unique_root(RootTriple *out, int *n_out, int max_out, uint32_t e1, uint32_t e2, uint32_t e3) {
    for (int i = 0; i < *n_out; i++)
        if (out[i].e1 == e1 && out[i].e2 == e2 && out[i].e3 == e3) return;
    if (*n_out < max_out) {
        out[*n_out].e1 = e1; out[*n_out].e2 = e2; out[*n_out].e3 = e3;
        (*n_out)++;
    }
}

static uint32_t det_small(uint32_t M[8][8], int n, const FqCtx *ctx) {
    uint32_t q = ctx->q, det = 1;
    int sign = 1;
    for (int k = 0; k < n; k++) {
        int pr = -1;
        for (int i = k; i < n; i++) if (M[i][k] != 0) { pr = i; break; }
        if (pr == -1) return 0;
        if (pr != k) {
            sign = -sign;
            for (int j = k; j < n; j++) { uint32_t t = M[k][j]; M[k][j] = M[pr][j]; M[pr][j] = t; }
        }
        det = fq_mul(det, M[k][k], ctx);
        uint32_t inv = fq_inv_fast(M[k][k], ctx);
        for (int i = k + 1; i < n; i++) {
            if (M[i][k] == 0) continue;
            uint32_t fac = fq_neg(fq_mul(M[i][k], inv, ctx), q);
            for (int j = k + 1; j < n; j++)
                M[i][j] = barrett_mod64((uint64_t)M[i][j] + (uint64_t)fac * M[k][j], ctx);
        }
    }
    return (sign < 0 && det != 0) ? (q - det) : det;
}

static void eval_bivar_in_v(Poly *pv, const uint32_t f_coeffs[15], uint32_t u0, const FqCtx *ctx) {
    uint32_t up[5] = { 1, u0, 0, 0, 0 };
    for (int d = 2; d <= 4; d++) up[d] = fq_mul(up[d - 1], u0, ctx);
    uint64_t acc[5] = { 0, 0, 0, 0, 0 };
    for (int m = 0; m < 15; m++) acc[MON_UV_V[m]] += (uint64_t)f_coeffs[m] * up[MON_UV_U[m]];
    pv->deg = 4;
    for (int d = 0; d <= 4; d++) pv->c[d] = barrett_mod64(acc[d], ctx);
    poly_trim(pv);
}

static uint32_t sylvester_res_deg4(const Poly *p, const Poly *r, const FqCtx *ctx) {
    int dp = p->deg, dr = r->deg;
    if (dp < 0 || dr < 0) return 0;
    if (dp == 0 && dr == 0) return 1;
    if (dp == 0) { uint32_t v = 1; for (int i = 0; i < dr; i++) v = fq_mul(v, p->c[0], ctx); return v; }
    if (dr == 0) { uint32_t v = 1; for (int i = 0; i < dp; i++) v = fq_mul(v, r->c[0], ctx); return v; }
    int n = dp + dr;
    uint32_t M[8][8];
    memset(M, 0, sizeof(M));
    for (int row = 0; row < dr; row++) for (int j = 0; j <= dp; j++) M[row][row + j] = p->c[dp - j];
    for (int row = 0; row < dp; row++) for (int j = 0; j <= dr; j++) M[dr + row][row + j] = r->c[dr - j];
    return det_small(M, n, ctx);
}

static void solve_bivariate_fiber(const SymS4System *sys, const uint32_t f[3][15],
                                  uint32_t t_val, int mode, RootTriple *roots,
                                  int *n_roots, int max_roots, uint32_t *rng, const FqCtx *ctx) {
    uint32_t r01[17], r02[17], r12[17];
    for (int uk = 0; uk <= 16; uk++) {
        Poly p0, p1, p2;
        eval_bivar_in_v(&p0, f[0], (uint32_t)uk, ctx);
        eval_bivar_in_v(&p1, f[1], (uint32_t)uk, ctx);
        eval_bivar_in_v(&p2, f[2], (uint32_t)uk, ctx);
        r01[uk] = sylvester_res_deg4(&p0, &p1, ctx);
        r02[uk] = sylvester_res_deg4(&p0, &p2, ctx);
        r12[uk] = sylvester_res_deg4(&p1, &p2, ctx);
    }
    Poly P01, P02, P12, G, G2;
    newton_interpolate_0_to_N(&P01, r01, 16, ctx);
    newton_interpolate_0_to_N(&P02, r02, 16, ctx);
    newton_interpolate_0_to_N(&P12, r12, 16, ctx);
    poly_gcd(&G, &P01, &P02, ctx);
    poly_gcd(&G2, &G, &P12, ctx);
    Poly cand = G2;
    if (cand.deg <= 0) {
        if (P01.deg > 0) cand = P01;
        else if (P02.deg > 0) cand = P02;
        else if (P12.deg > 0) cand = P12;
    }
    uint32_t u_roots[32];
    int nu = poly_distinct_roots_fq(&cand, u_roots, rng, ctx);
    for (int i = 0; i < nu; i++) {
        uint32_t u0 = u_roots[i];
        Poly p0, p1, p2, gv, gv2;
        eval_bivar_in_v(&p0, f[0], u0, ctx);
        eval_bivar_in_v(&p1, f[1], u0, ctx);
        eval_bivar_in_v(&p2, f[2], u0, ctx);
        poly_gcd(&gv, &p0, &p1, ctx);
        poly_gcd(&gv2, &gv, &p2, ctx);
        uint32_t v_roots[8];
        int nv = poly_distinct_roots_fq(&gv2, v_roots, rng, ctx);
        for (int j = 0; j < nv; j++) {
            uint32_t e1, e2, e3;
            map_tuv_to_e123(mode, t_val, u0, v_roots[j], &e1, &e2, &e3);
            if (verify_syms4_root(sys, e1, e2, e3, ctx))
                add_unique_root(roots, n_roots, max_roots, e1, e2, e3);
        }
    }
}

static int split_cubic_fq(uint32_t e1, uint32_t e2, uint32_t e3, SplitTriple *out,
                          uint32_t *rng, const FqCtx *ctx) {
    uint32_t q = ctx->q;
    Poly p3;
    p3.deg = 3;
    p3.c[3] = 1; p3.c[2] = fq_neg(e1, q); p3.c[1] = e2; p3.c[0] = fq_neg(e3, q);
    uint32_t dist_roots[4];
    int nd = poly_distinct_roots_fq(&p3, dist_roots, rng, ctx);
    if (nd == 0) return 0;
    uint32_t xs[3]; int nx = 0;
    Poly rem = p3;
    for (int i = 0; i < nd && nx < 3; i++) {
        uint32_t r = dist_roots[i];
        while (rem.deg >= 1) {
            uint32_t val = rem.c[rem.deg];
            for (int k = rem.deg - 1; k >= 0; k--) val = fq_add(fq_mul(val, r, ctx), rem.c[k], q);
            if (val != 0) break;
            xs[nx++] = r;
            Poly nxt;
            nxt.deg = rem.deg - 1;
            uint32_t cur = rem.c[rem.deg];
            nxt.c[nxt.deg] = cur;
            for (int k = nxt.deg - 1; k >= 0; k--) {
                cur = fq_add(fq_mul(cur, r, ctx), rem.c[k + 1], q);
                nxt.c[k] = cur;
            }
            rem = nxt; poly_trim(&rem);
        }
    }
    if (nx != 3) return 0;
    if (xs[0] > xs[1]) { uint32_t t = xs[0]; xs[0] = xs[1]; xs[1] = t; }
    if (xs[1] > xs[2]) { uint32_t t = xs[1]; xs[1] = xs[2]; xs[2] = t; }
    if (xs[0] > xs[1]) { uint32_t t = xs[0]; xs[0] = xs[1]; xs[1] = t; }
    out->x1 = xs[0]; out->x2 = xs[1]; out->x3 = xs[2];
    return 1;
}

static void finalize_roots_and_splits(SolveResult *res, uint32_t *rng, const FqCtx *ctx) {
    for (int i = 0; i < res->n_roots; i++) {
        for (int j = i + 1; j < res->n_roots; j++) {
            RootTriple a = res->roots[i], b = res->roots[j];
            if (a.e1 > b.e1 || (a.e1 == b.e1 && (a.e2 > b.e2 || (a.e2 == b.e2 && a.e3 > b.e3)))) {
                res->roots[i] = b; res->roots[j] = a;
            }
        }
    }
    res->n_splits = 0;
    for (int i = 0; i < res->n_roots; i++) {
        SplitTriple st;
        if (split_cubic_fq(res->roots[i].e1, res->roots[i].e2, res->roots[i].e3, &st, rng, ctx))
            res->splits[res->n_splits++] = st;
    }
}

/* ============================================================================
 * 5. %100 Tasmasiz Skaler 20x20 Referans (q < 2^30)
 * ============================================================================ */

static inline void eval_bivar_at_t(uint32_t f[3][15], const uint32_t poly_t[3][15][5],
                                   uint32_t t, const FqCtx *ctx) {
    uint32_t t2 = fq_mul(t, t, ctx);
    uint32_t t3 = fq_mul(t2, t, ctx);
    uint32_t t4 = fq_mul(t3, t, ctx);
    for (int comp = 0; comp < 3; comp++) {
        f[comp][0] = barrett_mod64(
            (uint64_t)poly_t[comp][0][0] + (uint64_t)poly_t[comp][0][1] * t
            + (uint64_t)poly_t[comp][0][2] * t2 + (uint64_t)poly_t[comp][0][3] * t3
            + (uint64_t)poly_t[comp][0][4] * t4, ctx);
        for (int m = 1; m <= 2; m++)
            f[comp][m] = barrett_mod64(
                (uint64_t)poly_t[comp][m][0] + (uint64_t)poly_t[comp][m][1] * t
                + (uint64_t)poly_t[comp][m][2] * t2 + (uint64_t)poly_t[comp][m][3] * t3, ctx);
        for (int m = 3; m <= 5; m++)
            f[comp][m] = barrett_mod64(
                (uint64_t)poly_t[comp][m][0] + (uint64_t)poly_t[comp][m][1] * t
                + (uint64_t)poly_t[comp][m][2] * t2, ctx);
        for (int m = 6; m <= 9; m++)
            f[comp][m] = barrett_mod64((uint64_t)poly_t[comp][m][0] + (uint64_t)poly_t[comp][m][1] * t, ctx);
        for (int m = 10; m <= 14; m++) f[comp][m] = poly_t[comp][m][0];
    }
}

static void assemble_dixon_20x20_u64(uint64_t M[20][20], const uint32_t f[3][15], const FqCtx *ctx) {
    uint32_t m2[15][15];
    uint64_t q2 = ctx->q2;
    for (int b = 0; b < 15; b++) {
        uint64_t f1b = f[1][b], f2b = f[2][b];
        for (int c = b + 1; c < 15; c++)
            m2[b][c] = barrett_mod64(f1b * (uint64_t)f[2][c] + q2 - (uint64_t)f[1][c] * f2b, ctx);
    }
    uint64_t *acc = &M[0][0];
    uint64_t bias = 64ULL * (uint64_t)ctx->q; /* 64*q < 2^36 << 2^64, %100 tasmasiz! */
    for (int i = 0; i < 400; i++) acc[i] = bias;
    for (int ti = 0; ti < N_PLUCKER_TRIPLES; ti++) {
        uint8_t a = PLUCKER_TRIPLES[ti].a, b = PLUCKER_TRIPLES[ti].b, c = PLUCKER_TRIPLES[ti].c;
        uint64_t raw_p = (uint64_t)f[0][a] * (uint64_t)m2[b][c]
                       + q2 - (uint64_t)f[0][b] * (uint64_t)m2[a][c]
                       + (uint64_t)f[0][c] * (uint64_t)m2[a][b];
        uint64_t p = barrett_mod64(raw_p, ctx);
        uint16_t poff = PLUCKER_TRIPLES[ti].poff;
        uint8_t plen = PLUCKER_TRIPLES[ti].plen;
        for (uint8_t k = 0; k < plen; k++) acc[PLUCKER_POS[poff + k]] += p;
        uint16_t noff = PLUCKER_TRIPLES[ti].noff;
        uint8_t nlen = PLUCKER_TRIPLES[ti].nlen;
        for (uint8_t k = 0; k < nlen; k++) acc[PLUCKER_NEG[noff + k]] -= p;
    }
    for (int i = 0; i < 400; i++) acc[i] = barrett_mod64(acc[i], ctx);
}

static uint32_t det_20x20_u64(uint64_t M[20][20], const FqCtx *ctx) {
    uint32_t q = ctx->q, det = 1;
    int sign = 1;
    for (int k = 0; k < 20; k++) {
        if (k == 8 || k == 16) {
            for (int i = k; i < 20; i++)
                for (int j = k; j < 20; j++) M[i][j] = barrett_mod64(M[i][j], ctx);
        }
        int piv_row = -1;
        uint32_t piv = 0;
        for (int i = k; i < 20; i++) {
            uint32_t v = (k == 0) ? (uint32_t)M[i][k] : barrett_mod64(M[i][k], ctx);
            M[i][k] = v;
            if (v != 0) { piv_row = i; piv = v; break; }
        }
        if (piv_row == -1) return 0;
        if (piv_row != k) {
            sign = -sign;
            for (int j = k; j < 20; j++) { uint64_t t = M[k][j]; M[k][j] = M[piv_row][j]; M[piv_row][j] = t; }
        }
        det = fq_mul(det, piv, ctx);
        uint32_t inv = fq_inv_fast(piv, ctx);
        uint64_t rk[20];
        for (int j = k + 1; j < 20; j++) {
            uint32_t v = (k == 0) ? (uint32_t)M[k][j] : barrett_mod64(M[k][j], ctx);
            M[k][j] = v; rk[j] = v;
        }
        for (int i = k + 1; i < 20; i++) {
            uint32_t aik = (k == 0) ? (uint32_t)M[i][k] : barrett_mod64(M[i][k], ctx);
            if (aik == 0) continue;
            uint64_t fac = q - fq_mul(aik, inv, ctx);
            for (int j = k + 1; j < 20; j++) M[i][j] += fac * rk[j];
        }
    }
    return (sign < 0 && det != 0) ? (q - det) : det;
}

static int kernel_nxn_u32(int n, uint32_t ker[20][20], const uint32_t D[20][20], const FqCtx *ctx) {
    uint32_t A[20][20];
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) A[i][j] = D[i][j];
    uint32_t q = ctx->q;
    int piv_col[20], is_piv_col[20];
    memset(is_piv_col, 0, sizeof(is_piv_col));
    int rank = 0;
    for (int col = 0; col < n && rank < n; col++) {
        int pr = -1;
        for (int r = rank; r < n; r++) if (A[r][col] != 0) { pr = r; break; }
        if (pr == -1) continue;
        if (pr != rank) {
            for (int j = col; j < n; j++) { uint32_t t = A[rank][j]; A[rank][j] = A[pr][j]; A[pr][j] = t; }
        }
        uint32_t inv = fq_inv_fast(A[rank][col], ctx);
        for (int j = col; j < n; j++) A[rank][j] = fq_mul(A[rank][j], inv, ctx);
        for (int r = 0; r < n; r++) {
            if (r == rank || A[r][col] == 0) continue;
            uint64_t fac = q - A[r][col];
            for (int j = col; j < n; j++)
                A[r][j] = barrett_mod64((uint64_t)A[r][j] + fac * (uint64_t)A[rank][j], ctx);
        }
        piv_col[rank] = col; is_piv_col[col] = 1; rank++;
    }
    int nullity = 0;
    for (int col = 0; col < n; col++) {
        if (is_piv_col[col]) continue;
        memset(ker[nullity], 0, sizeof(uint32_t) * (size_t)n);
        ker[nullity][col] = 1;
        for (int r = 0; r < rank; r++) ker[nullity][piv_col[r]] = fq_neg(A[r][col], q);
        nullity++;
    }
    return nullity;
}

static void solve_syms4_scalar_20x20(SolveResult *res, const FqCtx *ctx, uint32_t delta,
                                     Fq3 B, Fq3 xr, uint32_t *rng) {
    memset(res, 0, sizeof(*res));
    SymS4System sys;
    build_syms4_system(&sys, B, xr, delta, ctx);
    uint32_t poly_t[3][15][5], det_vals[68];
    Poly P_det;
    int chosen_mode = -1;
    uint32_t q = ctx->q;
    static const int MODE_ORDER[3] = { 1, 0, 2 };
    uint32_t pdiff[11][384];
    uint64_t M64[20][20];
    uint32_t mat_u32[400];

    for (int mi = 0; mi < 3; mi++) {
        int mode = MODE_ORDER[mi];
        pack_hidden_polys(poly_t, &sys, mode);
        int any_nz = 0;
        memset(mat_u32, 0, sizeof(mat_u32));
        uint32_t f[3][15];
        for (int k = 0; k <= 10; k++) {
            eval_bivar_at_t(f, poly_t, (uint32_t)k, ctx);
            assemble_dixon_20x20_u64(M64, f, ctx);
            const uint64_t *src = &M64[0][0];
            uint32_t *dst = pdiff[10 - k];
            int lim = (k == 10) ? 372 : 348;
            for (int i = 0; i < lim; i++) {
                uint32_t cidx = DEG20_PERM_CELL[i];
                uint32_t v = (uint32_t)src[cidx];
                dst[i] = v; mat_u32[cidx] = v;
            }
            if (k == 0)
                for (int i = 348; i < 372; i++) mat_u32[DEG20_PERM_CELL[i]] = (uint32_t)src[DEG20_PERM_CELL[i]];
            uint64_t tmp[20][20];
            for (int i = 0; i < 20; i++) for (int j = 0; j < 20; j++) tmp[i][j] = mat_u32[i * 20 + j];
            uint32_t dv = det_20x20_u64(tmp, ctx);
            det_vals[k] = dv;
            if (dv != 0) any_nz = 1;
        }
        for (int d = 1; d <= 10; d++) {
            int n = DEG20_PREFIX_LEN[d];
            for (int k = 10; k >= d; k--)
                for (int i = 0; i < n; i++) {
                    uint32_t a = pdiff[k - 1][i], b = pdiff[k][i];
                    pdiff[k][i] = a >= b ? a - b : a + q - b;
                }
        }
        for (int k = 11; k <= 64; k++) {
            for (int d = 9; d >= 0; d--) {
                int n = DEG20_PREFIX_LEN[d + 1];
                for (int i = 0; i < n; i++) {
                    uint32_t s = pdiff[d][i] + pdiff[d + 1][i];
                    pdiff[d][i] = s >= q ? s - q : s;
                }
            }
            for (int i = 0; i < 348; i++) mat_u32[DEG20_PERM_CELL[i]] = pdiff[0][i];
            uint64_t tmp[20][20];
            for (int i = 0; i < 20; i++) for (int j = 0; j < 20; j++) tmp[i][j] = mat_u32[i * 20 + j];
            uint32_t dv = det_20x20_u64(tmp, ctx);
            det_vals[k] = dv;
            if (dv != 0) any_nz = 1;
        }
        if (any_nz) {
            newton_interpolate_0_to_N(&P_det, det_vals, 64, ctx);
            if (P_det.deg >= 0) { chosen_mode = mode; break; }
        }
    }
    res->mode_used = chosen_mode;
    if (chosen_mode < 0) { res->det_deg = -1; return; }
    res->det_deg = P_det.deg;
    uint32_t t_roots[64];
    int nt = poly_distinct_roots_fq(&P_det, t_roots, rng, ctx);

    uint32_t f[3][15], M32[20][20], ker[20][20];
    for (int ri = 0; ri < nt; ri++) {
        uint32_t tv = t_roots[ri];
        eval_bivar_at_t(f, poly_t, tv, ctx);
        assemble_dixon_20x20_u64(M64, f, ctx);
        for (int i = 0; i < 20; i++) for (int j = 0; j < 20; j++) M32[i][j] = (uint32_t)M64[i][j];
        int nullity = kernel_nxn_u32(20, ker, M32, ctx);
        int ok = 0;
        if (nullity == 1 && ker[0][0] != 0) {
            uint32_t inv0 = fq_inv_fast(ker[0][0], ctx);
            uint32_t u_val = fq_mul(ker[0][7], inv0, ctx);
            uint32_t v_val = fq_mul(ker[0][1], inv0, ctx);
            uint32_t e1, e2, e3;
            map_tuv_to_e123(chosen_mode, tv, u_val, v_val, &e1, &e2, &e3);
            if (verify_syms4_root(&sys, e1, e2, e3, ctx)) {
                add_unique_root(res->roots, &res->n_roots, 64, e1, e2, e3);
                ok = 1;
            }
        }
        if (!ok) {
            res->fiber_fallbacks++;
            solve_bivariate_fiber(&sys, f, tv, chosen_mode, res->roots, &res->n_roots, 64, rng, ctx);
        }
    }
    finalize_roots_and_splits(res, rng, ctx);
}

/* ============================================================================
 * 6. MOTOR A: 30-Bit Signed Barrett NEON4x (vqdmulhq_s32) + 12x12 Pfaffian-Schur
 *    Tum 3 <= q < 2^30 asallari icin %100 tasmasiz!
 * ============================================================================ */

static void eval_bivar_barrett_4x(uint32x4_t f[3][15], const uint32x4_t poly_t4[3][15][5],
                                  uint32_t t, const FqCtx *ctx) {
    uint32x4_t vq = vdupq_n_u32(ctx->q);
    int32x4_t vmu_b = vdupq_n_s32(ctx->mu_barrett);
    int64x2_t vsh = vdupq_n_s64(-ctx->barrett_shift);
    uint32_t t1 = t % ctx->q;
    uint32_t t2 = fq_mul(t1, t1, ctx);
    uint32_t t3 = fq_mul(t2, t1, ctx);
    uint32_t t4 = fq_mul(t3, t1, ctx);
    uint32x4_t vt1 = vdupq_n_u32(t1), vt2 = vdupq_n_u32(t2);
    uint32x4_t vt3 = vdupq_n_u32(t3), vt4 = vdupq_n_u32(t4);

    for (int comp = 0; comp < 3; comp++) {
        uint32x4_t s = poly_t4[comp][0][0];
        s = vadd_mod_u32(s, vmul_barrett_u32(poly_t4[comp][0][1], vt1, vq, vmu_b, vsh), vq);
        s = vadd_mod_u32(s, vmul_barrett_u32(poly_t4[comp][0][2], vt2, vq, vmu_b, vsh), vq);
        s = vadd_mod_u32(s, vmul_barrett_u32(poly_t4[comp][0][3], vt3, vq, vmu_b, vsh), vq);
        s = vadd_mod_u32(s, vmul_barrett_u32(poly_t4[comp][0][4], vt4, vq, vmu_b, vsh), vq);
        f[comp][0] = s;
        for (int m = 1; m <= 2; m++) {
            s = poly_t4[comp][m][0];
            s = vadd_mod_u32(s, vmul_barrett_u32(poly_t4[comp][m][1], vt1, vq, vmu_b, vsh), vq);
            s = vadd_mod_u32(s, vmul_barrett_u32(poly_t4[comp][m][2], vt2, vq, vmu_b, vsh), vq);
            s = vadd_mod_u32(s, vmul_barrett_u32(poly_t4[comp][m][3], vt3, vq, vmu_b, vsh), vq);
            f[comp][m] = s;
        }
        for (int m = 3; m <= 5; m++) {
            s = poly_t4[comp][m][0];
            s = vadd_mod_u32(s, vmul_barrett_u32(poly_t4[comp][m][1], vt1, vq, vmu_b, vsh), vq);
            s = vadd_mod_u32(s, vmul_barrett_u32(poly_t4[comp][m][2], vt2, vq, vmu_b, vsh), vq);
            f[comp][m] = s;
        }
        for (int m = 6; m <= 9; m++)
            f[comp][m] = vadd_mod_u32(poly_t4[comp][m][0], vmul_barrett_u32(poly_t4[comp][m][1], vt1, vq, vmu_b, vsh), vq);
        for (int m = 10; m <= 14; m++) f[comp][m] = poly_t4[comp][m][0];
    }
}

static void assemble_dixon_20x20_barrett_4x(uint32x4_t M4[20][20], const uint32x4_t f[3][15], const FqCtx *ctx) {
    uint32x4_t vq = vdupq_n_u32(ctx->q);
    int32x4_t vmu_b = vdupq_n_s32(ctx->mu_barrett);
    int64x2_t vsh = vdupq_n_s64(-ctx->barrett_shift);
    uint32x4_t m2[15][15];
    for (int b = 0; b < 15; b++) {
        uint32x4_t f1b = f[1][b], f2b = f[2][b];
        for (int c = b + 1; c < 15; c++) {
            uint32x4_t p1 = vmul_barrett_u32(f1b, f[2][c], vq, vmu_b, vsh);
            uint32x4_t p2 = vmul_barrett_u32(f[1][c], f2b, vq, vmu_b, vsh);
            m2[b][c] = vsub_mod_u32(p1, p2, vq);
        }
    }
    uint32x4_t *acc = &M4[0][0];
    uint32x4_t vzero = vdupq_n_u32(0);
    for (int i = 0; i < 400; i++) acc[i] = vzero;
    for (int ti = 0; ti < N_PLUCKER_TRIPLES; ti++) {
        uint8_t a = PLUCKER_TRIPLES[ti].a, b = PLUCKER_TRIPLES[ti].b, c = PLUCKER_TRIPLES[ti].c;
        uint32x4_t t0 = vmul_barrett_u32(f[0][a], m2[b][c], vq, vmu_b, vsh);
        uint32x4_t t1 = vmul_barrett_u32(f[0][b], m2[a][c], vq, vmu_b, vsh);
        uint32x4_t t2 = vmul_barrett_u32(f[0][c], m2[a][b], vq, vmu_b, vsh);
        uint32x4_t p  = vadd_mod_u32(vsub_mod_u32(t0, t1, vq), t2, vq);
        uint16_t poff = PLUCKER_TRIPLES[ti].poff;
        uint8_t plen = PLUCKER_TRIPLES[ti].plen;
        for (uint8_t k = 0; k < plen; k++) {
            uint16_t idx = PLUCKER_POS[poff + k];
            acc[idx] = vadd_mod_u32(acc[idx], p, vq);
        }
        uint16_t noff = PLUCKER_TRIPLES[ti].noff;
        uint8_t nlen = PLUCKER_TRIPLES[ti].nlen;
        for (uint8_t k = 0; k < nlen; k++) {
            uint16_t idx = PLUCKER_NEG[noff + k];
            acc[idx] = vsub_mod_u32(acc[idx], p, vq);
        }
    }
}

typedef struct {
    uint32x4_t ainv01, neg_ainv01;
    uint32x4_t cinv01, neg_cinv01;
    uint32x4_t Binv[4][4];
    int valid_mask;
} SchurInvBarrett4x;

static void schur_init_inv_barrett_4x(SchurInvBarrett4x *si, const uint32x4_t M4[20][20], const FqCtx *ctx) {
    uint32x4_t vq = vdupq_n_u32(ctx->q);
    int32x4_t vmu_b = vdupq_n_s32(ctx->mu_barrett);
    int64x2_t vsh = vdupq_n_s64(-ctx->barrett_shift);
    uint32x4_t a01 = M4[15][10], c01 = M4[7][12];
    uint32x4_t b01 = M4[11][11], b02 = M4[11][16], b03 = M4[11][19];
    uint32x4_t b12 = M4[14][16], b13 = M4[14][19], b23 = M4[17][19];

    uint32x4_t pf = vadd_mod_u32(
        vsub_mod_u32(vmul_barrett_u32(b01, b23, vq, vmu_b, vsh),
                     vmul_barrett_u32(b02, b13, vq, vmu_b, vsh), vq),
        vmul_barrett_u32(b03, b12, vq, vmu_b, vsh), vq);

    uint32_t a_arr[4], c_arr[4], pf_arr[4];
    vst1q_u32(a_arr, a01); vst1q_u32(c_arr, c01); vst1q_u32(pf_arr, pf);

    /* 12-elemanli tek Oklid batch inversion! */
    int dead[4];
    si->valid_mask = 0;
    for (int l = 0; l < 4; l++) {
        if (a_arr[l] != 0 && c_arr[l] != 0 && pf_arr[l] != 0) {
            si->valid_mask |= (1 << l); dead[l] = 0;
        } else { dead[l] = 1; }
    }
    uint32_t vals[12], pref[12], invs[12];
    for (int l = 0; l < 4; l++) {
        vals[l]     = dead[l] ? 1u : a_arr[l];
        vals[4 + l] = dead[l] ? 1u : c_arr[l];
        vals[8 + l] = dead[l] ? 1u : pf_arr[l];
    }
    pref[0] = vals[0];
    for (int i = 1; i < 12; i++) pref[i] = fq_mul(pref[i - 1], vals[i], ctx);
    uint32_t inv_all = fq_inv_fast(pref[11], ctx);
    for (int i = 11; i >= 1; i--) {
        invs[i] = fq_mul(inv_all, pref[i - 1], ctx);
        inv_all = fq_mul(inv_all, vals[i], ctx);
    }
    invs[0] = inv_all;
    for (int l = 0; l < 4; l++) if (dead[l]) invs[l] = invs[4 + l] = invs[8 + l] = 0;

    si->ainv01 = vld1q_u32(&invs[0]);
    si->cinv01 = vld1q_u32(&invs[4]);
    si->neg_ainv01 = vneg_mod_u32(si->ainv01, vq);
    si->neg_cinv01 = vneg_mod_u32(si->cinv01, vq);
    uint32x4_t vpfi = vld1q_u32(&invs[8]);
    uint32x4_t vzero = vdupq_n_u32(0);

    uint32x4_t s01 = vmul_barrett_u32(b23, vpfi, vq, vmu_b, vsh);
    uint32x4_t s02 = vmul_barrett_u32(b13, vpfi, vq, vmu_b, vsh);
    uint32x4_t s03 = vmul_barrett_u32(b12, vpfi, vq, vmu_b, vsh);
    uint32x4_t s12 = vmul_barrett_u32(b03, vpfi, vq, vmu_b, vsh);
    uint32x4_t s13 = vmul_barrett_u32(b02, vpfi, vq, vmu_b, vsh);
    uint32x4_t s23 = vmul_barrett_u32(b01, vpfi, vq, vmu_b, vsh);

    si->Binv[0][0] = vzero; si->Binv[0][1] = vneg_mod_u32(s01, vq); si->Binv[0][2] = s02; si->Binv[0][3] = vneg_mod_u32(s03, vq);
    si->Binv[1][0] = s01;   si->Binv[1][1] = vzero; si->Binv[1][2] = vneg_mod_u32(s12, vq); si->Binv[1][3] = s13;
    si->Binv[2][0] = vneg_mod_u32(s02, vq); si->Binv[2][1] = s12; si->Binv[2][2] = vzero; si->Binv[2][3] = vneg_mod_u32(s23, vq);
    si->Binv[3][0] = s03;   si->Binv[3][1] = vneg_mod_u32(s13, vq); si->Binv[3][2] = s23; si->Binv[3][3] = vzero;
}

static void schur_reduce_20_to_12_barrett_4x(uint32x4_t S12[12][12], const uint32x4_t M4[20][20],
                                             const SchurInvBarrett4x *si, const FqCtx *ctx) {
    uint32x4_t vq = vdupq_n_u32(ctx->q);
    int32x4_t vmu_b = vdupq_n_s32(ctx->mu_barrett);
    int64x2_t vsh = vdupq_n_s64(-ctx->barrett_shift);
    uint32x4_t X[8][12];

    for (int j = 0; j < 12; j++) {
        uint8_t cj = SCHUR_C_KP[j];
        X[0][j] = vmul_barrett_u32(si->neg_ainv01, M4[18][cj], vq, vmu_b, vsh);
        X[1][j] = vmul_barrett_u32(si->ainv01,     M4[15][cj], vq, vmu_b, vsh);
    }

    uint32x4_t T1[4][12];
    for (int i = 0; i < 4; i++) {
        uint8_t ri = SCHUR_R_EL[2 + i];
        uint32x4_t np0 = vneg_mod_u32(M4[ri][4], vq);
        uint32x4_t np1 = vneg_mod_u32(M4[ri][10], vq);
        for (int j = 0; j < 12; j++) {
            uint32x4_t d = M4[ri][SCHUR_C_KP[j]];
            uint64x2_t lo = vmovl_u32(vget_low_u32(d));
            uint64x2_t hi = vmovl_high_u32(d);
            lo = vmlal_u32(lo, vget_low_u32(np0), vget_low_u32(X[0][j]));
            hi = vmlal_high_u32(hi, np0, X[0][j]);
            lo = vmlal_u32(lo, vget_low_u32(np1), vget_low_u32(X[1][j]));
            hi = vmlal_high_u32(hi, np1, X[1][j]);
            T1[i][j] = vbarrett_u64x2_to_u32(lo, hi, ctx);
        }
    }
    for (int i = 0; i < 4; i++) {
        int k0 = (i == 0) ? 1 : 0, k1 = (i <= 1) ? 2 : 1, k2 = (i <= 2) ? 3 : 2;
        uint32x4_t b0 = si->Binv[i][k0], b1 = si->Binv[i][k1], b2 = si->Binv[i][k2];
        for (int j = 0; j < 12; j++) {
            uint64x2_t lo = vmull_u32(vget_low_u32(b0), vget_low_u32(T1[k0][j]));
            uint64x2_t hi = vmull_high_u32(b0, T1[k0][j]);
            lo = vmlal_u32(lo, vget_low_u32(b1), vget_low_u32(T1[k1][j]));
            hi = vmlal_high_u32(hi, b1, T1[k1][j]);
            lo = vmlal_u32(lo, vget_low_u32(b2), vget_low_u32(T1[k2][j]));
            hi = vmlal_high_u32(hi, b2, T1[k2][j]);
            X[2 + i][j] = vbarrett_u64x2_to_u32(lo, hi, ctx);
        }
    }

    uint32x4_t T2[2][12];
    for (int i = 0; i < 2; i++) {
        uint8_t ri = SCHUR_R_EL[6 + i];
        uint32x4_t nd[6];
        for (int k = 0; k < 6; k++) nd[k] = vneg_mod_u32(M4[ri][SCHUR_C_EL[k]], vq);
        for (int j = 0; j < 12; j++) {
            uint32x4_t d = M4[ri][SCHUR_C_KP[j]];
            uint64x2_t lo = vmovl_u32(vget_low_u32(d));
            uint64x2_t hi = vmovl_high_u32(d);
            for (int k = 0; k < 6; k++) {
                lo = vmlal_u32(lo, vget_low_u32(nd[k]), vget_low_u32(X[k][j]));
                hi = vmlal_high_u32(hi, nd[k], X[k][j]);
            }
            T2[i][j] = vbarrett_u64x2_to_u32(lo, hi, ctx);
        }
    }
    for (int j = 0; j < 12; j++) {
        X[6][j] = vmul_barrett_u32(si->neg_cinv01, T2[1][j], vq, vmu_b, vsh);
        X[7][j] = vmul_barrett_u32(si->cinv01,     T2[0][j], vq, vmu_b, vsh);
    }

    for (int i = 0; i < 12; i++) {
        uint8_t ri = SCHUR_R_KP[i];
        uint32x4_t nd[8];
        for (int k = 0; k < 8; k++) nd[k] = vneg_mod_u32(M4[ri][SCHUR_C_EL[k]], vq);
        for (int j = 0; j < 12; j++) {
            uint32x4_t d = M4[ri][SCHUR_C_KP[j]];
            uint64x2_t lo = vmovl_u32(vget_low_u32(d));
            uint64x2_t hi = vmovl_high_u32(d);
            for (int k = 0; k < 8; k++) {
                lo = vmlal_u32(lo, vget_low_u32(nd[k]), vget_low_u32(X[k][j]));
                hi = vmlal_high_u32(hi, nd[k], X[k][j]);
            }
            S12[i][j] = vbarrett_u64x2_to_u32(lo, hi, ctx);
        }
    }
}

/* 12x12 Barrett NEON4x determinant (uint64x2_t lazy: 11*(q-1)^2 < 11*2^60 < 2^64, SIFIR ara indirgeme!) */
static void det_12x12_barrett_4x(uint32_t out_det[4], const uint32x4_t S_in[12][12], const FqCtx *ctx) {
    uint32x4_t vq = vdupq_n_u32(ctx->q);
    int32x4_t vmu_b = vdupq_n_s32(ctx->mu_barrett);
    int64x2_t vsh = vdupq_n_s64(-ctx->barrett_shift);
    uint64x2_t Mlo[12][12] __attribute__((aligned(16)));
    uint64x2_t Mhi[12][12] __attribute__((aligned(16)));
    uint32x4_t vdet = vdupq_n_u32(1);
    int sign[4] = { 1, 1, 1, 1 };
    int dead[4] = { 0, 0, 0, 0 };
    int start_k = 0;

    if (__builtin_expect(vminvq_u32(S_in[0][0]) != 0, 1)) {
        uint32x4_t vpiv = S_in[0][0];
        uint32_t piv_arr[4], inv_arr[4];
        vst1q_u32(piv_arr, vpiv);
        batch_inv4_std(inv_arr, piv_arr, dead, ctx);
        uint32x4_t vinv = vld1q_u32(inv_arr);
        vdet = vpiv;
        uint32x4_t rk[12];
        for (int j = 1; j < 12; j++) rk[j] = S_in[0][j];
        for (int i = 1; i + 3 < 12; i += 4) {
            uint32x4_t f0 = vneg_mod_u32(vmul_barrett_u32(S_in[i + 0][0], vinv, vq, vmu_b, vsh), vq);
            uint32x4_t f1 = vneg_mod_u32(vmul_barrett_u32(S_in[i + 1][0], vinv, vq, vmu_b, vsh), vq);
            uint32x4_t f2 = vneg_mod_u32(vmul_barrett_u32(S_in[i + 2][0], vinv, vq, vmu_b, vsh), vq);
            uint32x4_t f3 = vneg_mod_u32(vmul_barrett_u32(S_in[i + 3][0], vinv, vq, vmu_b, vsh), vq);
            uint32x2_t f0l = vget_low_u32(f0), f1l = vget_low_u32(f1);
            uint32x2_t f2l = vget_low_u32(f2), f3l = vget_low_u32(f3);
            for (int j = 1; j < 12; j++) {
                uint32x4_t rkj = rk[j]; uint32x2_t rkjl = vget_low_u32(rkj);
                Mlo[i + 0][j] = vmlal_u32(vmovl_u32(vget_low_u32(S_in[i + 0][j])), f0l, rkjl);
                Mhi[i + 0][j] = vmlal_high_u32(vmovl_high_u32(S_in[i + 0][j]), f0, rkj);
                Mlo[i + 1][j] = vmlal_u32(vmovl_u32(vget_low_u32(S_in[i + 1][j])), f1l, rkjl);
                Mhi[i + 1][j] = vmlal_high_u32(vmovl_high_u32(S_in[i + 1][j]), f1, rkj);
                Mlo[i + 2][j] = vmlal_u32(vmovl_u32(vget_low_u32(S_in[i + 2][j])), f2l, rkjl);
                Mhi[i + 2][j] = vmlal_high_u32(vmovl_high_u32(S_in[i + 2][j]), f2, rkj);
                Mlo[i + 3][j] = vmlal_u32(vmovl_u32(vget_low_u32(S_in[i + 3][j])), f3l, rkjl);
                Mhi[i + 3][j] = vmlal_high_u32(vmovl_high_u32(S_in[i + 3][j]), f3, rkj);
            }
        }
        for (int i = 9; i < 12; i++) {
            uint32x4_t f0 = vneg_mod_u32(vmul_barrett_u32(S_in[i][0], vinv, vq, vmu_b, vsh), vq);
            uint32x2_t f0l = vget_low_u32(f0);
            for (int j = 1; j < 12; j++) {
                Mlo[i][j] = vmlal_u32(vmovl_u32(vget_low_u32(S_in[i][j])), f0l, vget_low_u32(rk[j]));
                Mhi[i][j] = vmlal_high_u32(vmovl_high_u32(S_in[i][j]), f0, rk[j]);
            }
        }
        start_k = 1;
    } else {
        for (int i = 0; i < 12; i++)
            for (int j = 0; j < 12; j++) {
                Mlo[i][j] = vmovl_u32(vget_low_u32(S_in[i][j]));
                Mhi[i][j] = vmovl_high_u32(S_in[i][j]);
            }
    }

    for (int k = start_k; k < 10; k++) {
        uint32x4_t vpiv = (k == 0) ? S_in[0][0] : vbarrett_u64x2_to_u32(Mlo[k][k], Mhi[k][k], ctx);
        uint32_t piv_arr[4];
        vst1q_u32(piv_arr, vpiv);
        if (__builtin_expect(vminvq_u32(vpiv) == 0, 0)) {
            uint64_t *lo_raw = (uint64_t *)&Mlo[0][0];
            uint64_t *hi_raw = (uint64_t *)&Mhi[0][0];
            for (int lane = 0; lane < 4; lane++) {
                if (dead[lane] || piv_arr[lane] != 0) continue;
                uint64_t *arr = (lane < 2) ? lo_raw : hi_raw;
                int sub = lane & 1;
                int found = -1;
                uint32_t found_val = 0;
                for (int i = k + 1; i < 12; i++) {
                    uint64_t rv = arr[(i * 12 + k) * 2 + sub];
                    uint32_t v = barrett_mod64(rv, ctx);
                    arr[(i * 12 + k) * 2 + sub] = v;
                    if (v != 0) { found = i; found_val = v; break; }
                }
                if (found < 0) { dead[lane] = 1; piv_arr[lane] = 1; }
                else {
                    sign[lane] = -sign[lane];
                    for (int j = k; j < 12; j++) {
                        int idx1 = (k * 12 + j) * 2 + sub;
                        int idx2 = (found * 12 + j) * 2 + sub;
                        uint64_t t = arr[idx1]; arr[idx1] = arr[idx2]; arr[idx2] = t;
                    }
                    piv_arr[lane] = found_val;
                }
            }
            vpiv = vld1q_u32(piv_arr);
            if (dead[0] && dead[1] && dead[2] && dead[3]) {
                out_det[0] = out_det[1] = out_det[2] = out_det[3] = 0;
                return;
            }
        }
        uint32_t inv_arr[4];
        batch_inv4_std(inv_arr, piv_arr, dead, ctx);
        uint32x4_t vinv = vld1q_u32(inv_arr);
        vdet = vmul_barrett_u32(vdet, vpiv, vq, vmu_b, vsh);

        uint32x4_t rk[12];
        for (int j = k + 1; j < 12; j++) rk[j] = vbarrett_u64x2_to_u32(Mlo[k][j], Mhi[k][j], ctx);

        int i = k + 1;
        for (; i + 3 < 12; i += 4) {
            uint32x4_t a0 = vbarrett_u64x2_to_u32(Mlo[i + 0][k], Mhi[i + 0][k], ctx);
            uint32x4_t a1 = vbarrett_u64x2_to_u32(Mlo[i + 1][k], Mhi[i + 1][k], ctx);
            uint32x4_t a2 = vbarrett_u64x2_to_u32(Mlo[i + 2][k], Mhi[i + 2][k], ctx);
            uint32x4_t a3 = vbarrett_u64x2_to_u32(Mlo[i + 3][k], Mhi[i + 3][k], ctx);
            uint32x4_t f0 = vneg_mod_u32(vmul_barrett_u32(a0, vinv, vq, vmu_b, vsh), vq);
            uint32x4_t f1 = vneg_mod_u32(vmul_barrett_u32(a1, vinv, vq, vmu_b, vsh), vq);
            uint32x4_t f2 = vneg_mod_u32(vmul_barrett_u32(a2, vinv, vq, vmu_b, vsh), vq);
            uint32x4_t f3 = vneg_mod_u32(vmul_barrett_u32(a3, vinv, vq, vmu_b, vsh), vq);
            uint32x2_t f0l = vget_low_u32(f0), f1l = vget_low_u32(f1);
            uint32x2_t f2l = vget_low_u32(f2), f3l = vget_low_u32(f3);
            uint64x2_t * restrict lo0 = Mlo[i + 0], * restrict hi0 = Mhi[i + 0];
            uint64x2_t * restrict lo1 = Mlo[i + 1], * restrict hi1 = Mhi[i + 1];
            uint64x2_t * restrict lo2 = Mlo[i + 2], * restrict hi2 = Mhi[i + 2];
            uint64x2_t * restrict lo3 = Mlo[i + 3], * restrict hi3 = Mhi[i + 3];
            for (int j = k + 1; j < 12; j++) {
                uint32x4_t rkj = rk[j]; uint32x2_t rkjl = vget_low_u32(rkj);
                lo0[j] = vmlal_u32(lo0[j], f0l, rkjl); hi0[j] = vmlal_high_u32(hi0[j], f0, rkj);
                lo1[j] = vmlal_u32(lo1[j], f1l, rkjl); hi1[j] = vmlal_high_u32(hi1[j], f1, rkj);
                lo2[j] = vmlal_u32(lo2[j], f2l, rkjl); hi2[j] = vmlal_high_u32(hi2[j], f2, rkj);
                lo3[j] = vmlal_u32(lo3[j], f3l, rkjl); hi3[j] = vmlal_high_u32(hi3[j], f3, rkj);
            }
        }
        for (; i < 12; i++) {
            uint32x4_t a0 = vbarrett_u64x2_to_u32(Mlo[i][k], Mhi[i][k], ctx);
            uint32x4_t f0 = vneg_mod_u32(vmul_barrett_u32(a0, vinv, vq, vmu_b, vsh), vq);
            uint32x2_t f0l = vget_low_u32(f0);
            uint64x2_t * restrict lo0 = Mlo[i], * restrict hi0 = Mhi[i];
            for (int j = k + 1; j < 12; j++) {
                uint32x4_t rkj = rk[j];
                lo0[j] = vmlal_u32(lo0[j], f0l, vget_low_u32(rkj));
                hi0[j] = vmlal_high_u32(hi0[j], f0, rkj);
            }
        }
    }

    uint32x4_t a = vbarrett_u64x2_to_u32(Mlo[10][10], Mhi[10][10], ctx);
    uint32x4_t b = vbarrett_u64x2_to_u32(Mlo[10][11], Mhi[10][11], ctx);
    uint32x4_t c = vbarrett_u64x2_to_u32(Mlo[11][10], Mhi[11][10], ctx);
    uint32x4_t d = vbarrett_u64x2_to_u32(Mlo[11][11], Mhi[11][11], ctx);
    uint32x4_t d2 = vsub_mod_u32(vmul_barrett_u32(a, d, vq, vmu_b, vsh),
                                 vmul_barrett_u32(b, c, vq, vmu_b, vsh), vq);
    vdet = vmul_barrett_u32(vdet, d2, vq, vmu_b, vsh);
    uint32_t det_arr[4];
    vst1q_u32(det_arr, vdet);
    for (int l = 0; l < 4; l++) {
        if (dead[l] || det_arr[l] == 0) out_det[l] = 0;
        else out_det[l] = (sign[l] < 0) ? (ctx->q - det_arr[l]) : det_arr[l];
    }
}

static void newton_interpolate_deg64_barrett_4x(uint32x4_t c_out[65], const uint32x4_t y_in[65], const FqCtx *ctx) {
    uint32x4_t dd[65];
    uint32x4_t vq = vdupq_n_u32(ctx->q);
    int32x4_t vmu_b = vdupq_n_s32(ctx->mu_barrett);
    int64x2_t vsh = vdupq_n_s64(-ctx->barrett_shift);
    for (int i = 0; i <= 64; i++) dd[i] = y_in[i];
    for (int k = 1; k <= 64; k++) {
        uint32x4_t vinv = vdupq_n_u32(ctx->inv_small[k]);
        for (int i = 64; i >= k; i--)
            dd[i] = vmul_barrett_u32(vsub_mod_u32(dd[i], dd[i - 1], vq), vinv, vq, vmu_b, vsh);
    }
    uint32x4_t vzero = vdupq_n_u32(0);
    for (int i = 0; i <= 64; i++) c_out[i] = vzero;
    c_out[0] = dd[64];
    for (int k = 63; k >= 0; k--) {
        uint32x4_t vkm = vdupq_n_u32((uint32_t)k % ctx->q);
        for (int j = 64 - k; j >= 1; j--)
            c_out[j] = vsub_mod_u32(c_out[j - 1], vmul_barrett_u32(c_out[j], vkm, vq, vmu_b, vsh), vq);
        c_out[0] = vsub_mod_u32(dd[k], vmul_barrett_u32(c_out[0], vkm, vq, vmu_b, vsh), vq);
    }
}

static void poly_sqrmod_deg64_barrett_4x(uint32x4_t cur[64], const uint32x4_t f[64], const FqCtx *ctx) {
    uint32x4_t vq = vdupq_n_u32(ctx->q);
    uint64x2_t tlo[128], thi[128];
    uint64x2_t vzero = vdupq_n_u64(0);
    for (int i = 0; i < 128; i++) { tlo[i] = vzero; thi[i] = vzero; }
    for (int i = 0; i < 64; i++) {
        uint32x4_t ai = cur[i];
        uint32x2_t ail = vget_low_u32(ai);
        tlo[2 * i] = vmlal_u32(tlo[2 * i], ail, ail);
        thi[2 * i] = vmlal_high_u32(thi[2 * i], ai, ai);
        uint32x4_t two_ai = vadd_mod_u32(ai, ai, vq);
        uint32x2_t two_ail = vget_low_u32(two_ai);
        for (int j = i + 1; j < 64; j++) {
            tlo[i + j] = vmlal_u32(tlo[i + j], two_ail, vget_low_u32(cur[j]));
            thi[i + j] = vmlal_high_u32(thi[i + j], two_ai, cur[j]);
        }
        /* Her 12 i-adiminda bir ara indirgeme: 12*(q-1)^2 < 12*2^60 < 2^64 (%100 tasmasiz!) */
        if (i == 11 || i == 23 || i == 35 || i == 47) {
            for (int k = 0; k <= 126; k++) {
                uint32x4_t rv = vbarrett_u64x2_to_u32(tlo[k], thi[k], ctx);
                tlo[k] = vmovl_u32(vget_low_u32(rv));
                thi[k] = vmovl_high_u32(rv);
            }
        }
    }
    for (int k = 0; k <= 126; k++) {
        uint32x4_t rv = vbarrett_u64x2_to_u32(tlo[k], thi[k], ctx);
        tlo[k] = vmovl_u32(vget_low_u32(rv));
        thi[k] = vmovl_high_u32(rv);
    }
    int step = 0;
    for (int top = 126; top >= 64; top--) {
        uint32x4_t lead = vbarrett_u64x2_to_u32(tlo[top], thi[top], ctx);
        uint32x4_t neg_lead = vneg_mod_u32(lead, vq);
        uint32x2_t negl = vget_low_u32(neg_lead);
        int sh = top - 64;
        for (int i = 0; i < 64; i++) {
            tlo[i + sh] = vmlal_u32(tlo[i + sh], negl, vget_low_u32(f[i]));
            thi[i + sh] = vmlal_high_u32(thi[i + sh], neg_lead, f[i]);
        }
        if (++step == 12) {
            for (int k = 0; k < top; k++) {
                uint32x4_t rv = vbarrett_u64x2_to_u32(tlo[k], thi[k], ctx);
                tlo[k] = vmovl_u32(vget_low_u32(rv));
                thi[k] = vmovl_high_u32(rv);
            }
            step = 0;
        }
    }
    for (int i = 0; i < 64; i++) cur[i] = vbarrett_u64x2_to_u32(tlo[i], thi[i], ctx);
}

static void poly_mulx_deg64_barrett_4x(uint32x4_t cur[64], const uint32x4_t f[64], const FqCtx *ctx) {
    uint32x4_t vq = vdupq_n_u32(ctx->q);
    int32x4_t vmu_b = vdupq_n_s32(ctx->mu_barrett);
    int64x2_t vsh = vdupq_n_s64(-ctx->barrett_shift);
    uint32x4_t neg_lead = vneg_mod_u32(cur[63], vq);
    for (int i = 63; i >= 1; i--)
        cur[i] = vadd_mod_u32(cur[i - 1], vmul_barrett_u32(neg_lead, f[i], vq, vmu_b, vsh), vq);
    cur[0] = vmul_barrett_u32(neg_lead, f[0], vq, vmu_b, vsh);
}

static void poly_powmod_x_deg64_barrett_4x(uint32x4_t out[64], uint32_t exp,
                                           const uint32x4_t f[64], const FqCtx *ctx) {
    uint32x4_t vzero = vdupq_n_u32(0);
    int msb = 31;
    while (msb > 0 && ((exp >> msb) & 1u) == 0) msb--;
    uint32_t e = 0;
    int bit = msb;
    while (bit >= 0) {
        uint32_t next_e = (e << 1) | ((exp >> bit) & 1u);
        if (next_e < 64u) { e = next_e; bit--; } else break;
    }
    for (int i = 0; i < 64; i++) out[i] = vzero;
    out[e] = vdupq_n_u32(1);
    for (; bit >= 0; bit--) {
        poly_sqrmod_deg64_barrett_4x(out, f, ctx);
        if ((exp >> bit) & 1u) poly_mulx_deg64_barrett_4x(out, f, ctx);
    }
}

static void solve_syms4_schur_barrett_4x(SolveResult res[4], const FqCtx *ctx, uint32_t delta,
                                         Fq3 B, const Fq3 xr4[4], uint32_t *rng) {
    SymS4System sys[4];
    uint32_t poly_t_sc[4][3][15][5];
    for (int l = 0; l < 4; l++) {
        memset(&res[l], 0, sizeof(SolveResult));
        build_syms4_system(&sys[l], B, xr4[l], delta, ctx);
        pack_hidden_polys(poly_t_sc[l], &sys[l], 1);
    }
    uint32x4_t poly_t4[3][15][5];
    for (int comp = 0; comp < 3; comp++)
        for (int m = 0; m < 15; m++)
            for (int it = 0; it <= MON_UV_TDEG[m]; it++) {
                uint32_t tmp[4] = {
                    poly_t_sc[0][comp][m][it], poly_t_sc[1][comp][m][it],
                    poly_t_sc[2][comp][m][it], poly_t_sc[3][comp][m][it]
                };
                poly_t4[comp][m][it] = vld1q_u32(tmp);
            }

    uint32x4_t f4[3][15];
    uint32x4_t M4[20][20] __attribute__((aligned(16)));
    uint32x4_t S12[12][12] __attribute__((aligned(16)));
    uint32x4_t pdiff4[11][144] __attribute__((aligned(16)));
    uint32x4_t det4[65];
    uint32_t det_tmp[4];
    uint32x4_t *s_cells = &S12[0][0];
    uint32x4_t vq = vdupq_n_u32(ctx->q);
    SchurInvBarrett4x si;

    for (int k = 0; k <= 10; k++) {
        eval_bivar_barrett_4x(f4, poly_t4, (uint32_t)k, ctx);
        assemble_dixon_20x20_barrett_4x(M4, f4, ctx);
        if (k == 0) schur_init_inv_barrett_4x(&si, M4, ctx);
        schur_reduce_20_to_12_barrett_4x(S12, M4, &si, ctx);
        uint32x4_t *dst = pdiff4[10 - k];
        for (int i = 0; i < 144; i++) dst[i] = s_cells[S12_DEG_PERM[i]];
        det_12x12_barrett_4x(det_tmp, S12, ctx);
        det4[k] = vld1q_u32(det_tmp);
    }
    for (int d = 1; d <= 10; d++) {
        int n = S12_DEG_PREFIX[d];
        for (int k = 10; k >= d; k--) {
            uint32x4_t * restrict dst = pdiff4[k];
            const uint32x4_t * restrict prev = pdiff4[k - 1];
            for (int i = 0; i < n; i++) dst[i] = vsub_mod_u32(prev[i], dst[i], vq);
        }
    }
    for (int k = 11; k <= 64; k++) {
        for (int d = 9; d >= 1; d--) {
            int n = S12_DEG_PREFIX[d + 1];
            uint32x4_t * restrict dst = pdiff4[d];
            const uint32x4_t * restrict src = pdiff4[d + 1];
            for (int i = 0; i < n; i++) dst[i] = vadd_mod_u32(dst[i], src[i], vq);
        }
        for (int i = 0; i < 144; i += 4) {
            uint32x4_t v0 = vadd_mod_u32(pdiff4[0][i + 0], pdiff4[1][i + 0], vq);
            uint32x4_t v1 = vadd_mod_u32(pdiff4[0][i + 1], pdiff4[1][i + 1], vq);
            uint32x4_t v2 = vadd_mod_u32(pdiff4[0][i + 2], pdiff4[1][i + 2], vq);
            uint32x4_t v3 = vadd_mod_u32(pdiff4[0][i + 3], pdiff4[1][i + 3], vq);
            pdiff4[0][i + 0] = v0; pdiff4[0][i + 1] = v1;
            pdiff4[0][i + 2] = v2; pdiff4[0][i + 3] = v3;
            s_cells[S12_DEG_PERM[i + 0]] = v0; s_cells[S12_DEG_PERM[i + 1]] = v1;
            s_cells[S12_DEG_PERM[i + 2]] = v2; s_cells[S12_DEG_PERM[i + 3]] = v3;
        }
        det_12x12_barrett_4x(det_tmp, S12, ctx);
        det4[k] = vld1q_u32(det_tmp);
    }

    uint32x4_t poly_c4[65];
    newton_interpolate_deg64_barrett_4x(poly_c4, det4, ctx);
    uint32_t lc_arr[4];
    vst1q_u32(lc_arr, poly_c4[64]);
    int all_ok = (si.valid_mask == 0xF) && lc_arr[0] && lc_arr[1] && lc_arr[2] && lc_arr[3];
    uint32_t t_roots4[4][64];
    int nt4[4] = { 0, 0, 0, 0 }, need_fb[4] = { 0, 0, 0, 0 };

    if (all_ok) {
        int32x4_t vmu_b = vdupq_n_s32(ctx->mu_barrett);
        int64x2_t vsh = vdupq_n_s64(-ctx->barrett_shift);
        int zdead[4] = { 0, 0, 0, 0 };
        uint32_t inv_lc[4];
        batch_inv4_std(inv_lc, lc_arr, zdead, ctx);
        uint32x4_t vinv_lc = vld1q_u32(inv_lc);
        uint32x4_t fm4[64], xq4[64];
        for (int i = 0; i < 64; i++) fm4[i] = vmul_barrett_u32(poly_c4[i], vinv_lc, vq, vmu_b, vsh);
        poly_powmod_x_deg64_barrett_4x(xq4, ctx->q, fm4, ctx);
        xq4[1] = vsub_mod_u32(xq4[1], vdupq_n_u32(1), vq);
        const uint32_t *fm_raw = (const uint32_t *)fm4, *xq_raw = (const uint32_t *)xq4;
        for (int l = 0; l < 4; l++) {
            Poly fp, xqp, g;
            fp.deg = 64; fp.c[64] = 1; xqp.deg = 63;
            for (int i = 0; i < 64; i++) { fp.c[i] = fm_raw[i * 4 + l]; xqp.c[i] = xq_raw[i * 4 + l]; }
            poly_trim(&xqp);
            poly_gcd(&g, &xqp, &fp, ctx);
            if (g.deg > 0) cz_split(&g, t_roots4[l], &nt4[l], rng, ctx);
            res[l].mode_used = 1; res[l].det_deg = 64; res[l].schur_used = 1;
        }
    } else {
        const uint32_t *pc_raw = (const uint32_t *)poly_c4;
        for (int l = 0; l < 4; l++) {
            if (((si.valid_mask >> l) & 1) == 0) { need_fb[l] = 1; continue; }
            Poly P_det; P_det.deg = 64;
            for (int i = 0; i <= 64; i++) P_det.c[i] = pc_raw[i * 4 + l];
            poly_trim(&P_det);
            if (P_det.deg < 0) need_fb[l] = 1;
            else {
                res[l].mode_used = 1; res[l].det_deg = P_det.deg; res[l].schur_used = 1;
                nt4[l] = poly_distinct_roots_fq(&P_det, t_roots4[l], rng, ctx);
            }
        }
    }

    int q_lanes[256]; uint32_t q_tvs[256]; int q_tot = 0;
    for (int l = 0; l < 4; l++) {
        if (need_fb[l]) { solve_syms4_scalar_20x20(&res[l], ctx, delta, B, xr4[l], rng); continue; }
        for (int ri = 0; ri < nt4[l]; ri++) { q_lanes[q_tot] = l; q_tvs[q_tot] = t_roots4[l][ri]; q_tot++; }
    }
    uint32_t f_sc4[4][3][15], S32[20][20], ker[20][20];
    for (int base = 0; base < q_tot; base += 4) {
        int cnt = (q_tot - base >= 4) ? 4 : (q_tot - base);
        for (int s = 0; s < cnt; s++) eval_bivar_at_t(f_sc4[s], poly_t_sc[q_lanes[base + s]], q_tvs[base + s], ctx);
        for (int s = cnt; s < 4; s++) memcpy(f_sc4[s], f_sc4[0], sizeof(f_sc4[0]));
        for (int comp = 0; comp < 3; comp++)
            for (int m = 0; m < 15; m++) {
                uint32_t tmp[4] = { f_sc4[0][comp][m], f_sc4[1][comp][m], f_sc4[2][comp][m], f_sc4[3][comp][m] };
                f4[comp][m] = vld1q_u32(tmp);
            }
        assemble_dixon_20x20_barrett_4x(M4, f4, ctx);
        SchurInvBarrett4x si_k;
        schur_init_inv_barrett_4x(&si_k, M4, ctx);
        schur_reduce_20_to_12_barrett_4x(S12, M4, &si_k, ctx);
        const uint32_t *s_raw = (const uint32_t *)&S12[0][0];
        for (int s = 0; s < cnt; s++) {
            int l = q_lanes[base + s];
            uint32_t tv = q_tvs[base + s];
            int ok = 0;
            if ((si_k.valid_mask >> s) & 1) {
                for (int i = 0; i < 12; i++)
                    for (int j = 0; j < 12; j++) S32[i][j] = s_raw[(i * 12 + j) * 4 + s];
                int nullity = kernel_nxn_u32(12, ker, S32, ctx);
                if (nullity == 1 && ker[0][0] != 0) {
                    uint32_t inv0 = fq_inv_fast(ker[0][0], ctx);
                    uint32_t u_val = fq_mul(ker[0][4], inv0, ctx);
                    uint32_t v_val = fq_mul(ker[0][1], inv0, ctx);
                    uint32_t e1, e2, e3;
                    map_tuv_to_e123(1, tv, u_val, v_val, &e1, &e2, &e3);
                    if (verify_syms4_root(&sys[l], e1, e2, e3, ctx)) {
                        add_unique_root(res[l].roots, &res[l].n_roots, 64, e1, e2, e3);
                        ok = 1;
                    }
                }
            }
            if (!ok) {
                res[l].fiber_fallbacks++;
                solve_bivariate_fiber(&sys[l], f_sc4[s], tv, 1, res[l].roots, &res[l].n_roots, 64, rng, ctx);
            }
        }
    }
    for (int l = 0; l < 4; l++) if (!need_fb[l]) finalize_roots_and_splits(&res[l], rng, ctx);
}

/* ============================================================================
 * 7. MOTOR B (AMIRAL GEMISI): 30-Bit Signed Montgomery NEON4x + 12x12 Pfaffian-Schur
 *    Seiler-style 5-komutluk vqdmulhq_s32 + vhsubq_s32, simetrik [-q/2, q/2],
 *    %100 NEON64 indirgeme (SIFIR bolme, SIFIR u128 ic dongude, SIFIR tasma!)
 * ============================================================================ */

static void eval_bivar_mont_4x(int32x4_t f[3][15], const int32x4_t poly_t4[3][15][5],
                               uint32_t t, const FqCtx *ctx) {
    int32x4_t vq = vdupq_n_s32(ctx->q_s32);
    int32x4_t vqi = vdupq_n_s32(ctx->qinv);
    int32x4_t vqh = vdupq_n_s32(ctx->q_half);
    int32x4_t vnqh = vdupq_n_s32(-ctx->q_half);
    uint32_t t1 = t % ctx->q;
    uint32_t t2 = fq_mul(t1, t1, ctx);
    uint32_t t3 = fq_mul(t2, t1, ctx);
    uint32_t t4 = fq_mul(t3, t1, ctx);
    int32x4_t vt1 = vdupq_n_s32(to_mont_sc(t1, ctx));
    int32x4_t vt2 = vdupq_n_s32(to_mont_sc(t2, ctx));
    int32x4_t vt3 = vdupq_n_s32(to_mont_sc(t3, ctx));
    int32x4_t vt4 = vdupq_n_s32(to_mont_sc(t4, ctx));

    for (int comp = 0; comp < 3; comp++) {
        int32x4_t s = poly_t4[comp][0][0];
        s = vadd_sym_s32(s, vmont_mul_s32_sym(poly_t4[comp][0][1], vt1, vq, vqi, vqh, vnqh), vq, vqh, vnqh);
        s = vadd_sym_s32(s, vmont_mul_s32_sym(poly_t4[comp][0][2], vt2, vq, vqi, vqh, vnqh), vq, vqh, vnqh);
        s = vadd_sym_s32(s, vmont_mul_s32_sym(poly_t4[comp][0][3], vt3, vq, vqi, vqh, vnqh), vq, vqh, vnqh);
        s = vadd_sym_s32(s, vmont_mul_s32_sym(poly_t4[comp][0][4], vt4, vq, vqi, vqh, vnqh), vq, vqh, vnqh);
        f[comp][0] = s;
        for (int m = 1; m <= 2; m++) {
            s = poly_t4[comp][m][0];
            s = vadd_sym_s32(s, vmont_mul_s32_sym(poly_t4[comp][m][1], vt1, vq, vqi, vqh, vnqh), vq, vqh, vnqh);
            s = vadd_sym_s32(s, vmont_mul_s32_sym(poly_t4[comp][m][2], vt2, vq, vqi, vqh, vnqh), vq, vqh, vnqh);
            s = vadd_sym_s32(s, vmont_mul_s32_sym(poly_t4[comp][m][3], vt3, vq, vqi, vqh, vnqh), vq, vqh, vnqh);
            f[comp][m] = s;
        }
        for (int m = 3; m <= 5; m++) {
            s = poly_t4[comp][m][0];
            s = vadd_sym_s32(s, vmont_mul_s32_sym(poly_t4[comp][m][1], vt1, vq, vqi, vqh, vnqh), vq, vqh, vnqh);
            s = vadd_sym_s32(s, vmont_mul_s32_sym(poly_t4[comp][m][2], vt2, vq, vqi, vqh, vnqh), vq, vqh, vnqh);
            f[comp][m] = s;
        }
        for (int m = 6; m <= 9; m++)
            f[comp][m] = vadd_sym_s32(poly_t4[comp][m][0],
                                      vmont_mul_s32_sym(poly_t4[comp][m][1], vt1, vq, vqi, vqh, vnqh),
                                      vq, vqh, vnqh);
        for (int m = 10; m <= 14; m++) f[comp][m] = poly_t4[comp][m][0];
    }
}

static void assemble_dixon_20x20_mont_4x(int32x4_t M4[20][20], const int32x4_t f[3][15], const FqCtx *ctx) {
    int32x4_t vq = vdupq_n_s32(ctx->q_s32);
    int32x4_t vqi = vdupq_n_s32(ctx->qinv);
    int32x4_t vqh = vdupq_n_s32(ctx->q_half);
    int32x4_t vnqh = vdupq_n_s32(-ctx->q_half);

    int32x4_t m2[15][15];
    for (int b = 0; b < 15; b++) {
        int32x4_t f1b = f[1][b], f2b = f[2][b];
        for (int c = b + 1; c < 15; c++) {
            int32x4_t p1 = vmont_mul_s32_raw(f1b, f[2][c], vq, vqi);
            int32x4_t p2 = vmont_mul_s32_raw(f[1][c], f2b, vq, vqi);
            m2[b][c] = vsym_red2_s32(vsubq_s32(p1, p2), vq, vqh, vnqh);
        }
    }
    int32x4_t *acc = &M4[0][0];
    int32x4_t vzero = vdupq_n_s32(0);
    for (int i = 0; i < 400; i++) acc[i] = vzero;
    for (int ti = 0; ti < N_PLUCKER_TRIPLES; ti++) {
        uint8_t a = PLUCKER_TRIPLES[ti].a, b = PLUCKER_TRIPLES[ti].b, c = PLUCKER_TRIPLES[ti].c;
        int32x4_t t0 = vmont_mul_s32_raw(f[0][a], m2[b][c], vq, vqi);
        int32x4_t t1 = vmont_mul_s32_raw(f[0][b], m2[a][c], vq, vqi);
        int32x4_t t2 = vmont_mul_s32_raw(f[0][c], m2[a][b], vq, vqi);
        /* |t0|,|t1|,|t2| < 0.75*q => |t0 - t1| < 1.5*q, indirge sonra +t2 */
        int32x4_t p = vadd_sym_s32(vsym_red2_s32(vsubq_s32(t0, t1), vq, vqh, vnqh),
                                   vsym_red1_s32(t2, vq, vqh, vnqh), vq, vqh, vnqh);
        uint16_t poff = PLUCKER_TRIPLES[ti].poff;
        uint8_t plen = PLUCKER_TRIPLES[ti].plen;
        for (uint8_t k = 0; k < plen; k++) {
            uint16_t idx = PLUCKER_POS[poff + k];
            acc[idx] = vadd_sym_s32(acc[idx], p, vq, vqh, vnqh);
        }
        uint16_t noff = PLUCKER_TRIPLES[ti].noff;
        uint8_t nlen = PLUCKER_TRIPLES[ti].nlen;
        for (uint8_t k = 0; k < nlen; k++) {
            uint16_t idx = PLUCKER_NEG[noff + k];
            acc[idx] = vsub_sym_s32(acc[idx], p, vq, vqh, vnqh);
        }
    }
}

typedef struct {
    int32x4_t ainv01, neg_ainv01;
    int32x4_t cinv01, neg_cinv01;
    int32x4_t Binv[4][4];
    int valid_mask;
} SchurInvMont4x;

static void schur_init_inv_mont_4x(SchurInvMont4x *si, const int32x4_t M4[20][20], const FqCtx *ctx) {
    int32x4_t vq = vdupq_n_s32(ctx->q_s32);
    int32x4_t vqi = vdupq_n_s32(ctx->qinv);
    int32x4_t vqh = vdupq_n_s32(ctx->q_half);
    int32x4_t vnqh = vdupq_n_s32(-ctx->q_half);

    int32x4_t a01 = M4[15][10], c01 = M4[7][12];
    int32x4_t b01 = M4[11][11], b02 = M4[11][16], b03 = M4[11][19];
    int32x4_t b12 = M4[14][16], b13 = M4[14][19], b23 = M4[17][19];

    int32x4_t p0 = vmont_mul_s32_raw(b01, b23, vq, vqi);
    int32x4_t p1 = vmont_mul_s32_raw(b02, b13, vq, vqi);
    int32x4_t p2 = vmont_mul_s32_raw(b03, b12, vq, vqi);
    int32x4_t pf = vadd_sym_s32(vsym_red2_s32(vsubq_s32(p0, p1), vq, vqh, vnqh),
                                vsym_red1_s32(p2, vq, vqh, vnqh), vq, vqh, vnqh);

    int32_t a_arr[4], c_arr[4], pf_arr[4];
    vst1q_s32(a_arr, a01); vst1q_s32(c_arr, c01); vst1q_s32(pf_arr, pf);

    int dead[4];
    si->valid_mask = 0;
    for (int l = 0; l < 4; l++) {
        if (a_arr[l] != 0 && c_arr[l] != 0 && pf_arr[l] != 0) {
            si->valid_mask |= (1 << l); dead[l] = 0;
        } else { dead[l] = 1; }
    }
    /* 12-elemanli Montgomery batch inversion (1 Oklid!) */
    int32_t one_m = ctx->R_mod_q_sym;
    int32_t vals[12], pref[12], invs[12];
    for (int l = 0; l < 4; l++) {
        vals[l]     = dead[l] ? one_m : a_arr[l];
        vals[4 + l] = dead[l] ? one_m : c_arr[l];
        vals[8 + l] = dead[l] ? one_m : pf_arr[l];
    }
    pref[0] = vals[0];
    for (int i = 1; i < 12; i++) pref[i] = mont_mul_sc(pref[i - 1], vals[i], ctx);
    uint32_t inv_std = fq_inv_fast(from_sym_s32(pref[11], ctx), ctx);
    int32_t inv_all = to_sym_s32(fq_mul(inv_std, ctx->R2_mod_q, ctx), ctx);
    for (int i = 11; i >= 1; i--) {
        invs[i] = mont_mul_sc(inv_all, pref[i - 1], ctx);
        inv_all = mont_mul_sc(inv_all, vals[i], ctx);
    }
    invs[0] = inv_all;
    for (int l = 0; l < 4; l++) if (dead[l]) invs[l] = invs[4 + l] = invs[8 + l] = 0;

    si->ainv01 = vld1q_s32(&invs[0]);
    si->cinv01 = vld1q_s32(&invs[4]);
    si->neg_ainv01 = vnegq_s32(si->ainv01); /* Tek komut negasyon! */
    si->neg_cinv01 = vnegq_s32(si->cinv01);
    int32x4_t vpfi = vld1q_s32(&invs[8]);
    int32x4_t vzero = vdupq_n_s32(0);

    int32x4_t s01 = vmont_mul_s32_sym(b23, vpfi, vq, vqi, vqh, vnqh);
    int32x4_t s02 = vmont_mul_s32_sym(b13, vpfi, vq, vqi, vqh, vnqh);
    int32x4_t s03 = vmont_mul_s32_sym(b12, vpfi, vq, vqi, vqh, vnqh);
    int32x4_t s12 = vmont_mul_s32_sym(b03, vpfi, vq, vqi, vqh, vnqh);
    int32x4_t s13 = vmont_mul_s32_sym(b02, vpfi, vq, vqi, vqh, vnqh);
    int32x4_t s23 = vmont_mul_s32_sym(b01, vpfi, vq, vqi, vqh, vnqh);

    si->Binv[0][0] = vzero;           si->Binv[0][1] = vnegq_s32(s01); si->Binv[0][2] = s02;             si->Binv[0][3] = vnegq_s32(s03);
    si->Binv[1][0] = s01;             si->Binv[1][1] = vzero;          si->Binv[1][2] = vnegq_s32(s12);  si->Binv[1][3] = s13;
    si->Binv[2][0] = vnegq_s32(s02);  si->Binv[2][1] = s12;            si->Binv[2][2] = vzero;           si->Binv[2][3] = vnegq_s32(s23);
    si->Binv[3][0] = s03;             si->Binv[3][1] = vnegq_s32(s13); si->Binv[3][2] = s23;             si->Binv[3][3] = vzero;
}

static void schur_reduce_20_to_12_mont_4x(int32x4_t S12[12][12], const int32x4_t M4[20][20],
                                          const SchurInvMont4x *si, const FqCtx *ctx) {
    int32x4_t vq = vdupq_n_s32(ctx->q_s32);
    int32x4_t vqi = vdupq_n_s32(ctx->qinv);
    int32x4_t vqh = vdupq_n_s32(ctx->q_half);
    int32x4_t vnqh = vdupq_n_s32(-ctx->q_half);
    int32x4_t X[8][12];

    for (int j = 0; j < 12; j++) {
        uint8_t cj = SCHUR_C_KP[j];
        X[0][j] = vmont_mul_s32_sym(si->neg_ainv01, M4[18][cj], vq, vqi, vqh, vnqh);
        X[1][j] = vmont_mul_s32_sym(si->ainv01,     M4[15][cj], vq, vqi, vqh, vnqh);
    }

    int32x4_t T1[4][12];
    for (int i = 0; i < 4; i++) {
        uint8_t ri = SCHUR_R_EL[2 + i];
        int32x4_t np0 = vnegq_s32(M4[ri][4]), np1 = vnegq_s32(M4[ri][10]);
        for (int j = 0; j < 12; j++) {
            int32x4_t d = M4[ri][SCHUR_C_KP[j]];
            int64x2_t lo = vshlq_n_s64(vmovl_s32(vget_low_s32(d)), 32);
            int64x2_t hi = vshlq_n_s64(vmovl_high_s32(d), 32);
            lo = vmlal_s32(lo, vget_low_s32(np0), vget_low_s32(X[0][j]));
            hi = vmlal_high_s32(hi, np0, X[0][j]);
            lo = vmlal_s32(lo, vget_low_s32(np1), vget_low_s32(X[1][j]));
            hi = vmlal_high_s32(hi, np1, X[1][j]);
            T1[i][j] = vmont_red_s64x2_sym(lo, hi, vq, vqi, vqh, vnqh);
        }
    }
    for (int i = 0; i < 4; i++) {
        int k0 = (i == 0) ? 1 : 0, k1 = (i <= 1) ? 2 : 1, k2 = (i <= 2) ? 3 : 2;
        int32x4_t b0 = si->Binv[i][k0], b1 = si->Binv[i][k1], b2 = si->Binv[i][k2];
        for (int j = 0; j < 12; j++) {
            int64x2_t lo = vmull_s32(vget_low_s32(b0), vget_low_s32(T1[k0][j]));
            int64x2_t hi = vmull_high_s32(b0, T1[k0][j]);
            lo = vmlal_s32(lo, vget_low_s32(b1), vget_low_s32(T1[k1][j]));
            hi = vmlal_high_s32(hi, b1, T1[k1][j]);
            lo = vmlal_s32(lo, vget_low_s32(b2), vget_low_s32(T1[k2][j]));
            hi = vmlal_high_s32(hi, b2, T1[k2][j]);
            X[2 + i][j] = vmont_red_s64x2_sym(lo, hi, vq, vqi, vqh, vnqh);
        }
    }

    int32x4_t T2[2][12];
    for (int i = 0; i < 2; i++) {
        uint8_t ri = SCHUR_R_EL[6 + i];
        int32x4_t nd[6];
        for (int k = 0; k < 6; k++) nd[k] = vnegq_s32(M4[ri][SCHUR_C_EL[k]]);
        for (int j = 0; j < 12; j++) {
            int32x4_t d = M4[ri][SCHUR_C_KP[j]];
            int64x2_t lo = vshlq_n_s64(vmovl_s32(vget_low_s32(d)), 32);
            int64x2_t hi = vshlq_n_s64(vmovl_high_s32(d), 32);
            for (int k = 0; k < 6; k++) {
                lo = vmlal_s32(lo, vget_low_s32(nd[k]), vget_low_s32(X[k][j]));
                hi = vmlal_high_s32(hi, nd[k], X[k][j]);
            }
            T2[i][j] = vmont_red_s64x2_sym(lo, hi, vq, vqi, vqh, vnqh);
        }
    }
    for (int j = 0; j < 12; j++) {
        X[6][j] = vmont_mul_s32_sym(si->neg_cinv01, T2[1][j], vq, vqi, vqh, vnqh);
        X[7][j] = vmont_mul_s32_sym(si->cinv01,     T2[0][j], vq, vqi, vqh, vnqh);
    }

    for (int i = 0; i < 12; i++) {
        uint8_t ri = SCHUR_R_KP[i];
        int32x4_t nd[8];
        for (int k = 0; k < 8; k++) nd[k] = vnegq_s32(M4[ri][SCHUR_C_EL[k]]);
        for (int j = 0; j < 12; j++) {
            int32x4_t d = M4[ri][SCHUR_C_KP[j]];
            int64x2_t lo = vshlq_n_s64(vmovl_s32(vget_low_s32(d)), 32);
            int64x2_t hi = vshlq_n_s64(vmovl_high_s32(d), 32);
            for (int k = 0; k < 8; k++) {
                lo = vmlal_s32(lo, vget_low_s32(nd[k]), vget_low_s32(X[k][j]));
                hi = vmlal_high_s32(hi, nd[k], X[k][j]);
            }
            S12[i][j] = vmont_red_s64x2_sym(lo, hi, vq, vqi, vqh, vnqh);
        }
    }
}

/* 12x12 Signed Montgomery NEON4x determinant (SIFIR ara indirgeme, %100 NEON64 indirgeme, k=0 fuzyonu!) */
static void det_12x12_mont_4x(int32_t out_det_m[4], const int32x4_t S_in[12][12], const FqCtx *ctx) {
    int32x4_t vq = vdupq_n_s32(ctx->q_s32);
    int32x4_t vqi = vdupq_n_s32(ctx->qinv);
    int32x4_t vqh = vdupq_n_s32(ctx->q_half);
    int32x4_t vnqh = vdupq_n_s32(-ctx->q_half);

    int64x2_t Mlo[12][12] __attribute__((aligned(16)));
    int64x2_t Mhi[12][12] __attribute__((aligned(16)));
    int32x4_t vdet = vdupq_n_s32(ctx->R_mod_q_sym);
    int sign[4] = { 1, 1, 1, 1 };
    int dead[4] = { 0, 0, 0, 0 };
    int start_k = 0;

    /* k=0 hizli yol: 4 seritte de S_in[0][0] != 0 */
    int32x4_t v00 = S_in[0][0];
    uint32x4_t nz_mask = vtstq_s32(v00, v00);
    if (__builtin_expect(vminvq_u32(nz_mask) != 0, 1)) {
        int32_t piv_arr[4], inv_arr[4];
        vst1q_s32(piv_arr, v00);
        batch_inv4_mont(inv_arr, piv_arr, dead, ctx);
        int32x4_t vinv = vld1q_s32(inv_arr);
        vdet = v00;
        int32x4_t rk[12];
        for (int j = 1; j < 12; j++) rk[j] = S_in[0][j];
        for (int i = 1; i + 3 < 12; i += 4) {
            int32x4_t f0 = vnegq_s32(vmont_mul_s32_sym(S_in[i + 0][0], vinv, vq, vqi, vqh, vnqh));
            int32x4_t f1 = vnegq_s32(vmont_mul_s32_sym(S_in[i + 1][0], vinv, vq, vqi, vqh, vnqh));
            int32x4_t f2 = vnegq_s32(vmont_mul_s32_sym(S_in[i + 2][0], vinv, vq, vqi, vqh, vnqh));
            int32x4_t f3 = vnegq_s32(vmont_mul_s32_sym(S_in[i + 3][0], vinv, vq, vqi, vqh, vnqh));
            int32x2_t f0l = vget_low_s32(f0), f1l = vget_low_s32(f1);
            int32x2_t f2l = vget_low_s32(f2), f3l = vget_low_s32(f3);
            for (int j = 1; j < 12; j++) {
                int32x4_t rkj = rk[j]; int32x2_t rkjl = vget_low_s32(rkj);
                Mlo[i + 0][j] = vmlal_s32(vshlq_n_s64(vmovl_s32(vget_low_s32(S_in[i + 0][j])), 32), f0l, rkjl);
                Mhi[i + 0][j] = vmlal_high_s32(vshlq_n_s64(vmovl_high_s32(S_in[i + 0][j]), 32), f0, rkj);
                Mlo[i + 1][j] = vmlal_s32(vshlq_n_s64(vmovl_s32(vget_low_s32(S_in[i + 1][j])), 32), f1l, rkjl);
                Mhi[i + 1][j] = vmlal_high_s32(vshlq_n_s64(vmovl_high_s32(S_in[i + 1][j]), 32), f1, rkj);
                Mlo[i + 2][j] = vmlal_s32(vshlq_n_s64(vmovl_s32(vget_low_s32(S_in[i + 2][j])), 32), f2l, rkjl);
                Mhi[i + 2][j] = vmlal_high_s32(vshlq_n_s64(vmovl_high_s32(S_in[i + 2][j]), 32), f2, rkj);
                Mlo[i + 3][j] = vmlal_s32(vshlq_n_s64(vmovl_s32(vget_low_s32(S_in[i + 3][j])), 32), f3l, rkjl);
                Mhi[i + 3][j] = vmlal_high_s32(vshlq_n_s64(vmovl_high_s32(S_in[i + 3][j]), 32), f3, rkj);
            }
        }
        for (int i = 9; i < 12; i++) {
            int32x4_t f0 = vnegq_s32(vmont_mul_s32_sym(S_in[i][0], vinv, vq, vqi, vqh, vnqh));
            int32x2_t f0l = vget_low_s32(f0);
            for (int j = 1; j < 12; j++) {
                Mlo[i][j] = vmlal_s32(vshlq_n_s64(vmovl_s32(vget_low_s32(S_in[i][j])), 32), f0l, vget_low_s32(rk[j]));
                Mhi[i][j] = vmlal_high_s32(vshlq_n_s64(vmovl_high_s32(S_in[i][j]), 32), f0, rk[j]);
            }
        }
        start_k = 1;
    } else {
        for (int i = 0; i < 12; i++)
            for (int j = 0; j < 12; j++) {
                Mlo[i][j] = vshlq_n_s64(vmovl_s32(vget_low_s32(S_in[i][j])), 32);
                Mhi[i][j] = vshlq_n_s64(vmovl_high_s32(S_in[i][j]), 32);
            }
    }

    for (int k = start_k; k < 10; k++) {
        int32x4_t vpiv = (k == 0) ? S_in[0][0] : vmont_red_s64x2_sym(Mlo[k][k], Mhi[k][k], vq, vqi, vqh, vnqh);
        int32_t piv_arr[4];
        vst1q_s32(piv_arr, vpiv);
        if (__builtin_expect(vminvq_u32(vtstq_s32(vpiv, vpiv)) == 0, 0)) {
            int64_t *lo_raw = (int64_t *)&Mlo[0][0];
            int64_t *hi_raw = (int64_t *)&Mhi[0][0];
            for (int lane = 0; lane < 4; lane++) {
                if (dead[lane] || piv_arr[lane] != 0) continue;
                int64_t *arr = (lane < 2) ? lo_raw : hi_raw;
                int sub = lane & 1;
                int found = -1;
                int32_t found_val = 0;
                for (int i = k + 1; i < 12; i++) {
                    int64_t x = arr[(i * 12 + k) * 2 + sub];
                    int32_t t = (int32_t)((uint32_t)x * (uint32_t)ctx->qinv);
                    int32_t v = (int32_t)((x - (int64_t)t * (int64_t)ctx->q_s32) >> 32);
                    if (v > ctx->q_half) v -= ctx->q_s32;
                    else if (v < -ctx->q_half) v += ctx->q_s32;
                    if (v > ctx->q_half) v -= ctx->q_s32;
                    else if (v < -ctx->q_half) v += ctx->q_s32;
                    if (v != 0) { found = i; found_val = v; break; }
                }
                if (found < 0) { dead[lane] = 1; piv_arr[lane] = ctx->R_mod_q_sym; }
                else {
                    sign[lane] = -sign[lane];
                    for (int j = k; j < 12; j++) {
                        int idx1 = (k * 12 + j) * 2 + sub;
                        int idx2 = (found * 12 + j) * 2 + sub;
                        int64_t tmp = arr[idx1]; arr[idx1] = arr[idx2]; arr[idx2] = tmp;
                    }
                    piv_arr[lane] = found_val;
                }
            }
            vpiv = vld1q_s32(piv_arr);
            if (dead[0] && dead[1] && dead[2] && dead[3]) {
                out_det_m[0] = out_det_m[1] = out_det_m[2] = out_det_m[3] = 0;
                return;
            }
        }
        int32_t inv_arr[4];
        batch_inv4_mont(inv_arr, piv_arr, dead, ctx);
        int32x4_t vinv = vld1q_s32(inv_arr);
        vdet = vmont_mul_s32_sym(vdet, vpiv, vq, vqi, vqh, vnqh);

        int32x4_t rk[12];
        if (k <= 4) {
            for (int j = k + 1; j < 12; j++) rk[j] = vmont_red_s64x2_sym1(Mlo[k][j], Mhi[k][j], vq, vqi, vqh, vnqh);
        } else {
            for (int j = k + 1; j < 12; j++) rk[j] = vmont_red_s64x2_sym(Mlo[k][j], Mhi[k][j], vq, vqi, vqh, vnqh);
        }

        int i = k + 1;
        for (; i + 3 < 12; i += 4) {
            int32x4_t a0 = vmont_red_s64x2_sym(Mlo[i + 0][k], Mhi[i + 0][k], vq, vqi, vqh, vnqh);
            int32x4_t a1 = vmont_red_s64x2_sym(Mlo[i + 1][k], Mhi[i + 1][k], vq, vqi, vqh, vnqh);
            int32x4_t a2 = vmont_red_s64x2_sym(Mlo[i + 2][k], Mhi[i + 2][k], vq, vqi, vqh, vnqh);
            int32x4_t a3 = vmont_red_s64x2_sym(Mlo[i + 3][k], Mhi[i + 3][k], vq, vqi, vqh, vnqh);
            int32x4_t f0 = vnegq_s32(vmont_mul_s32_sym(a0, vinv, vq, vqi, vqh, vnqh));
            int32x4_t f1 = vnegq_s32(vmont_mul_s32_sym(a1, vinv, vq, vqi, vqh, vnqh));
            int32x4_t f2 = vnegq_s32(vmont_mul_s32_sym(a2, vinv, vq, vqi, vqh, vnqh));
            int32x4_t f3 = vnegq_s32(vmont_mul_s32_sym(a3, vinv, vq, vqi, vqh, vnqh));
            int32x2_t f0l = vget_low_s32(f0), f1l = vget_low_s32(f1);
            int32x2_t f2l = vget_low_s32(f2), f3l = vget_low_s32(f3);
            int64x2_t * restrict lo0 = Mlo[i + 0], * restrict hi0 = Mhi[i + 0];
            int64x2_t * restrict lo1 = Mlo[i + 1], * restrict hi1 = Mhi[i + 1];
            int64x2_t * restrict lo2 = Mlo[i + 2], * restrict hi2 = Mhi[i + 2];
            int64x2_t * restrict lo3 = Mlo[i + 3], * restrict hi3 = Mhi[i + 3];
            for (int j = k + 1; j < 12; j++) {
                int32x4_t rkj = rk[j]; int32x2_t rkjl = vget_low_s32(rkj);
                lo0[j] = vmlal_s32(lo0[j], f0l, rkjl); hi0[j] = vmlal_high_s32(hi0[j], f0, rkj);
                lo1[j] = vmlal_s32(lo1[j], f1l, rkjl); hi1[j] = vmlal_high_s32(hi1[j], f1, rkj);
                lo2[j] = vmlal_s32(lo2[j], f2l, rkjl); hi2[j] = vmlal_high_s32(hi2[j], f2, rkj);
                lo3[j] = vmlal_s32(lo3[j], f3l, rkjl); hi3[j] = vmlal_high_s32(hi3[j], f3, rkj);
            }
        }
        for (; i < 12; i++) {
            int32x4_t a0 = vmont_red_s64x2_sym(Mlo[i][k], Mhi[i][k], vq, vqi, vqh, vnqh);
            int32x4_t f0 = vnegq_s32(vmont_mul_s32_sym(a0, vinv, vq, vqi, vqh, vnqh));
            int32x2_t f0l = vget_low_s32(f0);
            int64x2_t * restrict lo0 = Mlo[i], * restrict hi0 = Mhi[i];
            for (int j = k + 1; j < 12; j++) {
                int32x4_t rkj = rk[j];
                lo0[j] = vmlal_s32(lo0[j], f0l, vget_low_s32(rkj));
                hi0[j] = vmlal_high_s32(hi0[j], f0, rkj);
            }
        }
    }

    int32x4_t a = vmont_red_s64x2_sym(Mlo[10][10], Mhi[10][10], vq, vqi, vqh, vnqh);
    int32x4_t b = vmont_red_s64x2_sym(Mlo[10][11], Mhi[10][11], vq, vqi, vqh, vnqh);
    int32x4_t c = vmont_red_s64x2_sym(Mlo[11][10], Mhi[11][10], vq, vqi, vqh, vnqh);
    int32x4_t d = vmont_red_s64x2_sym(Mlo[11][11], Mhi[11][11], vq, vqi, vqh, vnqh);
    int32x4_t d2 = vsym_red2_s32(vsubq_s32(vmont_mul_s32_raw(a, d, vq, vqi),
                                           vmont_mul_s32_raw(b, c, vq, vqi)), vq, vqh, vnqh);
    vdet = vmont_mul_s32_sym(vdet, d2, vq, vqi, vqh, vnqh);
    int32_t det_arr[4];
    vst1q_s32(det_arr, vdet);
    for (int l = 0; l < 4; l++) {
        if (dead[l] || det_arr[l] == 0) out_det_m[l] = 0;
        else out_det_m[l] = (sign[l] < 0) ? -det_arr[l] : det_arr[l];
    }
}

static void newton_interpolate_deg64_mont_4x(int32x4_t c_out[65], const int32x4_t y_in[65], const FqCtx *ctx) {
    int32x4_t dd[65];
    int32x4_t vq = vdupq_n_s32(ctx->q_s32);
    int32x4_t vqi = vdupq_n_s32(ctx->qinv);
    int32x4_t vqh = vdupq_n_s32(ctx->q_half);
    int32x4_t vnqh = vdupq_n_s32(-ctx->q_half);
    for (int i = 0; i <= 64; i++) dd[i] = y_in[i];
    for (int k = 1; k <= 64; k++) {
        int32x4_t vinv = vdupq_n_s32(ctx->inv_small_m[k]);
        for (int i = 64; i >= k; i--)
            dd[i] = vmont_mul_s32_sym(vsub_sym_s32(dd[i], dd[i - 1], vq, vqh, vnqh), vinv, vq, vqi, vqh, vnqh);
    }
    int32x4_t vzero = vdupq_n_s32(0);
    for (int i = 0; i <= 64; i++) c_out[i] = vzero;
    c_out[0] = dd[64];
    for (int k = 63; k >= 0; k--) {
        int32x4_t vkm = vdupq_n_s32(ctx->small_m[k]);
        for (int j = 64 - k; j >= 1; j--)
            c_out[j] = vsub_sym_s32(c_out[j - 1], vmont_mul_s32_sym(c_out[j], vkm, vq, vqi, vqh, vnqh), vq, vqh, vnqh);
        c_out[0] = vsub_sym_s32(dd[k], vmont_mul_s32_sym(c_out[0], vkm, vq, vqi, vqh, vnqh), vq, vqh, vnqh);
    }
}

/* %100 NEON Signed Montgomery deg-64 kareleme (2 grup x <=17 terim + 12-adimli indirgeme, SIFIR u128!) */
static void poly_sqrmod_deg64_mont_4x(int32x4_t cur[64], const int32x4_t f[64], const FqCtx *ctx) {
    int32x4_t vq = vdupq_n_s32(ctx->q_s32);
    int32x4_t vqi = vdupq_n_s32(ctx->qinv);
    int32x4_t vqh = vdupq_n_s32(ctx->q_half);
    int32x4_t vnqh = vdupq_n_s32(-ctx->q_half);
    int64x2_t tlo[128], thi[128];
    int64x2_t vzero64 = vdupq_n_s64(0);
    int32x4_t part1[128];

    /* Grup 1: i = 0..15 (her katsayida <= 16 carpim => <= 16*(q/2)^2 < 4*2^60, |x-tq| < 6*2^60 < 2^63!) */
    for (int k = 0; k < 128; k++) { tlo[k] = vzero64; thi[k] = vzero64; }
    for (int i = 0; i < 16; i++) {
        int32x4_t ai = cur[i]; int32x2_t ail = vget_low_s32(ai);
        tlo[2 * i] = vmlal_s32(tlo[2 * i], ail, ail);
        thi[2 * i] = vmlal_high_s32(thi[2 * i], ai, ai);
        int32x4_t two_ai = vadd_sym_s32(ai, ai, vq, vqh, vnqh);
        int32x2_t two_ail = vget_low_s32(two_ai);
        for (int j = i + 1; j < 64; j++) {
            tlo[i + j] = vmlal_s32(tlo[i + j], two_ail, vget_low_s32(cur[j]));
            thi[i + j] = vmlal_high_s32(thi[i + j], two_ai, cur[j]);
        }
    }
    for (int k = 0; k <= 126; k++) part1[k] = vmont_red_s64x2_sym(tlo[k], thi[k], vq, vqi, vqh, vnqh);

    /* Grup 2: i = 16..63 (her katsayida <= 17 carpim => |x-tq| < 25*2^58 < 2^63!) */
    for (int k = 0; k < 128; k++) { tlo[k] = vzero64; thi[k] = vzero64; }
    for (int i = 16; i < 64; i++) {
        int32x4_t ai = cur[i]; int32x2_t ail = vget_low_s32(ai);
        tlo[2 * i] = vmlal_s32(tlo[2 * i], ail, ail);
        thi[2 * i] = vmlal_high_s32(thi[2 * i], ai, ai);
        int32x4_t two_ai = vadd_sym_s32(ai, ai, vq, vqh, vnqh);
        int32x2_t two_ail = vget_low_s32(two_ai);
        for (int j = i + 1; j < 64; j++) {
            tlo[i + j] = vmlal_s32(tlo[i + j], two_ail, vget_low_s32(cur[j]));
            thi[i + j] = vmlal_high_s32(thi[i + j], two_ai, cur[j]);
        }
    }
    for (int k = 0; k <= 126; k++) {
        int32x4_t s = vadd_sym_s32(part1[k], vmont_red_s64x2_sym(tlo[k], thi[k], vq, vqi, vqh, vnqh), vq, vqh, vnqh);
        tlo[k] = vshlq_n_s64(vmovl_s32(vget_low_s32(s)), 32);
        thi[k] = vshlq_n_s64(vmovl_high_s32(s), 32);
    }

    int step = 0;
    for (int top = 126; top >= 64; top--) {
        int32x4_t lead = vmont_red_s64x2_sym(tlo[top], thi[top], vq, vqi, vqh, vnqh);
        int32x4_t neg_lead = vnegq_s32(lead);
        int32x2_t negl = vget_low_s32(neg_lead);
        int sh = top - 64;
        for (int i = 0; i < 64; i += 4) {
            tlo[i + sh + 0] = vmlal_s32(tlo[i + sh + 0], negl, vget_low_s32(f[i + 0]));
            thi[i + sh + 0] = vmlal_high_s32(thi[i + sh + 0], neg_lead, f[i + 0]);
            tlo[i + sh + 1] = vmlal_s32(tlo[i + sh + 1], negl, vget_low_s32(f[i + 1]));
            thi[i + sh + 1] = vmlal_high_s32(thi[i + sh + 1], neg_lead, f[i + 1]);
            tlo[i + sh + 2] = vmlal_s32(tlo[i + sh + 2], negl, vget_low_s32(f[i + 2]));
            thi[i + sh + 2] = vmlal_high_s32(thi[i + sh + 2], neg_lead, f[i + 2]);
            tlo[i + sh + 3] = vmlal_s32(tlo[i + sh + 3], negl, vget_low_s32(f[i + 3]));
            thi[i + sh + 3] = vmlal_high_s32(thi[i + sh + 3], neg_lead, f[i + 3]);
        }
        if (++step == 14) {
            for (int k = 0; k < top; k++) {
                int32x4_t rv = vmont_red_s64x2_sym(tlo[k], thi[k], vq, vqi, vqh, vnqh);
                tlo[k] = vshlq_n_s64(vmovl_s32(vget_low_s32(rv)), 32);
                thi[k] = vshlq_n_s64(vmovl_high_s32(rv), 32);
            }
            step = 0;
        }
    }
    for (int i = 0; i < 64; i++) cur[i] = vmont_red_s64x2_sym(tlo[i], thi[i], vq, vqi, vqh, vnqh);
}

static void poly_mulx_deg64_mont_4x(int32x4_t cur[64], const int32x4_t f[64], const FqCtx *ctx) {
    int32x4_t vq = vdupq_n_s32(ctx->q_s32);
    int32x4_t vqi = vdupq_n_s32(ctx->qinv);
    int32x4_t vqh = vdupq_n_s32(ctx->q_half);
    int32x4_t vnqh = vdupq_n_s32(-ctx->q_half);
    int32x4_t neg_lead = vnegq_s32(cur[63]);
    for (int i = 63; i >= 1; i--)
        cur[i] = vadd_sym_s32(cur[i - 1], vmont_mul_s32_sym(neg_lead, f[i], vq, vqi, vqh, vnqh), vq, vqh, vnqh);
    cur[0] = vmont_mul_s32_sym(neg_lead, f[0], vq, vqi, vqh, vnqh);
}

static void poly_powmod_x_deg64_mont_4x(int32x4_t out[64], uint32_t exp,
                                        const int32x4_t f[64], const FqCtx *ctx) {
    int32x4_t vzero = vdupq_n_s32(0);
    int msb = 31;
    while (msb > 0 && ((exp >> msb) & 1u) == 0) msb--;
    uint32_t e = 0;
    int bit = msb;
    while (bit >= 0) {
        uint32_t next_e = (e << 1) | ((exp >> bit) & 1u);
        if (next_e < 64u) { e = next_e; bit--; } else break;
    }
    for (int i = 0; i < 64; i++) out[i] = vzero;
    out[e] = vdupq_n_s32(ctx->R_mod_q_sym);
    for (; bit >= 0; bit--) {
        poly_sqrmod_deg64_mont_4x(out, f, ctx);
        if ((exp >> bit) & 1u) poly_mulx_deg64_mont_4x(out, f, ctx);
    }
}

static void solve_syms4_schur_mont_4x(SolveResult res[4], const FqCtx *ctx, uint32_t delta,
                                      Fq3 B, const Fq3 xr4[4], uint32_t *rng) {
    SymS4System sys[4];
    uint32_t poly_t_sc[4][3][15][5];
    for (int l = 0; l < 4; l++) {
        memset(&res[l], 0, sizeof(SolveResult));
        build_syms4_system(&sys[l], B, xr4[l], delta, ctx);
        pack_hidden_polys(poly_t_sc[l], &sys[l], 1);
    }
    int32x4_t vq = vdupq_n_s32(ctx->q_s32);
    int32x4_t vqi = vdupq_n_s32(ctx->qinv);
    int32x4_t vqh = vdupq_n_s32(ctx->q_half);
    int32x4_t vnqh = vdupq_n_s32(-ctx->q_half);
    int32x4_t vR2 = vdupq_n_s32(ctx->R2_mod_q_sym);
    int32x4_t v1 = vdupq_n_s32(1);

    /* Polinom katsayilarini tek seferde Signed Montgomery alanina cevir! */
    int32x4_t poly_t4[3][15][5];
    for (int comp = 0; comp < 3; comp++)
        for (int m = 0; m < 15; m++)
            for (int it = 0; it <= MON_UV_TDEG[m]; it++) {
                int32_t tmp[4] = {
                    to_sym_s32(poly_t_sc[0][comp][m][it], ctx), to_sym_s32(poly_t_sc[1][comp][m][it], ctx),
                    to_sym_s32(poly_t_sc[2][comp][m][it], ctx), to_sym_s32(poly_t_sc[3][comp][m][it], ctx)
                };
                poly_t4[comp][m][it] = vmont_mul_s32_sym(vld1q_s32(tmp), vR2, vq, vqi, vqh, vnqh);
            }

    int32x4_t f4[3][15];
    int32x4_t M4[20][20] __attribute__((aligned(16)));
    int32x4_t S12[12][12] __attribute__((aligned(16)));
    int32x4_t pdiff4[11][144] __attribute__((aligned(16)));
    int32x4_t det4[65];
    int32_t det_tmp[4];
    int32x4_t *s_cells = &S12[0][0];
    SchurInvMont4x si;

    for (int k = 0; k <= 10; k++) {
        eval_bivar_mont_4x(f4, poly_t4, (uint32_t)k, ctx);
        assemble_dixon_20x20_mont_4x(M4, f4, ctx);
        if (k == 0) schur_init_inv_mont_4x(&si, M4, ctx);
        schur_reduce_20_to_12_mont_4x(S12, M4, &si, ctx);
        int32x4_t *dst = pdiff4[10 - k];
        for (int i = 0; i < 144; i++) dst[i] = s_cells[S12_DEG_PERM[i]];
        det_12x12_mont_4x(det_tmp, S12, ctx);
        det4[k] = vld1q_s32(det_tmp);
    }
    for (int d = 1; d <= 10; d++) {
        int n = S12_DEG_PREFIX[d];
        for (int k = 10; k >= d; k--) {
            int32x4_t * restrict dst = pdiff4[k];
            const int32x4_t * restrict prev = pdiff4[k - 1];
            for (int i = 0; i < n; i++) dst[i] = vsub_sym_s32(prev[i], dst[i], vq, vqh, vnqh);
        }
    }
    for (int k = 11; k <= 64; k++) {
        for (int d = 9; d >= 1; d--) {
            int n = S12_DEG_PREFIX[d + 1];
            int32x4_t * restrict dst = pdiff4[d];
            const int32x4_t * restrict src = pdiff4[d + 1];
            for (int i = 0; i < n; i++) dst[i] = vadd_sym_s32(dst[i], src[i], vq, vqh, vnqh);
        }
        for (int i = 0; i < 144; i += 4) {
            int32x4_t v0 = vadd_sym_s32(pdiff4[0][i + 0], pdiff4[1][i + 0], vq, vqh, vnqh);
            int32x4_t v1 = vadd_sym_s32(pdiff4[0][i + 1], pdiff4[1][i + 1], vq, vqh, vnqh);
            int32x4_t v2 = vadd_sym_s32(pdiff4[0][i + 2], pdiff4[1][i + 2], vq, vqh, vnqh);
            int32x4_t v3 = vadd_sym_s32(pdiff4[0][i + 3], pdiff4[1][i + 3], vq, vqh, vnqh);
            pdiff4[0][i + 0] = v0; pdiff4[0][i + 1] = v1;
            pdiff4[0][i + 2] = v2; pdiff4[0][i + 3] = v3;
            s_cells[S12_DEG_PERM[i + 0]] = v0; s_cells[S12_DEG_PERM[i + 1]] = v1;
            s_cells[S12_DEG_PERM[i + 2]] = v2; s_cells[S12_DEG_PERM[i + 3]] = v3;
        }
        det_12x12_mont_4x(det_tmp, S12, ctx);
        det4[k] = vld1q_s32(det_tmp);
    }

    int32x4_t poly_c4[65];
    newton_interpolate_deg64_mont_4x(poly_c4, det4, ctx);
    int32_t lc_arr[4];
    vst1q_s32(lc_arr, poly_c4[64]);
    int all_ok = (si.valid_mask == 0xF) && lc_arr[0] && lc_arr[1] && lc_arr[2] && lc_arr[3];
    uint32_t t_roots4[4][64];
    int nt4[4] = { 0, 0, 0, 0 }, need_fb[4] = { 0, 0, 0, 0 };

    if (all_ok) {
        int zdead[4] = { 0, 0, 0, 0 };
        int32_t inv_lc[4];
        batch_inv4_mont(inv_lc, lc_arr, zdead, ctx);
        int32x4_t vinv_lc = vld1q_s32(inv_lc);
        int32x4_t fm4[64], xq4[64];
        for (int i = 0; i < 64; i++) fm4[i] = vmont_mul_s32_sym(poly_c4[i], vinv_lc, vq, vqi, vqh, vnqh);
        poly_powmod_x_deg64_mont_4x(xq4, ctx->q, fm4, ctx);
        xq4[1] = vsub_sym_s32(xq4[1], vdupq_n_s32(ctx->R_mod_q_sym), vq, vqh, vnqh);
        /* Standart alana donustur (mont_mul(..., 1)) */
        int32x4_t fm_std[64], xq_std[64];
        for (int i = 0; i < 64; i++) {
            fm_std[i] = vmont_mul_s32_sym(fm4[i], v1, vq, vqi, vqh, vnqh);
            xq_std[i] = vmont_mul_s32_sym(xq4[i], v1, vq, vqi, vqh, vnqh);
        }
        const int32_t *fm_raw = (const int32_t *)fm_std, *xq_raw = (const int32_t *)xq_std;
        for (int l = 0; l < 4; l++) {
            Poly fp, xqp, g;
            fp.deg = 64; fp.c[64] = 1; xqp.deg = 63;
            for (int i = 0; i < 64; i++) {
                fp.c[i] = from_sym_s32(fm_raw[i * 4 + l], ctx);
                xqp.c[i] = from_sym_s32(xq_raw[i * 4 + l], ctx);
            }
            poly_trim(&xqp);
            poly_gcd(&g, &xqp, &fp, ctx);
            if (g.deg > 0) cz_split(&g, t_roots4[l], &nt4[l], rng, ctx);
            res[l].mode_used = 1; res[l].det_deg = 64; res[l].schur_used = 1;
        }
    } else {
        for (int i = 0; i <= 64; i++) poly_c4[i] = vmont_mul_s32_sym(poly_c4[i], v1, vq, vqi, vqh, vnqh);
        const int32_t *pc_raw = (const int32_t *)poly_c4;
        for (int l = 0; l < 4; l++) {
            if (((si.valid_mask >> l) & 1) == 0) { need_fb[l] = 1; continue; }
            Poly P_det; P_det.deg = 64;
            for (int i = 0; i <= 64; i++) P_det.c[i] = from_sym_s32(pc_raw[i * 4 + l], ctx);
            poly_trim(&P_det);
            if (P_det.deg < 0) need_fb[l] = 1;
            else {
                res[l].mode_used = 1; res[l].det_deg = P_det.deg; res[l].schur_used = 1;
                nt4[l] = poly_distinct_roots_fq(&P_det, t_roots4[l], rng, ctx);
            }
        }
    }

    /* Cekirdek kurtarma: 12x12 Montgomery Schur cekirdegi! */
    int q_lanes[256]; uint32_t q_tvs[256]; int q_tot = 0;
    for (int l = 0; l < 4; l++) {
        if (need_fb[l]) { solve_syms4_scalar_20x20(&res[l], ctx, delta, B, xr4[l], rng); continue; }
        for (int ri = 0; ri < nt4[l]; ri++) { q_lanes[q_tot] = l; q_tvs[q_tot] = t_roots4[l][ri]; q_tot++; }
    }
    uint32_t f_sc4[4][3][15], S32[20][20], ker[20][20];
    for (int base = 0; base < q_tot; base += 4) {
        int cnt = (q_tot - base >= 4) ? 4 : (q_tot - base);
        for (int s = 0; s < cnt; s++) eval_bivar_at_t(f_sc4[s], poly_t_sc[q_lanes[base + s]], q_tvs[base + s], ctx);
        for (int s = cnt; s < 4; s++) memcpy(f_sc4[s], f_sc4[0], sizeof(f_sc4[0]));
        for (int comp = 0; comp < 3; comp++)
            for (int m = 0; m < 15; m++) {
                int32_t tmp[4] = {
                    to_sym_s32(f_sc4[0][comp][m], ctx), to_sym_s32(f_sc4[1][comp][m], ctx),
                    to_sym_s32(f_sc4[2][comp][m], ctx), to_sym_s32(f_sc4[3][comp][m], ctx)
                };
                f4[comp][m] = vmont_mul_s32_sym(vld1q_s32(tmp), vR2, vq, vqi, vqh, vnqh);
            }
        assemble_dixon_20x20_mont_4x(M4, f4, ctx);
        SchurInvMont4x si_k;
        schur_init_inv_mont_4x(&si_k, M4, ctx);
        schur_reduce_20_to_12_mont_4x(S12, M4, &si_k, ctx);
        /* S12 zaten R*S_true -> cekirdegi R carpani degistirmez! Sadece [0, q-1]'e cevir */
        const int32_t *s_raw = (const int32_t *)&S12[0][0];
        for (int s = 0; s < cnt; s++) {
            int l = q_lanes[base + s];
            uint32_t tv = q_tvs[base + s];
            int ok = 0;
            if ((si_k.valid_mask >> s) & 1) {
                for (int i = 0; i < 12; i++)
                    for (int j = 0; j < 12; j++) S32[i][j] = from_sym_s32(s_raw[(i * 12 + j) * 4 + s], ctx);
                int nullity = kernel_nxn_u32(12, ker, S32, ctx);
                if (nullity == 1 && ker[0][0] != 0) {
                    uint32_t inv0 = fq_inv_fast(ker[0][0], ctx);
                    uint32_t u_val = fq_mul(ker[0][4], inv0, ctx);
                    uint32_t v_val = fq_mul(ker[0][1], inv0, ctx);
                    uint32_t e1, e2, e3;
                    map_tuv_to_e123(1, tv, u_val, v_val, &e1, &e2, &e3);
                    if (verify_syms4_root(&sys[l], e1, e2, e3, ctx)) {
                        add_unique_root(res[l].roots, &res[l].n_roots, 64, e1, e2, e3);
                        ok = 1;
                    }
                }
            }
            if (!ok) {
                res[l].fiber_fallbacks++;
                solve_bivariate_fiber(&sys[l], f_sc4[s], tv, 1, res[l].roots, &res[l].n_roots, 64, rng, ctx);
            }
        }
    }
    for (int l = 0; l < 4; l++) if (!need_fb[l]) finalize_roots_and_splits(&res[l], rng, ctx);
}

/* ============================================================================
 * 8. GERCEK 30-BIT F_{q^3} POLLARD RHO (6-katli, K=64 batch-affine, Signed Montgomery)
 *    q = 2^30 - 105 = 1,073,741,719, eta = 2, E(F_{q^3}): y^2 = x^3 + 7 (#E ~ 2^90)
 * ============================================================================ */

typedef struct { int32_t c0, c1, c2; } Fq3M; /* Signed Montgomery [-q/2, q/2] */

static inline int32_t sym_add_sc(int32_t a, int32_t b, const FqCtx *ctx) {
    int32_t s = a + b;
    if (s > ctx->q_half) s -= ctx->q_s32;
    else if (s < -ctx->q_half) s += ctx->q_s32;
    return s;
}

static inline int32_t sym_sub_sc(int32_t a, int32_t b, const FqCtx *ctx) {
    int32_t s = a - b;
    if (s > ctx->q_half) s -= ctx->q_s32;
    else if (s < -ctx->q_half) s += ctx->q_s32;
    return s;
}

static inline Fq3M fq3m_add(Fq3M a, Fq3M b, const FqCtx *ctx) {
    Fq3M r = { sym_add_sc(a.c0, b.c0, ctx), sym_add_sc(a.c1, b.c1, ctx), sym_add_sc(a.c2, b.c2, ctx) };
    return r;
}

static inline Fq3M fq3m_sub(Fq3M a, Fq3M b, const FqCtx *ctx) {
    Fq3M r = { sym_sub_sc(a.c0, b.c0, ctx), sym_sub_sc(a.c1, b.c1, ctx), sym_sub_sc(a.c2, b.c2, ctx) };
    return r;
}

/* Karatsuba F_{q^3} = F_q[u]/(u^3 - 2) Signed Montgomery carpma (6 F_q carpma!) */
static inline Fq3M fq3m_mul_eta2(Fq3M a, Fq3M b, const FqCtx *ctx) {
    int32_t v0 = mont_mul_sc(a.c0, b.c0, ctx);
    int32_t v1 = mont_mul_sc(a.c1, b.c1, ctx);
    int32_t v2 = mont_mul_sc(a.c2, b.c2, ctx);
    int32_t s01 = mont_mul_sc(sym_add_sc(a.c0, a.c1, ctx), sym_add_sc(b.c0, b.c1, ctx), ctx);
    int32_t s02 = mont_mul_sc(sym_add_sc(a.c0, a.c2, ctx), sym_add_sc(b.c0, b.c2, ctx), ctx);
    int32_t s12 = mont_mul_sc(sym_add_sc(a.c1, a.c2, ctx), sym_add_sc(b.c1, b.c2, ctx), ctx);
    int32_t t1 = sym_sub_sc(sym_sub_sc(s01, v0, ctx), v1, ctx);
    int32_t t2 = sym_add_sc(sym_sub_sc(sym_sub_sc(s02, v0, ctx), v2, ctx), v1, ctx);
    int32_t t3 = sym_sub_sc(sym_sub_sc(s12, v1, ctx), v2, ctx);
    int32_t c0 = sym_add_sc(v0, sym_add_sc(t3, t3, ctx), ctx); /* + 2 * t3 */
    int32_t c1 = sym_add_sc(t1, sym_add_sc(v2, v2, ctx), ctx); /* + 2 * v2 */
    Fq3M r = { c0, c1, t2 };
    return r;
}

/* Chung-Hasan / Karatsuba F_{q^3} kareleme (5 F_q carpma!) */
static inline Fq3M fq3m_sqr_eta2(Fq3M a, const FqCtx *ctx) {
    int32_t s0 = mont_mul_sc(a.c0, a.c0, ctx);
    int32_t ab = mont_mul_sc(a.c0, a.c1, ctx);
    int32_t s1 = sym_add_sc(ab, ab, ctx);
    int32_t d = sym_add_sc(sym_sub_sc(a.c0, a.c1, ctx), a.c2, ctx);
    int32_t s2 = mont_mul_sc(d, d, ctx);
    int32_t bc = mont_mul_sc(a.c1, a.c2, ctx);
    int32_t s3 = sym_add_sc(bc, bc, ctx);
    int32_t s4 = mont_mul_sc(a.c2, a.c2, ctx);
    int32_t t1 = sym_sub_sc(sym_add_sc(sym_add_sc(s1, s2, ctx), s3, ctx), sym_add_sc(s0, s4, ctx), ctx);
    Fq3M r = {
        sym_add_sc(s0, sym_add_sc(s3, s3, ctx), ctx),
        sym_add_sc(s1, sym_add_sc(s4, s4, ctx), ctx),
        t1
    };
    return r;
}

static Fq3M fq3m_inv_eta2(Fq3M a, const FqCtx *ctx) {
    int32_t a0_2 = mont_mul_sc(a.c0, a.c0, ctx);
    int32_t a1_2 = mont_mul_sc(a.c1, a.c1, ctx);
    int32_t a2_2 = mont_mul_sc(a.c2, a.c2, ctx);
    int32_t a01 = mont_mul_sc(a.c0, a.c1, ctx);
    int32_t a02 = mont_mul_sc(a.c0, a.c2, ctx);
    int32_t a12 = mont_mul_sc(a.c1, a.c2, ctx);
    int32_t A0 = sym_sub_sc(a0_2, sym_add_sc(a12, a12, ctx), ctx);
    int32_t A1 = sym_sub_sc(sym_add_sc(a2_2, a2_2, ctx), a01, ctx);
    int32_t A2 = sym_sub_sc(a1_2, a02, ctx);
    int32_t t0 = mont_mul_sc(a.c0, A0, ctx);
    int32_t t1 = mont_mul_sc(a.c2, A1, ctx);
    int32_t t2 = mont_mul_sc(a.c1, A2, ctx);
    int32_t t12 = sym_add_sc(t1, t2, ctx);
    int32_t norm = sym_add_sc(t0, sym_add_sc(t12, t12, ctx), ctx);
    uint32_t inv_n_std = fq_inv_euclid(from_sym_s32(norm, ctx), ctx->q);
    int32_t inv_n = to_sym_s32(fq_mul(inv_n_std, ctx->R2_mod_q, ctx), ctx);
    Fq3M r = { mont_mul_sc(A0, inv_n, ctx), mont_mul_sc(A1, inv_n, ctx), mont_mul_sc(A2, inv_n, ctx) };
    return r;
}

typedef struct { Fq3M x, y; } ECPtM;

static ECPtM ec_add_m(ECPtM P, ECPtM Q, const FqCtx *ctx) {
    Fq3M dx = fq3m_sub(Q.x, P.x, ctx);
    Fq3M dy = fq3m_sub(Q.y, P.y, ctx);
    Fq3M lam = fq3m_mul_eta2(dy, fq3m_inv_eta2(dx, ctx), ctx);
    Fq3M rx = fq3m_sub(fq3m_sub(fq3m_sqr_eta2(lam, ctx), P.x, ctx), Q.x, ctx);
    Fq3M ry = fq3m_sub(fq3m_mul_eta2(lam, fq3m_sub(P.x, rx, ctx), ctx), P.y, ctx);
    ECPtM R = { rx, ry };
    return R;
}

static int ec_on_curve_m(ECPtM P, int32_t B0_m, const FqCtx *ctx) {
    Fq3M y2 = fq3m_sqr_eta2(P.y, ctx);
    Fq3M x3 = fq3m_mul_eta2(fq3m_sqr_eta2(P.x, ctx), P.x, ctx);
    x3.c0 = sym_add_sc(x3.c0, B0_m, ctx);
    return (y2.c0 == x3.c0 && y2.c1 == x3.c1 && y2.c2 == x3.c2);
}

#define RHO_BATCH 64
#define RHO_TBL   32

typedef struct {
    const FqCtx *ctx;
    const ECPtM *tbl;
    ECPtM init_pts[RHO_BATCH];
    int32_t zeta_m, zeta2_m, B0_m;
    uint64_t batch_iters;
    int verified_ok;
    uint64_t sink;
} RhoArg;

static void *rho_worker(void *arg) {
    RhoArg *ra = (RhoArg *)arg;
    const FqCtx *ctx = ra->ctx;
    const ECPtM *tbl = ra->tbl;
    ECPtM W[RHO_BATCH];
    memcpy(W, ra->init_pts, sizeof(W));
    int32_t zeta = ra->zeta_m, zeta2 = ra->zeta2_m;
    Fq3M dx[RHO_BATCH], pref[RHO_BATCH];
    uint8_t idx[RHO_BATCH];

    for (uint64_t it = 0; it < ra->batch_iters; it++) {
        for (int k = 0; k < RHO_BATCH; k++) {
            /* 6-katli kanonik esdegerlik sinifi secimi: {-y, y} x {x, zeta*x, zeta^2*x} */
            if (W[k].y.c0 < 0) { W[k].y.c0 = -W[k].y.c0; W[k].y.c1 = -W[k].y.c1; W[k].y.c2 = -W[k].y.c2; }
            int32_t x0 = W[k].x.c0;
            int32_t x1 = mont_mul_sc(x0, zeta, ctx);
            int32_t x2 = mont_mul_sc(x0, zeta2, ctx);
            if (x1 < x0 && x1 <= x2) {
                W[k].x.c0 = x1;
                W[k].x.c1 = mont_mul_sc(W[k].x.c1, zeta, ctx);
                W[k].x.c2 = mont_mul_sc(W[k].x.c2, zeta, ctx);
            } else if (x2 < x0 && x2 < x1) {
                W[k].x.c0 = x2;
                W[k].x.c1 = mont_mul_sc(W[k].x.c1, zeta2, ctx);
                W[k].x.c2 = mont_mul_sc(W[k].x.c2, zeta2, ctx);
            }
            uint8_t h = (uint8_t)(((uint32_t)W[k].x.c0 ^ ((uint32_t)W[k].x.c1 << 3)) & (RHO_TBL - 1));
            idx[k] = h;
            dx[k] = fq3m_sub(tbl[h].x, W[k].x, ctx);
        }
        pref[0] = dx[0];
        for (int k = 1; k < RHO_BATCH; k++) pref[k] = fq3m_mul_eta2(pref[k - 1], dx[k], ctx);
        Fq3M inv_all = fq3m_inv_eta2(pref[RHO_BATCH - 1], ctx);
        for (int k = RHO_BATCH - 1; k >= 0; k--) {
            Fq3M inv_dx = (k == 0) ? inv_all : fq3m_mul_eta2(inv_all, pref[k - 1], ctx);
            if (k > 0) inv_all = fq3m_mul_eta2(inv_all, dx[k], ctx);
            const ECPtM *T = &tbl[idx[k]];
            Fq3M dy = fq3m_sub(T->y, W[k].y, ctx);
            Fq3M lam = fq3m_mul_eta2(dy, inv_dx, ctx);
            Fq3M rx = fq3m_sub(fq3m_sub(fq3m_sqr_eta2(lam, ctx), W[k].x, ctx), T->x, ctx);
            Fq3M ry = fq3m_sub(fq3m_mul_eta2(lam, fq3m_sub(W[k].x, rx, ctx), ctx), W[k].y, ctx);
            W[k].x = rx; W[k].y = ry;
        }
    }
    int ok = 1;
    uint64_t sink = 0;
    for (int k = 0; k < RHO_BATCH; k++) {
        if (!ec_on_curve_m(W[k], ra->B0_m, ctx)) ok = 0;
        sink ^= (uint64_t)(uint32_t)W[k].x.c0;
    }
    ra->verified_ok = ok;
    ra->sink = sink;
    return NULL;
}

/* --- 4-Seritli NEON4x Signed Montgomery 30-Bit Pollard Rho (K=64 = 16 x 4 yuruyus!) --- */
typedef struct { int32x4_t c0, c1, c2; } Fq3M4;
typedef struct { Fq3M4 x, y; } ECPtM4;

static inline Fq3M4 fq3m4_sub(Fq3M4 a, Fq3M4 b, int32x4_t vq, int32x4_t vqh, int32x4_t vnqh) {
    Fq3M4 r = { vsub_sym_s32(a.c0, b.c0, vq, vqh, vnqh),
                vsub_sym_s32(a.c1, b.c1, vq, vqh, vnqh),
                vsub_sym_s32(a.c2, b.c2, vq, vqh, vnqh) };
    return r;
}

static inline Fq3M4 fq3m4_mul_eta2(Fq3M4 a, Fq3M4 b, int32x4_t vq, int32x4_t vqi, int32x4_t vqh, int32x4_t vnqh) {
    int32x4_t v0 = vmont_mul_s32_sym(a.c0, b.c0, vq, vqi, vqh, vnqh);
    int32x4_t v1 = vmont_mul_s32_sym(a.c1, b.c1, vq, vqi, vqh, vnqh);
    int32x4_t v2 = vmont_mul_s32_sym(a.c2, b.c2, vq, vqi, vqh, vnqh);
    int32x4_t s01 = vmont_mul_s32_sym(vadd_sym_s32(a.c0, a.c1, vq, vqh, vnqh),
                                      vadd_sym_s32(b.c0, b.c1, vq, vqh, vnqh), vq, vqi, vqh, vnqh);
    int32x4_t s02 = vmont_mul_s32_sym(vadd_sym_s32(a.c0, a.c2, vq, vqh, vnqh),
                                      vadd_sym_s32(b.c0, b.c2, vq, vqh, vnqh), vq, vqi, vqh, vnqh);
    int32x4_t s12 = vmont_mul_s32_sym(vadd_sym_s32(a.c1, a.c2, vq, vqh, vnqh),
                                      vadd_sym_s32(b.c1, b.c2, vq, vqh, vnqh), vq, vqi, vqh, vnqh);
    int32x4_t t1 = vsub_sym_s32(vsub_sym_s32(s01, v0, vq, vqh, vnqh), v1, vq, vqh, vnqh);
    int32x4_t t2 = vadd_sym_s32(vsub_sym_s32(vsub_sym_s32(s02, v0, vq, vqh, vnqh), v2, vq, vqh, vnqh), v1, vq, vqh, vnqh);
    int32x4_t t3 = vsub_sym_s32(vsub_sym_s32(s12, v1, vq, vqh, vnqh), v2, vq, vqh, vnqh);
    Fq3M4 r = {
        vadd_sym_s32(v0, vadd_sym_s32(t3, t3, vq, vqh, vnqh), vq, vqh, vnqh),
        vadd_sym_s32(t1, vadd_sym_s32(v2, v2, vq, vqh, vnqh), vq, vqh, vnqh),
        t2
    };
    return r;
}

static inline Fq3M4 fq3m4_sqr_eta2(Fq3M4 a, int32x4_t vq, int32x4_t vqi, int32x4_t vqh, int32x4_t vnqh) {
    int32x4_t s0 = vmont_mul_s32_sym(a.c0, a.c0, vq, vqi, vqh, vnqh);
    int32x4_t ab = vmont_mul_s32_sym(a.c0, a.c1, vq, vqi, vqh, vnqh);
    int32x4_t s1 = vadd_sym_s32(ab, ab, vq, vqh, vnqh);
    int32x4_t d  = vadd_sym_s32(vsub_sym_s32(a.c0, a.c1, vq, vqh, vnqh), a.c2, vq, vqh, vnqh);
    int32x4_t s2 = vmont_mul_s32_sym(d, d, vq, vqi, vqh, vnqh);
    int32x4_t bc = vmont_mul_s32_sym(a.c1, a.c2, vq, vqi, vqh, vnqh);
    int32x4_t s3 = vadd_sym_s32(bc, bc, vq, vqh, vnqh);
    int32x4_t s4 = vmont_mul_s32_sym(a.c2, a.c2, vq, vqi, vqh, vnqh);
    int32x4_t t1 = vsub_sym_s32(vadd_sym_s32(vadd_sym_s32(s1, s2, vq, vqh, vnqh), s3, vq, vqh, vnqh),
                                vadd_sym_s32(s0, s4, vq, vqh, vnqh), vq, vqh, vnqh);
    Fq3M4 r = {
        vadd_sym_s32(s0, vadd_sym_s32(s3, s3, vq, vqh, vnqh), vq, vqh, vnqh),
        vadd_sym_s32(s1, vadd_sym_s32(s4, s4, vq, vqh, vnqh), vq, vqh, vnqh),
        t1
    };
    return r;
}

static Fq3M4 fq3m4_inv_eta2(Fq3M4 a, const FqCtx *ctx) {
    int32x4_t vq = vdupq_n_s32(ctx->q_s32), vqi = vdupq_n_s32(ctx->qinv);
    int32x4_t vqh = vdupq_n_s32(ctx->q_half), vnqh = vdupq_n_s32(-ctx->q_half);
    int32x4_t a0_2 = vmont_mul_s32_sym(a.c0, a.c0, vq, vqi, vqh, vnqh);
    int32x4_t a1_2 = vmont_mul_s32_sym(a.c1, a.c1, vq, vqi, vqh, vnqh);
    int32x4_t a2_2 = vmont_mul_s32_sym(a.c2, a.c2, vq, vqi, vqh, vnqh);
    int32x4_t a01  = vmont_mul_s32_sym(a.c0, a.c1, vq, vqi, vqh, vnqh);
    int32x4_t a02  = vmont_mul_s32_sym(a.c0, a.c2, vq, vqi, vqh, vnqh);
    int32x4_t a12  = vmont_mul_s32_sym(a.c1, a.c2, vq, vqi, vqh, vnqh);
    int32x4_t A0 = vsub_sym_s32(a0_2, vadd_sym_s32(a12, a12, vq, vqh, vnqh), vq, vqh, vnqh);
    int32x4_t A1 = vsub_sym_s32(vadd_sym_s32(a2_2, a2_2, vq, vqh, vnqh), a01, vq, vqh, vnqh);
    int32x4_t A2 = vsub_sym_s32(a1_2, a02, vq, vqh, vnqh);
    int32x4_t t0 = vmont_mul_s32_sym(a.c0, A0, vq, vqi, vqh, vnqh);
    int32x4_t t1 = vmont_mul_s32_sym(a.c2, A1, vq, vqi, vqh, vnqh);
    int32x4_t t2 = vmont_mul_s32_sym(a.c1, A2, vq, vqi, vqh, vnqh);
    int32x4_t t12 = vadd_sym_s32(t1, t2, vq, vqh, vnqh);
    int32x4_t norm = vadd_sym_s32(t0, vadd_sym_s32(t12, t12, vq, vqh, vnqh), vq, vqh, vnqh);
    int32_t narr[4], iarr[4];
    int zdead[4] = { 0, 0, 0, 0 };
    vst1q_s32(narr, norm);
    batch_inv4_mont(iarr, narr, zdead, ctx);
    int32x4_t vinv = vld1q_s32(iarr);
    Fq3M4 r = { vmont_mul_s32_sym(A0, vinv, vq, vqi, vqh, vnqh),
                vmont_mul_s32_sym(A1, vinv, vq, vqi, vqh, vnqh),
                vmont_mul_s32_sym(A2, vinv, vq, vqi, vqh, vnqh) };
    return r;
}

static void *rho_neon4_worker(void *arg) {
    RhoArg *ra = (RhoArg *)arg;
    const FqCtx *ctx = ra->ctx;
    const ECPtM *tbl = ra->tbl;
    int32x4_t vq = vdupq_n_s32(ctx->q_s32), vqi = vdupq_n_s32(ctx->qinv);
    int32x4_t vqh = vdupq_n_s32(ctx->q_half), vnqh = vdupq_n_s32(-ctx->q_half);
    int32x4_t vzeta = vdupq_n_s32(ra->zeta_m), vzeta2 = vdupq_n_s32(ra->zeta2_m);
    int32x4_t vzero = vdupq_n_s32(0);

    const int NB = RHO_BATCH / 4; /* 16 vektorel grup = 64 yuruyus! */
    ECPtM4 W[16];
    for (int g = 0; g < NB; g++) {
        int32_t x0[4], x1[4], x2[4], y0[4], y1[4], y2[4];
        for (int l = 0; l < 4; l++) {
            const ECPtM *p = &ra->init_pts[g * 4 + l];
            x0[l] = p->x.c0; x1[l] = p->x.c1; x2[l] = p->x.c2;
            y0[l] = p->y.c0; y1[l] = p->y.c1; y2[l] = p->y.c2;
        }
        W[g].x.c0 = vld1q_s32(x0); W[g].x.c1 = vld1q_s32(x1); W[g].x.c2 = vld1q_s32(x2);
        W[g].y.c0 = vld1q_s32(y0); W[g].y.c1 = vld1q_s32(y1); W[g].y.c2 = vld1q_s32(y2);
    }

    Fq3M4 dx[16], pref[16];
    ECPtM4 Tvec[16];

    for (uint64_t it = 0; it < ra->batch_iters; it++) {
        for (int g = 0; g < NB; g++) {
            /* 6-katli kanonik esdegerlik sinifi secimi (tamamen dalisiz NEON4x!) */
            uint32x4_t negy = vcltq_s32(W[g].y.c0, vzero);
            W[g].y.c0 = vbslq_s32(negy, vnegq_s32(W[g].y.c0), W[g].y.c0);
            W[g].y.c1 = vbslq_s32(negy, vnegq_s32(W[g].y.c1), W[g].y.c1);
            W[g].y.c2 = vbslq_s32(negy, vnegq_s32(W[g].y.c2), W[g].y.c2);

            int32x4_t x0 = W[g].x.c0;
            int32x4_t x1 = vmont_mul_s32_sym(x0, vzeta, vq, vqi, vqh, vnqh);
            int32x4_t x2 = vmont_mul_s32_sym(x0, vzeta2, vq, vqi, vqh, vnqh);
            uint32x4_t pick1 = vandq_u32(vcltq_s32(x1, x0), vcleq_s32(x1, x2));
            uint32x4_t pick2 = vandq_u32(vcltq_s32(x2, x0), vcltq_s32(x2, x1));
            int32x4_t mult = vbslq_s32(pick1, vzeta, vbslq_s32(pick2, vzeta2, vdupq_n_s32(ctx->R_mod_q_sym)));
            W[g].x.c0 = vbslq_s32(pick1, x1, vbslq_s32(pick2, x2, x0));
            W[g].x.c1 = vmont_mul_s32_sym(W[g].x.c1, mult, vq, vqi, vqh, vnqh);
            W[g].x.c2 = vmont_mul_s32_sym(W[g].x.c2, mult, vq, vqi, vqh, vnqh);

            int32_t hx0[4], hx1[4];
            vst1q_s32(hx0, W[g].x.c0); vst1q_s32(hx1, W[g].x.c1);
            int32_t tx0[4], tx1[4], tx2[4], ty0[4], ty1[4], ty2[4];
            for (int l = 0; l < 4; l++) {
                uint8_t h = (uint8_t)(((uint32_t)hx0[l] ^ ((uint32_t)hx1[l] << 3)) & (RHO_TBL - 1));
                tx0[l] = tbl[h].x.c0; tx1[l] = tbl[h].x.c1; tx2[l] = tbl[h].x.c2;
                ty0[l] = tbl[h].y.c0; ty1[l] = tbl[h].y.c1; ty2[l] = tbl[h].y.c2;
            }
            Tvec[g].x.c0 = vld1q_s32(tx0); Tvec[g].x.c1 = vld1q_s32(tx1); Tvec[g].x.c2 = vld1q_s32(tx2);
            Tvec[g].y.c0 = vld1q_s32(ty0); Tvec[g].y.c1 = vld1q_s32(ty1); Tvec[g].y.c2 = vld1q_s32(ty2);
            dx[g] = fq3m4_sub(Tvec[g].x, W[g].x, vq, vqh, vnqh);
        }
        pref[0] = dx[0];
        for (int g = 1; g < NB; g++) pref[g] = fq3m4_mul_eta2(pref[g - 1], dx[g], vq, vqi, vqh, vnqh);
        Fq3M4 inv_all = fq3m4_inv_eta2(pref[NB - 1], ctx);
        for (int g = NB - 1; g >= 0; g--) {
            Fq3M4 inv_dx = (g == 0) ? inv_all : fq3m4_mul_eta2(inv_all, pref[g - 1], vq, vqi, vqh, vnqh);
            if (g > 0) inv_all = fq3m4_mul_eta2(inv_all, dx[g], vq, vqi, vqh, vnqh);
            Fq3M4 dy  = fq3m4_sub(Tvec[g].y, W[g].y, vq, vqh, vnqh);
            Fq3M4 lam = fq3m4_mul_eta2(dy, inv_dx, vq, vqi, vqh, vnqh);
            Fq3M4 rx  = fq3m4_sub(fq3m4_sub(fq3m4_sqr_eta2(lam, vq, vqi, vqh, vnqh), W[g].x, vq, vqh, vnqh), Tvec[g].x, vq, vqh, vnqh);
            Fq3M4 ry  = fq3m4_sub(fq3m4_mul_eta2(lam, fq3m4_sub(W[g].x, rx, vq, vqh, vnqh), vq, vqi, vqh, vnqh), W[g].y, vq, vqh, vnqh);
            W[g].x = rx; W[g].y = ry;
        }
    }

    int ok = 1;
    uint64_t sink = 0;
    for (int g = 0; g < NB; g++) {
        int32_t x0[4], x1[4], x2[4], y0[4], y1[4], y2[4];
        vst1q_s32(x0, W[g].x.c0); vst1q_s32(x1, W[g].x.c1); vst1q_s32(x2, W[g].x.c2);
        vst1q_s32(y0, W[g].y.c0); vst1q_s32(y1, W[g].y.c1); vst1q_s32(y2, W[g].y.c2);
        for (int l = 0; l < 4; l++) {
            ECPtM pt = { { x0[l], x1[l], x2[l] }, { y0[l], y1[l], y2[l] } };
            if (!ec_on_curve_m(pt, ra->B0_m, ctx)) ok = 0;
            sink ^= (uint64_t)(uint32_t)x0[l];
        }
    }
    ra->verified_ok = ok;
    ra->sink = sink;
    return NULL;
}

static int run_bench_rho(int n_threads, uint64_t steps_per_thread, int use_neon4) {
    /* Gercek 30-bit q = 2^30 - 105 = 1,073,741,719, eta=2, E(F_{q^3}): y^2 = x^3 + 7 */
    uint32_t q = 1073741719u;
    FqCtx ctx;
    fq_ctx_init(&ctx, q);
    /* Kube kok zeta_3: g^((q-1)/3) mod q (g=2 icin) */
    uint32_t exp3 = (q - 1u) / 3u;
    uint32_t zeta = 1u, base = 2u;
    while (exp3 > 0) {
        if (exp3 & 1u) zeta = fq_mul(zeta, base, &ctx);
        base = fq_mul(base, base, &ctx);
        exp3 >>= 1;
    }
    uint32_t zeta2 = fq_mul(zeta, zeta, &ctx);
    int32_t zeta_m = to_mont_sc(zeta, &ctx);
    int32_t zeta2_m = to_mont_sc(zeta2, &ctx);
    int32_t B0_m = to_mont_sc(7u, &ctx);

    /* Sage ile dogrulanmis taban noktasi P = (1 + 4u + 9u^2, 386354025 + 610098909u + 808040718u^2) */
    ECPtM P = {
        { to_mont_sc(1u, &ctx), to_mont_sc(4u, &ctx), to_mont_sc(9u, &ctx) },
        { to_mont_sc(386354025u, &ctx), to_mont_sc(610098909u, &ctx), to_mont_sc(808040718u, &ctx) }
    };
    if (!ec_on_curve_m(P, B0_m, &ctx)) { fprintf(stderr, "Base point P not on curve!\n"); return 1; }

    /* 32 adimlik r-adding walk tablosu + 64 baslangic noktasi */
    ECPtM tbl[RHO_TBL];
    ECPtM cur = P;
    /* P2 = 2*P */
    Fq3M x2 = fq3m_sqr_eta2(P.x, &ctx);
    Fq3M three_x2 = fq3m_add(fq3m_add(x2, x2, &ctx), x2, &ctx);
    Fq3M two_y = fq3m_add(P.y, P.y, &ctx);
    Fq3M lam2 = fq3m_mul_eta2(three_x2, fq3m_inv_eta2(two_y, &ctx), &ctx);
    Fq3M x2p = fq3m_sub(fq3m_sub(fq3m_sqr_eta2(lam2, &ctx), P.x, &ctx), P.x, &ctx);
    Fq3M y2p = fq3m_sub(fq3m_mul_eta2(lam2, fq3m_sub(P.x, x2p, &ctx), &ctx), P.y, &ctx);
    ECPtM P2 = { x2p, y2p };
    cur = P2;
    for (int i = 0; i < RHO_TBL; i++) {
        cur = ec_add_m(cur, P, &ctx);
        tbl[i] = cur;
    }
    ECPtM init_pts[RHO_BATCH];
    for (int k = 0; k < RHO_BATCH; k++) {
        cur = ec_add_m(cur, P, &ctx);
        init_pts[k] = cur;
    }

    uint64_t batch_iters = steps_per_thread / RHO_BATCH;
    if (batch_iters < 100) batch_iters = 100;
    uint64_t real_steps_per_th = batch_iters * RHO_BATCH;

    pthread_t th[16];
    RhoArg args[16];
    for (int t = 0; t < n_threads; t++) {
        args[t].ctx = &ctx; args[t].tbl = tbl;
        args[t].zeta_m = zeta_m; args[t].zeta2_m = zeta2_m; args[t].B0_m = B0_m;
        args[t].batch_iters = batch_iters;
        args[t].verified_ok = 0; args[t].sink = 0;
        for (int k = 0; k < RHO_BATCH; k++) args[t].init_pts[k] = init_pts[(k + t * 7) % RHO_BATCH];
    }

    double t0 = now_ns();
    if (n_threads == 1) {
        if (use_neon4) rho_neon4_worker(&args[0]); else rho_worker(&args[0]);
    } else {
        for (int t = 0; t < n_threads; t++)
            pthread_create(&th[t], NULL, use_neon4 ? rho_neon4_worker : rho_worker, &args[t]);
        for (int t = 0; t < n_threads; t++) pthread_join(th[t], NULL);
    }
    double elapsed_ns = now_ns() - t0;
    int all_ok = 1;
    uint64_t sink = 0;
    for (int t = 0; t < n_threads; t++) { all_ok &= args[t].verified_ok; sink ^= args[t].sink; }
    uint64_t total_steps = real_steps_per_th * (uint64_t)n_threads;
    double ns_per_op = elapsed_ns / (double)total_steps;
    printf("{\"bench\":\"%s\",\"q\":%u,\"threads\":%d,\"batch_K\":%d,\"total_steps\":%llu,"
           "\"ns_per_op\":%.3f,\"all_points_on_curve\":%s,\"sink\":%llu}\n",
           use_neon4 ? "rho_30bit_fq3_neon4" : "rho_30bit_fq3_scalar",
           q, n_threads, RHO_BATCH, (unsigned long long)total_steps, ns_per_op,
           all_ok ? "true" : "false", (unsigned long long)sink);
    fq_ctx_free(&ctx);
    return all_ok ? 0 : 1;
}

/* ============================================================================
 * 9. GERCEK 90-BIT GRUP MERTEBESI (r ~ 2^90) CSR WIEDEMANN SpMV BENCHMARK
 *    r = 1,237,939,676,115,197,126,338,198,516 (gercek #E(F_{q^3}), u128 mod r!)
 * ============================================================================ */

typedef struct {
    const uint32_t *col_idx;
    const uint8_t  *val_wt;
    const uint32_t *row_ptr;
    const u128     *x_vec;
    u128           *y_vec;
    u128            r_mod;
    uint32_t        r_start, r_end;
    int             matvecs;
} WiedArg;

static void *wied_worker(void *arg) {
    WiedArg *wa = (WiedArg *)arg;
    const uint32_t *col = wa->col_idx;
    const uint8_t  *wt  = wa->val_wt;
    const uint32_t *rp  = wa->row_ptr;
    const u128 *x = wa->x_vec;
    u128 *y = wa->y_vec;
    u128 r = wa->r_mod;
    for (int it = 0; it < wa->matvecs; it++) {
        for (uint32_t row = wa->r_start; row < wa->r_end; row++) {
            uint32_t s = rp[row], e = rp[row + 1];
            u128 acc = 0;
            for (uint32_t k = s; k < e; k++) {
                u128 v = x[col[k]];
                uint8_t w = wt[k];
                if (w == 1) acc += v;
                else if (w == 2) acc += v + v;
                else acc += v + v + v;
            }
            /* r ~ 2^90, acc <= 3*28*r < 2^97 << 2^128: tek u128 mod r */
            y[row] = acc % r;
        }
    }
    return NULL;
}

static int run_bench_wied(int n_threads, int matvecs, uint32_t S) {
    /* S satir (ornegin 65536 = L2 ici veya 1048576 = 16 MB L2-disi DRAM!), w = 28 */
    if (S < 4096u) S = 4096u;
    const uint32_t W = 28u;
    const uint32_t NNZ = S * W;
    /* r = 1237939676115197126338198516 = (67108857ULL << 64) | ... */
    u128 r_mod = ((u128)67108857ULL << 64) | (u128)15294609515487777780ULL;
    /* Tam deger kontrolu: 67108857 * 2^64 + ... -> exact olusturalim: */
    r_mod = (u128)1237939676115197ULL * (u128)1000000000000ULL + (u128)126338198516ULL;

    uint32_t *row_ptr = (uint32_t *)malloc((size_t)(S + 1) * sizeof(uint32_t));
    uint32_t *col_idx = (uint32_t *)malloc((size_t)NNZ * sizeof(uint32_t));
    uint8_t  *val_wt  = (uint8_t *)malloc((size_t)NNZ * sizeof(uint8_t));
    u128 *x_vec = (u128 *)malloc((size_t)S * sizeof(u128));
    u128 *y_vec = (u128 *)malloc((size_t)S * sizeof(u128));

    uint64_t rng = 0xdeadbeefcafebabeULL;
    for (uint32_t i = 0; i < S; i++) {
        row_ptr[i] = i * W;
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        u128 lo = rng;
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        x_vec[i] = (((u128)(rng & 0x3FFFFFFULL) << 64) | lo) % r_mod;
        for (uint32_t k = 0; k < W; k++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            col_idx[i * W + k] = (uint32_t)((rng >> 32) & (S - 1));
            val_wt[i * W + k] = (uint8_t)(((rng >> 28) % 3u) + 1u);
        }
    }
    row_ptr[S] = NNZ;

    pthread_t th[16];
    WiedArg args[16];
    uint32_t chunk = S / (uint32_t)n_threads;
    for (int t = 0; t < n_threads; t++) {
        args[t].col_idx = col_idx; args[t].val_wt = val_wt; args[t].row_ptr = row_ptr;
        args[t].x_vec = x_vec; args[t].y_vec = y_vec; args[t].r_mod = r_mod;
        args[t].r_start = (uint32_t)t * chunk;
        args[t].r_end = (t == n_threads - 1) ? S : (uint32_t)(t + 1) * chunk;
        args[t].matvecs = matvecs;
    }

    /* Warmup */
    WiedArg warm = args[0]; warm.r_start = 0; warm.r_end = S; warm.matvecs = 2;
    wied_worker(&warm);

    double t0 = now_ns();
    if (n_threads == 1) {
        wied_worker(&args[0]);
    } else {
        for (int t = 0; t < n_threads; t++) pthread_create(&th[t], NULL, wied_worker, &args[t]);
        for (int t = 0; t < n_threads; t++) pthread_join(th[t], NULL);
    }
    double elapsed_ns = now_ns() - t0;
    uint64_t total_nnz = (uint64_t)NNZ * (uint64_t)matvecs;
    double ns_per_op = elapsed_ns / (double)total_nnz;
    uint64_t sink = (uint64_t)y_vec[12345];
    printf("{\"bench\":\"wied_90bit_u128\",\"S\":%u,\"w\":%u,\"threads\":%d,\"matvecs\":%d,"
           "\"total_ops\":%llu,\"ns_per_op\":%.3f,\"sink\":%llu}\n",
           S, W, n_threads, matvecs, (unsigned long long)total_nnz, ns_per_op, (unsigned long long)sink);

    free(row_ptr); free(col_idx); free(val_wt); free(x_vec); free(y_vec);
    return 0;
}

/* ============================================================================
 * 10. Cok-Cekirdekli (1c / 8c) Toplu Calistirici & CLI
 * ============================================================================ */

typedef struct {
    uint32_t q, delta;
    Fq3 B, xr;
    SolveResult res;
} BatchJob;

typedef struct {
    BatchJob *jobs;
    int n_jobs;
    int repeat_mult;
    int alg_id; /* 0=scalar20, 1=barrett_neon4, 2=mont_neon4 */
    atomic_int *next_idx;
    const FqCtx *ctx;
    int tid;
} WorkerArg;

static void *worker_fn(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    uint32_t rng = 0x9E3779B9u ^ ((uint32_t)(wa->tid + 1) * 0x85ebca6bu);
    int total = wa->n_jobs * wa->repeat_mult;
    int stride = (wa->alg_id == 0) ? 1 : 4;

    for (;;) {
        int base = atomic_fetch_add(wa->next_idx, stride);
        if (base >= total) break;
        int cnt = total - base;
        if (cnt > stride) cnt = stride;

        if (wa->alg_id == 0) {
            int idx = base % wa->n_jobs;
            SolveResult r;
            solve_syms4_scalar_20x20(&r, wa->ctx, wa->jobs[idx].delta, wa->jobs[idx].B, wa->jobs[idx].xr, &rng);
            if (base < wa->n_jobs) wa->jobs[idx].res = r;
        } else {
            Fq3 xr4[4];
            int idxs[4];
            for (int k = 0; k < 4; k++) {
                idxs[k] = (base + (k < cnt ? k : 0)) % wa->n_jobs;
                xr4[k] = wa->jobs[idxs[k]].xr;
            }
            SolveResult r4[4];
            if (wa->alg_id == 1)
                solve_syms4_schur_barrett_4x(r4, wa->ctx, wa->jobs[idxs[0]].delta, wa->jobs[idxs[0]].B, xr4, &rng);
            else
                solve_syms4_schur_mont_4x(r4, wa->ctx, wa->jobs[idxs[0]].delta, wa->jobs[idxs[0]].B, xr4, &rng);
            for (int k = 0; k < cnt; k++) if (base + k < wa->n_jobs) wa->jobs[idxs[k]].res = r4[k];
        }
    }
    return NULL;
}

static void print_result_json(const SolveResult *res, double avg_us) {
    printf("{\"det_deg\":%d,\"mode\":%d,\"schur\":%d,\"fallbacks\":%d,\"us\":%.3f,\"roots\":[",
           res->det_deg, res->mode_used, res->schur_used, res->fiber_fallbacks, avg_us);
    for (int i = 0; i < res->n_roots; i++) {
        if (i) printf(",");
        printf("[%u,%u,%u]", res->roots[i].e1, res->roots[i].e2, res->roots[i].e3);
    }
    printf("],\"splits\":[");
    for (int i = 0; i < res->n_splits; i++) {
        if (i) printf(",");
        printf("[%u,%u,%u]", res->splits[i].x1, res->splits[i].x2, res->splits[i].x3);
    }
    printf("]}\n");
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "bench_rho") == 0) {
        int nth = (argc >= 3) ? atoi(argv[2]) : 1;
        uint64_t steps = (argc >= 4) ? (uint64_t)strtoull(argv[3], NULL, 10) : 2000000ULL;
        if (nth < 1) nth = 1; if (nth > 16) nth = 16;
        return run_bench_rho(nth, steps, 0);
    }
    if (argc >= 2 && strcmp(argv[1], "bench_rho_neon4") == 0) {
        int nth = (argc >= 3) ? atoi(argv[2]) : 1;
        uint64_t steps = (argc >= 4) ? (uint64_t)strtoull(argv[3], NULL, 10) : 2000000ULL;
        if (nth < 1) nth = 1; if (nth > 16) nth = 16;
        return run_bench_rho(nth, steps, 1);
    }
    if (argc >= 2 && strcmp(argv[1], "bench_wied") == 0) {
        int nth = (argc >= 3) ? atoi(argv[2]) : 1;
        int mvs = (argc >= 4) ? atoi(argv[3]) : 30;
        uint32_t S_dim = (argc >= 5) ? (uint32_t)strtoul(argv[4], NULL, 10) : 65536u;
        if (nth < 1) nth = 1; if (nth > 16) nth = 16;
        if (mvs < 1) mvs = 1;
        return run_bench_wied(nth, mvs, S_dim);
    }
    if (argc < 4) {
        fprintf(stderr,
            "Kullanim:\n"
            "  %s <scalar20|barrett_neon4|mont_neon4> <threads> <repeat_mult>\n"
            "  %s bench_rho <threads> <steps_per_thread>\n"
            "  %s bench_wied <threads> <matvecs>\n", argv[0], argv[0], argv[0]);
        return 1;
    }
    int alg_id = -1;
    if (strcmp(argv[1], "scalar20") == 0) alg_id = 0;
    else if (strcmp(argv[1], "barrett_neon4") == 0) alg_id = 1;
    else if (strcmp(argv[1], "mont_neon4") == 0) alg_id = 2;
    else { fprintf(stderr, "Bilinmeyen alg: %s\n", argv[1]); return 1; }

    int n_threads = atoi(argv[2]);
    if (n_threads < 1) n_threads = 1; if (n_threads > 16) n_threads = 16;
    int repeat_mult = atoi(argv[3]);
    if (repeat_mult < 1) repeat_mult = 1;

    int cap = 256, n_jobs = 0;
    BatchJob *jobs = (BatchJob *)malloc((size_t)cap * sizeof(BatchJob));
    uint32_t q, delta, b0, b1, b2, x0, x1, x2;
    while (scanf("%u %u %u %u %u %u %u %u", &q, &delta, &b0, &b1, &b2, &x0, &x1, &x2) == 8) {
        if (n_jobs == cap) { cap *= 2; jobs = (BatchJob *)realloc(jobs, (size_t)cap * sizeof(BatchJob)); }
        jobs[n_jobs].q = q; jobs[n_jobs].delta = delta;
        jobs[n_jobs].B.c0 = b0; jobs[n_jobs].B.c1 = b1; jobs[n_jobs].B.c2 = b2;
        jobs[n_jobs].xr.c0 = x0; jobs[n_jobs].xr.c1 = x1; jobs[n_jobs].xr.c2 = x2;
        memset(&jobs[n_jobs].res, 0, sizeof(SolveResult));
        n_jobs++;
    }
    if (n_jobs == 0) { free(jobs); return 0; }
    if (jobs[0].q >= (1u << 30)) {
        fprintf(stderr, "Hata: q=%u >= 2^30!\n", jobs[0].q);
        free(jobs); return 1;
    }

    FqCtx ctx;
    fq_ctx_init(&ctx, jobs[0].q);

    atomic_int next_w;
    atomic_init(&next_w, 0);
    WorkerArg warm = { jobs, n_jobs, 1, alg_id, &next_w, &ctx, 0 };
    worker_fn(&warm);

    atomic_int next_idx;
    atomic_init(&next_idx, 0);
    pthread_t th[16];
    WorkerArg args[16];
    double t0 = now_us();
    if (n_threads == 1) {
        args[0].jobs = jobs; args[0].n_jobs = n_jobs; args[0].repeat_mult = repeat_mult;
        args[0].alg_id = alg_id; args[0].next_idx = &next_idx; args[0].ctx = &ctx; args[0].tid = 0;
        worker_fn(&args[0]);
    } else {
        for (int t = 0; t < n_threads; t++) {
            args[t].jobs = jobs; args[t].n_jobs = n_jobs; args[t].repeat_mult = repeat_mult;
            args[t].alg_id = alg_id; args[t].next_idx = &next_idx; args[t].ctx = &ctx; args[t].tid = t;
            pthread_create(&th[t], NULL, worker_fn, &args[t]);
        }
        for (int t = 0; t < n_threads; t++) pthread_join(th[t], NULL);
    }
    double elapsed_us = now_us() - t0;
    double avg_us = elapsed_us / (double)(n_jobs * repeat_mult);

    for (int i = 0; i < n_jobs; i++) print_result_json(&jobs[i].res, avg_us);
    fprintf(stderr, "SUMMARY alg=%s q=%u threads=%d jobs=%d repeats=%d avg_us=%.3f total_ms=%.2f\n",
            argv[1], jobs[0].q, n_threads, n_jobs, repeat_mult, avg_us, elapsed_us * 1e-3);

    fq_ctx_free(&ctx);
    free(jobs);
    return 0;
}
