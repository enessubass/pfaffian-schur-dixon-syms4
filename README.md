# Universal 20×20 → 12×12 Pfaffian–Schur Dixon Collapse & Overflow-Free 30-Bit Seiler-Montgomery NEON4x

[![C11 ARM64 NEON](https://img.shields.io/badge/C11-ARM64%20NEON4x%20(30--bit)-blue)](#architecture-and-key-results)
[![Lean 4.36.0](https://img.shields.io/badge/Lean%204.36.0-22%20theorems%20%7C%200%20sorry-brightgreen)](#formal-verification-lean-4360)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Complete, self-contained academic paper, ARM64 NEON C11 implementation, SageMath/Singular algebraic verification suite, and zero-Mathlib Lean 4 formal proofs for:

> **Universal 20×20 → 12×12 Skew-Symmetric Pfaffian–Schur Reduction of the Semaev $S_4$ Dixon Matrix and Overflow-Free 30-Bit NEON Elimination over $\mathbb{F}_{q^3}$**

---

## Architecture and Key Results

1. **Universal Short Weierstrass `20×20 → 12×12` Pfaffian–Schur Collapse (Theorem 1):**
   - For the Weil-restricted symmetric Semaev summation system $\mathrm{SymS}_4(e_1, e_2, e_3; x_R, A, B)$ over $\mathbb{F}_{q^3}$, the Kapur–Saxena–Yang (KSY) Dixon resultant matrix $D_{20}(t)$ admits an exact static block-lower-triangular $8 \times 8$ elimination block $D_{11}(t)$ whose diagonal blocks $A_{2\times 2}$, $B_{4\times 4}$, and $C_{2\times 2}$ are **degree-$0$ (constant in $t$) and skew-symmetric** ($M^\top = -M$).
   - Inverting $D_{11}$ requires only **3 scalar inversions** ($a_{01}^{-1}$, $\operatorname{Pf}(B)^{-1}$, $c_{01}^{-1}$), collapsing $D_{20}(t)$ into a $12 \times 12$ Schur complement $S_{12}(t)$ with **0 spurious factors** ($\deg\det S_{12} = 64$, exact match to the Singular `std/kbase` characteristic polynomial), cutting cubic Gaussian elimination work by **$4.63\times$** ($20^3/12^3$), dynamic polynomial cells from **`348 → 144`** (`-58.62%`), and the finite-difference total degree budget from **`1,304 → 768`** (`-41.10%`) while preserving $\max \deg_t = 10$.
   - **Universality & $(A,B)$-Invariance:** Rather than being exclusive to $j=0$, this `20×20 → 12×12` collapse is **universal** across all short Weierstrass curves ($j=0$, $j=1728$, generic $j\neq 0$, base curves and $\mathbb{F}_{q^3}\setminus\mathbb{F}_q$ twists) and even generic dense degree-$(4,4,4)$ systems (`10/10` + `15/15` Singular verified), with **$r_0 = 8$ provably maximal** (pigeonhole principle: `0` entries of $\deg \le 0$ exist in $D_{22}$). Under `mode=1` (hidden variable $e_1$), $\mathrm{SymS}_4|_{e_1=0,\deg=4} = (e_3 - x_R e_2)^4$ is **100% independent of $(A, B)$**, yielding an identical `(a01, Pf(B), c01)` signature across all 9 Weierstrass classes. The genuine structural advantages of $j=0$ are its **`2.92×` term sparsity** (`49` terms vs `59` for $j=1728$ and `143` for general $j\neq 0$) and its **$6\times$ $\mu_6$ automorphism**.

2. **Overflow-Free 30-Bit 5-Instruction Seiler-Style Signed Montgomery NEON4x (Theorem 2):**
   - Previous 16-bit `uint16x8_t` NEON implementations overflow for $q \ge 2^{15}$. We construct an overflow-free 30-bit ($q < 2^{30}$, $q \equiv 1 \pmod 3$) `int32x4_t` engine (`mont_neon4`) in symmetric representation $[-q/2, q/2]$ using a **5-instruction ARM64 NEON Montgomery multiply** (`vmulq_s32` ×2, `vqdmulhq_s32` ×2, `vhsubq_s32`) with zero 64-bit widening in the multiply, zero saturation, and zero mid-loop reductions inside `12×12` Gaussian elimination (`int64x2_t` lazy accumulation bounded strictly below $2^{63}$).
   - Verified `150/150` exact match against Singular (`q = 103, 271, 2113`) and `200/200` exact match against a 64-bit/`u128` `scalar20` reference across $q \in \{2^{24}-3,\, 2^{28}+3,\, 2^{29}-43,\, 2^{30}-105\}$ (`350/350` total, `0` overflows, `0` fiber fallbacks).

3. **Hardware Benchmarks & Honest Extrapolation-Free 30-Bit Crossover (Apple M1 Pro):**

| Prime ($q < 2^{30}, q \equiv 1 \pmod 3$) | `scalar20` 1c | `barrett_neon4` 1c | `barrett_neon4` 8c | **`mont_neon4` 1c** | **`mont_neon4` 8c** | `Mont` vs `sc20` (1c / 8c) |
|---|---:|---:|---:|---:|---:|---:|
| 24-bit ($2^{24}-3$, $B=7$) | 360.52 µs | 104.07 µs | 19.10 µs | **94.86 µs** | **16.56 µs** | 3.80× / 21.8× |
| 28-bit ($2^{28}+3$, $B'=u$) | 378.56 µs | 114.01 µs | 20.00 µs | **97.89 µs** | **17.95 µs** | 3.87× / 21.1× |
| 29-bit ($2^{29}-43$, gen. $B'$) | 382.58 µs | 114.48 µs | 20.91 µs | **102.06 µs** | **17.03 µs** | 3.75× / 22.5× |
| **30-bit ($2^{30}-105$, $B=7$)** | **394.50 µs** | **121.23 µs** | **20.55 µs** | **104.09 µs** | **19.68 µs** | **3.79× / 20.0×** |

| Extrapolation-Free 30-Bit Crossover Scenario ($q = 2^{30}-105$, $r \approx 2^{90}$) | $t_S$ (µs) | $t_W$ (ns) | $t_{\text{rho}}$ (ns) | $\log_2 q^*$ | **$\log_2 r^*$ (bit)** |
|---|---:|---:|---:|---:|---:|
| Mont30 1v1 vs Scalar Rho + L2 Wiedemann | 104.09 | 2.48 | 150.93 | 32.99 | **98.96** |
| Mont30 8v8 vs Scalar Rho + DRAM Wiedemann | 19.68 | 2.90 | 28.75 | 38.68 | **116.03** |
| Mont30 1v1 vs Scalar Rho + DRAM Wiedemann | 104.09 | 26.38 | 150.93 | 40.44 | **121.33** |
| **SIMD-vs-SIMD 8v8 (NEON4 Rho + DRAM Wiedemann)** | **19.68** | **2.90** | **6.90** | **51.94** | **155.81** |
| **SIMD-vs-SIMD 1v1 (NEON4 Rho + DRAM Wiedemann)** | **104.09** | **26.38** | **37.66** | **53.30** | **159.91** |

*Honest correction of small-prime extrapolation:* Extrapolating a 16-bit `uint16x8_t` solver (`17.5–18.1 µs`) to 30-bit primes understated the DLPV–Rho crossover (`87.3` bits). Measuring all three kernels (`SymS_4`, 6-fold Pollard Rho, and 90-bit `u128` Wiedemann SpMV) natively at $q = 2^{30}-105$ lifts the realistic DRAM crossover to **`116.03–121.33` bits** against scalar Rho and **`155.81–159.91` bits** in a strict SIMD-vs-SIMD comparison.

---

## Repository Layout

```text
.
├── paper/
│   ├── paper.tex                      # Complete academic paper (LaTeX)
│   ├── references.bib                 # BibTeX bibliography
│   └── paper.pdf                      # Compiled PDF (Tectonic, 0 errors)
├── src/
│   └── syms4_30bit_schur_neon4.c      # Overflow-free 30-bit C11 ARM64 NEON4x solver + Rho/Wiedemann benches
├── sage/
│   └── j_nonzero_vs_j0_schur.sage     # Full algebraic + Singular + C11 benchmark verification driver
├── lean4/
│   ├── lakefile.toml                  # Pure Lean 4.36.0 project (zero Mathlib)
│   ├── lean-toolchain                 # leanprover/lean4:v4.36.0
│   ├── ThirtyBitSchurAndJNonzero.lean # 22 formal theorems (Montgomery, Pfaffian-Schur, Crossover)
│   └── AuditAxioms.lean               # Axiom audit for all 22 public theorems
├── data/
│   └── metrics.json                   # Raw ground-truth experimental metrics
├── tests/
│   └── selftest.py                    # Fast C11 24b/28b/30b exactness & kernel invariant test
├── .github/workflows/ci.yml           # CI for ARM64 C11 build/test & Lean 4 verification
├── Makefile                           # One-command build, test, lean, paper targets
└── LICENSE                            # MIT License
```

---

## Quick Start (One-Command Build & Verification)

### Prerequisites
- **C11 Engine:** ARM64 (Apple Silicon or AArch64 Linux) with `clang` or `gcc` (C11, POSIX threads).
- **Formal Proofs:** Lean `v4.36.0` (`lake`).
- **Paper Compilation:** `tectonic` (or standard TeX Live `pdflatex` + `bibtex`).
- **Algebraic Suite (optional):** SageMath 10+ with Singular.

### Commands

```bash
# 1. Build the 30-bit ARM64 NEON4x C11 engine
make build

# 2. Run fast exactness & invariant self-test (scalar20 == barrett_neon4 == mont_neon4 + Rho/Wiedemann)
make test

# 3. Verify all 22 Lean 4.36.0 formal theorems (0 sorry, 0 custom axioms)
make lean

# 4. Compile the academic paper PDF
make paper

# 5. (Optional) Re-run the complete SageMath + Singular + 350-target verification suite
sage sage/j_nonzero_vs_j0_schur.sage
```

---

## Formal Verification (Lean 4.36.0)

`lean4/ThirtyBitSchurAndJNonzero.lean` proves **22 public theorems** using only the core Lean 4.36.0 kernel (zero Mathlib dependencies, `0 sorry`, `0 admit`, `0 native_decide`, `0` custom axioms, audited by `lean4/AuditAxioms.lean`):
- **10 arithmetic & overflow-freedom theorems:** Montgomery divisibility, exact congruence, ARM64 `vqdmulhq_s32 + vhsubq_s32` halving-subtract identity, strict/relaxed output bounds ($4|c| < 3q$ and $|c| < q$), non-saturation of `vqdmulhq_s32`, `int64x2_t` lazy 12×12 Gaussian elimination overflow freedom ($< 2^{63}$), `uint64x2_t` Barrett bound ($< 2^{64}$), and 30-bit Extended Euclidean `int32_t` overflow freedom.
- **7 algebraic & universality theorems:** $(A,B)$-invariance of $(e_3 - x_R e_2)^4$, universal $4\times 4$ Pfaffian inverse identity, $j=0$ term sparsity (`49 < 59 < 143`), pigeonhole maximality of $r_0 = 8$, degree-budget reduction (`348 → 144`, `1,304 → 768`, $20^3/12^3 > 4.62$), mode degeneration comparison, and prime admissibility ($q < 2^{30}, q \equiv 1 \pmod 3$).
- **5 crossover theorems:** Exact sensitivity law $r^* \propto t_S^{12} t_W^6 / t_{\text{rho}}^{18}$, measured 30-bit speedup inequalities, scalar-Rho L2 `< 100`-bit bound, 3-term AM-GM inequality $4(x+y)^3 \ge 27 x^2 y$, and SIMD-vs-SIMD 100-bit lower-bound separation.

*(Together with the companion `orig1` Lean 4 suite of 24 theorems on Schur determinant invariance and 16-bit bounds, the complete formalization spans 46 zero-Mathlib theorems.)*

---

## Citation

```bibtex
@misc{subas2026pfaffianschursyms4,
  title        = {Universal $20\times 20 \to 12\times 12$ Skew-Symmetric Pfaffian--Schur Reduction of the Semaev $S_4$ Dixon Matrix and Overflow-Free 30-Bit NEON Elimination over $\mathbb{F}_{q^3}$},
  author       = {Enes Subas},
  year         = {2026},
  howpublished = {\url{https://github.com/enessubass/pfaffian-schur-dixon-syms4}},
  note         = {Self-contained artifact with C11 ARM64 NEON4x implementation, SageMath/Singular scripts, and 46 pure Lean 4.36.0 formal proofs}
}
```
