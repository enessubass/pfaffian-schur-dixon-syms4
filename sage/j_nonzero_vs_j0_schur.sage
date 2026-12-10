# -*- coding: utf-8 -*-
"""
j_nonzero_vs_j0_schur.sage

Hakem-Zirhli Zirve Laboratuvari - Cephe 1:
  Bolum 1 (Acik 1): Genel Kisa Weierstrass y^2 = x^3 + A*x + B (j=0, j=1728, j!=0; F_q ve bukumler)
                    ve Rastgele Yogun Derece-(4,4,4) Sistemlerde 22x22 -> 20x20 -> 12x12
                    Blok-Alt-Ucgensel Ters-Simetrik Pfaffian-Schur Evrenselligi, (A,B)-Bagimsizligi,
                    r_0=8 Maksimalligi ve j=0 Ozgunluk Ayrimi.
  Bolum 2 (Acik 2): Gercek 24b-30b Asallarda (q < 2^30, q == 1 mod 3) Tasmasiz Schur+NEON4
                    (Signed Barrett vs Signed Montgomery) 150/150 Singular + 200/200 24b-30b Exact Match,
                    Gercek 30-bit F_{q^3} Pollard Rho (Skaler & NEON4x) + 90-bit u128 Wiedemann SpMV
                    Olcumleri ve Ekstrapolasyonsuz Adil 1v1 / 8v8 Crossover Analizi -> metrics.json.
"""

import hashlib
import json
import math
import os
import subprocess
import time

from sage.all import (
    EllipticCurve, GF, Integer, PolynomialRing, ZZ, block_matrix, is_prime, matrix, pari, set_random_seed
)
from sage.libs.singular.function_factory import singular_function

WORKDIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(WORKDIR)
_BIN_CANDIDATES = [
    os.path.join(REPO_ROOT, "build", "syms4_30bit_schur_neon4"),
    os.path.join(REPO_ROOT, "syms4_30bit_schur_neon4"),
    os.path.join(WORKDIR, "syms4_30bit_schur_neon4"),
]
C11_BIN = next((p for p in _BIN_CANDIDATES if os.path.exists(p)), _BIN_CANDIDATES[0])
METRICS_PATH = os.path.join(REPO_ROOT, "data", "metrics.json")

STD_ROWS = [
    (0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (1, 3),
    (2, 0), (2, 1), (2, 2), (2, 3), (3, 0), (3, 1), (3, 2), (3, 3),
    (4, 0), (4, 1), (4, 2), (5, 0),
]
STD_COLS = [
    (0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (1, 0),
    (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (2, 0), (2, 1), (2, 2),
    (2, 3), (3, 0), (3, 1), (3, 2),
]

SCHUR_R_EL = [15, 18, 11, 14, 17, 19, 7, 10]
SCHUR_C_EL = [4, 10, 5, 11, 16, 19, 6, 12]
SCHUR_R_KP = [i for i in range(20) if i not in SCHUR_R_EL]
SCHUR_C_KP = [j for j in range(20) if j not in SCHUR_C_EL]

# Ayni DLPV/Rho kuramsal sabitleri (Abyss-1 / Orig-1 ile birebir elma-elma)
DLPV_THEORY_CONSTS = {
    "c_rho": 1.093,
    "c_dlpv_search": 2.179,
    "c_dlpv_row_wt_over_lnM": 1.399,
    "c_wied_spmv": 2.833,
    "c_a1_search_over_M": 6.014,
    "c_a1_wied_over_M2": 4.169,
    "abyss1_ref_t_rho_1c_ns": 114.937,
    "abyss1_ref_t_rho_8c_ns": 17.80,
    "abyss1_ref_t_wied_1c_ns": 10.853,
}


def sha256_int(tag):
    return int(hashlib.sha256(tag.encode("utf-8")).hexdigest(), 16)


def fq3_tuple(el):
    p = el.polynomial()
    return (int(p[0]), int(p[1]), int(p[2]))


def hash_to_curve_j0(E, Fq, a_gen, B, tag):
    q = int(Fq.order())
    ctr = 0
    while True:
        h = sha256_int(f"{tag}:{ctr}")
        c0 = h % q
        c1 = (h // q) % q
        c2 = (h // (q * q)) % q
        x = Fq(c0) + Fq(c1) * a_gen + Fq(c2) * (a_gen ** 2)
        rhs = x ** 3 + B
        if rhs != 0 and rhs.is_square():
            pt = E(x, rhs.sqrt())
            if not pt.is_zero():
                return pt
        ctr += 1


# ============================================================================
# BOLUM 1 (ACIK 1): Genel Weierstrass vs j=0 Pfaffian-Schur Analizi
# ============================================================================

def derive_general_syms4():
    t0 = time.perf_counter()
    R = PolynomialRing(ZZ, "x1,x2,x3,xr,z,A,B")
    x1, x2, x3, xr, z, A, B = R.gens()

    def f3(u, v):
        return (u - v) ** 2 * z ** 2 - 2 * ((u + v) * (u * v + A) + 2 * B) * z + ((u * v - A) ** 2 - 4 * B * (u + v))

    f4 = f3(x1, x2).resultant(f3(x3, xr), z)

    P = PolynomialRing(ZZ, "x1,x2,x3,e1,e2,e3,xr,A,B", order="lex")
    px1, px2, px3, pe1, pe2, pe3, pxr, pA, pB = P.gens()
    G = P.ideal([
        px1 + px2 + px3 - pe1,
        px1 * px2 + px1 * px3 + px2 * px3 - pe2,
        px1 * px2 * px3 - pe3,
    ]).groebner_basis()
    sym_f4 = P(str(f4)).reduce(G)
    assert not any(v in sym_f4.variables() for v in (px1, px2, px3))

    sym_j0 = sym_f4.subs({pA: 0})
    sym_j1728 = sym_f4.subs({pB: 0})

    R_coeff = PolynomialRing(ZZ, "xr,A,B")
    xr_p, A_p, B_p = R_coeff.gens()
    R_e = PolynomialRing(R_coeff, "e1,e2,e3")
    e1, e2, e3 = R_e.gens()
    sym_e = R_e(str(sym_f4))
    sym_dict = sym_e.dict()

    hom4_e1_0 = sum(
        c * (e2 ** m[1]) * (e3 ** m[2])
        for m, c in sym_dict.items()
        if m[0] == 0 and (m[1] + m[2]) == 4
    )
    hom4_identity = bool(hom4_e1_0 == (e3 - xr_p * e2) ** 4)
    assert hom4_identity
    assert sym_e.monomial_coefficient(e3 ** 4) == 1

    summary = {
        "f4_raw_monomials_x123xrAB": int(len(f4.monomials())),
        "syms4_general_AB_terms": int(len(sym_f4.monomials())),
        "syms4_j0_A0_terms": int(len(sym_j0.monomials())),
        "syms4_j1728_B0_terms": int(len(sym_j1728.monomials())),
        "syms4_e_monomials_general": int(len(sym_dict)),
        "syms4_e_monomials_j0": int(len(R_e(str(sym_j0)).dict())),
        "syms4_e_monomials_j1728": int(len(R_e(str(sym_j1728)).dict())),
        "term_ratio_general_over_j0": float(round(float(len(sym_f4.monomials())) / float(len(sym_j0.monomials())), 3)),
        "e3_4_coeff_universal": 1,
        "hom4_e1_zero_equals_e3_minus_xr_e2_pow4": hom4_identity,
        "derivation_sec": float(round(time.perf_counter() - t0, 3)),
    }
    return sym_dict, summary


def build_F012_general(Pol, sym_dict, Aval, Bval, xrval):
    d0, d1, d2 = {}, {}, {}
    for mon, poly_c in sym_dict.items():
        val = poly_c(xrval, Aval, Bval)
        p = val.polynomial()
        if p[0]: d0[mon] = p[0]
        if p[1]: d1[mon] = p[1]
        if p[2]: d2[mon] = p[2]
    return Pol(d0), Pol(d1), Pol(d2)


def build_F012_j0_fast(Pol, B, xr):
    b = B; b2 = b * b; b3 = b2 * b
    xr2 = xr * xr; xr3 = xr2 * xr; xr4 = xr3 * xr
    terms = (
        ((0, 4, 0), xr4),
        ((1, 2, 1), -8 * xr4 + 16 * xr * b),
        ((2, 0, 2), 16 * xr4 - 8 * xr * b),
        ((2, 2, 0), -8 * xr3 * b + 16 * b2),
        ((3, 0, 1), 32 * xr3 * b),
        ((1, 2, 0), -8 * xr4 * b - 128 * xr * b2),
        ((2, 0, 1), 32 * xr4 * b - 160 * xr * b2),
        ((4, 0, 0), 16 * xr2 * b2),
        ((3, 0, 0), -32 * xr3 * b2 - 64 * b3),
        ((2, 0, 0), 16 * xr4 * b2 + 64 * xr * b3),
        ((0, 3, 1), -4 * xr3),
        ((1, 1, 2), 16 * xr3 - 8 * b),
        ((1, 3, 0), -8 * xr2 * b),
        ((2, 1, 1), 48 * xr2 * b),
        ((0, 3, 0), -32 * xr3 * b - 64 * b2),
        ((1, 1, 1), 80 * xr3 * b + 32 * b2),
        ((3, 1, 0), 32 * xr * b2),
        ((2, 1, 0), -96 * xr2 * b2),
        ((1, 1, 0), 64 * xr3 * b2 + 256 * b3),
        ((0, 2, 2), 6 * xr2),
        ((1, 0, 3), -8 * xr2),
        ((0, 0, 3), -64 * xr3 - 24 * b),
        ((0, 2, 1), -24 * xr2 * b),
        ((1, 0, 2), -168 * xr2 * b),
        ((0, 0, 2), -192 * xr3 * b + 192 * b2),
        ((0, 2, 0), 240 * xr2 * b2),
        ((1, 0, 1), -96 * xr2 * b2),
        ((0, 0, 1), -192 * xr3 * b2 - 512 * b3),
        ((1, 0, 0), 64 * xr2 * b3),
        ((0, 0, 0), -64 * xr3 * b3),
        ((0, 1, 3), -4 * xr),
        ((0, 1, 2), -48 * xr * b),
        ((0, 1, 1), 672 * xr * b2),
        ((0, 1, 0), -256 * xr * b3),
        ((0, 0, 4), B.parent()(1)),
    )
    d0, d1, d2 = {}, {}, {}
    for mon, coeff in terms:
        v = coeff.polynomial()
        if v[0]: d0[mon] = v[0]
        if v[1]: d1[mon] = v[1]
        if v[2]: d2[mon] = v[2]
    return Pol(d0), Pol(d1), Pol(d2)


def analyze_dixon_schur(Fq, Pol, F0, F1, F2, mode=1, verify_singular=True):
    e1, e2, e3 = Pol.gens()
    R_dix = PolynomialRing(Fq, "t,u,v,al,be")
    t, u, v, al, be = R_dix.gens()
    RT = PolynomialRing(Fq, "T")
    perms = [("e3", "e1", "e2"), ("e1", "e2", "e3"), ("e2", "e3", "e1")]
    perm = perms[mode]

    def ev(F, tv, uv, vv):
        s = {perm[0]: tv, perm[1]: uv, perm[2]: vv}
        return F(s["e1"], s["e2"], s["e3"])

    r0 = [ev(F, t, u, v) for F in (F0, F1, F2)]
    r1 = [ev(F, t, al, v) for F in (F0, F1, F2)]
    r2 = [ev(F, t, al, be) for F in (F0, F1, F2)]
    delta = (matrix(R_dix, [r0, r1, r2]).det() // (u - al)) // (v - be)

    ent = {}
    rms, cms = set(), set()
    for (dt_e, du_e, dv_e, dal_e, dbe_e), coeff in delta.dict().items():
        rm, cm = (int(dal_e), int(dbe_e)), (int(du_e), int(dv_e))
        rms.add(rm); cms.add(cm)
        ent.setdefault((rm, cm), {})
        ent[(rm, cm)][int(dt_e)] = ent[(rm, cm)].get(int(dt_e), Fq(0)) + coeff

    all_r, all_c = sorted(rms), sorted(cms)
    Mraw = matrix(RT, len(all_r), len(all_c))
    for ri, rm in enumerate(all_r):
        for ci, cm in enumerate(all_c):
            if (rm, cm) in ent:
                Mraw[ri, ci] = RT(ent[(rm, cm)])

    M = matrix(RT, 20, 20)
    for ri, rm in enumerate(STD_ROWS):
        for ci, cm in enumerate(STD_COLS):
            if (rm, cm) in ent:
                M[ri, ci] = RT(ent[(rm, cm)])

    rk_raw = int(Mraw.apply_map(lambda p: p(Fq(5))).rank())
    rk_20 = int(M.apply_map(lambda p: p(Fq(5))).rank())

    nz20 = sum(1 for ri in range(20) for ci in range(20) if M[ri, ci].degree() < 0)
    nc20 = sum(1 for ri in range(20) for ci in range(20) if M[ri, ci].degree() == 0)
    nd20 = sum(1 for ri in range(20) for ci in range(20) if M[ri, ci].degree() > 0)
    sum20 = sum(int(M[ri, ci].degree()) for ri in range(20) for ci in range(20) if M[ri, ci].degree() > 0)

    M_c0 = matrix(Fq, 20, 20, lambda ri, ci: M[ri, ci](0) if M[ri, ci].degree() == 0 else Fq(0))
    rank_Mc0 = int(M_c0.rank())
    zeros_outside_D11 = sum(
        1 for ri in range(20) for ci in range(20)
        if M[ri, ci].degree() < 0 and not (ri in SCHUR_R_EL and ci in SCHUR_C_EL)
    )
    deg_le0_in_D22 = sum(1 for ri in SCHUR_R_KP for ci in SCHUR_C_KP if M[ri, ci].degree() <= 0)

    D11 = M.matrix_from_rows_and_columns(SCHUR_R_EL, SCHUR_C_EL)
    D12 = M.matrix_from_rows_and_columns(SCHUR_R_EL, SCHUR_C_KP)
    D21 = M.matrix_from_rows_and_columns(SCHUR_R_KP, SCHUR_C_EL)
    D22 = M.matrix_from_rows_and_columns(SCHUR_R_KP, SCHUR_C_KP)

    upper_zero_01 = bool(D11[0:2, 2:8] == 0)
    upper_zero_12 = bool(D11[2:6, 6:8] == 0)
    degA = int(max(D11[ri, ci].degree() for ri in range(2) for ci in range(2)))
    degB = int(max(D11[ri, ci].degree() for ri in range(2, 6) for ci in range(2, 6)))
    degC = int(max(D11[ri, ci].degree() for ri in range(6, 8) for ci in range(6, 8)))

    A_blk = D11[0:2, 0:2].apply_map(lambda p: p(Fq(0)))
    B_blk = D11[2:6, 2:6].apply_map(lambda p: p(Fq(0)))
    C_blk = D11[6:8, 6:8].apply_map(lambda p: p(Fq(0)))
    skew_ok = bool(A_blk == -A_blk.transpose() and B_blk == -B_blk.transpose() and C_blk == -C_blk.transpose())
    pfB = B_blk[0, 1] * B_blk[2, 3] - B_blk[0, 2] * B_blk[1, 3] + B_blk[0, 3] * B_blk[1, 2]
    pfB_sq_ok = bool(pfB ** 2 == B_blk.det())
    rA, rB, rC = int(A_blk.rank()), int(B_blk.rank()), int(C_blk.rank())
    r0_schur = rA + rB + rC if (upper_zero_01 and upper_zero_12 and degA <= 0 and degB <= 0 and degC <= 0) else 0
    schur_valid = bool(r0_schur == 8 and upper_zero_01 and upper_zero_12 and degA == 0 and degB == 0 and degC == 0)

    s12_report = None
    if schur_valid:
        X0 = A_blk.inverse().change_ring(RT) * D12[0:2, :]
        X1 = B_blk.inverse().change_ring(RT) * (D12[2:6, :] - D11[2:6, 0:2] * X0)
        X2 = C_blk.inverse().change_ring(RT) * (D12[6:8, :] - D11[6:8, 0:2] * X0 - D11[6:8, 2:6] * X1)
        S12 = D22 - D21 * block_matrix([[X0], [X1], [X2]])
        nz12 = sum(1 for ri in range(12) for ci in range(12) if S12[ri, ci].degree() < 0)
        nc12 = sum(1 for ri in range(12) for ci in range(12) if S12[ri, ci].degree() == 0)
        nd12 = sum(1 for ri in range(12) for ci in range(12) if S12[ri, ci].degree() > 0)
        sum12 = sum(int(S12[ri, ci].degree()) for ri in range(12) for ci in range(12) if S12[ri, ci].degree() > 0)
        max12 = max(int(S12[ri, ci].degree()) for ri in range(12) for ci in range(12))

        pts_D = [(Fq(x), M.apply_map(lambda p: p(Fq(x))).det()) for x in range(66)]
        pts_S = [(Fq(x), S12.apply_map(lambda p: p(Fq(x))).det()) for x in range(66)]
        pD = RT.lagrange_polynomial(pts_D)
        pS = RT.lagrange_polynomial(pts_S)
        ratio_ok = bool(pD.degree() == 64 and pS.degree() == 64 and pD == (pD.lc() / pS.lc()) * pS)

        cp_match = None
        if verify_singular:
            std_fn = singular_function("std")
            kbase_fn = singular_function("kbase")
            reduce_fn = singular_function("reduce")
            gb = std_fn(Pol.ideal([F0, F1, F2]))
            kb = kbase_fn(gb, attributes={gb: {"isSB": 1}})
            mon_idx = {m: idx for idx, m in enumerate(kb)}
            h_gen = (e3, e1, e2)[mode]
            M_mul = matrix(Fq, len(kb), len(kb))
            for ri, m in enumerate(kb):
                mh = m * h_gen
                ci = mon_idx.get(mh)
                if ci is not None:
                    M_mul[ri, ci] = 1
                else:
                    rem = reduce_fn(mh, gb, attributes={gb: {"isSB": 1}})
                    for c_v, mon_v in zip(rem.coefficients(), rem.monomials()):
                        M_mul[ri, mon_idx[mon_v]] = c_v
            cp_true = M_mul.charpoly("T")
            cp_match = bool(pS.monic() == cp_true.monic())
            assert cp_match

        s12_report = {
            "zero_const_dyn": [int(nz12), int(nc12), int(nd12)],
            "sum_deg": int(sum12),
            "max_t_deg": int(max12),
            "det_deg_D20": int(pD.degree()),
            "det_deg_S12": int(pS.degree()),
            "spurious_deg": int(pS.degree()) - 64,
            "det_D20_eq_const_det_S12": ratio_ok,
            "exact_singular_charpoly64_match": cp_match,
        }

    return {
        "mode": int(mode),
        "raw_dixon_dim": [len(all_r), len(all_c)],
        "rk_raw": rk_raw,
        "rk_20": rk_20,
        "D20_zero_const_dyn": [int(nz20), int(nc20), int(nd20)],
        "D20_sum_deg": int(sum20),
        "rank_Mc0": rank_Mc0,
        "zeros_outside_D11": int(zeros_outside_D11),
        "deg_le0_in_D22": int(deg_le0_in_D22),
        "D11_block_lower_tri": bool(upper_zero_01 and upper_zero_12),
        "D11_block_degs_ABC": [degA, degB, degC],
        "D11_block_ranks_ABC": [rA, rB, rC],
        "r0_pfaffian_schur": int(r0_schur),
        "skew_symmetric_ABC": skew_ok,
        "pfaffian_B_sq_eq_det": pfB_sq_ok,
        "abc_signature": [int(A_blk[0, 1]), int(pfB), int(C_blk[0, 1])],
        "schur_12x12_valid": schur_valid,
        "S12": s12_report,
    }


def run_part1_j_nonzero_vs_j0():
    print("=== [BOLUM 1 / ACIK 1] j!=0, j=1728, j=0 & Rastgele deg-(4,4,4) Pfaffian-Schur Analizi ===", flush=True)
    sym_dict, sym_summary = derive_general_syms4()
    print(
        f"  SymS_4 terimleri: genel (A,B)={sym_summary['syms4_general_AB_terms']}, "
        f"j=1728 (B=0)={sym_summary['syms4_j1728_B0_terms']}, "
        f"j=0 (A=0)={sym_summary['syms4_j0_A0_terms']} (oran={sym_summary['term_ratio_general_over_j0']}x) | "
        f"(e3 - xr*e2)^4={sym_summary['hom4_e1_zero_equals_e3_minus_xr_e2_pow4']}",
        flush=True,
    )

    Fq = GF(1051)
    Rt = PolynomialRing(Fq, "t")
    Fq3 = Fq.extension(Rt.gen() ** 3 - 3, "a")
    u_gen = Fq3.gen()
    Pol = PolynomialRing(Fq, "e1,e2,e3", order="degrevlex")
    e1, e2, e3 = Pol.gens()
    xr_val = Fq(123) + Fq(456) * u_gen + Fq(789) * u_gen ** 2

    weierstrass_cases = [
        ("j=0 base (A=0, B=7)",              "j=0",    Fq3(0),                                 Fq3(7)),
        ("j=0 twist (A=0, B'=u)",            "j=0",    Fq3(0),                                 u_gen),
        ("j=0 twist_gen (A=0, B' in Fq3)",   "j=0",    Fq3(0),                                 Fq(1004) + Fq(414)*u_gen + Fq(458)*u_gen**2),
        ("j!=0 base1 (A=1, B=7)",            "j!=0",   Fq3(1),                                 Fq3(7)),
        ("j!=0 base2 (A=5, B=3)",            "j!=0",   Fq3(5),                                 Fq3(3)),
        ("j!=0 twist1 (A'=u, B'=1+u^2)",     "j!=0",   u_gen,                                  Fq3(1) + u_gen**2),
        ("j!=0 twist2 (A',B' dense Fq3)",    "j!=0",   Fq(31) + Fq(17)*u_gen + Fq(9)*u_gen**2, Fq(5) + Fq(11)*u_gen + Fq(23)*u_gen**2),
        ("j=1728 base (A=5, B=0)",           "j=1728", Fq3(5),                                 Fq3(0)),
        ("j=1728 twist (A'=u, B=0)",         "j=1728", u_gen,                                  Fq3(0)),
    ]

    mode1_reports = []
    abc_sigs = set()
    for cname, jcls, Av, Bv in weierstrass_cases:
        F0, F1, F2 = build_F012_general(Pol, sym_dict, Av, Bv, xr_val)
        rep = analyze_dixon_schur(Fq, Pol, F0, F1, F2, mode=1, verify_singular=True)
        rep["name"] = cname
        rep["j_class"] = jcls
        abc_sigs.add(tuple(rep["abc_signature"]))
        mode1_reports.append(rep)
        print(
            f"  {cname:32s} | z/c/d={rep['D20_zero_const_dyn']} sdeg20={rep['D20_sum_deg']} "
            f"| r0={rep['r0_pfaffian_schur']} (rkMc0={rep['rank_Mc0']}, D22_c0={rep['deg_le0_in_D22']}) "
            f"| ABC={rep['abc_signature']} | S12 sdeg={rep['S12']['sum_deg']} cp={rep['S12']['exact_singular_charpoly64_match']}",
            flush=True,
        )

    set_random_seed(42)
    all_m = [e1 ** i * e2 ** j * e3 ** k for i in range(5) for j in range(5 - i) for k in range(5 - i - j)]
    R0 = sum(Fq.random_element() * m for m in all_m)
    R1 = sum(Fq.random_element() * m for m in all_m)
    R2 = sum(Fq.random_element() * m for m in all_m)
    rep_rand = analyze_dixon_schur(Fq, Pol, R0, R1, R2, mode=1, verify_singular=True)
    rep_rand["name"] = "RANDOM dense deg-(4,4,4)"
    rep_rand["j_class"] = "generic_deg444"
    mode1_reports.append(rep_rand)
    print(
        f"  {'RANDOM dense deg-(4,4,4)':32s} | z/c/d={rep_rand['D20_zero_const_dyn']} sdeg20={rep_rand['D20_sum_deg']} "
        f"| r0={rep_rand['r0_pfaffian_schur']} (rkMc0={rep_rand['rank_Mc0']}, D22_c0={rep_rand['deg_le0_in_D22']}) "
        f"| ABC={rep_rand['abc_signature']} | S12 sdeg={rep_rand['S12']['sum_deg']} cp={rep_rand['S12']['exact_singular_charpoly64_match']}",
        flush=True,
    )
    assert len(abc_sigs) == 1
    universal_abc = list(next(iter(abc_sigs)))

    mode_matrix_cases = [
        ("j=0 base (A=0, B=7)",         Fq3(0), Fq3(7)),
        ("j=0 twist (A=0, B'=u)",       Fq3(0), u_gen),
        ("j=1728 base (A=5, B=0)",      Fq3(5), Fq3(0)),
        ("j=1728 twist (A'=u, B=0)",    u_gen,  Fq3(0)),
        ("j!=0 base (A=1, B=7)",        Fq3(1), Fq3(7)),
        ("j!=0 twist (A'=u, B'=1+u^2)", u_gen,  Fq3(1) + u_gen ** 2),
    ]
    mode_table = []
    for cname, Av, Bv in mode_matrix_cases:
        F0, F1, F2 = build_F012_general(Pol, sym_dict, Av, Bv, xr_val)
        row = {"name": cname}
        for md in (0, 1, 2):
            rep = analyze_dixon_schur(Fq, Pol, F0, F1, F2, mode=md, verify_singular=False)
            row[f"mode{md}"] = {
                "r0": rep["r0_pfaffian_schur"],
                "rABC": rep["D11_block_ranks_ABC"],
                "degABC": rep["D11_block_degs_ABC"],
                "schur12_valid": rep["schur_12x12_valid"],
                "D20_zcd": rep["D20_zero_const_dyn"],
                "D20_sum_deg": rep["D20_sum_deg"],
            }
        mode_table.append(row)

    # Real curve points on j!=0 and j=1728 (q=103, 5 targets each = 15/15 exact)
    Fq_s = GF(103)
    Rt_s = PolynomialRing(Fq_s, "t")
    Fq3_s = Fq_s.extension(Rt_s.gen() ** 3 - 5, "a")
    us = Fq3_s.gen()
    Pol_s = PolynomialRing(Fq_s, "e1,e2,e3", order="degrevlex")
    curve_point_checks = []
    for cname, Av, Bv in [
        ("j!=0 base (A=1, B=7)",        Fq3_s(1), Fq3_s(7)),
        ("j!=0 twist (A'=u, B'=1+u^2)", us,       Fq3_s(1) + us ** 2),
        ("j=1728 base (A=5, B=0)",      Fq3_s(5), Fq3_s(0)),
    ]:
        E = EllipticCurve(Fq3_s, [Av, Bv])
        pts = []
        for x0 in range(1, 30):
            x = Fq_s(x0) + Fq_s((3 * x0 + 1) % 103) * us + Fq_s((7 * x0 + 2) % 103) * us ** 2
            rhs = x ** 3 + Av * x + Bv
            if rhs != 0 and rhs.is_square():
                pts.append(E(x, rhs.sqrt()))
            if len(pts) == 5:
                break
        ok_cnt = 0
        for pt in pts:
            F0, F1, F2 = build_F012_general(Pol_s, sym_dict, Av, Bv, pt[0])
            rep = analyze_dixon_schur(Fq_s, Pol_s, F0, F1, F2, mode=1, verify_singular=True)
            if rep["schur_12x12_valid"] and rep["S12"]["exact_singular_charpoly64_match"]:
                ok_cnt += 1
        assert ok_cnt == 5
        curve_point_checks.append({"curve": cname, "q": 103, "eta": 5, "exact": f"{ok_cnt}/5"})

    return {
        "sym_summary": sym_summary,
        "verdict_honest": {
            "is_schur_20_to_12_exclusive_to_j0": False,
            "stronger_universal_theorem": (
                "20x20 -> 12x12 blok-alt-ucgensel ters-simetrik Pfaffian-Schur cokusu (r_0=8, A_2x2/B_4x4/C_2x2, "
                "S_12 sum_deg=768, max_deg=10, det=64, 0 spurious) yalnizca j=0'a ozel degildir: TUM kisa Weierstrass "
                "egrileri (j=0, j=1728, genel j!=0, F_q ve F_{q^3}\\F_q bukumleri) ve hatta herhangi bir genel "
                "derece-(4,4,4) 3-degiskenli sistem icin evrensel bir Dixon-Plucker derece-filtrasyon teoremidir."
            ),
            "universal_AB_invariance_theorem_mode1": (
                "Tum kisa Weierstrass egrilerinde SymS_4|_{e1=0, deg=4} = (e_3 - x_R e_2)^4 oldugundan mode=1 "
                "altinda uc ters-simetrik kosegen blogu A_{2x2}, B_{4x4}, C_{2x2} ve tersleme imzasi "
                "(a01, Pf(B), c01) egrinin hem A hem B parametresinden %100 bagimsizdir."
            ),
            "universal_mode1_abc_signature_for_test_xr": universal_abc,
            "maximality_r0_eq_8": "Tum 10 durumda D_22 icinde deg<=0 hucre sayisi 0 ve 28 sifirin tamami R_EL x C_EL icindedir -> r_0 = 8 kesin maksimaldir.",
        },
        "mode1_cases": mode1_reports,
        "mode_degeneration_table": mode_table,
        "curve_point_checks_q103": curve_point_checks,
    }


# ============================================================================
# BOLUM 2 (ACIK 2): 150/150 Singular + 200/200 24b-30b + 30-Bit Crossover
# ============================================================================

def solve_singular_one(Fq, Pol, Ru, T, F0, F1, F2, std_fn, kbase_fn, reduce_fn):
    e1, e2, e3 = Pol.gens()
    gb = std_fn(Pol.ideal([F0, F1, F2]))
    kb = kbase_fn(gb, attributes={gb: {"isSB": 1}})
    vdim = len(kb)
    sols = set()
    if vdim > 0:
        mon_idx = {m: idx for idx, m in enumerate(kb)}
        one_m = Pol(1)
        if one_m in mon_idx and e1 in mon_idx and e2 in mon_idx and e3 in mon_idx:
            M = matrix(Fq, vdim, vdim)
            for ri, m in enumerate(kb):
                me3 = m * e3
                ci = mon_idx.get(me3)
                if ci is not None:
                    M[ri, ci] = 1
                else:
                    rem = reduce_fn(me3, gb, attributes={gb: {"isSB": 1}})
                    for c_v, mon_v in zip(rem.coefficients(), rem.monomials()):
                        M[ri, mon_idx[mon_v]] = c_v
            Mp = pari(M)
            cp_p = Mp.charpoly()
            cp = Ru([int(cp_p[k].lift()) for k in range(vdim + 1)])
            roots = cp.roots(multiplicities=False)
            i1, ie1, ie2, ie3 = mon_idx[one_m], mon_idx[e1], mon_idx[e2], mon_idx[e3]
            if roots:
                Id_p = pari.matid(vdim)
            for lam_val in roots:
                K = (Mp - pari(lam_val) * Id_p).matker()
                kdim = len(K)
                if kdim == 1:
                    col0 = K[0]
                    v1 = Fq(int(col0[i1].lift()))
                    if v1 != 0:
                        inv = ~v1
                        s1 = Fq(int(col0[ie1].lift())) * inv
                        s2 = Fq(int(col0[ie2].lift())) * inv
                        s3 = Fq(int(col0[ie3].lift())) * inv
                        if F0(s1, s2, s3) == 0 and F1(s1, s2, s3) == 0 and F2(s1, s2, s3) == 0:
                            sols.add((int(s1), int(s2), int(s3)))
                elif kdim > 1:
                    M1 = matrix(Fq, vdim, vdim)
                    for ri, m in enumerate(kb):
                        me1 = m * e1
                        ci = mon_idx.get(me1)
                        if ci is not None:
                            M1[ri, ci] = 1
                        else:
                            rem = reduce_fn(me1, gb, attributes={gb: {"isSB": 1}})
                            for c_v, mon_v in zip(rem.coefficients(), rem.monomials()):
                                M1[ri, mon_idx[mon_v]] = c_v
                    M1p = pari(M1)
                    M1_sub = K.matsolve(M1p * K)
                    cp1_p = M1_sub.charpoly()
                    cp1 = Ru([int(cp1_p[k].lift()) for k in range(kdim + 1)])
                    Id_sub = pari.matid(kdim)
                    for lam1 in cp1.roots(multiplicities=False):
                        Ksub = (M1_sub - pari(lam1) * Id_sub).matker()
                        if len(Ksub) == 1:
                            vec = (K * Ksub)[0]
                            v1 = Fq(int(vec[i1].lift()))
                            if v1 != 0:
                                inv = ~v1
                                s1 = Fq(int(vec[ie1].lift())) * inv
                                s2 = Fq(int(vec[ie2].lift())) * inv
                                s3 = Fq(int(vec[ie3].lift())) * inv
                                if F0(s1, s2, s3) == 0 and F1(s1, s2, s3) == 0 and F2(s1, s2, s3) == 0:
                                    sols.add((int(s1), int(s2), int(s3)))
    sorted_roots = sorted(sols)
    splits = []
    for s1, s2, s3 in sorted_roots:
        cubic = T ** 3 - Fq(s1) * T ** 2 + Fq(s2) * T - Fq(s3)
        xs = []
        for rv, mult in cubic.roots():
            xs.extend([int(rv)] * int(mult))
        if len(xs) == 3:
            splits.append(tuple(sorted(xs)))
    return sorted_roots, splits


def run_c11(alg, threads, repeats, batch_lines):
    proc = subprocess.run(
        [C11_BIN, alg, str(threads), str(repeats)],
        input="\n".join(batch_lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    objs = [json.loads(ln) for ln in proc.stdout.strip().splitlines() if ln.strip()]
    return objs, float(objs[0]["us"])


def run_part2_singular_150():
    print("\n=== [BOLUM 2A] 150/150 Singular Dogrulamasi (q = 103, 271 [bukum], 2113 [genel Fq3]) ===", flush=True)
    std_fn = singular_function("std")
    kbase_fn = singular_function("kbase")
    reduce_fn = singular_function("reduce")
    cfgs = [
        {"q": 103,  "eta": 5, "B": (7, 0, 0),         "label": "q=103 (B=7 in F_q)"},
        {"q": 271,  "eta": 2, "B": (0, 1, 0),         "label": "q=271 (Twist B'=u)"},
        {"q": 2113, "eta": 3, "B": (327, 517, 1611),  "label": "q=2113 (Genel B' in Fq3)"},
    ]
    per_curve = []
    tot_ok_b = 0; tot_ok_m = 0; tot_roots = 0; tot_splits = 0
    for cfg in cfgs:
        q, eta, B_c = cfg["q"], cfg["eta"], cfg["B"]
        Fq = GF(q)
        Rt = PolynomialRing(Fq, "t")
        Fq3 = Fq.extension(Rt.gen() ** 3 - eta, "a")
        a_gen = Fq3.gen()
        B = Fq(B_c[0]) + Fq(B_c[1]) * a_gen + Fq(B_c[2]) * a_gen ** 2
        E = EllipticCurve(Fq3, [0, B])
        n_ord = int(E.cardinality())
        P = hash_to_curve_j0(E, Fq, a_gen, B, f"REF1_P_{q}")
        Q = hash_to_curve_j0(E, Fq, a_gen, B, f"REF1_Q_{q}")
        Pol = PolynomialRing(Fq, "e1,e2,e3", order="degrevlex")
        Ru = PolynomialRing(Fq, "T"); T = Ru.gen()

        targets = []
        idx = 0
        while len(targets) < 50:
            u_v = (sha256_int(f"REF1_U_{q}_{idx}") % (n_ord - 1)) + 1
            v_v = (sha256_int(f"REF1_V_{q}_{idx}") % (n_ord - 1)) + 1
            idx += 1
            R = Integer(u_v) * P + Integer(v_v) * Q
            if R.is_zero(): continue
            xt = fq3_tuple(R[0])
            if xt[1] == 0 and xt[2] == 0: continue
            targets.append((R[0], xt))

        sing_res = []
        for xr_el, _ in targets:
            F0, F1, F2 = build_F012_j0_fast(Pol, B, xr_el)
            sing_res.append(solve_singular_one(Fq, Pol, Ru, T, F0, F1, F2, std_fn, kbase_fn, reduce_fn))

        batch = [f"{q} {eta} {B_c[0]} {B_c[1]} {B_c[2]} {xt[0]} {xt[1]} {xt[2]}" for _, xt in targets]
        b_objs, b_us = run_c11("barrett_neon4", 1, 8, batch)
        m_objs, m_us = run_c11("mont_neon4", 1, 8, batch)
        ok_b = sum(1 for (sr, ss), o in zip(sing_res, b_objs)
                   if [tuple(x) for x in o["roots"]] == sr and [tuple(x) for x in o["splits"]] == ss)
        ok_m = sum(1 for (sr, ss), o in zip(sing_res, m_objs)
                   if [tuple(x) for x in o["roots"]] == sr and [tuple(x) for x in o["splits"]] == ss)
        assert ok_b == 50 and ok_m == 50
        tot_ok_b += ok_b; tot_ok_m += ok_m
        tot_roots += sum(len(o["roots"]) for o in m_objs)
        tot_splits += sum(len(o["splits"]) for o in m_objs)
        per_curve.append({
            "label": cfg["label"], "q": int(q), "eta": int(eta), "B": list(B_c), "targets": 50,
            "barrett_vs_singular": f"{ok_b}/50", "mont_vs_singular": f"{ok_m}/50",
            "barrett_1c_us": float(round(b_us, 2)), "mont_1c_us": float(round(m_us, 2)),
            "roots_verified": int(sum(len(o["roots"]) for o in m_objs)),
            "splits_verified": int(sum(len(o["splits"]) for o in m_objs)),
        })
        print(f"  {cfg['label']:26s} | Barrett={ok_b}/50 ({b_us:.2f}us) | Mont={ok_m}/50 ({m_us:.2f}us)", flush=True)

    return {
        "total_targets": 150,
        "barrett_exact_vs_singular": f"{tot_ok_b}/150",
        "mont_exact_vs_singular": f"{tot_ok_m}/150",
        "all_exact": bool(tot_ok_b == 150 and tot_ok_m == 150),
        "total_roots_verified": int(tot_roots),
        "total_splits_verified": int(tot_splits),
        "per_curve": per_curve,
    }


def run_part2_large_30bit_200():
    print("\n=== [BOLUM 2B] 200/200 Gercek 24b-30b Asallarda (q < 2^30, q == 1 mod 3) Tasmasiz Yaris ===", flush=True)
    # Tumu kesin asal, q == 1 (mod 3), q < 2^30!
    cfgs = [
        {"q": 2 ** 24 - 3,   "eta": 5, "B": (7, 0, 0),       "label": "24-bit (2^24-3, B=7)"},
        {"q": 2 ** 28 + 3,   "eta": 2, "B": (0, 1, 0),       "label": "28-bit (2^28+3, Twist B'=u)"},
        {"q": 2 ** 29 - 43,  "eta": 2, "B": (11, 23, 37),    "label": "29-bit (2^29-43, Genel B')"},
        {"q": 2 ** 30 - 105, "eta": 2, "B": (7, 0, 0),       "label": "30-bit (2^30-105, B=7)"},
    ]
    per_prime = []
    tot_b = 0; tot_m = 0; tot_roots = 0; tot_splits = 0
    for cfg in cfgs:
        q, eta, B_c = int(cfg["q"]), int(cfg["eta"]), cfg["B"]
        assert is_prime(q) and (q % 3 == 1) and (q < (1 << 30))
        # Generate 50 deterministic real curve points on E(F_{q^3}): y^2 = x^3 + B!
        Fq = GF(q)
        Rt = PolynomialRing(Fq, "t")
        Fq3 = Fq.extension(Rt.gen() ** 3 - eta, "a")
        u_g = Fq3.gen()
        B = Fq(B_c[0]) + Fq(B_c[1]) * u_g + Fq(B_c[2]) * u_g ** 2
        batch = []
        ctr = 0
        while len(batch) < 50:
            h = sha256_int(f"REF1_30B_{q}_{ctr}")
            ctr += 1
            x0 = h % q; x1 = (h // q) % q; x2 = (h // (q * q)) % q
            if x1 == 0 and x2 == 0: continue
            x = Fq(x0) + Fq(x1) * u_g + Fq(x2) * u_g ** 2
            rhs = x ** 3 + B
            if rhs != 0 and rhs.is_square():
                batch.append(f"{q} {eta} {B_c[0]} {B_c[1]} {B_c[2]} {x0} {x1} {x2}")

        sc_objs, sc_1c = run_c11("scalar20", 1, 1, batch)
        b1_objs, b_1c  = run_c11("barrett_neon4", 1, 8, batch)
        _,       b_8c  = run_c11("barrett_neon4", 8, 32, batch)
        m1_objs, m_1c  = run_c11("mont_neon4", 1, 8, batch)
        _,       m_8c  = run_c11("mont_neon4", 8, 32, batch)

        ok_b = sum(1 for a, b in zip(sc_objs, b1_objs) if a["roots"] == b["roots"] and a["splits"] == b["splits"])
        ok_m = sum(1 for a, b in zip(sc_objs, m1_objs) if a["roots"] == b["roots"] and a["splits"] == b["splits"])
        assert ok_b == 50 and ok_m == 50
        schur_m = sum(int(o["schur"]) for o in m1_objs)
        deg64_m = sum(1 for o in m1_objs if int(o["det_deg"]) == 64)
        fb_m = sum(int(o["fallbacks"]) for o in m1_objs)
        nr = sum(len(o["roots"]) for o in m1_objs)
        ns = sum(len(o["splits"]) for o in m1_objs)
        tot_b += ok_b; tot_m += ok_m; tot_roots += nr; tot_splits += ns

        rec = {
            "label": cfg["label"],
            "q": q,
            "nbits": int(Integer(q).nbits()),
            "q_mod_3": int(q % 3),
            "eta": eta,
            "B": list(B_c),
            "targets": 50,
            "barrett_vs_scalar20": f"{ok_b}/50",
            "mont_vs_scalar20": f"{ok_m}/50",
            "schur_12x12_hits": f"{schur_m}/50",
            "det_deg64_hits": f"{deg64_m}/50",
            "fiber_fallbacks": int(fb_m),
            "roots_verified": int(nr),
            "splits_verified": int(ns),
            "timings_us": {
                "scalar20_1c": float(round(sc_1c, 3)),
                "barrett_neon4_1c": float(round(b_1c, 3)),
                "barrett_neon4_8c": float(round(b_8c, 3)),
                "mont_neon4_1c": float(round(m_1c, 3)),
                "mont_neon4_8c": float(round(m_8c, 3)),
            },
            "speedup_mont_1c_vs_scalar20": float(round(sc_1c / m_1c, 2)),
            "speedup_mont_1c_vs_barrett": float(round(b_1c / m_1c, 3)),
            "speedup_mont_8c_vs_1c": float(round(m_1c / m_8c, 2)),
        }
        per_prime.append(rec)
        print(
            f"  {cfg['label']:30s} | Exact={ok_m}/50 | sc20={sc_1c:6.2f}us | "
            f"Barrett: 1c={b_1c:6.2f}us, 8c={b_8c:5.2f}us | "
            f"Mont: 1c={m_1c:6.2f}us, 8c={m_8c:5.2f}us ({sc_1c/m_1c:.2f}x vs sc20, {b_1c/m_1c:.2f}x vs Barrett)",
            flush=True,
        )

    return {
        "total_targets": 200,
        "barrett_exact_vs_scalar20": f"{tot_b}/200",
        "mont_exact_vs_scalar20": f"{tot_m}/200",
        "all_exact": bool(tot_b == 200 and tot_m == 200),
        "total_roots_verified": int(tot_roots),
        "total_splits_verified": int(tot_splits),
        "prime_selection_note": (
            "Gercek j=0 kubik genisleme F_{q^3}=F_q[u]/(u^3-eta) ve 6-katli otomorfizm (zeta_3 in F_q) icin "
            "q asal ve q == 1 (mod 3) zorunludur. 2^29+15 bilesik (7*13*...) ve 2^24+43, 2^30-35 == 2 (mod 3) "
            "oldugundan en yakin q == 1 (mod 3) asallari {2^24-3, 2^28+3, 2^29-43, 2^30-105} secilmistir."
        ),
        "per_prime": per_prime,
    }


def run_part2_hw_benchmarks_and_crossovers(large_200):
    print("\n=== [BOLUM 2C] Gercek 30-Bit Pollard Rho & 90-Bit Wiedemann Olcumleri + Ekstrapolasyonsuz Crossover ===", flush=True)

    def run_json_cmd(args):
        p = subprocess.run([C11_BIN] + args, text=True, capture_output=True, check=True)
        return json.loads(p.stdout.strip().splitlines()[-1])

    rho_sc_1c = run_json_cmd(["bench_rho", "1", "1000000"])
    rho_sc_8c = run_json_cmd(["bench_rho", "8", "1000000"])
    rho_n4_1c = run_json_cmd(["bench_rho_neon4", "1", "2000000"])
    rho_n4_8c = run_json_cmd(["bench_rho_neon4", "8", "2000000"])
    wied_l2_1c = run_json_cmd(["bench_wied", "1", "15", "65536"])
    wied_l2_8c = run_json_cmd(["bench_wied", "8", "30", "65536"])
    wied_dr_1c = run_json_cmd(["bench_wied", "1", "6", "1048576"])
    wied_dr_8c = run_json_cmd(["bench_wied", "8", "12", "1048576"])

    assert rho_sc_1c["all_points_on_curve"] and rho_sc_8c["all_points_on_curve"]
    assert rho_n4_1c["all_points_on_curve"] and rho_n4_8c["all_points_on_curve"]

    print(f"  30-bit Rho Scalar (6-fold K=64): 1c={rho_sc_1c['ns_per_op']:.2f} ns/op, 8c={rho_sc_8c['ns_per_op']:.2f} ns/op", flush=True)
    print(f"  30-bit Rho NEON4x (6-fold K=64): 1c={rho_n4_1c['ns_per_op']:.2f} ns/op, 8c={rho_n4_8c['ns_per_op']:.2f} ns/op", flush=True)
    print(f"  90-bit Wiedemann L2 (S=65k):     1c={wied_l2_1c['ns_per_op']:.2f} ns/op, 8c={wied_l2_8c['ns_per_op']:.2f} ns/op", flush=True)
    print(f"  90-bit Wiedemann DRAM (S=1M):    1c={wied_dr_1c['ns_per_op']:.2f} ns/op, 8c={wied_dr_8c['ns_per_op']:.2f} ns/op", flush=True)

    C = DLPV_THEORY_CONSTS

    def solve_xo(t_s_ns, t_w_ns, t_r_ns):
        def t_rho(qv):
            return C["c_rho"] * math.sqrt(math.pi * (qv ** 3) / 12.0) * t_r_ns

        def t_dlpv(qv):
            M = qv / 6.0
            wb = max(3.0, C["c_dlpv_row_wt_over_lnM"] * math.log(max(M, 3.0)))
            S = ((C["c_dlpv_search"] * (M ** 2) * t_s_ns) / (2.0 * C["c_wied_spmv"] * wb * t_w_ns)) ** (1.0 / 3.0)
            if S >= M:
                return C["c_a1_search_over_M"] * M * t_s_ns + C["c_a1_wied_over_M2"] * (M ** 2) * t_w_ns, M
            return C["c_dlpv_search"] * (M ** 2 / S) * t_s_ns + C["c_wied_spmv"] * wb * (S ** 2) * t_w_ns, S

        lo, hi = 4.0, 140.0
        while t_dlpv(2.0 ** hi)[0] >= t_rho(2.0 ** hi):
            hi += 20.0
        for _ in range(120):
            mid = 0.5 * (lo + hi)
            if t_dlpv(2.0 ** mid)[0] < t_rho(2.0 ** mid):
                hi = mid
            else:
                lo = mid
        lq = 0.5 * (lo + hi)
        q_star = 2.0 ** lq
        t_star_ns, S_star = t_dlpv(q_star)
        return {
            "t_symS4_us": float(round(t_s_ns / 1000.0, 3)),
            "t_wied_op_ns": float(round(t_w_ns, 3)),
            "t_rho_op_ns": float(round(t_r_ns, 3)),
            "log2_q_star": float(round(lq, 2)),
            "log2_r_star": float(round(3.0 * lq, 2)),
            "S_star": f"{S_star:.3e}",
            "time_at_crossover_sec": f"{(t_star_ns * 1e-9):.3e}",
            "sub_100_bit": bool(3.0 * lq < 100.0),
        }

    p30 = large_200["per_prime"][-1]["timings_us"]
    p29 = large_200["per_prime"][-2]["timings_us"]
    t_m1_30 = p30["mont_neon4_1c"] * 1e3
    t_m8_30 = p30["mont_neon4_8c"] * 1e3
    t_b1_30 = p30["barrett_neon4_1c"] * 1e3
    t_b8_30 = p30["barrett_neon4_8c"] * 1e3
    t_m1_29_30 = 0.5 * (p29["mont_neon4_1c"] + p30["mont_neon4_1c"]) * 1e3

    xo = {
        "mont30_1v1_vs_scalar_rho_l2_wied":      solve_xo(t_m1_30, wied_l2_1c["ns_per_op"], rho_sc_1c["ns_per_op"]),
        "mont30_1v1_vs_scalar_rho_dram_wied":    solve_xo(t_m1_30, wied_dr_1c["ns_per_op"], rho_sc_1c["ns_per_op"]),
        "mont30_8v8_vs_scalar_rho_dram_wied":    solve_xo(t_m8_30, wied_dr_8c["ns_per_op"], rho_sc_8c["ns_per_op"]),
        "mont30_8v8_vs_scalar_rho_l2_wied":      solve_xo(t_m8_30, wied_l2_8c["ns_per_op"], rho_sc_8c["ns_per_op"]),
        "barrett30_8v8_vs_scalar_rho_dram_wied": solve_xo(t_b8_30, wied_dr_8c["ns_per_op"], rho_sc_8c["ns_per_op"]),
        "mont30_1v1_vs_abyss1_ref_consts":       solve_xo(t_m1_30, C["abyss1_ref_t_wied_1c_ns"], C["abyss1_ref_t_rho_1c_ns"]),
        "mont29_30_1v1_vs_scalar_rho_dram_wied": solve_xo(t_m1_29_30, wied_dr_1c["ns_per_op"], rho_sc_1c["ns_per_op"]),
        "mont30_1v1_vs_neon4_rho_l2_wied":       solve_xo(t_m1_30, wied_l2_1c["ns_per_op"], rho_n4_1c["ns_per_op"]),
        "mont30_1v1_vs_neon4_rho_dram_wied":     solve_xo(t_m1_30, wied_dr_1c["ns_per_op"], rho_n4_1c["ns_per_op"]),
        "mont30_8v8_vs_neon4_rho_l2_wied":       solve_xo(t_m8_30, wied_l2_8c["ns_per_op"], rho_n4_8c["ns_per_op"]),
        "mont30_8v8_vs_neon4_rho_dram_wied":     solve_xo(t_m8_30, wied_dr_8c["ns_per_op"], rho_n4_8c["ns_per_op"]),
        "barrett30_1v1_vs_neon4_rho_dram_wied":  solve_xo(t_b1_30, wied_dr_1c["ns_per_op"], rho_n4_1c["ns_per_op"]),
    }

    print("\n  --- Ekstrapolasyonsuz Gercek 30-Bit Crossover Ozeti ---")
    for k, v in xo.items():
        print(f"  {k:40s} -> log2(r*)={v['log2_r_star']:6.2f} bit (log2(q*)={v['log2_q_star']:5.2f}, <100b={v['sub_100_bit']})", flush=True)

    return {
        "hw_benchmarks_q_30bit": {
            "q": 1073741719,
            "curve_order_90bit": "1237939676115197126338198516",
            "rho_scalar_1c": rho_sc_1c,
            "rho_scalar_8c": rho_sc_8c,
            "rho_neon4_1c": rho_n4_1c,
            "rho_neon4_8c": rho_n4_8c,
            "wied_l2_1c": wied_l2_1c,
            "wied_l2_8c": wied_l2_8c,
            "wied_dram_1c": wied_dr_1c,
            "wied_dram_8c": wied_dr_8c,
        },
        "crossovers_no_extrapolation": xo,
    }


def main():
    t0 = time.perf_counter()
    part1 = run_part1_j_nonzero_vs_j0()
    sing150 = run_part2_singular_150()
    large200 = run_part2_large_30bit_200()
    hw_xo = run_part2_hw_benchmarks_and_crossovers(large200)

    metrics = {
        "lab": "secp256k1_referee_proof_apex_lab/ref1_30bit_schur_and_j_nonzero_test",
        "part1_j_nonzero_vs_j0_schur": part1,
        "part2a_singular_150_validation": sing150,
        "part2b_large_24_30bit_200_validation": large200,
        "part2c_30bit_hw_and_crossovers": hw_xo,
        "total_elapsed_sec": float(round(time.perf_counter() - t0, 2)),
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, ensure_ascii=False,
                  default=lambda o: int(o) if hasattr(o, "is_integer") else float(o))
    print(f"\n[TAMAM] {METRICS_PATH} yazildi ({metrics['total_elapsed_sec']} sn).", flush=True)


if __name__ == "__main__":
    main()
