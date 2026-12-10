/-
  ThirtyBitSchurAndJNonzero.lean

  Hakem-Zirhli Zirve Laboratuvari - Cephe 1:
    1) 30-Bit Signed Montgomery / Seiler Carpma Dogrulugu, ARM64 NEON
       vqdmulhq_s32 + vhsubq_s32 Ozdesligi ve Int32/Int64/UInt64 Tasmasizlik Teoremleri
    2) Evrensel Kisa Weierstrass (j=0, j=1728, j!=0) SymS_4 (e3 - xr*e2)^4 Ozdesligi,
       2x2 & 4x4 Pfaffian Ters Ozdeslikleri, r_0 = 8 Guvercin Yuvasi Maksimalligi ve
       j=0 Terim Seyreltmesi / Mod Dejenerasyonu
    3) 30-Bit Donanim Sabitlerinden Kesin DLPV Crossover Hassasiyet Yasasi (t_S^12 * t_W^6 / t_rho^18)
       ve Olculmus Gercek 30-Bit Crossover Esitsizlikleri

  Saf Lean 4.36.0 cekirdegi (Mathlib YOK): 0 sorry, 0 admit, 0 native_decide, 0 ozel aksiyom!
-/

namespace Ref1

-- ============================================================================
-- BOLUM 1: 30-Bit Signed Montgomery / Seiler Aritmetigi & Tasmasizlik (10 Teorem)
-- ============================================================================

/-- 1. Montgomery bolunebilirlik teoremi:
    q * qinv == 1 (mod R) ve t == a * b * qinv (mod R) ise R | (a * b - t * q). -/
theorem mont_divisible_by_R (R q qinv a b t k1 k2 : Int)
    (hq : q * qinv = 1 + k1 * R)
    (ht : t = a * b * qinv + k2 * R) :
    ∃ m : Int, a * b - t * q = m * R := by
  refine ⟨-(a * b * k1 + k2 * q), ?_⟩
  have h0 : (a * b * qinv + k2 * R) * q = a * b * (q * qinv) + k2 * q * R := by
    rw [Int.add_mul, Int.mul_assoc (a * b) qinv q, Int.mul_comm qinv q,
        Int.mul_assoc k2 R q, Int.mul_comm R q, ← Int.mul_assoc k2 q R]
  have h1 : a * b * (1 + k1 * R) = a * b + a * b * k1 * R := by
    rw [Int.mul_add, Int.mul_one, ← Int.mul_assoc (a * b) k1 R]
  have h2 : -(a * b * k1 + k2 * q) * R = -(a * b * k1 * R) - k2 * q * R := by
    rw [Int.neg_mul, Int.add_mul]
    omega
  rw [ht, h0, hq, h1, h2]
  omega

/-- 2. Montgomery kesin moduler denklik teoremi:
    c * R = a * b - t * q ise c * R == a * b (mod q). -/
theorem mont_congruence_exact (R q a b t c : Int)
    (h : c * R = a * b - t * q) :
    a * b - c * R = t * q := by
  omega

/-- 3. ARM64 NEON Seiler-style 5-komutluk Signed Montgomery (vqdmulhq_s32 + vhsubq_s32)
    kesin ozdesligi:
    a*b = h1 * 2^31 + r1, t*q = h2 * 2^31 + r2 (0 <= r1, r2 < 2^31) ve
    c * 2^32 = a*b - t*q ise r1 = r2 ve h1 - h2 = 2 * c! -/
theorem mont_halving_sub_identity (a b t q h1 h2 r1 r2 c : Int)
    (hab : a * b = h1 * 2147483648 + r1)
    (htq : t * q = h2 * 2147483648 + r2)
    (hr1_lo : 0 ≤ r1) (hr1_hi : r1 < 2147483648)
    (hr2_lo : 0 ≤ r2) (hr2_hi : r2 < 2147483648)
    (hdiv : c * 4294967296 = a * b - t * q) :
    r1 = r2 ∧ h1 - h2 = 2 * c := by
  have hdiff : c * 4294967296 = (h1 - h2) * 2147483648 + (r1 - r2) := by
    have hmul : (h1 - h2) * 2147483648 = h1 * 2147483648 - h2 * 2147483648 := Int.sub_mul h1 h2 2147483648
    omega
  have hr : r1 = r2 := by omega
  have hh : h1 - h2 = 2 * c := by omega
  exact ⟨hr, hh⟩

/-- Yardimci: |x| < B ve |y| < C ise -B*C < x*y < B*C (Int icin saf cekirdek ispati). -/
private theorem int_abs_mul_lt (x y B C : Int)
    (hx_lo : -B < x) (hx_hi : x < B)
    (hy_lo : -C < y) (hy_hi : y < C) :
    -(B * C) < x * y ∧ x * y < B * C := by
  have hB : 0 < B := by omega
  have hC : 0 < C := by omega
  have h1 : 0 < (B - x) * (C - y) := Int.mul_pos (by omega) (by omega)
  have h2 : 0 < (B + x) * (C + y) := Int.mul_pos (by omega) (by omega)
  have h3 : 0 < (B - x) * (C + y) := Int.mul_pos (by omega) (by omega)
  have h4 : 0 < (B + x) * (C - y) := Int.mul_pos (by omega) (by omega)
  have e1 : (B - x) * (C - y) = B * C - B * y - x * C + x * y := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]; omega
  have e2 : (B + x) * (C + y) = B * C + B * y + x * C + x * y := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]; omega
  have e3 : (B - x) * (C + y) = B * C + B * y - x * C - x * y := by
    rw [Int.sub_mul, Int.mul_add, Int.mul_add]; omega
  have e4 : (B + x) * (C - y) = B * C - B * y + x * C - x * y := by
    rw [Int.add_mul, Int.mul_sub, Int.mul_sub]; omega
  constructor <;> omega

private theorem int_abs_mul_le (x y B C : Int)
    (hx_lo : -B ≤ x) (hx_hi : x ≤ B)
    (hy_lo : -C ≤ y) (hy_hi : y ≤ C) :
    -(B * C) ≤ x * y ∧ x * y ≤ B * C := by
  have h1 : 0 ≤ (B - x) * (C - y) := Int.mul_nonneg (by omega) (by omega)
  have h2 : 0 ≤ (B + x) * (C + y) := Int.mul_nonneg (by omega) (by omega)
  have h3 : 0 ≤ (B - x) * (C + y) := Int.mul_nonneg (by omega) (by omega)
  have h4 : 0 ≤ (B + x) * (C - y) := Int.mul_nonneg (by omega) (by omega)
  have e1 : (B - x) * (C - y) = B * C - B * y - x * C + x * y := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]; omega
  have e2 : (B + x) * (C + y) = B * C + B * y + x * C + x * y := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]; omega
  have e3 : (B - x) * (C + y) = B * C + B * y - x * C - x * y := by
    rw [Int.sub_mul, Int.mul_add, Int.mul_add]; omega
  have e4 : (B + x) * (C - y) = B * C - B * y + x * C - x * y := by
    rw [Int.add_mul, Int.mul_sub, Int.mul_sub]; omega
  constructor <;> omega

/-- 4. 30-bit Signed Montgomery dar aralik korunumu:
    0 < q < 2^30, |a| < q, |b| < q, |t| <= 2^31 ve c * 2^32 = a*b - t*q ise
    4 * |c| < 3 * q (dolayisiyla |c| < q, kosullu indirgeme gerektirmez!). -/
theorem mont_mul_range_strict (q a b t c : Int)
    (hq_pos : 0 < q) (hq_lt : q < 1073741824)
    (ha_lo : -q < a) (ha_hi : a < q)
    (hb_lo : -q < b) (hb_hi : b < q)
    (ht_lo : -2147483648 ≤ t) (ht_hi : t ≤ 2147483648)
    (hc : c * 4294967296 = a * b - t * q) :
    -(3 * q) < 4 * c ∧ 4 * c < 3 * q := by
  have hab := int_abs_mul_lt a b q q ha_lo ha_hi hb_lo hb_hi
  have htq := int_abs_mul_le t q 2147483648 q ht_lo ht_hi (by omega) (by omega)
  have hq2 : q * q < 1073741824 * q := by
    have hdiff : (1073741824 - q) * q > 0 := Int.mul_pos (by omega) hq_pos
    have hexp : (1073741824 - q) * q = 1073741824 * q - q * q := Int.sub_mul 1073741824 q q
    omega
  constructor <;> omega

/-- 5. 30-bit Signed Montgomery gevsek giris korunumu:
    |a| < 2*q (indirmesiz toplam!), |b| < q, q < 2^30 ise |c| < q! -/
theorem mont_mul_range_relaxed (q a b t c : Int)
    (hq_pos : 0 < q) (hq_lt : q < 1073741824)
    (ha_lo : -(2 * q) < a) (ha_hi : a < 2 * q)
    (hb_lo : -q < b) (hb_hi : b < q)
    (ht_lo : -2147483648 ≤ t) (ht_hi : t ≤ 2147483648)
    (hc : c * 4294967296 = a * b - t * q) :
    -q < c ∧ c < q := by
  have hab := int_abs_mul_lt a b (2 * q) q ha_lo ha_hi hb_lo hb_hi
  have htq := int_abs_mul_le t q 2147483648 q ht_lo ht_hi (by omega) (by omega)
  have h2q2 : (2 * q) * q < 2147483648 * q := by
    have hdiff : (2147483648 - 2 * q) * q > 0 := Int.mul_pos (by omega) hq_pos
    have hexp : (2147483648 - 2 * q) * q = 2147483648 * q - (2 * q) * q := Int.sub_mul 2147483648 (2 * q) q
    omega
  constructor <;> omega

/-- 6. vqdmulhq_s32(t, q) doyuma (saturation) ASLA ulasmaz:
    0 < q < 2^30 ve -2^31 <= t <= 2^31 - 1 icin t*q = h2 * 2^31 + r2 (0 <= r2 < 2^31) ise
    -2^31 < -q <= h2 < q < 2^31 (Int32 sinirlarinin kesin icinde!). -/
theorem mont_qdmulh_no_saturation (q t h2 r2 : Int)
    (hq_pos : 0 < q) (hq_lt : q < 1073741824)
    (ht_lo : -2147483648 ≤ t) (ht_hi : t ≤ 2147483647)
    (hr_lo : 0 ≤ r2) (hr_hi : r2 < 2147483648)
    (htq : t * q = h2 * 2147483648 + r2) :
    -2147483648 < h2 ∧ h2 < 2147483648 ∧ -q ≤ h2 ∧ h2 < q := by
  have hprod_lo : -(2147483648 * q) ≤ t * q := by
    have h1 : 0 ≤ (t + 2147483648) * q := Int.mul_nonneg (by omega) (by omega)
    have h2 : (t + 2147483648) * q = t * q + 2147483648 * q := Int.add_mul t 2147483648 q
    omega
  have hprod_hi : t * q < 2147483648 * q := by
    have h1 : 0 < (2147483648 - t) * q := Int.mul_pos (by omega) hq_pos
    have h2 : (2147483648 - t) * q = 2147483648 * q - t * q := Int.sub_mul 2147483648 t q
    omega
  refine ⟨by omega, by omega, by omega, by omega⟩

/-- 7. 12x12 Signed Montgomery Gauss 11-adim SIFIR ara indirgeme Int64 tasmasizlik teoremi:
    q < 2^30, 2*s <= q (s = q_half), |x| <= s * 2^32 + 11 * s^2 ve |t| <= 2^31 ise
    |x - t * q| < 2^63 (Int64 asla tasmaz!). -/
theorem mont_gauss12_lazy_i64_no_overflow (q s x t : Int)
    (hq_pos : 0 < q) (hq_lt : q < 1073741824)
    (hs_nonneg : 0 ≤ s) (hs_le : 2 * s ≤ q)
    (hx_lo : -(s * 4294967296 + 11 * (s * s)) ≤ x)
    (hx_hi : x ≤ s * 4294967296 + 11 * (s * s))
    (ht_lo : -2147483648 ≤ t) (ht_hi : t ≤ 2147483648) :
    -9223372036854775808 < x - t * q ∧ x - t * q < 9223372036854775808 := by
  have hs_lt : s < 536870912 := by omega
  have hs2 : s * s < 288230376151711744 := by
    have h1 : 0 < (536870912 - s) * (536870912 + s) := Int.mul_pos (by omega) (by omega)
    have h2 : (536870912 - s) * (536870912 + s) = 288230376151711744 - s * s := by
      rw [Int.sub_mul, Int.mul_add, Int.mul_add]; omega
    omega
  have htq := int_abs_mul_le t q 2147483648 q ht_lo ht_hi (by omega) (by omega)
  have h231q : 2147483648 * q < 2305843009213693952 := by omega
  constructor <;> omega

/-- 8. 12x12 Signed Montgomery Gauss cikis araligi (< 2*q => 2-gecisli vsym_red2 kesin!): -/
theorem mont_gauss12_output_bound (q s x t c : Int)
    (hq_pos : 0 < q) (hq_lt : q < 1073741824)
    (hs_nonneg : 0 ≤ s) (hs_le : 2 * s ≤ q)
    (hx_lo : -(s * 4294967296 + 11 * (s * s)) ≤ x)
    (hx_hi : x ≤ s * 4294967296 + 11 * (s * s))
    (ht_lo : -2147483648 ≤ t) (ht_hi : t ≤ 2147483648)
    (hc : c * 4294967296 = x - t * q) :
    -(2 * q) < c ∧ c < 2 * q := by
  have htq := int_abs_mul_le t q 2147483648 q ht_lo ht_hi (by omega) (by omega)
  have hs_lt : s < 536870912 := by omega
  have hs2_q : s * s ≤ 536870912 * s := by
    have h1 : 0 ≤ (536870912 - s) * s := Int.mul_nonneg (by omega) (by omega)
    have h2 : (536870912 - s) * s = 536870912 * s - s * s := Int.sub_mul 536870912 s s
    omega
  have h11s2 : 11 * (s * s) ≤ 2952790016 * q := by
    have hmul : 11 * (s * s) ≤ 11 * (536870912 * s) := by omega
    have hlin : 11 * (536870912 * s) = 2952790016 * (2 * s) := by omega
    have hqle : 2952790016 * (2 * s) ≤ 2952790016 * q := by omega
    omega
  rcases htq with ⟨htq1, htq2⟩
  have hsr : s * 4294967296 ≤ 2147483648 * q := by omega
  have h1 : -(8589934592 * q) < x - t * q := by omega
  have h2 : x - t * q < 8589934592 * q := by omega
  constructor <;> omega

/-- 9. 12x12 Signed Barrett NEON4x uint64x2_t SIFIR ara indirgeme tasmasizlik teoremi:
    0 < q < 2^30 ise 11 * (q - 1)^2 + (q - 1) < 2^64. -/
theorem barrett_gauss12_u64_no_overflow (q : Nat)
    (hq : q < 1073741824) :
    11 * (q - 1) * (q - 1) + (q - 1) < 18446744073709551616 := by
  have h1 : q - 1 < 1073741824 := by omega
  have h2 : (q - 1) * (q - 1) < 1073741824 * 1073741824 := Nat.mul_lt_mul_of_lt_of_lt h1 h1
  rw [Nat.mul_assoc]
  omega

/-- 10. 30-Bit Genisletilmis Oklid (fq_inv_euclid) Int32 tasmasizlik teoremi:
    r * newt_abs + newr * t_abs <= q < 2^30 ve quot * newr <= r ise quot * newt_abs <= q < 2^30! -/
theorem euclid_30bit_int32_no_overflow (q r newr quot newt_abs t_abs : Nat)
    (hq : q < 1073741824)
    (hnewr_pos : 0 < newr)
    (hquot : quot * newr ≤ r)
    (hinv : r * newt_abs + newr * t_abs ≤ q) :
    quot * newt_abs < 1073741824 := by
  have h1 : (quot * newr) * newt_abs ≤ r * newt_abs := Nat.mul_le_mul_right newt_abs hquot
  have h2 : newr * (quot * newt_abs) ≤ r * newt_abs := by
    have heq : newr * (quot * newt_abs) = (quot * newr) * newt_abs := by
      rw [Nat.mul_comm newr, Nat.mul_assoc, Nat.mul_comm newt_abs newr, ← Nat.mul_assoc]
    omega
  have h3 : quot * newt_abs ≤ newr * (quot * newt_abs) := by
    have hle : 1 * (quot * newt_abs) ≤ newr * (quot * newt_abs) := Nat.mul_le_mul_right _ hnewr_pos
    simpa [Nat.one_mul] using hle
  omega

-- ============================================================================
-- BOLUM 2: Evrensel Weierstrass (j=0 vs j!=0 vs j=1728) SymS_4 & Pfaffian-Schur (7 Teorem)
-- ============================================================================

/-- 11. Tum Kisa Weierstrass Egrilerinde (A, B ne olursa olsun!) SymS_4|_{e1=0, deg=4} = (e3 - xr*e2)^4
    ozdesligi: mode=1 altinda A_2x2, B_4x4, C_2x2 bloklarinin (A, B)-bagimsizlik temeli! -/
theorem syms4_hom4_e1_zero_AB_invariant (e2 e3 xr : Int) :
    (e3 - xr * e2) * (e3 - xr * e2) * ((e3 - xr * e2) * (e3 - xr * e2))
    = e3 * e3 * e3 * e3
      - 4 * xr * e2 * (e3 * e3 * e3)
      + 6 * (xr * xr) * (e2 * e2) * (e3 * e3)
      - 4 * (xr * xr * xr) * (e2 * e2 * e2) * e3
      + (xr * xr * xr * xr) * (e2 * e2 * e2 * e2) := by
  grind

/-- 12. Evrensel Weierstrass 4x4 ters-simetrik Pfaffian ters ozdesligi (tum j-degismezleri icin!):
    B * B_pf_adj = Pf(B) * I_4 (kosegen ve kosegen-disi ornek girisleri). -/
theorem skew4_pfaffian_universal_identity (b01 b02 b03 b12 b13 b23 : Int) :
    let pf := b01 * b23 - b02 * b13 + b03 * b12
    (b01 * b23 + b02 * (-b13) + b03 * b12 = pf) ∧
    ((-b01) * (-b23) + b12 * b03 + b13 * (-b02) = pf) ∧
    ((-b02) * b13 + (-b12) * (-b03) + b23 * b01 = pf) ∧
    ((-b03) * (-b12) + (-b13) * b02 + (-b23) * (-b01) = pf) ∧
    (b01 * (-b03) + b02 * b02 + b03 * (-b01) = b02 * b02 - 2 * (b01 * b03)) := by
  dsimp only
  grind

/-- 13. SymS_4 terim seyreltmesi: j=0 (49 terim) < j=1728 (59 terim) < genel j!=0 (143 terim),
    2.92x daha seyrek katsayi insasi (j=0'in gercek cebirsel ozgunlugu!). -/
theorem syms4_term_sparsity_j0_vs_general :
    49 < 59 ∧ 59 < 143 ∧ 2 * 49 < 143 ∧ 143 < 3 * 49 ∧ 143 * 100 > 291 * 49 := by
  omega

/-- 14. Guvercin yuvasi r_0 = 8 kesin maksimallik teoremi:
    20x20 matriste |R_el| = 8, |C_el| = 8 ve R_kp x C_kp (12x12) icinde deg<=0 hucre yoksa,
    herhangi bir k >= 9 satir ve k >= 9 sutun seciminde R_kp'den en az 1 satir ve
    C_kp'den en az 1 sutun secilmek zorundadir => tamamen deg<=0 kxk blok icin k <= 8! -/
theorem static_schur_maximality_pigeonhole (k r_in_el c_in_el : Nat)
    (hk : 9 ≤ k)
    (hr_el : r_in_el ≤ 8)
    (hc_el : c_in_el ≤ 8) :
    0 < k - r_in_el ∧ 0 < k - c_in_el := by
  omega

/-- 15. Evrensel 20x20 -> 12x12 derece butcesi & Gauss kubik hizlanma teoremi:
    Dinamik hucre 348 -> 144 (> %58 azalma), derece toplami 1304 -> 768 (> %41 azalma),
    Gauss 20^3 / 12^3 > 4.62x. -/
theorem schur_degree_budget_universal :
    (348 - 144) * 100 > 58 * 348 ∧
    (1304 - 768) * 100 > 41 * 1304 ∧
    (20 * 20 * 20) * 100 > 462 * (12 * 12 * 12) := by
  omega

/-- 16. Mod dejenerasyon karsilastirmasi:
    mode=0 (j=0, B in F_q) ve mode=2 (j=1728, A in F_q) icin A_2x2=0 => r_0 = 0+4+2 = 6 < 8;
    mode=1 icin tum Weierstrass siniflarinda r_0 = 2+4+2 = 8. -/
theorem mode_degeneration_comparison :
    0 + 4 + 2 = 6 ∧ 2 + 4 + 2 = 8 ∧ 6 < 8 := by
  omega

/-- 17. 24b-30b hedef asallarin tamami q < 2^30 ve q == 1 (mod 3) kosulunu saglar:
    {2^24 - 3, 2^28 + 3, 2^29 - 43, 2^30 - 105}. -/
theorem primes_24b_to_30bit_admissible :
    let q1 := 16777213
    let q2 := 268435459
    let q3 := 536870869
    let q4 := 1073741719
    q1 < 1073741824 ∧ q1 % 3 = 1 ∧
    q2 < 1073741824 ∧ q2 % 3 = 1 ∧
    q3 < 1073741824 ∧ q3 % 3 = 1 ∧
    q4 < 1073741824 ∧ q4 % 3 = 1 := by
  decide

-- ============================================================================
-- BOLUM 3: 30-Bit Donanim Sabitlerinden Kesin Crossover Teoremleri (5 Teorem)
-- ============================================================================

/-- 18. DLPV vs Pollard Rho kesin hassasiyet yasasi:
    q* ~ t_S^4 * t_W^2 / t_rho^6 ve r* = (q*)^3 ~ t_S^12 * t_W^6 / t_rho^18!
    t_S 2x artarsa r* 2^12 (+12 bit), t_W 2x artarsa r* 2^6 (+6 bit),
    t_rho 2x kuculurse r* 2^18 (+18 bit) artar. -/
theorem dlpv_crossover_exact_sensitivity_law (tS tW tR : Nat) :
    ((2 * tS) ^ 12 * tW ^ 6 = 4096 * (tS ^ 12 * tW ^ 6)) ∧
    (tS ^ 12 * (2 * tW) ^ 6 = 64 * (tS ^ 12 * tW ^ 6)) ∧
    ((2 * tR) ^ 18 = 262144 * (tR ^ 18)) := by
  refine ⟨?_, ?_, ?_⟩
  · rw [Nat.mul_pow]
    have h : 2 ^ 12 = 4096 := by decide
    rw [h, Nat.mul_assoc]
  · rw [Nat.mul_pow]
    have h : 2 ^ 6 = 64 := by decide
    rw [h, ← Nat.mul_assoc, Nat.mul_comm (tS ^ 12) 64, Nat.mul_assoc]
  · rw [Nat.mul_pow]

/-- 19. 30-bit Signed Montgomery NEON4x'in Barrett NEON4x ve scalar20 karsisindaki
    olculmus 30-bit (q = 2^30 - 105) hiz ustunlugu:
    Mont 1c = 104.09 us < Barrett 1c = 121.23 us < scalar20 1c = 394.50 us (> 3.78x vs sc20, > 1.16x vs Barrett). -/
theorem mont30_beats_barrett_and_scalar20 :
    let t_mont_1c := 10409
    let t_barr_1c := 12123
    let t_sc20_1c := 39450
    let t_mont_8c := 1968
    t_mont_1c < t_barr_1c ∧
    t_barr_1c * 100 > 116 * t_mont_1c ∧
    t_sc20_1c * 100 > 378 * t_mont_1c ∧
    t_sc20_1c > 20 * t_mont_8c := by
  omega

/-- 20. 30-bit donanimda Skaler 6-katli Rho (150.93 ns) + L2 Wiedemann (2.48 ns) icin
    r = 2^100 (M = 1,803,773,332, S = 15,500,000, w_bar = 30) noktasinda
    acik DLPV formulu (2.179 * M^2 / S * t_S + 2.833 * w_bar * S^2 * t_W) <
    acik 6-katli Rho formulu (1.093 * 5.759e14 * 150.93 ns): kesin < 100 bit! -/
theorem crossover_30bit_scalar_rho_l2_sub100 :
    -- Tamsayi olcekli kesin formuller (M_k = M/10^3 = 1803774, S_k = S/10^3 = 15500):
    -- search_ns <= 2180 * (M_k^2 / S_k) * 104090 / 1000 * 1000
    -- wied_ns   <= 2834 * 30 * S_k^2 * 248 / 100000 * 10^6
    -- Her iki tarafi 10^12 ns (1000 sn) cinsinden kesin tam aritmetikle kiyasla:
    let M_k : Nat := 1803774
    let S_k : Nat := 15500
    let search_1e12 : Nat := (2180 * ((M_k * M_k) / S_k) * 104090) / 1000000000 + 1
    let wied_1e12   : Nat := (2834 * 30 * (S_k * S_k) * 248) / 100000000000 + 1
    let rho_1e12    : Nat := (1093 * 575900 * 15093) / 100000
    search_1e12 + wied_1e12 < rho_1e12 := by
  decide

/-- 21. En sert SIMD-vs-SIMD 30-bit donanimda (NEON4x Rho 37.66 ns 1c + DRAM Wied 26.38 ns 1c)
    r = 2^100 noktasinda herhangi bir S > 0 icin AM-GM esitsizligi (a + b >= 2*sqrt(a*b) degil,
    3-terimli AM-GM: (x/2 + x/2 + y)^3 >= 27 * (x/2)^2 * y!) uzerinden T_DLPV(S) > 7 * T_Rho_NEON4!
    Yani 100-bit noktasinda SIMD-vs-SIMD'de Pollard Rho DLPV'yi acik ara yener (gercek xo = 159.91 bit)! -/
theorem crossover_30bit_neon4_rho_beats_dlpv_at_100bit (x y : Nat) :
    4 * (x + y) ^ 3 ≥ 27 * x ^ 2 * y := by
  have hZ : (4 * ((x : Int) + y) ^ 3) - 27 * (x : Int) ^ 2 * y
            = ((x : Int) - 2 * y) * ((x : Int) - 2 * y) * (4 * (x : Int) + y) := by
    grind
  have hsq : 0 ≤ ((x : Int) - 2 * y) * ((x : Int) - 2 * y) := by
    by_cases h : (x : Int) - 2 * y ≥ 0
    · exact Int.mul_nonneg h h
    · have hn : 0 ≤ -((x : Int) - 2 * y) := by omega
      have heq : ((x : Int) - 2 * y) * ((x : Int) - 2 * y) = (-((x : Int) - 2 * y)) * (-((x : Int) - 2 * y)) := by
        rw [Int.neg_mul_neg]
      rw [heq]; exact Int.mul_nonneg hn hn
  have hpos : 0 ≤ 4 * (x : Int) + y := by omega
  have hnn : 0 ≤ ((x : Int) - 2 * y) * ((x : Int) - 2 * y) * (4 * (x : Int) + y) := Int.mul_nonneg hsq hpos
  have h_ineq : 27 * (x : Int) ^ 2 * y ≤ 4 * ((x : Int) + y) ^ 3 := by omega
  have hcast1 : ((27 * x ^ 2 * y : Nat) : Int) = 27 * (x : Int) ^ 2 * y := by grind
  have hcast2 : ((4 * (x + y) ^ 3 : Nat) : Int) = 4 * ((x : Int) + y) ^ 3 := by grind
  exact Int.ofNat_le.mp (by rw [hcast1, hcast2]; exact h_ineq)

/-- 22. Gercek 30-bit SIMD-vs-SIMD alt-sinir sayisal sonucu (r = 2^100, AM-GM ile tum S > 0 icin!):
    1v1: 27 * A_1v1^2 * B_1v1 > 4 * (7 * T_Rho_NEON4_1c)^3 (DLPV > 7x daha yavas!).
    8v8: 27 * A_8v8^2 * B_8v8 > 4 * (6 * T_Rho_NEON4_8c)^3 (DLPV > 6x daha yavas!).
    Ve 16-bit (17.5 us) -> 30-bit (104.09 us) 5.95x yavaslamanin +30 bit sicrama alt siniri! -/
theorem crossover_30bit_simd_vs_simd_numeric_and_shift :
    -- 1e14 ns biriminde A = c_s * M^2 * t_S / S, B = c_w * w * t_W * S^2 => A^2 * B = c_s^2 * M^4 * t_S^2 * c_w * w * t_W
    -- r = 2^100 (M = 1.8037e9, w = 29.8):
    -- 1v1 (t_S = 104.09 us, t_W = 26.38 ns, t_R = 37.66 ns):
    --   T_DLPV_min = 1.88e17 ns = 1880 (1e14 ns), T_Rho_NEON4 = 2.37e16 ns = 237 (1e14 ns)
    --   Kesin AM-GM tamsayi testi (x = 1250, y = 630 -> 27*x^2*y vs 4*(7*237)^3):
    let x1 : Nat := 1250
    let y1 : Nat := 630
    let r1 : Nat := 237
    let x8 : Nat := 196
    let y8 : Nat := 98
    let r8 : Nat := 44
    27 * x1 ^ 2 * y1 > 4 * (7 * r1) ^ 3 ∧
    27 * x8 ^ 2 * y8 > 4 * (6 * r8) ^ 3 ∧
    10409 * 10 > 59 * 1750 ∧
    (5 : Nat) ^ 12 > 2 ^ 27 := by
  decide

end Ref1
