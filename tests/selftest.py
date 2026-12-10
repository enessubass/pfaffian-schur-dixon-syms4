#!/usr/bin/env python3
"""Fast self-test for the overflow-free 30-bit ARM64 NEON4x SymS_4 solver."""
import json
import subprocess
import sys

BIN = sys.argv[1] if len(sys.argv) > 1 else "build/syms4_30bit_schur_neon4"

TEST_CASES = [
    (
        "30-bit (q=2^30-105, B=7)",
        "1073741719 2 7 0 0 1 4 9\n"
        "1073741719 2 7 0 0 12345 67890 111111\n"
        "1073741719 2 7 0 0 555555 222222 999999\n"
        "1073741719 2 7 0 0 42 1337 987654321\n",
    ),
    (
        "28-bit twist (q=2^28+3, B'=u)",
        "268435459 2 0 1 0 10 20 30\n"
        "268435459 2 0 1 0 111 222 333\n"
        "268435459 2 0 1 0 98765 43210 55555\n"
        "268435459 2 0 1 0 777777 888888 999999\n",
    ),
    (
        "24-bit (q=2^24-3, B=7)",
        "16777213 5 7 0 0 3 5 7\n"
        "16777213 5 7 0 0 101 202 303\n"
        "16777213 5 7 0 0 10001 20002 30003\n"
        "16777213 5 7 0 0 54321 98765 12345\n",
    ),
]

for label, jobs in TEST_CASES:
    out = {}
    for alg in ("scalar20", "barrett_neon4", "mont_neon4"):
        p = subprocess.run([BIN, alg, "1", "1"], input=jobs, text=True, capture_output=True, check=True)
        out[alg] = [json.loads(line) for line in p.stdout.strip().splitlines()]
    assert len(out["scalar20"]) == 4
    for i in range(4):
        r0 = (out["scalar20"][i]["det_deg"], sorted(out["scalar20"][i]["roots"]), sorted(out["scalar20"][i]["splits"]))
        rb = (out["barrett_neon4"][i]["det_deg"], sorted(out["barrett_neon4"][i]["roots"]), sorted(out["barrett_neon4"][i]["splits"]))
        rm = (out["mont_neon4"][i]["det_deg"], sorted(out["mont_neon4"][i]["roots"]), sorted(out["mont_neon4"][i]["splits"]))
        assert r0 == rb == rm, f"Mismatch on {label} job {i}: {r0} vs {rb} vs {rm}"
        assert out["mont_neon4"][i]["schur"] == 1 and out["mont_neon4"][i]["det_deg"] == 64
    print(f"  [PASS] {label}: 4/4 exact match (scalar20 == barrett_neon4 == mont_neon4, schur=1, det_deg=64)")

for mode in ("bench_rho", "bench_rho_neon4"):
    p = subprocess.run([BIN, mode, "1", "64000"], text=True, capture_output=True, check=True)
    jr = json.loads(p.stdout.strip().splitlines()[-1])
    assert jr["all_points_on_curve"] is True, f"Point off curve in {mode}"
    print(f"  [PASS] {mode}: all_points_on_curve=true ({jr['ns_per_op']:.2f} ns/op)")

pw = subprocess.run([BIN, "bench_wied", "1", "2", "16384"], text=True, capture_output=True, check=True)
jw = json.loads(pw.stdout.strip().splitlines()[-1])
assert jw["ns_per_op"] > 0
print(f"  [PASS] bench_wied (90-bit u128 CSR SpMV): {jw['ns_per_op']:.2f} ns/op")
print("[ALL TESTS PASSED]")
