#!/usr/bin/env python3
"""Algebraic-seed (Legendre / Jacobi / skew-sym projections) + fast tabu benchmark for LABS."""
import ctypes
import json
import math
import multiprocessing as mp
import os
import random
import subprocess
import time
from pathlib import Path

WORK = Path.home() / "openphysics-submissions" / "p19-work"
SUB = WORK / "submission"
CHECK = WORK / "task_pkg" / "tasks" / "labs-bernasconi" / "tests" / "check.py"
SO_PATH = WORK / "seed_exp_tabu.so"


def exact_energy(bits):
    n, x = len(bits), int(bits, 2)
    return sum((n - k - 2 * ((x ^ (x >> k)) & ((1 << (n - k)) - 1)).bit_count()) ** 2 for k in range(1, n))


def merit_factor(n, E):
    return (n * n) / (2.0 * E)


def legendre_seq(p, zero_val=1):
    seq = [zero_val]
    exp = (p - 1) // 2
    for a in range(1, p):
        seq.append(1 if pow(a, exp, p) == 1 else -1)
    return seq


def jacobi_symbol(a, n):
    a %= n
    t = 1
    while a != 0:
        while a % 2 == 0:
            a //= 2
            r = n % 8
            if r == 3 or r == 5:
                t = -t
        a, n = n, a
        if a % 4 == 3 and n % 4 == 3:
            t = -t
        a %= n
    return t if n == 1 else 0


def jacobi_seq(n, zero_fill=1, div_fill=1):
    seq = []
    for a in range(n):
        j = jacobi_symbol(a, n)
        if j == 0:
            seq.append(zero_fill if a == 0 else div_fill)
        else:
            seq.append(j)
    return seq


def seq_to_bits(seq):
    return "".join("1" if v > 0 else "0" for v in seq)


def skew_project_left(bits):
    n = len(bits)
    m = (n + 1) // 2
    arr = list(bits)
    for i in range(m):
        j = n - 1 - i
        if j != i:
            v = arr[i]
            arr[j] = ("0" if v == "1" else "1") if (i & 1) else v
    return "".join(arr)


def skew_project_right(bits):
    n = len(bits)
    m = (n + 1) // 2
    arr = list(bits)
    for i in range(m):
        j = n - 1 - i
        if j != i:
            v = arr[j]
            arr[i] = ("0" if v == "1" else "1") if (i & 1) else v
    return "".join(arr)


def worker_sk(args):
    so_path, n, init_bits, sk_iters, mn, mx, seed, label = args
    t0 = time.time()
    lib = ctypes.CDLL(so_path)
    lib.tabu_sk_fast.argtypes = [
        ctypes.POINTER(ctypes.c_int8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
    ]
    lib.tabu_sk_fast.restype = ctypes.c_int64

    buf = (ctypes.c_int8 * n)()
    for i, ch in enumerate(init_bits):
        buf[i] = 1 if ch == "1" else -1
    E = int(lib.tabu_sk_fast(buf, n, sk_iters, mn, mx, seed))
    if E < 0:
        raise RuntimeError("C kernel energy verification mismatch in tabu_sk_fast!")
    bits = "".join("1" if buf[i] > 0 else "0" for i in range(n))
    assert E == exact_energy(bits), f"Python energy mismatch: {E} != {exact_energy(bits)}"
    return label, E, bits, time.time() - t0


def worker_full(args):
    so_path, n, init_bits, fu_iters, mn, mx, seed, label = args
    t0 = time.time()
    lib = ctypes.CDLL(so_path)
    lib.tabu_full_fast.argtypes = [
        ctypes.POINTER(ctypes.c_int8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
    ]
    lib.tabu_full_fast.restype = ctypes.c_int64

    buf = (ctypes.c_int8 * n)()
    for i, ch in enumerate(init_bits):
        buf[i] = 1 if ch == "1" else -1
    E = int(lib.tabu_full_fast(buf, n, fu_iters, mn, mx, seed))
    if E < 0:
        raise RuntimeError("C kernel energy verification mismatch in tabu_full_fast!")
    bits = "".join("1" if buf[i] > 0 else "0" for i in range(n))
    assert E == exact_energy(bits), f"Python energy mismatch: {E} != {exact_energy(bits)}"
    return label, E, bits, time.time() - t0


def save_and_verify(best_by_n):
    pay = {"version": 1, "sequences": [{"length": n, "bits": best_by_n[n][1]} for n in sorted(best_by_n)]}
    raw = json.dumps(pay, separators=(",", ":"))
    assert len(raw.encode("utf-8")) < 8192, f"sequences.json too large: {len(raw)}"
    tmp = SUB / ".sequences.json.tmp"
    tmp.write_text(raw)
    os.replace(tmp, SUB / "sequences.json")
    resp = subprocess.run(["python3", "-I", str(CHECK), str(SUB)], capture_output=True, text=True, check=True)
    return json.loads(resp.stdout.strip())


def generate_n451_candidates():
    n = 451
    cands = []  # (E, label, bits)
    seen = set()

    def add_cand(label, bits):
        if bits not in seen:
            seen.add(bits)
            cands.append((exact_energy(bits), label, bits))

    # 1. Legendre sequences from nearby primes
    for p in [439, 443, 449, 457, 461, 463]:
        for zv in [1, -1]:
            base = legendre_seq(p, zero_val=zv)
            for shift in range(p):
                if p >= n:
                    seq = [base[(shift + i) % p] for i in range(n)]
                else:
                    # cyclic wraparound extension to length n
                    seq = [base[(shift + i) % p] for i in range(n)]
                add_cand(f"Leg(p={p},z={zv},s={shift})", seq_to_bits(seq))

    # 2. Jacobi symbol sequences on Z_451 (451 = 11 * 41) across all cyclic shifts
    for zf, df in [(1, 1), (1, -1), (-1, 1)]:
        base = jacobi_seq(451, zero_fill=zf, div_fill=df)
        for shift in range(451):
            seq = [base[(shift + i) % 451] for i in range(451)]
            add_cand(f"Jac(451,z={zf},d={df},s={shift})", seq_to_bits(seq))

    cands.sort(key=lambda t: t[0])
    return cands


def generate_z493_jacobi():
    n = 493
    best = (10**12, "", "")
    for zf, df in [(1, 1), (1, -1), (-1, 1)]:
        base = jacobi_seq(n, zero_fill=zf, div_fill=df)
        for shift in range(n):
            bits = seq_to_bits([base[(shift + i) % n] for i in range(n)])
            E = exact_energy(bits)
            if E < best[0]:
                best = (E, f"Jac(493,z={zf},d={df},s={shift})", bits)
    return best


def main():
    t0 = time.time()
    n_cores = os.cpu_count() or 2
    n = 451
    m = (n + 1) // 2

    sub_data = json.loads((SUB / "sequences.json").read_text())
    best_by_n = {row["length"]: (exact_energy(row["bits"]), row["bits"]) for row in sub_data["sequences"]}
    baseline_E = best_by_n[n][0]

    print(f"=== Algebraic-Seed + Tabu Benchmark (cores={n_cores}, N=451 baseline E={baseline_E}) ===", flush=True)

    # Generate & evaluate algebraic candidates for N=451
    t_gen = time.time()
    cands = generate_n451_candidates()
    print(f"Generated {len(cands)} unique N=451 algebraic candidates in {time.time()-t_gen:.2f}s", flush=True)

    # Best by family
    best_by_fam = {}
    for E, lbl, bits in cands:
        fam = lbl.split(",")[0]
        if fam not in best_by_fam or E < best_by_fam[fam][0]:
            best_by_fam[fam] = (E, lbl, bits)

    print("Best initial algebraic seeds by family (N=451):", flush=True)
    for fam in sorted(best_by_fam):
        E, lbl, _ = best_by_fam[fam]
        print(f"  {lbl:30s} -> E={E:6d} (F={merit_factor(n, E):.4f})", flush=True)

    # Optional Z_493 Jacobi check
    e493, lbl493, _ = generate_z493_jacobi()
    print(f"Best initial Jacobi Z_493 (N=493): {lbl493} -> E={e493} (F={merit_factor(493, e493):.4f})", flush=True)

    # 3. Skew-symmetric projections of top 24 algebraic candidates
    sk_cands = []
    seen_sk = set()
    for E, lbl, bits in cands[:24]:
        for side, proj_fn in [("skL", skew_project_left), ("skR", skew_project_right)]:
            pb = proj_fn(bits)
            if pb not in seen_sk:
                seen_sk.add(pb)
                pe = exact_energy(pb)
                sk_cands.append((pe, f"{lbl}+{side}(initE={E})", pb))
    sk_cands.sort(key=lambda t: t[0])
    print("Top 5 skew-symmetric projections (N=451):", flush=True)
    for pe, lbl, _ in sk_cands[:5]:
        print(f"  {lbl:42s} -> E={pe:6d} (F={merit_factor(n, pe):.4f})", flush=True)

    best_E = baseline_E
    best_bits = best_by_n[n][1]
    polished_results = []

    mn_sk, mx_sk = round(0.08 * m), round(0.15 * m)
    mn_fu, mx_fu = round(0.08 * n), round(0.15 * n)

    with mp.Pool(n_cores) as pool:
        # Phase A: tabu_sk_fast (20,000 iters) on top 14 skew-sym projected seeds (~20s)
        sk_tasks = [
            (str(SO_PATH), n, bits, 20000, mn_sk, mx_sk, (0x11110000 + i * 101) & 0xFFFFFFFFFFFFFFFF, lbl)
            for i, (_, lbl, bits) in enumerate(sk_cands[:14])
        ]
        sk_elites = []
        t_a = time.time()
        for lbl, E, bits, dt in pool.imap_unordered(worker_sk, sk_tasks):
            sk_elites.append((E, lbl, bits))
            if E < best_E:
                best_E, best_bits = E, bits
        sk_elites.sort(key=lambda t: t[0])
        print(f"[Phase A: tabu_sk_fast on 14 sk-proj seeds | {time.time()-t_a:.1f}s] top3={[(e, l.split('+')[0]) for e, l, _ in sk_elites[:3]]}", flush=True)

        # Phase B: tabu_sk_fast (25,000 iters) on perturbed top-4 sk_elites (~20s)
        rng = random.Random(2026120903)
        pert_tasks = []
        for idx in range(12):
            base_e, base_l, base_b = sk_elites[idx % 4]
            arr = list(base_b[:m])
            flips = rng.choice([2, 3, 4, 6, 8, 12])
            for pos in rng.sample(range(m), flips):
                arr[pos] = "0" if arr[pos] == "1" else "1"
            half_p = "".join(arr)
            full_p = skew_project_left(half_p + "0" * (n - m))
            pert_tasks.append((str(SO_PATH), n, full_p, 25000, mn_sk, mx_sk, (0x22220000 + idx * 313) & 0xFFFFFFFFFFFFFFFF, f"pert({base_l.split('+')[0]},k={flips})"))

        t_b = time.time()
        for lbl, E, bits, dt in pool.imap_unordered(worker_sk, pert_tasks):
            sk_elites.append((E, lbl, bits))
            if E < best_E:
                best_E, best_bits = E, bits
        sk_elites.sort(key=lambda t: t[0])
        print(f"[Phase B: tabu_sk_fast on 12 perturbed sk-elites | {time.time()-t_b:.1f}s] top3={[(e, l) for e, l, _ in sk_elites[:3]]}", flush=True)

        # Phase C: tabu_full_fast (12,000 iters) on top 6 raw algebraic seeds + top 6 sk_elites (~22s)
        full_tasks = []
        for i, (e0, lbl, bits) in enumerate(cands[:6]):
            full_tasks.append((str(SO_PATH), n, bits, 12000, mn_fu, mx_fu, (0x33330000 + i * 71) & 0xFFFFFFFFFFFFFFFF, f"raw:{lbl}(init={e0})"))
        for i, (e0, lbl, bits) in enumerate(sk_elites[:6]):
            full_tasks.append((str(SO_PATH), n, bits, 12000, mn_fu, mx_fu, (0x44440000 + i * 73) & 0xFFFFFFFFFFFFFFFF, f"sk:{lbl}(skE={e0})"))

        t_c = time.time()
        for lbl, E, bits, dt in pool.imap_unordered(worker_full, full_tasks):
            polished_results.append((E, lbl, bits))
            if E < best_E:
                best_E, best_bits = E, bits
        polished_results.sort(key=lambda t: t[0])
        print(f"[Phase C: tabu_full_fast on 12 seeds | {time.time()-t_c:.1f}s]", flush=True)

    print("Top 8 polished results (N=451):", flush=True)
    for E, lbl, _ in polished_results[:8]:
        print(f"  {lbl:50s} -> E={E:6d} (F={merit_factor(n, E):.4f})", flush=True)

    total_wall = time.time() - t0
    print(f"Total wall time: {total_wall:.2f}s | best_E={best_E} (baseline={baseline_E})", flush=True)

    if best_E < baseline_E:
        best_by_n[n] = (best_E, best_bits)
        chk = save_and_verify(best_by_n)
        print(f"[CHECK] {json.dumps(chk)}", flush=True)
    else:
        print("No improvement over baseline E=18845; submission/sequences.json left untouched.", flush=True)


if __name__ == "__main__":
    main()
