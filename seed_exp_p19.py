#!/usr/bin/env python3
"""Fast 150s seeded MA-TS experiment for LABS N=451."""
import ctypes
import json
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

TARGET_N = 451
TOTAL_BUDGET_S = 150.0
SK_BUDGET_S = 144.0  # >95% of budget in tabu_sk_fast
POP_SIZE = 12
MIN_DIST = 4
SK_ITERS = 25000
FULL_POLISH_ITERS = 8000


def exact_energy(bits):
    n, x = len(bits), int(bits, 2)
    return sum((n - k - 2 * ((x ^ (x >> k)) & ((1 << (n - k)) - 1)).bit_count()) ** 2 for k in range(1, n))


def half_to_full_buf(half_bits, n):
    m = (n + 1) // 2
    buf = (ctypes.c_int8 * n)()
    for i in range(m):
        v = 1 if half_bits[i] == "1" else -1
        buf[i] = v
        j = n - 1 - i
        if j != i:
            buf[j] = (-v) if (i & 1) else v
    return buf


def buf_to_bits(buf, n):
    return "".join("1" if buf[i] > 0 else "0" for i in range(n))


def worker_sk(args):
    so_path, n, half_bits, sk_iters, mn, mx, seed = args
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

    buf = half_to_full_buf(half_bits, n)
    E = int(lib.tabu_sk_fast(buf, n, sk_iters, mn, mx, seed))
    if E < 0:
        raise RuntimeError("C kernel energy verification mismatch in tabu_sk_fast!")
    bits = buf_to_bits(buf, n)
    assert E == exact_energy(bits), f"Python energy mismatch: {E} != {exact_energy(bits)}"
    m = (n + 1) // 2
    return E, bits[:m], bits, time.time() - t0


def worker_full(args):
    so_path, n, init_bits, fu_iters, mn, mx, seed = args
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
    bits = buf_to_bits(buf, n)
    assert E == exact_energy(bits), f"Python energy mismatch: {E} != {exact_energy(bits)}"
    return E, bits, time.time() - t0


def hamming(a, b):
    return sum(1 for x, y in zip(a, b) if x != y)


def perturb_half(half, k, rng):
    arr = list(half)
    for idx in rng.sample(range(len(arr)), k):
        arr[idx] = "0" if arr[idx] == "1" else "1"
    return "".join(arr)


def crossover_and_mutate(p1, p2, rng):
    m = len(p1)
    mode = rng.randrange(3)
    if mode == 0:
        child = [p1[i] if rng.getrandbits(1) else p2[i] for i in range(m)]
    elif mode == 1:
        cut = rng.randrange(1, m)
        child = list(p1[:cut] + p2[cut:])
    else:
        a, b = sorted(rng.sample(range(1, m), 2))
        child = list(p1[:a] + p2[a:b] + p1[b:])
    pmut = rng.uniform(0.005, 0.03)
    for i in range(m):
        if rng.random() < pmut:
            child[i] = "0" if child[i] == "1" else "1"
    return "".join(child)


def save_and_verify(best_by_n):
    pay = {"version": 1, "sequences": [{"length": n, "bits": best_by_n[n][1]} for n in sorted(best_by_n)]}
    raw = json.dumps(pay, separators=(",", ":"))
    assert len(raw.encode("utf-8")) < 8192, f"sequences.json too large: {len(raw)}"
    tmp = SUB / ".sequences.json.tmp"
    tmp.write_text(raw)
    os.replace(tmp, SUB / "sequences.json")
    resp = subprocess.run(["python3", "-I", str(CHECK), str(SUB)], capture_output=True, text=True, check=True)
    return json.loads(resp.stdout.strip())


def main():
    t_start = time.time()
    n_cores = os.cpu_count() or 2
    n = TARGET_N
    m = (n + 1) // 2
    mn = round(0.08 * m)  # 18
    mx = round(0.15 * m)  # 34
    rng = random.Random(2026120902)

    sub_data = json.loads((SUB / "sequences.json").read_text())
    best_by_n = {row["length"]: (exact_energy(row["bits"]), row["bits"]) for row in sub_data["sequences"]}
    baseline_E, baseline_bits = best_by_n[n]
    sk_A = baseline_bits[:m]
    sk_B = list(sk_A)
    sk_B[165] = "0" if sk_B[165] == "1" else "1"
    sk_B = "".join(sk_B)

    print(f"=== Seeded MA-TS N={n} (m={m}, cores={n_cores}, tenure=[{mn},{mx}], budget={TOTAL_BUDGET_S:.0f}s) ===", flush=True)
    print(f"Baseline: E={baseline_E}, F={n*n/(2*baseline_E):.4f} | sk_A E={exact_energy(buf_to_bits(half_to_full_buf(sk_A, n), n))} | sk_B E={exact_energy(buf_to_bits(half_to_full_buf(sk_B, n), n))}", flush=True)

    best_E = baseline_E
    best_bits = baseline_bits
    best_sk_E = 10**9
    best_sk_bits = None

    sk_wall = 0.0
    sk_cpu = 0.0
    sk_evals = 0
    full_wall = 0.0
    full_cpu = 0.0
    full_evals = 0

    pop = []  # (E, half, full)

    def add_to_pop(E, half, full):
        nonlocal pop
        if len(pop) < POP_SIZE:
            dists = [hamming(half, p[1]) for p in pop]
            if not pop or min(dists) >= MIN_DIST:
                pop.append((E, half, full))
                pop.sort(key=lambda t: t[0])
                return
        if E < pop[-1][0]:
            dists = [hamming(half, p[1]) for p in pop]
            if min(dists) >= MIN_DIST:
                if len(pop) < POP_SIZE:
                    pop.append((E, half, full))
                else:
                    pop[-1] = (E, half, full)
                pop.sort(key=lambda t: t[0])
            else:
                c_idx = min(range(len(pop)), key=lambda idx: dists[idx])
                if E < pop[c_idx][0]:
                    pop[c_idx] = (E, half, full)
                    pop.sort(key=lambda t: t[0])

    with mp.Pool(n_cores) as pool:
        # Phase 1: Seeded starts + perturbations of sk_A / sk_B + 2 random starts
        t_sk0 = time.time()
        seed_halves = [sk_A, sk_B]
        for k in [2, 3, 4, 6, 8, 10, 12, 16, 20, 28]:
            base = sk_A if (k % 3 != 0) else sk_B
            seed_halves.append(perturb_half(base, k, rng))
        for _ in range(2):
            seed_halves.append("".join("1" if rng.getrandbits(1) else "0" for _ in range(m)))

        init_tasks = [
            (str(SO_PATH), n, h, SK_ITERS, mn, mx, (0xBEEF0000 + i * 1009) & 0xFFFFFFFFFFFFFFFF)
            for i, h in enumerate(seed_halves)
        ]
        for E, half, full, dt_cpu in pool.imap_unordered(worker_sk, init_tasks):
            sk_evals += 1
            sk_cpu += dt_cpu
            add_to_pop(E, half, full)
            if E < best_sk_E:
                best_sk_E, best_sk_bits = E, full
                print(f"[init | eval={sk_evals} | {time.time()-t_start:.1f}s] BEST_SK E={best_sk_E} (F={n*n/(2*best_sk_E):.4f})", flush=True)
            if E < best_E:
                best_E, best_bits = E, full
                print(f"[init | eval={sk_evals} | {time.time()-t_start:.1f}s] NEW OVERALL BEST (skew) E={best_E}", flush=True)

        print(f"[phase1 done | {time.time()-t_start:.1f}s] pop_best={pop[0][0]} pop_worst={pop[-1][0]} pop_size={len(pop)}", flush=True)

        # Phase 2: Memetic + perturbed restarts in tabu_sk_fast until SK_BUDGET_S
        gen = 0
        while time.time() - t_start < SK_BUDGET_S - 4.0:
            gen += 1
            tasks = []
            for k in range(n_cores * 2):
                if k % 2 == 0 and len(pop) >= 2:
                    p1 = pop[rng.randrange(min(4, len(pop)))][1]
                    p2 = pop[rng.randrange(len(pop))][1]
                    child = crossover_and_mutate(p1, p2, rng)
                else:
                    p = pop[rng.randrange(min(4, len(pop)))][1]
                    flips = rng.choice([2, 3, 4, 6, 8, 12, 16])
                    child = perturb_half(p, flips, rng)
                seed = (gen * 1000003 + k * 97 + 31) & 0xFFFFFFFFFFFFFFFF
                tasks.append((str(SO_PATH), n, child, SK_ITERS, mn, mx, seed))

            for E, half, full, dt_cpu in pool.imap_unordered(worker_sk, tasks):
                sk_evals += 1
                sk_cpu += dt_cpu
                add_to_pop(E, half, full)
                if E < best_sk_E:
                    best_sk_E, best_sk_bits = E, full
                    print(f"[gen {gen} | eval={sk_evals} | {time.time()-t_start:.1f}s] BEST_SK E={best_sk_E} (F={n*n/(2*best_sk_E):.4f})", flush=True)
                if E < best_E:
                    best_E, best_bits = E, full
                    print(f"[gen {gen} | eval={sk_evals} | {time.time()-t_start:.1f}s] NEW OVERALL BEST (skew) E={best_E}", flush=True)
            if gen % 5 == 0:
                print(f"[gen {gen} | eval={sk_evals} | {time.time()-t_start:.1f}s] pop_top3={[p[0] for p in pop[:3]]} pop_worst={pop[-1][0]}", flush=True)

        sk_wall = time.time() - t_sk0

        # Phase 3: Short full-space polish on top elites (<5% of budget)
        t_fu0 = time.time()
        fu_mn = round(0.08 * n)
        fu_mx = round(0.15 * n)
        elites = [p[2] for p in pop[:4]]
        p_tasks = [
            (str(SO_PATH), n, bits, FULL_POLISH_ITERS, fu_mn, fu_mx, (0xCAFE0000 + i * 7919) & 0xFFFFFFFFFFFFFFFF)
            for i, bits in enumerate(elites)
        ]
        for E_f, full_f, dt_cpu in pool.imap_unordered(worker_full, p_tasks):
            full_evals += 1
            full_cpu += dt_cpu
            print(f"[polish | eval={full_evals} | {time.time()-t_start:.1f}s] E={E_f} (F={n*n/(2*E_f):.4f})", flush=True)
            if E_f < best_E:
                best_E, best_bits = E_f, full_f
                print(f"[polish | {time.time()-t_start:.1f}s] NEW OVERALL BEST (full) E={best_E}", flush=True)
        full_wall = time.time() - t_fu0

    total_wall = time.time() - t_start
    print(
        f"=== SUMMARY ===\n"
        f"Total wall: {total_wall:.2f}s | sk_wall: {sk_wall:.2f}s ({100*sk_wall/total_wall:.1f}%) | full_wall: {full_wall:.2f}s ({100*full_wall/total_wall:.1f}%)\n"
        f"sk_evals: {sk_evals} ({sk_evals*SK_ITERS} iters, {sk_cpu:.2f}s cpu) | full_evals: {full_evals} ({full_evals*FULL_POLISH_ITERS} iters, {full_cpu:.2f}s cpu)\n"
        f"best_sk_E={best_sk_E} | overall_best_E={best_E} (baseline={baseline_E})",
        flush=True,
    )

    if best_E < baseline_E:
        best_by_n[n] = (best_E, best_bits)
        chk = save_and_verify(best_by_n)
        print(f"[CHECK] {json.dumps(chk)}", flush=True)
    else:
        print("No improvement over baseline E=18845; submission/sequences.json left untouched.", flush=True)


if __name__ == "__main__":
    main()
