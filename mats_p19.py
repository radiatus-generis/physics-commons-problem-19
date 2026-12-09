#!/usr/bin/env python3
"""Memetic Tabu Search (MA-TS) for LABS (p19 / labs-bernasconi), targeting N=451.

1. Compiles labs_tabu.c -> labs_tabu.so (O(n) incremental tabu_sk_only + tabu_full
   with exact comp_c energy consistency checks).
2. Maintains an elite population pool of skew-symmetric half-sequences (m = (N+1)//2)
   with uniform / one-point / two-point crossover, mutation, and parallel tabu local
   search across all CPU cores, plus full-sequence tabu_full polish on new elites.
3. Updates submission/sequences.json ONLY if E < current best (18845) and check.py
   confirms valid: true.
"""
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
C_PATH = WORK / "labs_tabu.c"
SO_PATH = WORK / "labs_tabu.so"

TARGET_N = 451
POP_SIZE = 12
MIN_DIST = 6
SK_INIT_ITERS = 8000
SK_EVOL_ITERS = 15000
FULL_POLISH_ITERS = 40000
TIME_BUDGET_S = 240.0


def build_so():
    subprocess.run(
        ["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(C_PATH), "-o", str(SO_PATH)],
        check=True,
    )
    return str(SO_PATH)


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
    so_path, n, half_bits, sk_iters, seed = args
    lib = ctypes.CDLL(so_path)
    lib.tabu_sk_only.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
    lib.tabu_sk_only.restype = ctypes.c_int64

    buf = half_to_full_buf(half_bits, n)
    E = int(lib.tabu_sk_only(buf, n, sk_iters, seed))
    if E < 0:
        raise RuntimeError("C kernel energy verification mismatch in tabu_sk_only!")
    bits = buf_to_bits(buf, n)
    assert E == exact_energy(bits), f"Python energy mismatch: {E} != {exact_energy(bits)}"
    m = (n + 1) // 2
    return E, bits[:m], bits


def worker_full_polish(args):
    so_path, n, init_bits, full_iters, seed = args
    lib = ctypes.CDLL(so_path)
    lib.tabu_full.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
    lib.tabu_full.restype = ctypes.c_int64

    buf = (ctypes.c_int8 * n)()
    for i, ch in enumerate(init_bits):
        buf[i] = 1 if ch == "1" else -1
    E = int(lib.tabu_full(buf, n, 0, full_iters, seed))
    if E < 0:
        raise RuntimeError("C kernel energy verification mismatch in tabu_full!")
    bits = buf_to_bits(buf, n)
    assert E == exact_energy(bits), f"Python energy mismatch: {E} != {exact_energy(bits)}"
    return E, bits


def hamming(a, b):
    return sum(1 for x, y in zip(a, b) if x != y)


def crossover_and_mutate(p1, p2, rng):
    m = len(p1)
    mode = rng.randrange(3)
    if mode == 0:
        # Uniform crossover
        child = [p1[i] if rng.getrandbits(1) else p2[i] for i in range(m)]
    elif mode == 1:
        # One-point crossover
        cut = rng.randrange(1, m)
        child = list(p1[:cut] + p2[cut:])
    else:
        # Two-point crossover
        a, b = sorted(rng.sample(range(1, m), 2))
        child = list(p1[:a] + p2[a:b] + p1[b:])

    # Mutation rate 0%..2.5%
    pmut = rng.uniform(0.0, 0.025)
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
    t0 = time.time()
    so_path = build_so()
    n_cores = os.cpu_count() or 2
    n = TARGET_N
    m = (n + 1) // 2
    rng = random.Random(20261209)

    # Load current submission baseline
    sub_data = json.loads((SUB / "sequences.json").read_text())
    best_by_n = {row["length"]: (exact_energy(row["bits"]), row["bits"]) for row in sub_data["sequences"]}
    baseline_E = best_by_n[n][0]
    print(f"=== MA-TS for N={n} (m={m}, cores={n_cores}, budget={TIME_BUDGET_S:.0f}s) ===", flush=True)
    print(f"Baseline N={n}: E={baseline_E}, F={n*n/(2*baseline_E):.4f}", flush=True)

    best_E = baseline_E
    best_bits = best_by_n[n][1]

    with mp.Pool(n_cores) as pool:
        # Step 1: Initialize elite population of skew-symmetric sequences
        init_tasks = []
        for idx in range(POP_SIZE):
            half = "".join("1" if rng.getrandbits(1) else "0" for _ in range(m))
            seed = (0xA5A50000 + idx * 10007) & 0xFFFFFFFFFFFFFFFF
            init_tasks.append((so_path, n, half, SK_INIT_ITERS, seed))

        pop = []  # list of (E, half_bits, full_bits)
        for E, half, full in pool.imap_unordered(worker_sk, init_tasks):
            pop.append((E, half, full))
            if E < best_E:
                best_E, best_bits = E, full
                print(f"[init | {time.time()-t0:.1f}s] NEW BEST E={best_E} (F={n*n/(2*best_E):.4f})", flush=True)
        pop.sort(key=lambda t: t[0])
        print(
            f"[init done | {time.time()-t0:.1f}s] pop_best={pop[0][0]} (F={n*n/(2*pop[0][0]):.4f}) "
            f"pop_worst={pop[-1][0]}",
            flush=True,
        )

        # Step 2: Memetic loop (crossover + mutation + parallel tabu_sk_only)
        gen = 0
        evals = len(pop)
        while time.time() - t0 < TIME_BUDGET_S - 15.0:
            gen += 1
            tasks = []
            for k in range(n_cores * 2):
                p1 = pop[rng.randrange(POP_SIZE // 2)][1]
                p2 = pop[rng.randrange(POP_SIZE)][1]
                child_half = crossover_and_mutate(p1, p2, rng)
                seed = (gen * 1000003 + k * 97 + 17) & 0xFFFFFFFFFFFFFFFF
                tasks.append((so_path, n, child_half, SK_EVOL_ITERS, seed))

            new_best_sk = False
            for E, half, full in pool.imap_unordered(worker_sk, tasks):
                evals += 1
                if E < best_E:
                    best_E, best_bits = E, full
                    new_best_sk = True
                    print(
                        f"[gen {gen} | eval={evals} | {time.time()-t0:.1f}s] "
                        f"NEW BEST (skew) E={best_E} (F={n*n/(2*best_E):.4f})",
                        flush=True,
                    )
                # Diversity-preserving replacement
                if E < pop[-1][0]:
                    dists = [hamming(half, p[1]) for p in pop]
                    if min(dists) >= MIN_DIST:
                        pop[-1] = (E, half, full)
                        pop.sort(key=lambda t: t[0])
                    else:
                        # Replace closest member if strictly better
                        c_idx = min(range(len(pop)), key=lambda idx: dists[idx])
                        if E < pop[c_idx][0]:
                            pop[c_idx] = (E, half, full)
                            pop.sort(key=lambda t: t[0])

            # Full-sequence polish whenever skew-best improves or every 6 generations
            if new_best_sk or (gen % 6 == 0):
                p_tasks = [
                    (so_path, n, pop[i][2], FULL_POLISH_ITERS, (gen * 99991 + i) & 0xFFFFFFFFFFFFFFFF)
                    for i in range(min(n_cores, len(pop)))
                ]
                for E_f, full_f in pool.imap_unordered(worker_full_polish, p_tasks):
                    evals += 1
                    if E_f < best_E:
                        best_E, best_bits = E_f, full_f
                        print(
                            f"[gen {gen} polish | eval={evals} | {time.time()-t0:.1f}s] "
                            f"NEW BEST (full) E={best_E} (F={n*n/(2*best_E):.4f})",
                            flush=True,
                        )

        print(
            f"[campaign end | {time.time()-t0:.1f}s] gen={gen} evals={evals} "
            f"pop_best={pop[0][0]} overall_best={best_E} (F={n*n/(2*best_E):.4f})",
            flush=True,
        )

    if best_E < baseline_E:
        best_by_n[n] = (best_E, best_bits)
        chk = save_and_verify(best_by_n)
        print(f"[CHECK] {json.dumps(chk)}", flush=True)
    else:
        print(f"No improvement over baseline E={baseline_E}; submission/sequences.json left untouched.", flush=True)


if __name__ == "__main__":
    main()
