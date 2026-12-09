#!/usr/bin/env python3
"""C-accelerated Legendre sweep + exhaustive 2-opt + ILS for LABS N in {451, 455, 493, 527}."""
import ctypes
import json
import multiprocessing as mp
import os
import subprocess
import time
from pathlib import Path

WORK = Path.home() / "openphysics-submissions" / "p19-work"
SUB = WORK / "submission"
CHECK = WORK / "task_pkg" / "tasks" / "labs-bernasconi" / "tests" / "check.py"
SO_PATH = WORK / "ils_tabu.so"

LENGTHS = (451, 455, 493, 527)
PRIMES = [401, 409, 419, 421, 431, 433, 439, 443, 449, 457, 461, 463, 467, 479, 487, 491, 499, 503, 509, 521, 523, 541, 547, 557]


def exact_energy(bits):
    n, x = len(bits), int(bits, 2)
    return sum((n - k - 2 * ((x ^ (x >> k)) & ((1 << (n - k)) - 1)).bit_count()) ** 2 for k in range(1, n))


def merit_factor(n, E):
    return (n * n) / (2.0 * E)


def legendre_seq(p, zv=1):
    exp = (p - 1) // 2
    return [zv] + [1 if pow(a, exp, p) == 1 else -1 for a in range(1, p)]


def seq_to_bits(seq):
    return "".join("1" if v > 0 else "0" for v in seq)


def sweep_prime_worker(args):
    so_path, p, lengths = args
    lib = ctypes.CDLL(so_path)
    lib.eval_energy_c.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.c_int]
    lib.eval_energy_c.restype = ctypes.c_int64

    best_by_n = {n: [] for n in lengths}  # list of (E, label, bits)
    for zv in (1, -1):
        base = legendre_seq(p, zv)
        dbl = base + base
        for n in lengths:
            buf = (ctypes.c_int8 * n)()
            top_local = []
            for s in range(p):
                if p >= n:
                    for i in range(n):
                        buf[i] = dbl[s + i]
                    E = int(lib.eval_energy_c(buf, n))
                    bits = seq_to_bits(buf)
                    top_local.append((E, f"Leg(p={p},z={zv},s={s},trunc)", bits))
                else:
                    # 1. Cyclic wraparound
                    for i in range(n):
                        buf[i] = base[(s + i) % p]
                    E = int(lib.eval_energy_c(buf, n))
                    bits = seq_to_bits(buf)
                    top_local.append((E, f"Leg(p={p},z={zv},s={s},wrap)", bits))
                    # 2. Constant +1 / -1 padding on right if gap <= 16
                    if n - p <= 16:
                        for pad_v in (1, -1):
                            for i in range(p):
                                buf[i] = dbl[s + i]
                            for i in range(p, n):
                                buf[i] = pad_v
                            Ep = int(lib.eval_energy_c(buf, n))
                            top_local.append((Ep, f"Leg(p={p},z={zv},s={s},pad={pad_v})", seq_to_bits(buf)))
            top_local.sort(key=lambda t: t[0])
            best_by_n[n].extend(top_local[:4])
    return best_by_n


def ils_worker(args):
    so_path, n, init_bits, n_iters, min_kick, max_kick, tabu_iters, seed, label = args
    t0 = time.time()
    lib = ctypes.CDLL(so_path)
    lib.ils_search.argtypes = [
        ctypes.POINTER(ctypes.c_int8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
    ]
    lib.ils_search.restype = ctypes.c_int64

    buf = (ctypes.c_int8 * n)()
    for i, ch in enumerate(init_bits):
        buf[i] = 1 if ch == "1" else -1
    E = int(lib.ils_search(buf, n, n_iters, min_kick, max_kick, tabu_iters, seed))
    if E < 0:
        raise RuntimeError("C kernel energy verification mismatch in ils_search!")
    bits = "".join("1" if buf[i] > 0 else "0" for i in range(n))
    assert E == exact_energy(bits), f"Python energy mismatch: {E} != {exact_energy(bits)}"
    return n, label, E, bits, time.time() - t0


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
    n_cores = os.cpu_count() or 2
    sub_data = json.loads((SUB / "sequences.json").read_text())
    best_by_n = {row["length"]: (exact_energy(row["bits"]), row["bits"]) for row in sub_data["sequences"]}
    orig_by_n = dict(best_by_n)

    print(f"=== Legendre Sweep + 2-opt + ILS (cores={n_cores}) ===", flush=True)
    print("Current baselines:", {n: best_by_n[n][0] for n in LENGTHS}, flush=True)

    # Step 1: Parallel Legendre sweep over all primes [401..557] across all 4 lengths
    t_sw = time.time()
    all_seeds = {n: [] for n in LENGTHS}
    with mp.Pool(n_cores) as pool:
        for res in pool.imap_unordered(sweep_prime_worker, [(str(SO_PATH), p, LENGTHS) for p in PRIMES]):
            for n in LENGTHS:
                all_seeds[n].extend(res[n])

    for n in LENGTHS:
        # deduplicate by bits
        seen = {}
        for E, lbl, bits in all_seeds[n]:
            if bits not in seen or E < seen[bits][0]:
                seen[bits] = (E, lbl, bits)
        all_seeds[n] = sorted(seen.values(), key=lambda t: t[0])

    print(f"[Sweep done in {time.time()-t_sw:.2f}s] Top Legendre seeds per length:", flush=True)
    for n in LENGTHS:
        top3 = [(e, l) for e, l, _ in all_seeds[n][:3]]
        print(f"  N={n} (base={orig_by_n[n][0]}): {top3}", flush=True)

    # Check if any raw Legendre seed already beats baseline
    for n in LENGTHS:
        E0, lbl0, bits0 = all_seeds[n][0]
        if E0 < best_by_n[n][0]:
            best_by_n[n] = (E0, bits0)
            print(f"  [RAW IMPROVEMENT] N={n}: {E0} < {orig_by_n[n][0]} ({lbl0}, F={merit_factor(n, E0):.4f})", flush=True)

    # Step 2: Exhaustive 2-opt + ILS (2..5 bit kicks + tabu + 1+2-flip descent) for ~95s
    ils_tasks = []
    # 12 ILS runs for N=451 (starting from Leg(439,z=1,s=104) and top seeds), plus 6 each for 455, 493, 527
    counts = {451: 10, 455: 8, 493: 8, 527: 8}
    # Use n_iters=25, tabu_iters=400 (each run ~5-6s on 1 core -> 34 runs / 2 cores ~ 95s)
    idx = 0
    for n in LENGTHS:
        for k in range(counts[n]):
            e0, lbl0, bits0 = all_seeds[n][k % min(6, len(all_seeds[n]))]
            seed = (0x55550000 + idx * 1009) & 0xFFFFFFFFFFFFFFFF
            idx += 1
            ils_tasks.append((str(SO_PATH), n, bits0, 25, 2, 5, 400, seed, f"{lbl0}(init={e0})"))

    t_ils = time.time()
    with mp.Pool(n_cores) as pool:
        for n, lbl, E, bits, dt in pool.imap_unordered(ils_worker, ils_tasks):
            if E < best_by_n[n][0]:
                old_e = best_by_n[n][0]
                best_by_n[n] = (E, bits)
                print(f"[ILS | {time.time()-t0:.1f}s] N={n} NEW BEST E={E} (was {old_e}, F={merit_factor(n, E):.4f}) via {lbl}", flush=True)
    print(f"[ILS done in {time.time()-t_ils:.1f}s]", flush=True)

    improved = [n for n in LENGTHS if best_by_n[n][0] < orig_by_n[n][0]]
    print(f"Total wall time: {time.time()-t0:.2f}s | Improved lengths: {improved}", flush=True)
    for n in LENGTHS:
        E = best_by_n[n][0]
        print(f"  Final N={n}: E={E} (was {orig_by_n[n][0]}), F={merit_factor(n, E):.4f}", flush=True)

    if improved:
        chk = save_and_verify(best_by_n)
        print(f"[CHECK] {json.dumps(chk)}", flush=True)
    else:
        print("No improvement over current submission/sequences.json; left untouched.", flush=True)


if __name__ == "__main__":
    main()
