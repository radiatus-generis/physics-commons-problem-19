#!/usr/bin/env python3
"""High-speed C-accelerated algebraic sweep + Iterated Tabu Search + 2-opt for N=493 (L1 push) and N=455."""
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
SO_PATH = WORK / "push20_p19.so"

PRIMES = [431, 433, 439, 443, 449, 457, 461, 463, 467, 479, 487, 491, 499, 503, 509, 521, 523, 541, 547, 557, 563]
CAMPAIGN_S = 200.0  # ~3.3 minutes


def exact_energy(bits):
    n, x = len(bits), int(bits, 2)
    return sum((n - k - 2 * ((x ^ (x >> k)) & ((1 << (n - k)) - 1)).bit_count()) ** 2 for k in range(1, n))


def merit_factor(n, E):
    return (n * n) / (2.0 * E)


def legendre_seq(p, zv=1):
    exp = (p - 1) // 2
    return [zv] + [1 if pow(a, exp, p) == 1 else -1 for a in range(1, p)]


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


def seq_to_bits(seq):
    return "".join("1" if v > 0 else "0" for v in seq)


def sweep_prime_worker(args):
    so_path, p, lengths = args
    lib = ctypes.CDLL(so_path)
    lib.eval_energy_popcnt.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.c_int]
    lib.eval_energy_popcnt.restype = ctypes.c_int64

    best_by_n = {n: [] for n in lengths}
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
                    E = int(lib.eval_energy_popcnt(buf, n))
                    top_local.append((E, f"Leg(p={p},z={zv},s={s},trunc)", seq_to_bits(buf)))
                else:
                    for i in range(n):
                        buf[i] = base[(s + i) % p]
                    E = int(lib.eval_energy_popcnt(buf, n))
                    top_local.append((E, f"Leg(p={p},z={zv},s={s},wrap)", seq_to_bits(buf)))
                    if n - p <= 24:
                        for pv in (1, -1):
                            for i in range(p):
                                buf[i] = dbl[s + i]
                            for i in range(p, n):
                                buf[i] = pv
                            Ep = int(lib.eval_energy_popcnt(buf, n))
                            top_local.append((Ep, f"Leg(p={p},z={zv},s={s},pad={pv})", seq_to_bits(buf)))
            top_local.sort(key=lambda t: t[0])
            best_by_n[n].extend(top_local[:4])
    return best_by_n


def sweep_jacobi_493_worker(args):
    so_path, mode, v0, s17, s29 = args
    n = 493
    lib = ctypes.CDLL(so_path)
    lib.eval_energy_popcnt.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.c_int]
    lib.eval_energy_popcnt.restype = ctypes.c_int64

    base = []
    for a in range(n):
        if a == 0:
            base.append(v0)
        elif a % 17 == 0:
            base.append(s17 * jacobi_symbol(a // 17, 29) if mode == "mod" else s17)
        elif a % 29 == 0:
            base.append(s29 * jacobi_symbol(a // 29, 17) if mode == "mod" else s29)
        else:
            base.append(jacobi_symbol(a, n))

    dbl = base + base
    buf = (ctypes.c_int8 * n)()
    top_local = []
    for s in range(n):
        for i in range(n):
            buf[i] = dbl[s + i]
        E = int(lib.eval_energy_popcnt(buf, n))
        top_local.append((E, f"Jac493({mode},v0={v0},s17={s17},s29={s29},s={s})", seq_to_bits(buf)))
    top_local.sort(key=lambda t: t[0])
    return top_local[:4]


def its_worker(args):
    so_path, n, init_bits, n_iters, tabu_iters, seed, label = args
    t0 = time.time()
    lib = ctypes.CDLL(so_path)
    lib.push20_its.argtypes = [
        ctypes.POINTER(ctypes.c_int8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
    ]
    lib.push20_its.restype = ctypes.c_int64

    buf = (ctypes.c_int8 * n)()
    for i, ch in enumerate(init_bits):
        buf[i] = 1 if ch == "1" else -1
    E = int(lib.push20_its(buf, n, n_iters, tabu_iters, seed))
    if E < 0:
        raise RuntimeError("C kernel verification mismatch in push20_its!")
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

    print(f"=== push20 L1 Campaign (cores={n_cores}, budget={CAMPAIGN_S:.0f}s) ===", flush=True)
    print(f"Baselines: N=493 E={orig_by_n[493][0]} (F={merit_factor(493, orig_by_n[493][0]):.4f}), N=455 E={orig_by_n[455][0]} (F={merit_factor(455, orig_by_n[455][0]):.4f})", flush=True)

    # 1. Sweep Legendre [431..563] for N=493 and N=455 + generalized Jacobi on Z_493
    t_sw = time.time()
    seeds_493 = [(best_by_n[493][0], "baseline_493", best_by_n[493][1])]
    seeds_455 = [(best_by_n[455][0], "baseline_455", best_by_n[455][1])]

    jac_configs = []
    for mode in ("const", "mod"):
        for v0 in (1, -1):
            for s17 in (1, -1):
                for s29 in (1, -1):
                    jac_configs.append((str(SO_PATH), mode, v0, s17, s29))

    with mp.Pool(n_cores) as pool:
        for res in pool.imap_unordered(sweep_prime_worker, [(str(SO_PATH), p, (493, 455)) for p in PRIMES]):
            seeds_493.extend(res[493])
            seeds_455.extend(res[455])
        jac_best = []
        for res in pool.imap_unordered(sweep_jacobi_493_worker, jac_configs):
            seeds_493.extend(res)
            jac_best.extend(res)

    def dedup(lst):
        seen = {}
        for E, lbl, bits in lst:
            if bits not in seen or E < seen[bits][0]:
                seen[bits] = (E, lbl, bits)
        return sorted(seen.values(), key=lambda t: t[0])

    seeds_493 = dedup(seeds_493)
    seeds_455 = dedup(seeds_455)
    jac_best = dedup(jac_best)

    print(f"[Sweep done in {time.time()-t_sw:.2f}s]", flush=True)
    print("Top 5 N=493 algebraic seeds:", [(e, l) for e, l, _ in seeds_493[:5]], flush=True)
    print("Top 3 Z_493 Jacobi/mod-Jacobi:", [(e, l) for e, l, _ in jac_best[:3]], flush=True)
    print("Top 5 N=455 algebraic seeds:", [(e, l) for e, l, _ in seeds_455[:5]], flush=True)

    # Check if raw sweep already improved
    for n, slist in [(493, seeds_493), (455, seeds_455)]:
        if slist[0][0] < best_by_n[n][0]:
            best_by_n[n] = (slist[0][0], slist[0][2])
            print(f"[RAW IMPROVEMENT] N={n}: E={slist[0][0]} (F={merit_factor(n, slist[0][0]):.4f}) via {slist[0][1]}", flush=True)

    # 2. Multi-wave cooperative ITS + 2-opt campaign (~75% N=493, ~25% N=455)
    pool_493 = seeds_493[:10]
    pool_455 = seeds_455[:6]
    wave = 0
    with mp.Pool(n_cores) as pool:
        while time.time() - t0 < CAMPAIGN_S - 10.0:
            wave += 1
            elapsed = time.time() - t0
            # First ~75% of time on N=493, last ~25% on N=455 (or alternate 3:1)
            target_n = 455 if (wave % 4 == 0) else 493
            cur_pool = pool_455 if target_n == 455 else pool_493
            tasks = []
            for k in range(n_cores * 2):
                # Worker 0 & 2 start from best; others from diverse top seeds
                idx = 0 if k % 2 == 0 else ((wave + k) % len(cur_pool))
                e0, lbl0, bits0 = cur_pool[idx]
                seed = (wave * 1000003 + k * 97 + target_n) & 0xFFFFFFFFFFFFFFFF
                tasks.append((str(SO_PATH), target_n, bits0, 12, 900, seed, f"{lbl0}(init={e0})"))

            for n, lbl, E, bits, dt in pool.imap_unordered(its_worker, tasks):
                if E < best_by_n[n][0]:
                    old_e = best_by_n[n][0]
                    best_by_n[n] = (E, bits)
                    print(f"[wave {wave} | {time.time()-t0:.1f}s] N={n} NEW BEST E={E} (was {old_e}, F={merit_factor(n, E):.4f}) via {lbl}", flush=True)
                # Update elite pool
                if n == 493:
                    pool_493 = dedup(pool_493 + [(E, lbl, bits)])[:10]
                else:
                    pool_455 = dedup(pool_455 + [(E, lbl, bits)])[:6]
            if wave % 2 == 0:
                print(f"[wave {wave} | {time.time()-t0:.1f}s] N=493 best={best_by_n[493][0]} (F={merit_factor(493, best_by_n[493][0]):.4f}) | N=455 best={best_by_n[455][0]} (F={merit_factor(455, best_by_n[455][0]):.4f})", flush=True)

    improved = [n for n in sorted(best_by_n) if best_by_n[n][0] < orig_by_n[n][0]]
    print(f"=== SUMMARY ({time.time()-t0:.1f}s) | Improved: {improved} ===", flush=True)
    for n in sorted(best_by_n):
        E = best_by_n[n][0]
        print(f"  N={n}: E={E} (was {orig_by_n[n][0]}), F={merit_factor(n, E):.4f}", flush=True)

    if improved:
        chk = save_and_verify(best_by_n)
        print(f"[CHECK] {json.dumps(chk)}", flush=True)
    else:
        print("No improvement over current submission/sequences.json; left untouched.", flush=True)


if __name__ == "__main__":
    main()
