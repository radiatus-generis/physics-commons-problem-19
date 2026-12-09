#!/usr/bin/env python3
import ctypes, json, multiprocessing as mp, os, random, subprocess, time
from pathlib import Path

WORK = Path.home() / "openphysics-submissions" / "p19-work"
SUB = WORK / "submission"
CHECK = WORK / "task_pkg" / "tasks" / "labs-bernasconi" / "tests" / "check.py"
LENGTHS = [451, 455, 493, 527]
RECORDS = {451: 12625, 455: 13043, 493: 15622, 527: 19343}

C_SRC = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
static uint64_t xs64(uint64_t *s) { uint64_t x = *s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return *s = x; }
static int64_t comp_c(const int8_t *s, int n, int32_t *C) {
  int64_t E = 0;
  for (int k = 1; k < n; ++k) {
    int32_t c = 0; int lim = n - k;
    for (int i = 0; i < lim; ++i) c += (int32_t)s[i] * (int32_t)s[i + k];
    C[k] = c; E += (int64_t)c * (int64_t)c;
  } return E;
}
static inline int64_t eval_f(const int8_t *s, const int32_t *C, int n, int p) {
  int64_t d = 0; int32_t sp2 = 2 * (int32_t)s[p];
  int mk = p > (n - 1 - p) ? p : (n - 1 - p);
  for (int k = 1; k <= mk; ++k) {
    int32_t dc = 0;
    if (p - k >= 0) dc -= sp2 * (int32_t)s[p - k];
    if (p + k < n)  dc -= sp2 * (int32_t)s[p + k];
    d += (int64_t)dc * (2 * (int64_t)C[k] + (int64_t)dc);
  } return d;
}
static void app_f(int8_t *s, int32_t *C, int n, int p) {
  int32_t sp2 = 2 * (int32_t)s[p];
  int mk = p > (n - 1 - p) ? p : (n - 1 - p);
  for (int k = 1; k <= mk; ++k) {
    int32_t dc = 0;
    if (p - k >= 0) dc -= sp2 * (int32_t)s[p - k];
    if (p + k < n)  dc -= sp2 * (int32_t)s[p + k];
    C[k] += dc;
  } s[p] = -s[p];
}
static void tabu_sk(int8_t *s, int n, int mit, uint64_t *rng) {
  int m = (n + 1) / 2;
  for (int i = 0; i < m; ++i) { int j = n - 1 - i; if (j != i) s[j] = (int8_t)(((i & 1) ? -1 : 1) * s[i]); }
  int32_t *C = calloc(n, sizeof(*C)); int8_t *bs = malloc(n); int32_t *tb = calloc(m, sizeof(*tb));
  memcpy(bs, s, n); int64_t E = comp_c(s, n, C), bE = E;
  int mn = m / 10 < 5 ? 5 : m / 10; int mx = m / 4 <= mn ? mn + 5 : m / 4;
  for (int it = 1; it <= mit; ++it) {
    int bi = -1; int64_t bd = ((int64_t)1) << 60; int tie = 0;
    for (int i = 0; i < m; ++i) {
      int j = n - 1 - i; int64_t dt = eval_f(s, C, n, i);
      if (j != i) { app_f(s, C, n, i); dt += eval_f(s, C, n, j); app_f(s, C, n, i); }
      if (it < tb[i] && (E + dt >= bE)) continue;
      if (dt < bd) { bd = dt; bi = i; tie = 1; } else if (dt == bd && (xs64(rng) % (uint64_t)(++tie)) == 0) bi = i;
    }
    if (bi < 0) bi = (int)(xs64(rng) % (uint64_t)m);
    int j = n - 1 - bi; app_f(s, C, n, bi); if (j != bi) app_f(s, C, n, j);
    E = comp_c(s, n, C); tb[bi] = it + mn + (int)(xs64(rng) % (uint64_t)(mx - mn + 1));
    if (E < bE) { bE = E; memcpy(bs, s, n); }
  }
  memcpy(s, bs, n); free(C); free(bs); free(tb);
}
int64_t tabu_full(int8_t *s, int n, int sk_it, int fu_it, uint64_t sd) {
  uint64_t rng = sd ? sd : 0x9e3779b97f4a7c15ULL;
  if (sk_it > 0) tabu_sk(s, n, sk_it, &rng);
  int32_t *C = calloc(n, sizeof(*C)); int8_t *bs = malloc(n); int32_t *tb = calloc(n, sizeof(*tb));
  memcpy(bs, s, n); int64_t E = comp_c(s, n, C), bE = E;
  int mn = n / 12, mx = n / 5;
  for (int it = 1; it <= fu_it; ++it) {
    int bp = -1; int64_t bd = ((int64_t)1) << 60; int tie = 0;
    for (int p = 0; p < n; ++p) {
      int64_t d = eval_f(s, C, n, p);
      if (it < tb[p] && (E + d >= bE)) continue;
      if (d < bd) { bd = d; bp = p; tie = 1; } else if (d == bd && (xs64(&rng) % (uint64_t)(++tie)) == 0) bp = p;
    }
    if (bp < 0) bp = (int)(xs64(&rng) % (uint64_t)n);
    app_f(s, C, n, bp); E += bd;
    tb[bp] = it + mn + (int)(xs64(&rng) % (uint64_t)(mx - mn + 1));
    if (E < bE) { bE = E; memcpy(bs, s, n); }
  }
  memcpy(s, bs, n); free(C); free(bs); free(tb); return bE;
}
"""
def build_so():
    c = WORK / "labs_tabu.c"; so = WORK / "labs_tabu.so"
    c.write_text(C_SRC)
    subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(c), "-o", str(so)], check=True)
    return str(so)

def e_py(bits):
    n, x = len(bits), int(bits, 2)
    return sum((n - k - 2 * ((x ^ (x >> k)) & ((1 << (n - k)) - 1)).bit_count()) ** 2 for k in range(1, n))

def worker(args):
    so, n, seed, sk, fu, init_b = args
    lib = ctypes.CDLL(so)
    lib.tabu_full.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
    lib.tabu_full.restype = ctypes.c_int64
    r = random.Random(seed); buf = (ctypes.c_int8 * n)()
    if init_b and r.random() < 0.5:
        for i, ch in enumerate(init_b):
            v = 1 if ch == "1" else -1
            buf[i] = -v if r.random() < 0.04 else v
    else:
        for i in range(n): buf[i] = 1 if r.getrandbits(1) else -1
    E = lib.tabu_full(buf, n, sk, fu, seed)
    return n, int(E), "".join("1" if buf[i] > 0 else "0" for i in range(n))

def save(best):
    SUB.mkdir(parents=True, exist_ok=True)
    pay = {"version": 1, "sequences": [{"length": n, "bits": best[n][1]} for n in sorted(best)]}
    tmp = SUB / ".sequences.json.tmp"; tmp.write_text(json.dumps(pay, separators=(",", ":")))
    os.replace(tmp, SUB / "sequences.json")
    resp = subprocess.run(["python3", "-I", str(CHECK), str(SUB)], capture_output=True, text=True)
    print(f"[CHECK] {resp.stdout.strip()}", flush=True)

def main():
    so = build_so(); best = {}; f = SUB / "sequences.json"
    if f.exists():
        for r in json.loads(f.read_text()).get("sequences", []): best[r["length"]] = (e_py(r["bits"]), r["bits"])
    t0 = time.time()
    with mp.Pool(2) as pool:
        for rnd in range(1, 51):
            tasks = [(so, n, (rnd * 10007 + n * 97 + i) & 0xFFFFFFFFFFFFFFFF, 15000, 40000, best[n][1] if n in best else None) for i, n in enumerate(LENGTHS)]
            imp = False
            for n, E, bits in pool.imap_unordered(worker, tasks):
                if E < best.get(n, (10**18, ""))[0]:
                    best[n] = (E, bits); imp = True
                    print(f"[round {rnd} | {time.time()-t0:.1f}s] n={n} NEW BEST E={E} (F={n*n/(2*E):.4f}, R={RECORDS[n]})", flush=True)
            if imp: save(best)

if __name__ == "__main__":
    main()
