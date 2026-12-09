#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint64_t xs64(uint64_t *s) {
  uint64_t x = *s;
  x ^= x << 13;
  x ^= x >> 7;
  x ^= x << 17;
  return *s = x;
}

static int64_t comp_c(const int8_t *s, int n, int32_t *C) {
  int64_t E = 0;
  for (int k = 1; k < n; ++k) {
    int32_t c = 0;
    int lim = n - k;
    for (int i = 0; i < lim; ++i) {
      c += (int32_t)s[i] * (int32_t)s[i + k];
    }
    C[k] = c;
    E += (int64_t)c * (int64_t)c;
  }
  return E;
}

static inline int64_t eval_f(const int8_t *s, const int32_t *C, int n, int p) {
  int64_t d = 0;
  int32_t sp2 = 2 * (int32_t)s[p];
  int mk = p > (n - 1 - p) ? p : (n - 1 - p);
  for (int k = 1; k <= mk; ++k) {
    int32_t dc = 0;
    if (p - k >= 0) dc -= sp2 * (int32_t)s[p - k];
    if (p + k < n)  dc -= sp2 * (int32_t)s[p + k];
    d += (int64_t)dc * (2 * (int64_t)C[k] + (int64_t)dc);
  }
  return d;
}

static void app_f(int8_t *s, int32_t *C, int n, int p) {
  int32_t sp2 = 2 * (int32_t)s[p];
  int mk = p > (n - 1 - p) ? p : (n - 1 - p);
  for (int k = 1; k <= mk; ++k) {
    int32_t dc = 0;
    if (p - k >= 0) dc -= sp2 * (int32_t)s[p - k];
    if (p + k < n)  dc -= sp2 * (int32_t)s[p + k];
    C[k] += dc;
  }
  s[p] = -s[p];
}

static inline int64_t eval_pair(const int8_t *s, const int32_t *C, int n, int i, int j) {
  if (i == j) return eval_f(s, C, n, i);
  int64_t d = 0;
  int32_t sp2_i = 2 * (int32_t)s[i];
  int32_t sp2_j = 2 * (int32_t)s[j];
  int32_t fix_ij = 4 * (int32_t)s[i] * (int32_t)s[j];
  int k_ij = j - i;
  for (int k = 1; k < n; ++k) {
    int32_t dc = 0;
    if (i - k >= 0) dc -= sp2_i * (int32_t)s[i - k];
    if (i + k < n)  dc -= sp2_i * (int32_t)s[i + k];
    if (j - k >= 0) dc -= sp2_j * (int32_t)s[j - k];
    if (j + k < n)  dc -= sp2_j * (int32_t)s[j + k];
    if (k == k_ij)  dc += fix_ij;
    if (dc != 0) {
      d += (int64_t)dc * (2 * (int64_t)C[k] + (int64_t)dc);
    }
  }
  return d;
}

/* Skew-symmetric tabu search with O(n) incremental energy updates (E += bd).
 * Returns best skew-symmetric energy, or -1 if exact comp_c verification fails.
 */
int64_t tabu_sk_only(int8_t *s, int n, int mit, uint64_t sd) {
  uint64_t rng = sd ? sd : 0x9e3779b97f4a7c15ULL;
  int m = (n + 1) / 2;
  for (int i = 0; i < m; ++i) {
    int j = n - 1 - i;
    if (j != i) {
      s[j] = (int8_t)(((i & 1) ? -1 : 1) * s[i]);
    }
  }
  int32_t *C = calloc(n, sizeof(*C));
  int32_t *C_chk = calloc(n, sizeof(*C_chk));
  int8_t *bs = malloc(n);
  int32_t *tb = calloc(m, sizeof(*tb));
  if (!C || !C_chk || !bs || !tb) {
    free(C); free(C_chk); free(bs); free(tb);
    return -1;
  }

  memcpy(bs, s, n);
  int64_t E = comp_c(s, n, C);
  int64_t bE = E;
  int mn = m / 10 < 5 ? 5 : m / 10;
  int mx = m / 4 <= mn ? mn + 5 : m / 4;

  for (int it = 1; it <= mit; ++it) {
    int bi = -1;
    int64_t bd = ((int64_t)1) << 60;
    int tie = 0;
    for (int i = 0; i < m; ++i) {
      int j = n - 1 - i;
      int64_t dt = eval_pair(s, C, n, i, j);
      if (it < tb[i] && (E + dt >= bE)) continue;
      if (dt < bd) {
        bd = dt;
        bi = i;
        tie = 1;
      } else if (dt == bd && (xs64(&rng) % (uint64_t)(++tie)) == 0) {
        bi = i;
      }
    }
    if (bi < 0) {
      bi = (int)(xs64(&rng) % (uint64_t)m);
      bd = eval_pair(s, C, n, bi, n - 1 - bi);
    }
    int j = n - 1 - bi;
    app_f(s, C, n, bi);
    if (j != bi) app_f(s, C, n, j);
    E += bd;
    tb[bi] = it + mn + (int)(xs64(&rng) % (uint64_t)(mx - mn + 1));
    if (E < bE) {
      bE = E;
      memcpy(bs, s, n);
    }
  }

  /* Verify exact incremental energy consistency against comp_c */
  int64_t E_exact = comp_c(s, n, C_chk);
  int64_t bE_exact = comp_c(bs, n, C_chk);
  int ok = (E == E_exact) && (bE == bE_exact);
  memcpy(s, bs, n);
  free(C); free(C_chk); free(bs); free(tb);
  return ok ? bE : -1;
}

int64_t tabu_full(int8_t *s, int n, int sk_it, int fu_it, uint64_t sd) {
  uint64_t rng = sd ? sd : 0x9e3779b97f4a7c15ULL;
  if (sk_it > 0) {
    int64_t sk_e = tabu_sk_only(s, n, sk_it, rng ^ 0x5555555555555555ULL);
    if (sk_e < 0) return -1;
  }
  int32_t *C = calloc(n, sizeof(*C));
  int32_t *C_chk = calloc(n, sizeof(*C_chk));
  int8_t *bs = malloc(n);
  int32_t *tb = calloc(n, sizeof(*tb));
  if (!C || !C_chk || !bs || !tb) {
    free(C); free(C_chk); free(bs); free(tb);
    return -1;
  }

  memcpy(bs, s, n);
  int64_t E = comp_c(s, n, C);
  int64_t bE = E;
  int mn = n / 12, mx = n / 5;

  for (int it = 1; it <= fu_it; ++it) {
    int bp = -1;
    int64_t bd = ((int64_t)1) << 60;
    int tie = 0;
    for (int p = 0; p < n; ++p) {
      int64_t d = eval_f(s, C, n, p);
      if (it < tb[p] && (E + d >= bE)) continue;
      if (d < bd) {
        bd = d;
        bp = p;
        tie = 1;
      } else if (d == bd && (xs64(&rng) % (uint64_t)(++tie)) == 0) {
        bp = p;
      }
    }
    if (bp < 0) {
      bp = (int)(xs64(&rng) % (uint64_t)n);
      bd = eval_f(s, C, n, bp);
    }
    app_f(s, C, n, bp);
    E += bd;
    tb[bp] = it + mn + (int)(xs64(&rng) % (uint64_t)(mx - mn + 1));
    if (E < bE) {
      bE = E;
      memcpy(bs, s, n);
    }
  }

  int64_t E_exact = comp_c(s, n, C_chk);
  int64_t bE_exact = comp_c(bs, n, C_chk);
  int ok = (E == E_exact) && (bE == bE_exact);
  memcpy(s, bs, n);
  free(C); free(C_chk); free(bs); free(tb);
  return ok ? bE : -1;
}
