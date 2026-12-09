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

/* Branchless single-flip delta using zero-padded sp (valid for indices -n..2n-1) */
static inline int64_t eval_f_pad(const int8_t *sp, const int32_t *C, int n, int p) {
  int64_t d = 0;
  int32_t sp2 = 2 * (int32_t)sp[p];
  int mk = p > (n - 1 - p) ? p : (n - 1 - p);
  for (int k = 1; k <= mk; ++k) {
    int32_t dc = -sp2 * ((int32_t)sp[p - k] + (int32_t)sp[p + k]);
    d += (int64_t)dc * (2 * (int64_t)C[k] + (int64_t)dc);
  }
  return d;
}

static void app_f_pad(int8_t *sp, int32_t *C, int n, int p) {
  int32_t sp2 = 2 * (int32_t)sp[p];
  int mk = p > (n - 1 - p) ? p : (n - 1 - p);
  for (int k = 1; k <= mk; ++k) {
    C[k] -= sp2 * ((int32_t)sp[p - k] + (int32_t)sp[p + k]);
  }
  sp[p] = -sp[p];
}

/* Branchless skew-symmetric pair flip delta for odd n.
 * For skew-symmetric s of odd length n, C[k] == 0 and dc[k] == 0 for all odd k.
 * Thus we only loop over even k = 2, 4, ..., n-1, and apply the k == j-i correction outside.
 */
static inline int64_t eval_pair_sk_odd(const int8_t *sp, const int32_t *C, int n, int i, int j) {
  if (i == j) return eval_f_pad(sp, C, n, i);
  int64_t d = 0;
  int32_t sp2_i = 2 * (int32_t)sp[i];
  int32_t sp2_j = 2 * (int32_t)sp[j];
  for (int k = 2; k < n; k += 2) {
    int32_t dc = -sp2_i * ((int32_t)sp[i - k] + (int32_t)sp[i + k])
                 -sp2_j * ((int32_t)sp[j - k] + (int32_t)sp[j + k]);
    d += (int64_t)dc * (2 * (int64_t)C[k] + (int64_t)dc);
  }
  int k_ij = j - i; /* always even for odd n and i < j */
  int32_t fix_ij = 4 * (int32_t)sp[i] * (int32_t)sp[j];
  int32_t dc_raw = -sp2_i * ((int32_t)sp[i - k_ij] + (int32_t)sp[i + k_ij])
                   -sp2_j * ((int32_t)sp[j - k_ij] + (int32_t)sp[j + k_ij]);
  d += (int64_t)fix_ij * (2 * (int64_t)C[k_ij] + 2 * (int64_t)dc_raw + (int64_t)fix_ij);
  return d;
}

/* Fast O(n) skew-symmetric tabu search with configurable tenure [mn, mx].
 * Returns best skew-symmetric energy, or -1 if exact comp_c verification fails.
 */
int64_t tabu_sk_fast(int8_t *s, int n, int mit, int mn, int mx, uint64_t sd) {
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
  int8_t *s_pad = calloc(3 * n, 1);
  int32_t *tb = calloc(m, sizeof(*tb));
  if (!C || !C_chk || !bs || !s_pad || !tb) {
    free(C); free(C_chk); free(bs); free(s_pad); free(tb);
    return -1;
  }

  int8_t *sp = s_pad + n;
  memcpy(sp, s, n);
  memcpy(bs, s, n);
  int64_t E = comp_c(sp, n, C);
  int64_t bE = E;
  if (mn < 1) mn = 1;
  if (mx < mn) mx = mn;

  for (int it = 1; it <= mit; ++it) {
    int bi = -1;
    int64_t bd = ((int64_t)1) << 60;
    int tie = 0;
    for (int i = 0; i < m; ++i) {
      int j = n - 1 - i;
      int64_t dt = eval_pair_sk_odd(sp, C, n, i, j);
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
      bd = eval_pair_sk_odd(sp, C, n, bi, n - 1 - bi);
    }
    int j = n - 1 - bi;
    app_f_pad(sp, C, n, bi);
    if (j != bi) app_f_pad(sp, C, n, j);
    E += bd;
    tb[bi] = it + mn + (int)(xs64(&rng) % (uint64_t)(mx - mn + 1));
    if (E < bE) {
      bE = E;
      memcpy(bs, sp, n);
    }
  }

  int64_t E_exact = comp_c(sp, n, C_chk);
  int64_t bE_exact = comp_c(bs, n, C_chk);
  int ok = (E == E_exact) && (bE == bE_exact);
  memcpy(s, bs, n);
  free(C); free(C_chk); free(bs); free(s_pad); free(tb);
  return ok ? bE : -1;
}

int64_t tabu_full_fast(int8_t *s, int n, int fu_it, int mn, int mx, uint64_t sd) {
  uint64_t rng = sd ? sd : 0x9e3779b97f4a7c15ULL;
  int32_t *C = calloc(n, sizeof(*C));
  int32_t *C_chk = calloc(n, sizeof(*C_chk));
  int8_t *bs = malloc(n);
  int8_t *s_pad = calloc(3 * n, 1);
  int32_t *tb = calloc(n, sizeof(*tb));
  if (!C || !C_chk || !bs || !s_pad || !tb) {
    free(C); free(C_chk); free(bs); free(s_pad); free(tb);
    return -1;
  }

  int8_t *sp = s_pad + n;
  memcpy(sp, s, n);
  memcpy(bs, s, n);
  int64_t E = comp_c(sp, n, C);
  int64_t bE = E;
  if (mn < 1) mn = 1;
  if (mx < mn) mx = mn;

  for (int it = 1; it <= fu_it; ++it) {
    int bp = -1;
    int64_t bd = ((int64_t)1) << 60;
    int tie = 0;
    for (int p = 0; p < n; ++p) {
      int64_t d = eval_f_pad(sp, C, n, p);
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
      bd = eval_f_pad(sp, C, n, bp);
    }
    app_f_pad(sp, C, n, bp);
    E += bd;
    tb[bp] = it + mn + (int)(xs64(&rng) % (uint64_t)(mx - mn + 1));
    if (E < bE) {
      bE = E;
      memcpy(bs, sp, n);
    }
  }

  int64_t E_exact = comp_c(sp, n, C_chk);
  int64_t bE_exact = comp_c(bs, n, C_chk);
  int ok = (E == E_exact) && (bE == bE_exact);
  memcpy(s, bs, n);
  free(C); free(C_chk); free(bs); free(s_pad); free(tb);
  return ok ? bE : -1;
}
