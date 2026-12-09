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

int64_t eval_energy_c(const int8_t *s, int n) {
  int32_t *C = malloc(n * sizeof(*C));
  if (!C) return -1;
  int64_t E = comp_c(s, n, C);
  free(C);
  return E;
}

/* Exhaustive 1-bit and 2-bit steepest descent in full space.
 * Uses precomputed v_i[k] = -s[i] * (sp[i-k] + sp[i+k]) for ultra-fast dot products.
 */
int64_t steepest_1_2_descent(int8_t *s, int n) {
  int32_t *C = calloc(n, sizeof(*C));
  int32_t *C_chk = calloc(n, sizeof(*C_chk));
  int8_t *s_pad = calloc(3 * n, 1);
  int64_t *d1 = malloc(n * sizeof(*d1));
  int16_t *V = malloc((size_t)n * (size_t)n * sizeof(*V));
  if (!C || !C_chk || !s_pad || !d1 || !V) {
    free(C); free(C_chk); free(s_pad); free(d1); free(V);
    return -1;
  }

  int8_t *sp = s_pad + n;
  memcpy(sp, s, n);
  int64_t E = comp_c(sp, n, C);

  for (;;) {
    /* 1-bit steepest descent */
    for (;;) {
      int bp = -1;
      int64_t bd = 0;
      for (int p = 0; p < n; ++p) {
        int64_t d = eval_f_pad(sp, C, n, p);
        if (d < bd) {
          bd = d;
          bp = p;
        }
      }
      if (bp < 0) break;
      app_f_pad(sp, C, n, bp);
      E += bd;
    }

    /* Precompute d1[i] and V[i * n + k] */
    for (int i = 0; i < n; ++i) {
      d1[i] = eval_f_pad(sp, C, n, i);
      int16_t *vi = V + (size_t)i * (size_t)n;
      int16_t neg_si = -(int16_t)sp[i];
      vi[0] = 0;
      for (int k = 1; k < n; ++k) {
        vi[k] = neg_si * ((int16_t)sp[i - k] + (int16_t)sp[i + k]);
      }
    }

    /* Exhaustive 2-bit scan */
    int bi = -1, bj = -1;
    int64_t bd2 = 0;
    for (int i = 0; i < n - 1; ++i) {
      const int16_t *vi = V + (size_t)i * (size_t)n;
      int64_t d1_i = d1[i];
      int32_t si = (int32_t)sp[i];
      for (int j = i + 1; j < n; ++j) {
        const int16_t *vj = V + (size_t)j * (size_t)n;
        int32_t dot = 0;
        for (int k = 1; k < n; ++k) {
          dot += (int32_t)vi[k] * (int32_t)vj[k];
        }
        int k_ij = j - i;
        int32_t fix_ij = 4 * si * (int32_t)sp[j];
        int32_t dc_raw = 2 * ((int32_t)vi[k_ij] + (int32_t)vj[k_ij]);
        int64_t d = d1_i + d1[j] + 8 * (int64_t)dot
                  + (int64_t)fix_ij * (2 * (int64_t)C[k_ij] + 2 * (int64_t)dc_raw + (int64_t)fix_ij);
        if (d < bd2) {
          bd2 = d;
          bi = i;
          bj = j;
        }
      }
    }

    if (bi < 0) break;
    app_f_pad(sp, C, n, bi);
    app_f_pad(sp, C, n, bj);
    E += bd2;
  }

  int64_t E_exact = comp_c(sp, n, C_chk);
  if (E != E_exact) {
    free(C); free(C_chk); free(s_pad); free(d1); free(V);
    return -1;
  }
  memcpy(s, sp, n);
  free(C); free(C_chk); free(s_pad); free(d1); free(V);
  return E;
}

static int64_t tabu_full_internal(int8_t *s, int n, int fu_it, int mn, int mx, uint64_t *rng) {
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
      } else if (d == bd && (xs64(rng) % (uint64_t)(++tie)) == 0) {
        bp = p;
      }
    }
    if (bp < 0) {
      bp = (int)(xs64(rng) % (uint64_t)n);
      bd = eval_f_pad(sp, C, n, bp);
    }
    app_f_pad(sp, C, n, bp);
    E += bd;
    tb[bp] = it + mn + (int)(xs64(rng) % (uint64_t)(mx - mn + 1));
    if (E < bE) {
      bE = E;
      memcpy(bs, sp, n);
    }
  }

  int64_t bE_exact = comp_c(bs, n, C_chk);
  if (bE != bE_exact) {
    free(C); free(C_chk); free(bs); free(s_pad); free(tb);
    return -1;
  }
  memcpy(s, bs, n);
  free(C); free(C_chk); free(bs); free(s_pad); free(tb);
  return bE;
}

/* Iterated Local Search: exhaustive 1+2-flip descent + (2..5 bit kicks + tabu + 1+2-flip descent). */
int64_t ils_search(int8_t *s, int n, int n_iters, int min_kick, int max_kick, int tabu_iters, uint64_t sd) {
  uint64_t rng = sd ? sd : 0x9e3779b97f4a7c15ULL;
  int8_t *bs = malloc(n);
  int8_t *cur = malloc(n);
  if (!bs || !cur) {
    free(bs); free(cur);
    return -1;
  }

  int64_t bE = steepest_1_2_descent(s, n);
  if (bE < 0) {
    free(bs); free(cur);
    return -1;
  }
  memcpy(bs, s, n);

  int mn = (int)(0.08 * n);
  int mx = (int)(0.15 * n);
  if (mn < 5) mn = 5;
  if (mx <= mn) mx = mn + 5;

  for (int it = 0; it < n_iters; ++it) {
    memcpy(cur, bs, n);
    int k = min_kick + (int)(xs64(&rng) % (uint64_t)(max_kick - min_kick + 1));
    for (int f = 0; f < k; ++f) {
      int pos = (int)(xs64(&rng) % (uint64_t)n);
      cur[pos] = -cur[pos];
    }
    if (tabu_iters > 0) {
      int64_t tE = tabu_full_internal(cur, n, tabu_iters, mn, mx, &rng);
      if (tE < 0) {
        free(bs); free(cur);
        return -1;
      }
    }
    int64_t E = steepest_1_2_descent(cur, n);
    if (E < 0) {
      free(bs); free(cur);
      return -1;
    }
    if (E < bE) {
      bE = E;
      memcpy(bs, cur, n);
    }
  }

  memcpy(s, bs, n);
  free(bs); free(cur);
  return bE;
}
