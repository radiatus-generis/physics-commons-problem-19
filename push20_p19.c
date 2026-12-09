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

/* 64-bit bit-packed exact energy using __builtin_popcountll */
int64_t eval_energy_popcnt(const int8_t *s, int n) {
  int nw = (n + 63) / 64;
  uint64_t w[10];
  memset(w, 0, sizeof(w));
  for (int i = 0; i < n; ++i) {
    if (s[i] > 0) w[i >> 6] |= (1ULL << (i & 63));
  }
  int64_t E = 0;
  for (int k = 1; k < n; ++k) {
    int lim = n - k;
    int word_shift = k >> 6;
    int bit_shift = k & 63;
    int full_words = lim >> 6;
    int rem_bits = lim & 63;
    int agree = 0;
    for (int j = 0; j < full_words; ++j) {
      uint64_t a = w[j];
      uint64_t b = w[j + word_shift] >> bit_shift;
      if (bit_shift && (j + word_shift + 1 < nw)) {
        b |= w[j + word_shift + 1] << (64 - bit_shift);
      }
      agree += __builtin_popcountll(~(a ^ b));
    }
    if (rem_bits) {
      uint64_t mask = (1ULL << rem_bits) - 1ULL;
      uint64_t a = w[full_words];
      uint64_t b = w[full_words + word_shift] >> bit_shift;
      if (bit_shift && (full_words + word_shift + 1 < nw)) {
        b |= w[full_words + word_shift + 1] << (64 - bit_shift);
      }
      agree += __builtin_popcountll((~(a ^ b)) & mask);
    }
    int32_t c = 2 * agree - lim;
    E += (int64_t)c * (int64_t)c;
  }
  return E;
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

int64_t steepest_1_2_descent(int8_t *s, int n) {
  int32_t *C = calloc(n, sizeof(*C));
  int8_t *s_pad = calloc(3 * n, 1);
  int64_t *d1 = malloc(n * sizeof(*d1));
  int16_t *V = malloc((size_t)n * (size_t)n * sizeof(*V));
  if (!C || !s_pad || !d1 || !V) {
    free(C); free(s_pad); free(d1); free(V);
    return -1;
  }

  int8_t *sp = s_pad + n;
  memcpy(sp, s, n);
  int64_t E = comp_c(sp, n, C);

  for (;;) {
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

    for (int i = 0; i < n; ++i) {
      d1[i] = eval_f_pad(sp, C, n, i);
      int16_t *vi = V + (size_t)i * (size_t)n;
      int16_t neg_si = -(int16_t)sp[i];
      vi[0] = 0;
      for (int k = 1; k < n; ++k) {
        vi[k] = neg_si * ((int16_t)sp[i - k] + (int16_t)sp[i + k]);
      }
    }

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

  int64_t E_chk = eval_energy_popcnt(sp, n);
  if (E != E_chk) {
    free(C); free(s_pad); free(d1); free(V);
    return -1;
  }
  memcpy(s, sp, n);
  free(C); free(s_pad); free(d1); free(V);
  return E;
}

static int64_t tabu_full_internal(int8_t *s, int n, int fu_it, int mn, int mx, uint64_t *rng) {
  int32_t *C = calloc(n, sizeof(*C));
  int8_t *bs = malloc(n);
  int8_t *s_pad = calloc(3 * n, 1);
  int32_t *tb = calloc(n, sizeof(*tb));
  if (!C || !bs || !s_pad || !tb) {
    free(C); free(bs); free(s_pad); free(tb);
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

  int64_t bE_chk = eval_energy_popcnt(bs, n);
  if (bE != bE_chk) {
    free(C); free(bs); free(s_pad); free(tb);
    return -1;
  }
  memcpy(s, bs, n);
  free(C); free(bs); free(s_pad); free(tb);
  return bE;
}

/* Iterated Tabu Search + window-shift/block-perturbation + 2-opt descent */
int64_t push20_its(int8_t *s, int n, int n_iters, int tabu_iters, uint64_t sd) {
  uint64_t rng = sd ? sd : 0x9e3779b97f4a7c15ULL;
  int8_t *bs = malloc(n);
  int8_t *cur = malloc(n);
  int8_t *tmp = malloc(n);
  if (!bs || !cur || !tmp) {
    free(bs); free(cur); free(tmp);
    return -1;
  }

  int64_t bE = steepest_1_2_descent(s, n);
  if (bE < 0) {
    free(bs); free(cur); free(tmp);
    return -1;
  }
  memcpy(bs, s, n);
  memcpy(cur, s, n);

  int mn = (int)(0.08 * n);
  int mx = (int)(0.15 * n);
  if (mn < 5) mn = 5;
  if (mx <= mn) mx = mn + 5;

  for (int it = 0; it < n_iters; ++it) {
    /* 80% restart from global best bs, 20% from current cur */
    if ((xs64(&rng) % 5ULL) != 0) {
      memcpy(cur, bs, n);
    }
    int mode = (int)(xs64(&rng) % 3ULL);
    if (mode == 0) {
      /* k-bit random kick (2..8 bits) */
      int k = 2 + (int)(xs64(&rng) % 7ULL);
      for (int f = 0; f < k; ++f) {
        int pos = (int)(xs64(&rng) % (uint64_t)n);
        cur[pos] = -cur[pos];
      }
    } else if (mode == 1) {
      /* block-flip of window [a, a+w) */
      int w = 3 + (int)(xs64(&rng) % 8ULL);
      int a = (int)(xs64(&rng) % (uint64_t)(n - w + 1));
      for (int i = a; i < a + w; ++i) cur[i] = -cur[i];
    } else {
      /* window cyclic shift of [a, a+w) */
      int w = 4 + (int)(xs64(&rng) % 13ULL);
      int a = (int)(xs64(&rng) % (uint64_t)(n - w + 1));
      int sh = 1 + (int)(xs64(&rng) % 3ULL);
      for (int i = 0; i < w; ++i) tmp[i] = cur[a + ((i + sh) % w)];
      for (int i = 0; i < w; ++i) cur[a + i] = tmp[i];
    }

    if (tabu_iters > 0) {
      int64_t tE = tabu_full_internal(cur, n, tabu_iters, mn, mx, &rng);
      if (tE < 0) {
        free(bs); free(cur); free(tmp);
        return -1;
      }
    }
    int64_t E = steepest_1_2_descent(cur, n);
    if (E < 0) {
      free(bs); free(cur); free(tmp);
      return -1;
    }
    if (E < bE) {
      bE = E;
      memcpy(bs, cur, n);
    }
  }

  memcpy(s, bs, n);
  free(bs); free(cur); free(tmp);
  return bE;
}
