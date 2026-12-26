/* C11 mirror of _numba_kernels.py. Output and workspace are caller-owned.
   Each trial stores n,y,x,z, selection, cohorts used, stop code, cumulative
   draws and cohort doses. Configuration layout is defined in _engine.py. */
#include <stdint.h>
#if defined(__clang__) && defined(_WIN32)
#if !__has_include(<math.h>)
#define NO_WINDOWS_SDK
#endif
#endif
#ifdef NO_WINDOWS_SDK
/* Standalone clang object build without the Windows SDK. */
#define INFINITY __builtin_inf()
extern double fabs(double), lgamma(double), log(double), log1p(double),
    exp(double), sqrt(double), erfc(double), fmin(double, double);
extern void *malloc(__SIZE_TYPE__);
extern void free(void *);
#else
#include <math.h>
#include <stdlib.h>
#endif
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

static void init_rng(uint64_t seed, uint64_t *state) {
  int i;
  uint64_t z;
  for (i = 0; i < 4; i++) {
    seed = (uint64_t)((seed + 11400714819323198485ULL));
    z = seed;
    z = ((z ^ (z >> 30ULL)) * 13787848793156543929ULL);
    z = ((z ^ (z >> 27ULL)) * 10723151780598845931ULL);
    state[i] = (z ^ (z >> 31ULL));
  }
}
static double draw(double *u, uint64_t *state) {
  uint64_t pos;
  uint64_t t;
  uint64_t x;
  pos = state[4];
  state[4] += 1ULL;
  if (state[6]) {
    if (pos >= state[6]) {
      return 0.0;
    }
    return u[pos];
  }
  x = (state[1] * 5ULL);
  x = (((x << 7ULL) | (x >> 57ULL)) * 9ULL);
  t = (state[1] << 17ULL);
  state[2] ^= state[0];
  state[3] ^= state[1];
  state[1] ^= state[2];
  state[0] ^= state[3];
  state[2] ^= t;
  state[3] = ((state[3] << 45ULL) | (state[3] >> 19ULL));
  return ((double)((x >> 11ULL)) * (1.0 / 9007199254740992.0));
}
static void pool(double *values, double *weights, double *ends, int size) {
  int blocks;
  int first;
  int j;
  int k;
  blocks = 0;
  for (j = 0; j < size; j++) {
    values[blocks] = values[j];
    weights[blocks] = weights[j];
    ends[blocks] = j;
    blocks += 1;
    while (((blocks > 1) && (values[(blocks - 2)] > values[(blocks - 1)]))) {
      k = (blocks - 2);
      values[k] =
          (((values[k] * weights[k]) + (values[(k + 1)] * weights[(k + 1)])) /
           (weights[k] + weights[(k + 1)]));
      weights[k] += weights[(k + 1)];
      ends[k] = j;
      blocks -= 1;
    }
  }
  j = size;
  for (k = (blocks - 1); k > -1; k--) {
    first = ((k == 0) ? 0 : ((int)(ends[(k - 1)]) + 1));
    while ((j > first)) {
      j -= 1;
      values[j] = values[k];
    }
  }
}
static double nonzero(double v) { return ((fabs(v) < 1e-300) ? 1e-300 : v); }
API double bootpsi_betainc(double a, double b, double x) {
  double c;
  double change;
  double coeff;
  double d;
  double factor;
  int flip;
  double h;
  int half;
  int m;
  double t;
  double tmp;
  if (x <= 0.0) {
    return 0.0;
  }
  if (x >= 1.0) {
    return 1.0;
  }
  flip = (x > ((a + 1) / ((a + b) + 2)));
  if (flip) {
    tmp = a;
    a = b;
    b = tmp;
    x = (1.0 - x);
  }
  factor = (exp(((((lgamma((a + b)) - lgamma(a)) - lgamma(b)) + (a * log(x))) +
                 (b * log1p(-x)))) /
            a);
  c = 1.0;
  d = (1.0 / nonzero((1.0 - (((a + b) * x) / (a + 1)))));
  h = d;
  for (m = 1; m < 1001; m++) {
    t = (a + (2 * m));
    for (half = 0; half < 2; half++) {
      coeff =
          ((half == 0) ? (((m * (b - m)) * x) / ((t - 1) * t))
                       : (((-(a + m) * ((a + b) + m)) * x) / (t * (t + 1))));
      d = (1.0 / nonzero((1.0 + (coeff * d))));
      c = nonzero((1.0 + (coeff / c)));
      change = (c * d);
      h *= change;
    }
    if ((fabs((change - 1.0)) < 4e-16)) {
      break;
    }
  }
  return (flip ? (1.0 - (factor * h)) : (factor * h));
}
static double quantile(double p) {
  double hi;
  int i;
  double lo;
  double mid;
  double tail;
  if (p <= 0.0) {
    return -INFINITY;
  }
  if (p >= 1.0) {
    return INFINITY;
  }
  tail = fmin(p, (1.0 - p));
  lo = 0.0;
  hi = 40.0;
  for (i = 0; i < 64; i++) {
    mid = ((lo + hi) * 0.5);
    if (((0.5 * erfc((mid / sqrt(2.0)))) > tail)) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return ((p < 0.5) ? -mid : mid);
}
static double utility(double *cfg, double *des, int n, int y, int x, int z,
                      int method) {
  double q;
  int width;
  width = (int)(cfg[6]);
  q = ((((100.0 * x) + (cfg[15] * ((n - y) - x))) + (cfg[16] * z)) / 100.0);
  if (method == 1) {
    return (q / n);
  }
  if (method == 0) {
    return ((cfg[17] + q) / ((n + cfg[17]) + cfg[18]));
  }
  if (cfg[16] == 0) {
    return des[((((n * width) + y) * width) + x)];
  }
  return bootpsi_betainc(((cfg[18] + n) - q), (cfg[17] + q), (1.0 - cfg[19]));
}
static int next12(int cur, double *n, double *y, double *x, double *z,
                  double *adm, double *cfg, double *des, double *u,
                  uint64_t *state) {
  int any_ok;
  double best;
  int count;
  int doses;
  int first;
  int j;
  int k;
  int last;
  int pick;
  double rate;
  double score;
  int second;
  int top;
  doses = (int)(cfg[1]);
  any_ok = 0;
  for (j = 0; j < doses; j++) {
    if (adm[j]) {
      any_ok = 1;
    }
  }
  if (!any_ok) {
    return -1;
  }
  rate = ((n[cur] > 0) ? (y[cur] / n[cur]) : 0.0);
  if (((n[cur] >= cfg[11]) && (rate < cfg[8]) && ((cur + 1) < doses) &&
       (n[(cur + 1)] == 0) && adm[(cur + 1)] && (!cfg[14] || adm[cur]))) {
    return (cur + 1);
  }
  if (rate >= cfg[8]) {
    for (j = (cur - 1); j > -1; j--) {
      if (adm[j]) {
        return j;
      }
    }
    if ((cfg[13] && (cur > 0))) {
      return -2;
    }
    if (adm[cur]) {
      return cur;
    }
  } else {
    top = (((rate > cfg[7]) && (n[cur] >= cfg[10])) ? cur : (cur + 1));
    best = -1.0;
    count = 0;
    first = 0;
    second = 0;
    last = 0;
    for (j = (cur - 1); j < (top + 1); j++) {
      if (((j < 0) || (j >= doses) || !adm[j])) {
        continue;
      }
      score = utility(cfg, des, (int)(n[j]), (int)(y[j]), (int)(x[j]),
                      (int)(z[j]), 2);
      if (score > best) {
        best = score;
        count = 0;
        first = j;
      }
      if (score == best) {
        count += 1;
        if (count == 2) {
          second = j;
        }
        last = j;
      }
    }
    if (count) {
      if (((count > 1) && cfg[12])) {
        pick = (int)((draw(u, state) * count));
        if (pick == 0) {
          return first;
        }
        if (pick == 1) {
          return second;
        }
      }
      return last;
    }
  }
  if (cfg[13]) {
    return -2;
  }
  for (k = 1; k < doses; k++) {
    if (((cur >= k) && adm[(cur - k)])) {
      return (cur - k);
    }
    if ((((cur + k) < doses) && adm[(cur + k)])) {
      return (cur + k);
    }
  }
  return -1;
}
API int bootpsi_next12(int cur, double *n, double *y, double *x, double *z,
                       double *adm, double *cfg, double *des, double *u,
                       uint64_t *state) {
  init_rng(state[5], state);
  return next12(cur, n, y, x, z, adm, cfg, des, u, state);
}

static void admissible(double *n, double *y, double *x, double *adm,
                       double *cfg, double *safe, double *active) {
  int idx;
  int j;
  int ok;
  int width;
  width = (int)(cfg[6]);
  ok = 1;
  for (j = 0; j < (int)(cfg[1]); j++) {
    idx = ((int)(n[j]) * width);
    if (!safe[(idx + (int)(y[j]))]) {
      ok = 0;
    }
    adm[j] = (active[(idx + (int)(x[j]))] ? ok : 0);
  }
}
static int select(double *n, double *y, double *x, double *z, double *adm,
                  double *cfg, double *des, double *values, double *weights,
                  double *ends) {
  double a;
  double b;
  double best;
  double dist;
  int doses;
  double gap;
  int j;
  int joint;
  int k;
  int mtd;
  int obd;
  int size;
  double total;
  double v;
  double value;
  doses = (int)(cfg[1]);
  joint = (cfg[0] == 2);
  a = cfg[21];
  b = cfg[22];
  size = 0;
  for (j = 0; j < doses; j++) {
    if (((n[j] > 0) && (joint || adm[j]))) {
      total = ((n[j] + a) + b);
      values[size] = ((y[j] + a) / total);
      weights[size] = (joint ? 1.0
                             : (1.0 / (((y[j] + a) * ((n[j] - y[j]) + b)) /
                                       ((total * total) * (total + 1)))));
      size += 1;
    }
  }
  pool(values, weights, ends, size);
  k = 0;
  mtd = -1;
  gap = 2.0;
  for (j = 0; j < doses; j++) {
    if (((n[j] > 0) && (joint || adm[j]))) {
      v = (joint ? values[k] : (values[k] + ((k + 1) * 1e-10)));
      dist = fabs((v - cfg[9]));
      if (((joint && (dist <= (gap + 1e-10))) ||
           (!joint && (dist < gap) && (v <= cfg[23])))) {
        gap = fmin(gap, dist);
        mtd = j;
      }
      k += 1;
    }
  }
  if (!joint) {
    return (mtd + 1);
  }
  best = -1.0;
  obd = -1;
  for (j = 0; j < (mtd + 1); j++) {
    if ((adm[j] && (n[j] > 0))) {
      value = utility(cfg, des, (int)(n[j]), (int)(y[j]), (int)(x[j]),
                      (int)(z[j]), (int)(cfg[20]));
      if ((value > (best + 1e-12))) {
        best = value;
        obd = j;
      }
    }
  }
  return (obd + 1);
}
static int run(double *cfg, double *prob, double *fixed, double *safe,
               double *active, double *de, double *es, double *des, double *u,
               uint64_t *state, double *out, double *work,
               const int64_t *groups) {
  double *adm;
  int base;
  int cohorts;
  int cur;
  int doses;
  int down;
  double *ends;
  int h;
  int i;
  int idx;
  int j;
  int kind;
  int left;
  int limit;
  int m;
  int meta;
  double *n;
  double normal;
  int nxt;
  int offset;
  int ok;
  int patient;
  double r;
  int reason;
  double rho;
  int right;
  int rounds;
  int size;
  int step;
  int stride;
  int t;
  int tox;
  int trial;
  int up;
  int used;
  double v;
  double *values;
  double *weights;
  int width;
  double *x;
  double *y;
  double *z;
  kind = (int)(cfg[0]);
  doses = (int)(cfg[1]);
  cohorts = (int)(cfg[3]);
  width = (int)(cfg[6]);
  step = (int)(cfg[28]);
  stride = (((4 * doses) + 4) + cohorts);
  adm = work + 0;
  values = work + doses;
  weights = work + (2 * doses);
  ends = work + (3 * doses);
  init_rng(state[5], state);
  for (trial = 0; trial < (int)(cfg[2]); trial++) {
    const double *curve = prob + groups[trial] * doses * (kind == 2 ? 3 : 1);
    base = (trial * stride);
    n = out + base;
    y = out + (base + doses);
    x = out + (base + (2 * doses));
    z = out + (base + (3 * doses));
    meta = (base + (4 * doses));
    cur = (int)(cfg[5]);
    reason = 2;
    limit = doses;
    rounds = (cfg[27] ? doses : cohorts);
    used = 0;
    for (i = 0; i < rounds; i++) {
      size = (int)(cfg[4]);
      if (cfg[27]) {
        cur = i;
        size = (int)(fixed[i]);
      } else {
        out[((meta + 4) + i)] = (cur + 1);
        used += 1;
      }
      for (patient = 0; patient < size; patient++) {
        r = draw(u, state);
        tox = (r < curve[cur]);
        n[cur] += 1;
        if (tox) {
          y[cur] += 1;
        }
        if (kind == 2) {
          v = draw(u, state);
          rho = cfg[26];
          if (rho != 0.0) {
            normal = ((rho * quantile(r)) +
                      (sqrt((1.0 - (rho * rho))) * quantile(v)));
            v = (0.5 * erfc((-normal / sqrt(2.0))));
          }
          if ((v < curve[(cur + ((tox ? 2 : 1) * doses))])) {
            x[cur] += 1;
            if (tox) {
              z[cur] += 1;
            }
          }
        }
      }
      if (cfg[27]) {
        continue;
      }
      m = (int)(n[cur]);
      t = (int)(y[cur]);
      idx = ((m * width) + t);
      if (kind == 2) {
        admissible(n, y, x, adm, cfg, safe, active);
        nxt = next12(cur, n, y, x, z, adm, cfg, des, u, state);
        if (nxt < 0) {
          reason = ((nxt == -1) ? 0 : 3);
          break;
        }
        if (((cfg[24] > 0) && (m >= cfg[24]) && (cfg[25] || (nxt == cur)))) {
          reason = 1;
          break;
        }
        cur = nxt;
      } else {
        if (((kind == 0) && (i == (cohorts - 1)))) {
          break;
        }
        if (((safe[idx] >= 1) ||
             ((cur == 0) && (active[idx] >= 1) &&
              ((kind == 1) || (safe[((m * width) + m)] >= 1))))) {
          limit = fmin(limit, cur);
          if (cur == 0) {
            reason = 0;
            break;
          }
        }
        nxt = cur;
        if (kind == 0) {
          if (((t <= es[m]) && ((cur + 1) < limit))) {
            nxt = (cur + 1);
          } else {
            if (((t >= de[m]) && (cur > 0))) {
              nxt = (cur - 1);
            }
          }
          if (((m >= cfg[24]) && (nxt == cur))) {
            reason = 1;
            break;
          }
        } else {
          if (cur >= limit) {
            nxt = (cur - 1);
          } else {
            offset = ((((m / step) * ((((m / step) - 1) * step) + 2)) / 2) + t);
            down = 0;
            up = 0;
            if (cur > 0) {
              h = ((int)(n[(cur - 1)]) / step);
              left = (((h * (((h - 1) * step) + 2)) / 2) + (int)(y[(cur - 1)]));
              if (de[((left * (int)(cfg[29])) + offset)]) {
                down = 1;
              }
            }
            if (((cur + 1) < limit)) {
              h = ((int)(n[(cur + 1)]) / step);
              right =
                  (((h * (((h - 1) * step) + 2)) / 2) + (int)(y[(cur + 1)]));
              if (es[((offset * (int)(cfg[29])) + right)]) {
                up = 1;
              }
            }
            nxt = ((cur + up) - down);
          }
        }
        cur = nxt;
      }
    }
    if (kind == 2) {
      admissible(n, y, x, adm, cfg, safe, active);
    } else {
      ok = 1;
      for (j = 0; j < doses; j++) {
        idx = (((int)(n[j]) * width) + (int)(y[j]));
        if (((safe[idx] > 1) || ((j == 0) && (active[idx] > 1)))) {
          ok = 0;
        }
        adm[j] = ok;
      }
    }
    if (((reason == 2) || (reason == 1))) {
      out[meta] = select(n, y, x, z, adm, cfg, des, values, weights, ends);
    }
    out[(meta + 1)] = used;
    out[(meta + 2)] = reason;
    out[(meta + 3)] = (double)(state[4]);
  }
  return 0;
}

API int bootpsi_pava_weighted(double *values, double *weights, int size) {
  if (size < 0)
    return -1;
  if (!size)
    return 0;
  double *ends = malloc(sizeof(double) * size);
  if (!ends)
    return -1;
  pool(values, weights, ends, size);
  free(ends);
  return 0;
}
API int bootpsi_pava_equal(double *values, int size) {
  if (size < 0)
    return -1;
  if (!size)
    return 0;
  double *weights = malloc(sizeof(double) * size);
  if (!weights)
    return -1;
  for (int i = 0; i < size; ++i)
    weights[i] = 1;
  int result = bootpsi_pava_weighted(values, weights, size);
  free(weights);
  return result;
}

API int bootpsi_boin_simulate_batch(double *cfg, double *prob, double *fixed,
                                    double *safe, double *active, double *de,
                                    double *es, double *des, double *u,
                                    uint64_t *state, double *out, double *work,
                                    const int64_t *groups) {
  return run(cfg, prob, fixed, safe, active, de, es, des, u, state, out, work,
             groups);
}
API int bootpsi_cfo_simulate_batch(double *cfg, double *prob, double *fixed,
                                   double *safe, double *active, double *de,
                                   double *es, double *des, double *u,
                                   uint64_t *state, double *out, double *work,
                                   const int64_t *groups) {
  return run(cfg, prob, fixed, safe, active, de, es, des, u, state, out, work,
             groups);
}
API int bootpsi_boin12_simulate_batch(double *cfg, double *prob, double *fixed,
                                      double *safe, double *active, double *de,
                                      double *es, double *des, double *u,
                                      uint64_t *state, double *out,
                                      double *work, const int64_t *groups) {
  return run(cfg, prob, fixed, safe, active, de, es, des, u, state, out, work,
             groups);
}
API int bootpsi_bootstrap_phase1(double *cfg, double *prob, double *fixed,
                                 double *safe, double *active, double *de,
                                 double *es, double *des, double *u,
                                 uint64_t *state, double *out, double *work,
                                 const int64_t *groups) {
  return run(cfg, prob, fixed, safe, active, de, es, des, u, state, out, work,
             groups);
}
API int bootpsi_bootstrap_phase12(double *cfg, double *prob, double *fixed,
                                  double *safe, double *active, double *de,
                                  double *es, double *des, double *u,
                                  uint64_t *state, double *out, double *work,
                                  const int64_t *groups) {
  return run(cfg, prob, fixed, safe, active, de, es, des, u, state, out, work,
             groups);
}
