"""CFO adjacent-dose comparisons and cached decisions."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import betainc, betaincc, betaln, roots_legendre
from scipy.stats import binom

from .boin import _select
from .pava import Record


@dataclass(frozen=True)
class CFOConfig:
    target: float
    ncohort: int
    cohortsize: int = 3
    init_level: int = 1
    alp_prior: float | None = None
    bet_prior: float | None = None
    cutoff_eli: float = 0.95
    early_stop: float = 0.95


def priors(t, a, b):
    a = t if a is None else a
    b = 1 - t if b is None else b
    if not (0 < t < 1 and a > 0 and b > 0):
        raise ValueError("Invalid target or prior")
    return a, b


def cfo_margin_phi(y, n, lower, upper):
    upper = min(upper, 1.0)
    return (betainc(y + 1, n - y + 1, upper) - betainc(y + 1, n - y + 1, lower)) / (
        (n + 1) * (upper - lower)
    )


@lru_cache(128)
def _basis(n, phi, a, b):
    # Transform x near zero and split the upper integral near the .999 cutoff.
    t, w = roots_legendre(96)
    t = (t + 1) / 2
    w = w / 2
    power = max(2.0, min(100.0, 8 / a))
    x = phi * t**power
    wt = phi * power * t ** (power - 1) * w
    last = phi
    for end in (0.9, 0.99, 0.999):
        if end <= last:
            continue
        x = np.r_[x, last + (end - last) * t]
        wt = np.r_[wt, (end - last) * w]
        last = end
    y = np.arange(n + 1)[:, None]
    aa = a + y
    bb = b + n - y
    pdf = np.exp((aa - 1) * np.log(x) + (bb - 1) * np.log1p(-x) - betaln(aa, bb)) * wt
    return pdf, betainc(aa, bb, x), betaincc(aa, bb, x)


@lru_cache(512)
def _pair(n1, n2, phi, a, b):
    f, F, _ = _basis(n1, phi, a, b)
    g, _, G = _basis(n2, phi, a, b)

    def ratio(left, right):
        # Each normalizer is truncated at .999 as in CFO.next.
        return (left[:, :96] @ right[:, :96].T) / (left @ right.T)

    return ratio(f, G), ratio(F, g)


def cfo_prob_int(phi, y1, n1, y2, n2, alp_prior, bet_prior):
    return tuple(float(p[y1, y2]) for p in _pair(n1, n2, phi, alp_prior, bet_prior))


def _odds(n1, n2, phi, side, a, b):
    if side not in ("L", "R"):
        raise ValueError("side must be L or R")
    p, q = _pair(n1, n2, phi, a, b)
    with np.errstate(divide="ignore", invalid="ignore"):
        left = (1 - p) * (1 - q) / (p * q)
        return left if side == "L" else 1 / left


def cfo_or_value(phi, y1, n1, y2, n2, alp_prior, bet_prior, side):
    return float(_odds(n1, n2, phi, side, alp_prior, bet_prior)[y1, y2])


@lru_cache(1024)
def cfo_optim_gamma(n1, n2, phi, side, alp_prior, bet_prior):
    odds = _odds(n1, n2, phi, side, alp_prior, bet_prior).ravel("F")
    if len(odds) == 1:
        return np.inf
    i = np.argsort(odds, kind="stable")
    y = np.arange(n1 + 1)
    z = np.arange(n2 + 1)
    h0 = np.outer(binom.pmf(y, n1, phi), cfo_margin_phi(z, n2, phi, 2 * phi)).ravel(
        "F"
    )[i]
    h1 = np.outer(cfo_margin_phi(y, n1, 0, phi), binom.pmf(z, n2, phi)).ravel("F")[i]
    if side == "R":
        h0, h1 = h1, h0
    err = np.cumsum(h0)[:-1] + np.cumsum(h1[::-1])[-2::-1]
    k = np.argmin(err)
    return 0.0 if err[k] > 1 else float(odds[i[k]])


_TABLES = {}


class CFOTable:
    """Flat pair indices use consecutive (n,y) blocks for each grid size."""

    def __new__(
        cls,
        target,
        max_n,
        cohortsize=3,
        alp_prior=None,
        bet_prior=None,
        cutoff_eli=0.95,
        early_stop=0.95,
        step=None,
    ):
        a, b = priors(target, alp_prior, bet_prior)
        step = cohortsize if step is None else step
        key = (target, max_n, step, a, b, cutoff_eli, early_stop)
        if key in _TABLES:
            return _TABLES[key]
        self = super().__new__(cls)
        self.key = key
        self.step = step
        self.max_n = max_n
        self.n_grid = np.arange(0, max_n + 1, step)
        self.offset = {}
        size = 0
        for n in self.n_grid:
            self.offset[int(n)] = size
            size += int(n) + 1
        self.size = size
        de = np.zeros((size, size), bool)
        es = np.zeros_like(de)
        for n1, i in self.offset.items():
            for n2, j in self.offset.items():
                if not n1 + n2:
                    continue
                for side, arr in [("L", de), ("R", es)]:
                    gamma = cfo_optim_gamma(n1, n2, target, side, a, b)
                    arr[i : i + n1 + 1, j : j + n2 + 1] = (
                        _odds(n1, n2, target, side, a, b) > gamma
                    )
        self.deesc_flat = de.ravel()
        self.esc_flat = es.ravel()
        n, y = np.ogrid[: max_n + 1, : max_n + 1]
        tail = 1 - betainc(y + a, n + b - y, target)
        self.overdose_eli = (n >= 3) & (y <= n) & (tail >= cutoff_eli)
        self.overdose_early = (n >= 3) & (y <= n) & (tail >= early_stop)
        _TABLES[key] = self
        return self


def cfo_next(
    target,
    cys,
    cns,
    currdose,
    alp_prior=None,
    bet_prior=None,
    cutoff_eli=0.95,
    early_stop=0.95,
    table=None,
):
    a, b = priors(target, alp_prior, bet_prior)
    y, n = np.asarray(cys, float), np.asarray(cns, float)
    if y.shape != (3,) or n.shape != (3,) or not np.isfinite(n[1]):
        raise ValueError("Expected three neighboring counts")
    prob = np.where(n > 0, 1 - betainc(a + y, b + n - y, target), np.nan)
    over = (n >= 3) & (prob >= cutoff_eli)
    if currdose <= 2:
        k = 2 - currdose
        over[k] |= n[k] >= 3 and prob[k] >= early_stop
    hits = np.flatnonzero(over)
    overtox = int(currdose + hits[0] - 1) if len(hits) else None

    def decision(i, side):
        n1, n2 = map(int, n[i : i + 2])
        y1, y2 = map(int, y[i : i + 2])
        if table is not None:
            if table.key != (
                target,
                table.max_n,
                table.step,
                a,
                b,
                cutoff_eli,
                early_stop,
            ):
                raise ValueError("Mismatched CFO table")
            index = (table.offset[n1] + y1) * table.size + table.offset[n2] + y2
            return bool((table.deesc_flat if side == "L" else table.esc_flat)[index])
        return cfo_or_value(target, y1, n1, y2, n2, a, b, side) > cfo_optim_gamma(
            n1, n2, target, side, a, b
        )

    if over[:2].any():
        move = -1
    else:
        down = np.isfinite(y[0]) and decision(0, "L")
        up = np.isfinite(y[2]) and not over[2] and decision(1, "R")
        move = int(up) - int(down)
    nxt = currdose + move
    return Record(
        decision="stop"
        if not nxt
        else ("de-escalation", "stay", "escalation")[move + 1],
        nextdose=nxt or 99,
        overtox=overtox,
        toxprob=prob,
    )


def select_cfo_mtd(
    target,
    npts,
    ntox,
    alp_prior=None,
    bet_prior=None,
    cutoff_eli=0.95,
    early_stop=0.95,
    *,
    backend="auto",
):
    a, b = priors(target, alp_prior, bet_prior)
    return _select(
        target, npts, ntox, cutoff_eli, early_stop, a, b, a, b, backend=backend
    )


def simulate_cfo_trial(
    p_true, config, table=None, rng_uniforms=None, seed=None, backend="auto"
):
    from ._engine import batch, single

    return single(batch(p_true, config, 1, seed, backend, rng_uniforms, table=table))


def get_cfo_oc(
    p_true, config, nsimu=1000, seed=1, backend="auto", rng_uniforms=None, table=None
):
    from ._engine import batch

    return batch(p_true, config, nsimu, seed, backend, rng_uniforms, table=table)
