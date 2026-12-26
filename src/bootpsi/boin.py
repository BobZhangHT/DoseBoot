import math
from dataclasses import dataclass

import numpy as np
from scipy.special import betainc

from .pava import Record, counts, pava


@dataclass(frozen=True)
class BOINConfig:
    target: float
    ncohort: int
    cohortsize: int = 3
    n_earlystop: int = 100
    startdose: int = 1
    p_saf: float | None = None
    p_tox: float | None = None
    cutoff_eli: float = 0.95
    extrasafe: bool = False
    offset: float = 0.05
    bound_mtd: bool = False


def boundaries(t, s, h):
    s = 0.6 * t if s is None else s
    h = 1.4 * t if h is None else h
    if not 0 < s < t < h < 1:
        raise ValueError("Require 0 < p_saf < target < p_tox < 1")
    return (
        math.log((1 - s) / (1 - t)) / math.log(t * (1 - s) / (s * (1 - t))),
        math.log((1 - t) / (1 - h)) / math.log(h * (1 - t) / (t * (1 - h))),
    )


def get_boin_boundary(
    target,
    ncohort,
    cohortsize=3,
    n_earlystop=100,
    p_saf=None,
    p_tox=None,
    cutoff_eli=0.95,
    extrasafe=False,
    offset=0.05,
):
    if (
        not 0.05 <= target <= 0.6
        or offset >= 0.5
        or (p_saf is not None and target - p_saf < 0.1 * target)
        or (p_tox is not None and p_tox - target < 0.1 * target)
    ):
        raise ValueError("Invalid BOIN target, interval or offset")
    le, ld = boundaries(target, p_saf, p_tox)
    n = np.arange(1, 1 + min(ncohort * cohortsize, n_earlystop))
    y = n[:, None]
    tail = 1 - betainc(y + 1, n - y + 1, target)

    def boundary(c):
        mask = (n >= 3) & (y <= n) & (tail > c)
        return np.where(mask.any(0), mask.argmax(0) + 1, -1)

    elim = boundary(cutoff_eli)
    d = n * ld
    bd = np.where(abs(d - np.rint(d)) < 1e-12, np.rint(d) + 1, np.ceil(d)).astype(int)
    return Record(
        lambda_e=le,
        lambda_d=ld,
        b_e=np.floor(n * le).astype(int),
        b_d=np.where(elim < 0, bd, np.minimum(bd, elim)),
        b_elim=elim,
        stop_boundary=boundary(cutoff_eli - offset) if extrasafe else None,
    )


def _select(target, npts, ntox, cut, early, a, b, ea, eb, limit=2, backend="auto"):
    n, y = counts(npts, ntox)
    tail = 1 - betainc(y + ea, n - y + eb, target)
    elim = (n >= 3) & (tail > cut)
    elim[0] |= n[0] >= 3 and tail[0] > early
    elim = np.maximum.accumulate(elim)

    def fit(mask):
        total = n[mask] + a + b
        var = (y[mask] + a) * (n[mask] - y[mask] + b) / (total**2 * (total + 1))
        return pava((y[mask] + a) / total, 1 / var, backend=backend)

    adm = (n > 0) & ~elim
    ph = fit(adm) + np.arange(1, adm.sum() + 1) * 1e-10
    candidates = np.flatnonzero(adm)[ph <= limit]
    dose = (
        int(candidates[np.argmin(abs(ph[ph <= limit] - target))] + 1)
        if len(candidates)
        else 0
    )
    return Record(mtd=dose, phat_adm=ph, phat_all=fit(n > 0), elimi=elim)


def select_boin_mtd(
    target,
    npts,
    ntox,
    cutoff_eli=0.95,
    extrasafe=False,
    offset=0.05,
    bound_mtd=False,
    p_tox=None,
    *,
    backend="auto",
):
    return _select(
        target,
        npts,
        ntox,
        cutoff_eli,
        cutoff_eli - offset if extrasafe else cutoff_eli,
        0.05,
        0.05,
        1,
        1,
        boundaries(target, None, p_tox)[1] if bound_mtd else 2,
        backend,
    )


def simulate_boin_trial(p_true, config, rng_uniforms=None, seed=None, backend="auto"):
    from ._engine import batch, single

    return single(batch(p_true, config, 1, seed, backend, rng_uniforms))


def get_boin_oc(p_true, config, ntrial=1000, seed=6, backend="auto", rng_uniforms=None):
    from ._engine import batch

    return batch(p_true, config, ntrial, seed, backend, rng_uniforms)
