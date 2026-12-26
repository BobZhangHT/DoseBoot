from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import betainc, betaincc
from scipy.stats import rankdata

from .boin import boundaries
from .pava import Record, counts, pava_equal

METHODS = ("posterior_mean", "observed", "tail_probability")


@dataclass(frozen=True)
class BOIN12Config:
    target_t: float
    target_e: float
    ncohort: int
    cohortsize: int = 3
    start_dose: int = 1
    n_earlystop: int = 0
    early_stop_simple: bool = False
    p_saf: float | None = None
    p_tox: float | None = None
    cutoff_eli_t: float = 0.95
    cutoff_eli_e: float = 0.9
    u01: float = 100.0
    u00: float = 40.0
    u11: float = 60.0
    u10: float = 0.0
    benchmark_weight: float = 0.5
    utility_prior: tuple = (1.0, 1.0)
    n_star: int = 6
    n_explore: int = 9
    tie_break: str = "higher"
    no_candidate: str = "nearest"
    explore_from: str = "any"
    est_method: str = "posterior_mean"

    def __post_init__(self):
        if (
            self.tie_break not in ("higher", "random")
            or self.no_candidate not in ("nearest", "stop")
            or self.explore_from not in ("any", "admissible")
            or self.est_method not in METHODS
        ):
            raise ValueError("Invalid BOIN12 rule")
        if not (
            self.u01 == 100
            and self.u10 == 0
            and 0 <= self.u00 <= 100
            and 0 <= self.u11 <= 100
            and 0 < self.benchmark_weight <= 1
            and 0 < self.target_e < 1
        ):
            raise ValueError(
                "Expected BOIN12 utility anchors 100 and 0, valid scores, target and benchmark weight"
            )
        object.__setattr__(self, "utility_prior", tuple(self.utility_prior))
        if len(self.utility_prior) != 2 or not all(v > 0 for v in self.utility_prior):
            raise ValueError("Invalid utility prior")


def boin12_design_params(config):
    c = config
    t, e = c.target_t, c.target_e
    le, ld = boundaries(t, c.p_saf, c.p_tox)
    low = 100 * e * (1 - t) + c.u00 * (1 - t) * (1 - e) + c.u11 * t * e
    return Record(
        lambda_e=le,
        lambda_d=ld,
        u_low=low,
        u_benchmark=c.benchmark_weight * low + (1 - c.benchmark_weight) * 100,
    )


def boin12_admissible_table(
    target_t, target_e, cutoff_eli_t=0.95, cutoff_eli_e=0.90, max_n=36
):
    n, k = np.ogrid[: max_n + 1, : max_n + 1]
    return Record(
        tox_ok=(k <= n) & (betaincc(1 + k, 1 + n - k, target_t) < cutoff_eli_t),
        resp_ok=(k <= n) & (betainc(1 + k, 1 + n - k, target_e) < cutoff_eli_e),
    )


def both(u00, u11):
    w = u00 + u11 - 100
    return 0.0 if abs(w) < 1e-9 else w


def boin12_quasi_events(n, y, x, z, u00=40.0, u11=60.0):
    return (100.0 * x + u00 * (n - y - x) + both(u00, u11) * z) / 100.0


def tail(c, n, q):
    a, b = c.utility_prior
    return betaincc(a + q, b + n - q, boin12_design_params(c).u_benchmark / 100)


def boin12_decision_table(
    target_t=0.35,
    target_e=0.25,
    n_values=(0, 3, 6, 9),
    *,
    reference="simFastBOIN",
    **kwargs,
):
    c = BOIN12Config(target_t, target_e, 1, **kwargs)
    joint = both(c.u00, c.u11) != 0
    rows = [
        (n, y, x, z)
        for n in sorted(set(n_values))
        for y in range(n + 1)
        for x in range(n + 1)
        for z in (range(max(0, x + y - n), min(x, y) + 1) if joint else (0,))
    ]
    n, y, x, z = np.array(rows).T
    a = boin12_admissible_table(
        target_t, target_e, c.cutoff_eli_t, c.cutoff_eli_e, max(n)
    )
    ok = a.tox_ok[n, y] & a.resp_ok[n, x]
    d = tail(c, n, boin12_quasi_events(n, y, x, z, c.u00, c.u11))
    score = np.full(len(n), np.nan)
    if reference == "escalation":
        if joint or c.benchmark_weight != 0.5:
            raise ValueError(
                "escalation RDS requires additive utility and midpoint benchmark"
            )
        score[ok] = rankdata(d[ok].round(12), method="average")
    elif reference == "simFastBOIN":
        score[ok] = rankdata(d[ok].round(12), method="min")
    else:
        raise ValueError("Unknown RDS reference")
    columns = {"n": n, "n_tox": y, "n_resp": x}
    if joint:
        columns["n_tox_resp"] = z
    columns.update(admissible=ok, desirability=d, score=score)
    return np.rec.fromarrays(list(columns.values()), names=list(columns))


@lru_cache(32)
def tables(c, m):
    tab = boin12_admissible_table(
        c.target_t, c.target_e, c.cutoff_eli_t, c.cutoff_eli_e, m
    )
    des = np.zeros(1)
    if not both(c.u00, c.u11):
        des = np.zeros((m + 1,) * 3)
        for n in range(m + 1):
            y, x = np.ogrid[: n + 1, : n + 1]
            des[n, : n + 1, : n + 1] = tail(
                c, n, boin12_quasi_events(n, y, x, 0, c.u00, c.u11)
            )
    return tab.tox_ok.astype(float), tab.resp_ok.astype(float), des.ravel()


def select_boin12_obd(
    n_pts,
    n_tox,
    n_resp,
    n_tox_resp=None,
    config=None,
    early_stop=False,
    *,
    backend="auto",
):
    c = config
    if n_tox_resp is None:
        if both(c.u00, c.u11):
            raise ValueError("Joint counts required")
        n_tox_resp = np.maximum(0, np.add(n_tox, n_resp) - n_pts)
    n, y, x, z = counts(n_pts, n_tox, n_resp, n_tox_resp)
    tab = boin12_admissible_table(
        c.target_t, c.target_e, c.cutoff_eli_t, c.cutoff_eli_e, max(n)
    )
    ok = np.logical_and.accumulate(tab.tox_ok[n, y]) & tab.resp_ok[n, x]
    util = np.full(len(n), np.nan)
    ans = Record(
        obd=0,
        utility=util,
        reason="early_stop" if early_stop else "no_admissible_dose",
        mtd=0,
    )
    if early_stop or not ok.any() or not n.any():
        return ans
    j = np.flatnonzero(n)
    gap = abs(pava_equal(y[j] / n[j], backend=backend) - c.target_t)
    mtd = j[np.flatnonzero(gap <= min(gap) + 1e-10)[-1]]
    ans["mtd"] = int(mtd + 1)
    q = boin12_quasi_events(n, y, x, z, c.u00, c.u11)
    a, b = c.utility_prior
    if c.est_method == "observed":
        util[j] = 100 * (q[j] / n[j])
    elif c.est_method == "posterior_mean":
        util[j] = 100 * ((q[j] + a) / (n[j] + a + b))
    else:
        util[j] = 100 * tail(c, n[j], q[j])
    best = -1.0
    for k in j:
        if k <= mtd and ok[k] and util[k] / 100 > best + 1e-12:
            best = util[k] / 100
            ans.update(obd=int(k + 1), reason="selected")
    return ans


def boin12_next_dose(
    cur,
    nn,
    yy,
    xx,
    zz,
    config,
    rng_uniforms=None,
    seed=None,
    *,
    backend="auto",
    reference="simFastBOIN",
):
    """Return 1-based dose, 0 for no admissible dose, or -1 for no candidate."""
    from ._backend import native, resolve
    from ._engine import random_inputs, setup12
    from ._numba_kernels import admissible, compiled_next12, standalone_next12

    n, y, x, z = counts(nn, yy, xx, zz)
    if not isinstance(cur, (int, np.integer)) or not 1 <= cur <= len(n):
        raise ValueError("Invalid dose")
    cfg = np.zeros(30)
    cfg[1] = len(n)
    safe, active, des = setup12(cfg, config, max(n))
    adm = np.zeros(len(n))
    if reference == "escalation":
        # escalation checks the adjacent doses independently, and de-escalates
        # by one even when lower doses are inadmissible.
        if not n.any():
            return config.start_dose
        i = cur - 1
        if n[i] == 0:
            raise ValueError("Current dose must be tried")
        rate = y[i] / n[i]
        if n[i] > 8 and rate < cfg[8] and cur < len(n) and n[cur] == 0:
            return cur + 1
        if rate >= cfg[8]:
            return max(cur - 1, 1)
        adm[:] = safe[n, y] * active[n, x]
        if rate > cfg[7] and n[i] >= config.n_star:
            candidates = [j for j in (i - 1, i) if j >= 0 and adm[j]]
            if not candidates:
                return 1
            q = boin12_quasi_events(n, y, x, z, config.u00, config.u11)
            return 1 + candidates[np.argmax(tail(config, n[candidates], q[candidates]))]
        cfg[11:14] = [max(n) + 1, 0, 1]
    elif reference == "simFastBOIN":
        admissible(n, y, x, adm, cfg, safe.ravel(), active.ravel())
    else:
        raise ValueError("Unknown BOIN12 reference")
    u, state = random_inputs(rng_uniforms, seed)
    arrays = [
        n.astype(float),
        y.astype(float),
        x.astype(float),
        z.astype(float),
        adm,
        cfg,
        des,
        u,
        state,
    ]
    name = resolve(backend)
    if name == "c":
        j = native()[0].bootpsi_next12(int(cur) - 1, *(v.ctypes.data for v in arrays))
    else:
        with np.errstate(over="ignore"):
            j = (compiled_next12 if name == "numba" else standalone_next12)(
                int(cur) - 1, *arrays
            )
    if len(u) and state[4] > len(u):
        raise ValueError("Insufficient uniforms")
    return max(0, j + 1) if reference == "escalation" else j + 1


def probabilities(pi_true, p_true, p_resp, resp_cor, resp_cor_type):
    if isinstance(pi_true, tuple) and len(pi_true) == 4 and np.isscalar(pi_true[2]):
        p_true, p_resp, resp_cor, resp_cor_type = pi_true
        pi_true = None
    if p_resp is None:
        pi = np.asarray(pi_true, float)
        if (
            pi.ndim != 2
            or pi.shape[1] != 4
            or np.any(pi < 0)
            or not np.allclose(pi.sum(1), 1, rtol=0, atol=1e-12)
        ):
            raise ValueError("Expected J x 4 joint probabilities")
        p = pi[:, 2] + pi[:, 3]
        return np.array(
            [
                p,
                np.divide(
                    pi[:, 1], pi[:, 0] + pi[:, 1], out=np.zeros_like(p), where=p < 1
                ),
                np.divide(pi[:, 3], p, out=np.zeros_like(p), where=p > 0),
            ]
        ), 0.0
    p = np.asarray(p_true if pi_true is None else pi_true, float)
    q = np.asarray(p_resp, float)
    if (
        p.ndim != 1
        or p.shape != q.shape
        or not -1 < resp_cor < 1
        or not np.all((p >= 0) & (p <= 1) & (q >= 0) & (q <= 1))
    ):
        raise ValueError("Invalid margins or correlation")
    if resp_cor_type == "copula":
        return np.array([p, q, q]), resp_cor
    if resp_cor_type != "binary":
        raise ValueError("Invalid correlation type")
    s = resp_cor * np.sqrt(q * (1 - q) * p * (1 - p))
    q0 = np.divide(s - q * (1 - p), p - 1, out=q.copy(), where=p < 1)
    q1 = np.divide(s + q * p, p, out=q.copy(), where=p > 0)
    prob = np.array([p, q0, q1])
    if np.any((prob < -1e-12) | (prob > 1 + 1e-12)):
        raise ValueError("Unattainable binary correlation")
    return prob.clip(0, 1), 0.0


def get_boin12_oc(
    pi_true=None,
    config=None,
    ntrial=1000,
    seed=123,
    backend="auto",
    rng_uniforms=None,
    *,
    p_true=None,
    p_resp=None,
    resp_cor=0.0,
    resp_cor_type="copula",
):
    from ._engine import batch

    prob, rho = probabilities(pi_true, p_true, p_resp, resp_cor, resp_cor_type)
    return batch(prob, config, ntrial, seed, backend, rng_uniforms, rho=rho)


def simulate_boin12_trial(
    pi_true=None, config=None, rng_uniforms=None, seed=None, backend="auto", **kwargs
):
    from ._engine import single

    return single(
        get_boin12_oc(pi_true, config, 1, seed, backend, rng_uniforms, **kwargs)
    )
