"""Batch ABI and operating characteristics shared by all designs."""

import secrets

import numpy as np
from scipy.special import betainc

from ._backend import native, resolve
from .boin import BOINConfig, get_boin_boundary
from .boin12 import METHODS, BOIN12Config, boin12_design_params, both, tables
from .cfo import CFOConfig, CFOTable, priors
from .pava import Record

REASONS = np.array(
    ["no_admissible_dose", "n_earlystop", "max_cohorts", "no_admissible_candidate"]
)


def setup12(cfg, c, m):
    d = boin12_design_params(c)
    cfg[6:21] = [
        m + 1,
        d.lambda_e,
        d.lambda_d,
        c.target_t,
        c.n_star,
        c.n_explore,
        c.tie_break == "random",
        c.no_candidate == "stop",
        c.explore_from == "admissible",
        c.u00,
        both(c.u00, c.u11),
        *c.utility_prior,
        d.u_benchmark / 100,
        METHODS.index(c.est_method),
    ]
    cfg[24:26] = [c.n_earlystop, c.early_stop_simple]
    return tables(c, m)


def random_inputs(uniforms, seed):
    u = np.ascontiguousarray([] if uniforms is None else uniforms, dtype=float)
    if (
        u.ndim != 1
        or not np.all((u >= 0) & (u <= 1))
        or (uniforms is not None and not len(u))
    ):
        raise ValueError("Expected a nonempty vector of uniforms")
    state = np.zeros(7, np.uint64)
    state[5] = secrets.randbits(64) if seed is None else seed
    state[6] = len(u)
    return u, state


def batch(
    prob,
    c,
    B,
    seed,
    backend,
    uniforms=None,
    *,
    table=None,
    rho=0.0,
    fixed=None,
    bootstrap=False,
    group_idx=None,
):
    prob = np.asarray(prob, float)
    joint = isinstance(c, BOIN12Config)
    if not isinstance(c, (BOINConfig, CFOConfig, BOIN12Config)):
        raise TypeError("Unknown design")
    if (
        (joint and (prob.ndim not in (2, 3) or prob.shape[-2] != 3))
        or (not joint and prob.ndim not in (1, 2))
        or not prob.size
        or not np.all((prob >= 0) & (prob <= 1))
    ):
        raise ValueError("Invalid probabilities")
    J = prob.shape[-1]
    K, L = c.ncohort, c.cohortsize
    kind = 2 if joint else int(isinstance(c, CFOConfig))
    start = c.start_dose if joint else c.init_level if kind else c.startdose
    if (
        not all(isinstance(v, (int, np.integer)) and v >= 1 for v in (start, K, L, B))
        or start > J
    ):
        raise ValueError("Invalid starting dose or trial size")
    m = K * L
    if fixed is not None:
        if len(fixed) != J or np.any(fixed < 0):
            raise ValueError("Invalid fixed allocation")
        m = max(m, int(max(fixed)))
    if B * (4 * J + 4 + K) >= 2**31 or (m + 1) ** (3 if joint else 2) >= 2**31:
        raise ValueError("Trial exceeds kernel index range")
    multi = prob.ndim == (3 if joint else 2)
    groups = len(prob) if multi else 1
    if group_idx is None:
        if groups != 1:
            raise ValueError("Multiple curves require group_idx")
        group_idx = np.zeros(B, dtype=np.int64)
    idx = np.asarray(group_idx)
    if (
        idx.shape != (B,)
        or idx.dtype.kind not in "iu"
        or np.any(idx < 0)
        or np.any(idx >= groups)
    ):
        raise ValueError("Invalid group_idx")
    idx = np.ascontiguousarray(idx, dtype=np.int64)
    cfg = np.zeros(30)
    cfg[:7] = [kind, J, B, K, L, start - 1, m + 1]
    cfg[26:29] = [rho, fixed is not None, 1]
    de = es = des = np.zeros(1)
    if joint:
        safe, active, des = setup12(cfg, c, m)
    else:
        cfg[9] = c.target
        cfg[23] = 2
        n, y = np.ogrid[: m + 1, : m + 1]
        if not kind:
            bd = get_boin_boundary(
                c.target, m, 1, m, c.p_saf, c.p_tox, c.cutoff_eli, c.extrasafe, c.offset
            )
            cfg[7:9] = [bd.lambda_e, bd.lambda_d]
            cfg[21:23] = 0.05
            if c.bound_mtd:
                cfg[23] = bd.lambda_d
            cfg[24] = c.n_earlystop
            de, es = np.r_[0, bd.b_d], np.r_[0, bd.b_e]
            tail = 1 - betainc(1 + y, 1 + n - y, c.target)
            safe = 2 * ((n >= 3) & (y <= n) & (tail > c.cutoff_eli))
            active = 2 * (
                (n >= 3) & (y <= n) & (tail > c.cutoff_eli - c.offset) & c.extrasafe
            )
        else:
            a, b = priors(c.target, c.alp_prior, c.bet_prior)
            cfg[21:23] = [a, b]
            tab = (
                table
                if table is not None
                else CFOTable(c.target, m, L, a, b, c.cutoff_eli, c.early_stop)
            )
            if (
                tab.max_n < m
                or L % tab.step
                or tab.key
                != (c.target, tab.max_n, tab.step, a, b, c.cutoff_eli, c.early_stop)
            ):
                raise ValueError("Incompatible CFO table")
            cfg[28:30] = [tab.step, tab.size]
            tail = 1 - betainc(y + a, n - y + b, c.target)
            sl = np.s_[: m + 1, : m + 1]
            # 1 denotes interim elimination only, 2 includes terminal elimination.
            safe = tab.overdose_eli[sl].astype(float) + (
                (n >= 3) & (tail > c.cutoff_eli)
            )
            active = tab.overdose_early[sl].astype(float) + (
                (n >= 3) & (tail > c.early_stop)
            )
            de, es = tab.deesc_flat, tab.esc_flat
    u, state = random_inputs(uniforms, seed)
    out = np.zeros(B * (4 * J + 4 + K))
    arrays = [
        cfg,
        prob,
        np.zeros(1) if fixed is None else fixed,
        safe,
        active,
        de,
        es,
        des,
        u,
    ]
    args = [np.ascontiguousarray(v, dtype=float).ravel() for v in arrays] + [
        state,
        out,
        np.empty(4 * J),
        idx,
    ]
    name = resolve(backend)
    if name == "c":
        key = (
            ("bootstrap_phase12" if joint else "bootstrap_phase1")
            if bootstrap
            else ("boin", "cfo", "boin12")[kind] + "_simulate_batch"
        )
        if getattr(native()[0], "bootpsi_" + key)(*(v.ctypes.data for v in args)):
            raise RuntimeError("C batch failed")
    else:
        from ._numba_kernels import compiled, run

        with np.errstate(over="ignore"):
            (compiled if name == "numba" else run)(*args)
    if len(u) and state[4] > len(u):
        raise ValueError("Insufficient uniforms")
    out = out.reshape(B, -1).astype(np.int64)
    n, y, x, z = np.split(out[:, : 4 * J], 4, axis=1)
    selected, used, code, draws = out[:, 4 * J : 4 * J + 4].T
    freq = np.bincount(selected, minlength=J + 1) / B
    scale = 1 if kind == 1 else 100
    result = Record(
        n=n,
        y=y,
        x=x,
        z=z,
        n_pts=n,
        n_tox=y,
        n_resp=x,
        n_tox_resp=z,
        selected=selected,
        cohorts_used=used,
        stop_reason=REASONS[code],
        early_stop=(code == 0) | (code == 3),
        cohortdose=out[:, 4 * J + 4 :],
        uniforms_used=np.diff(draws, prepend=0),
        selection_probs=freq,
        selpercent=scale * freq[1:],
        percentstop=scale * freq[0],
        npatients=n.mean(0),
        ntox=y.mean(0),
        totaltox=y.sum() / B,
        totaln=n.sum() / B,
        backend_used=name,
    )
    if joint:
        result.update(
            obd=selected,
            sel_percent=result.selpercent,
            percent_no_obd=result.percentstop,
            percent_early_stop=result.early_stop.mean() * 100,
            n_pts_dose=result.npatients,
            n_tox_dose=result.ntox,
            n_resp_dose=x.mean(0),
            total_n_pts=result.totaln,
            total_n_tox=result.totaltox,
            total_n_resp=x.sum() / B,
            stop_reason_percent=dict(
                zip(REASONS, np.bincount(code, minlength=4) * 100 / B)
            ),
            **boin12_design_params(c),
        )
    else:
        result.update(mtd=selected)
        if multi:
            return result  # Operating characteristics assume a single population.
        if kind:
            tmtd = (
                0 if prob[0] > c.target + 0.1 else np.argmin(abs(prob - c.target)) + 1
            )
            result.update(
                MTDsel=freq[tmtd],
                MTDallo=n[:, tmtd - 1].sum() / n.sum() if tmtd else np.nan,
                oversel=np.mean(selected > tmtd) if tmtd else 0,
                overallo=n[selected > 0, tmtd:].sum() / n.sum() if tmtd else 0,
                averDLT=y.sum() / n.sum(),
            )
        else:
            over = n[:, prob > c.target].sum(1)
            result.update(
                lambda_e=cfg[7],
                lambda_d=cfg[8],
                overdose60=100 * np.mean(over > 0.6 * m),
                overdose80=100 * np.mean(over > 0.8 * m),
            )
    return result


def single(result):
    one = Record(
        {
            k: result[k][0]
            for k in (
                "n",
                "y",
                "x",
                "z",
                "n_pts",
                "n_tox",
                "n_resp",
                "n_tox_resp",
                "selected",
                "cohorts_used",
                "stop_reason",
                "early_stop",
                "cohortdose",
                "uniforms_used",
            )
        }
    )
    one.update(backend_used=result.backend_used, npatients=one.n, ntox=one.y)
    one["obd" if "obd" in result else "mtd"] = int(one.selected)
    return one
