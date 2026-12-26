"""Random-target errors condition on selection. BSSI includes every replay."""

import numpy as np
from scipy.special import expit, logit
from scipy.stats import beta, norm

from ._engine import batch
from .boin import BOINConfig, select_boin_mtd
from .boin12 import probabilities, select_boin12_obd
from .cfo import CFOConfig, priors, select_cfo_mtd
from .pava import Record, counts, pava


class DoseBootResult(Record):
    """Point estimates, bootstrap errors, intervals and selection probabilities."""


class DoseBoot12Result(Record):
    """Three estimand-specific results sharing the same replay sample."""


def _weight(kappa, kappa_t, smoothed):
    if kappa_t is not None:
        if kappa != 0.5 and kappa != kappa_t:
            raise ValueError("Conflicting kappa and kappa_t")
        kappa = kappa_t
    if not np.isfinite(kappa) or kappa <= 0:
        raise ValueError("Expected positive finite kappa")
    return kappa if smoothed else 0.0


def _tox_curves(n, rates, target, k, backend, delta=0.5, eps=0.01):
    """Fit each row on treated doses only, then fill gaps on the logit scale."""
    if not 0 < target < 1 or not 0 < eps < 0.5 or not 0 <= delta < np.inf:
        raise ValueError("Invalid regularization parameters")
    j = np.flatnonzero(n)
    if not j.size:
        return np.full((len(rates), len(n)), float(target)).clip(eps, 1 - eps)
    weights = n[j] + 2 * k
    fit = np.stack([pava(row, weights, backend=backend) for row in rates])
    if k:
        fit = fit.clip(eps, 1 - eps)
    if len(j) == len(n):
        return fit
    grid = np.arange(len(n))
    offset = delta * (grid - grid.clip(j[0], j[-1]))
    logits = logit(fit.clip(eps, 1 - eps))
    curve = expit(np.stack([np.interp(grid, j, row) for row in logits]) + offset)
    curve = curve.clip(eps, 1 - eps)
    curve[:, j] = fit
    return curve


def build_phase1_plugin(
    n_pts,
    n_tox,
    target,
    kappa=0.5,
    delta_logit=0.5,
    eps0=0.01,
    smoothed=True,
    *,
    backend="auto",
    kappa_t=None,
):
    n, y = counts(n_pts, n_tox)
    k = _weight(kappa, kappa_t, smoothed)
    j = n > 0
    rates = (y[j] + k) / (n[j] + 2 * k)
    return _tox_curves(n, rates[None], target, k, backend, delta_logit, eps0)[0]


def _eb(n, x, target_e, eps0=0.01):
    """Vectorized across curves or replay rows. Return treated margins."""
    total = n.sum(-1, keepdims=True)
    mu = ((x.sum(-1, keepdims=True) + target_e) / (total + 1)).clip(eps0, 1 - eps0)
    count = (n > 0).sum(-1, keepdims=True)
    q = (n * (x / np.maximum(n, 1) - mu) ** 2).sum(-1, keepdims=True)
    vw = mu * (1 - mu)
    denom = total - (n.astype(float) ** 2).sum(-1, keepdims=True) / np.maximum(total, 1)
    tau = np.maximum(0, (q - (count - 1) * vw) / np.where(count > 1, denom, 1))
    rho = np.minimum(0.85, tau / np.maximum(vw, 1e-8))
    m = np.where(count <= 1, 2, ((1 - rho) / np.maximum(rho, 0.001)).clip(1.5, 20))
    return ((x + m * mu) / (n + m)).clip(eps0, 1 - eps0)


def _carry(n, q):
    j = np.flatnonzero(n)
    if not len(j):
        return q
    nearest = np.argmin(abs(np.arange(len(n))[:, None] - j), axis=1)
    if q.shape[-1] == len(n):  # Full grid rather than treated columns only.
        nearest = j[nearest]
    return q[..., nearest]


def eb_shrink_efficacy(n, x, target_e, eps0=0.01):
    n, x = counts(n, x)
    if not 0 < target_e < 1 or not 0 < eps0 < 0.5:
        raise ValueError("Invalid efficacy parameters")
    return _carry(n, _eb(n, x, target_e, eps0))


def _isotonic(values, weights):
    """Max-min weighted regression across rows with zero weight for missing doses."""
    num = (values * weights).cumsum(1)
    den = weights.cumsum(1)
    fit = np.zeros_like(num)
    for left in range(num.shape[1]):
        a = num[:, left:]
        b = den[:, left:]
        if left:
            a = a - num[:, left - 1, None]
            b = b - den[:, left - 1, None]
        avg = np.divide(a, b, out=np.full_like(a, np.inf), where=b > 0)
        low = np.minimum.accumulate(avg[:, ::-1], axis=1)[:, ::-1]
        np.maximum(fit[:, left:], low, out=fit[:, left:])
    return fit


def _pool(n, x, target_e):
    """Estimate DerSimonian-Laird pooling weights from observed response rates."""
    j = n > 0
    nj, xj = n[j].astype(float), x[j].astype(float)
    M, jp = float(nj.sum()), int(j.sum())
    qbar = float(xj.sum()) / M if M > 0 else float(target_e)
    bk = np.zeros(len(n), dtype=float)
    if jp <= 1:
        return qbar, bk
    v0 = max(qbar * (1.0 - qbar), 1e-12)
    qj = xj / nj
    Q = float(np.sum(nj * (qj - qbar) ** 2)) / v0
    C = (M - float(np.sum(nj**2)) / M) / v0
    tau2 = max(0.0, (Q - (jp - 1)) / max(C, 1e-12))
    bk[j] = v0 / (v0 + nj * tau2)
    return qbar, bk


def _joint_curves(n, v, target_t, k, pooled, weight, backend, delta=0.5, eps=0.01):
    p = _tox_curves(n, v[..., 2:].sum(-1), target_t, k, backend, delta, eps)
    j = n > 0
    if j.any():
        denom = v[..., ::2] + v[..., 1::2]
        q = np.divide(
            v[..., 1::2], denom, out=np.full_like(denom, pooled), where=denom > 0
        )
        w_j = np.asarray(weight, float)
        if w_j.ndim == 1:
            w_j = w_j[j][None, :]
        q0, q1 = np.moveaxis(q, -1, 0)
        q0 = _carry(n, (1.0 - w_j) * q0 + w_j * pooled)
        q1 = _carry(n, (1.0 - w_j) * q1 + w_j * pooled)
    else:
        q0 = q1 = pooled
    return np.stack(((1 - p) * (1 - q0), (1 - p) * q0, p * (1 - q1), p * q1), axis=-1)


def _cells(n, y, x, z):
    return np.stack((n - y - x + z, x - z, y - z, z), axis=-1)


def build_phase12_plugin(
    n_pts,
    n_tox,
    n_resp,
    n_tox_resp,
    target_t,
    target_e,
    kappa=0.5,
    kappa_e=1.0,
    kappa_te=1.0,
    delta_logit=0.5,
    eps0=0.01,
    smoothed=True,
    *,
    backend="auto",
    eb_eff=False,
    kappa_t=None,
    shrink_eff=None,
):
    """Fit one joint curve. Legacy kappa_e and kappa_te no longer set separate priors."""
    n, y, x, z = counts(n_pts, n_tox, n_resp, n_tox_resp)
    if kappa_e <= 0 or kappa_te <= 0 or not 0 < target_e < 1:
        raise ValueError("Invalid efficacy or joint prior")
    k = _weight(kappa, kappa_t, smoothed)
    j = n > 0
    v = (_cells(n, y, x, z)[j] + k / 2) / (n[j, None] + 2 * k)
    pooled, weight = _pool(n, x, target_e)
    if shrink_eff is None:
        shrink_eff = eb_eff
    return _joint_curves(
        n,
        v[None],
        target_t,
        k,
        pooled,
        weight if shrink_eff else 0,
        backend,
        delta_logit,
        eps0,
    )[0]


def clopper_pearson_ci(y, n, alpha=0.05):
    return (
        beta.ppf(alpha / 2, y, n - y + 1) if y else 0.0,
        beta.ppf(1 - alpha / 2, y + 1, n - y) if y < n else 1.0,
    )


def solve_score_bound(p_hat, n, z):
    """Invert a signed binomial score at the observed rate."""
    if n <= 0:
        raise ValueError("A score bound requires a positive sample size")
    if p_hat <= 0 and z >= 0:
        return 0.0
    if p_hat >= 1 and z <= 0:
        return 1.0
    if z == 0:
        return float(p_hat)
    t = z * z / n
    a, b = 1 + t, 2 * p_hat + t
    root = max(0.0, b * b - 4 * a * p_hat**2) ** 0.5
    return min(1.0, max(0.0, (b - root if z >= 0 else b + root) / (2 * a)))


def wilson_ci(y, n, alpha=0.05):
    if not n:
        return (0.0, 1.0)
    z = norm.isf(alpha / 2)
    center = (y + z * z / 2) / (n + z * z)
    half = z * np.sqrt(y * (1 - y / n) + z * z / 4) / (n + z * z)
    return max(0.0, center - half), min(1.0, center + half)


def beta_credible_ci(y, n, alpha=0.05, a=0.5, b=0.5):
    return tuple(beta.ppf([alpha / 2, 1 - alpha / 2], a + y, b + n - y))


def utility_wald_ci(n, y, x, z, alpha=0.05, u00=40.0, u11=60.0):
    if n < 2:
        return (0.0, 100.0)
    cells = np.array([n - y - x + z, x - z, y - z, z])
    scores = np.array([u00, 100.0, 0.0, u11])
    mean = cells @ scores / n
    se = np.sqrt(cells @ (scores - mean) ** 2 / (n * (n - 1)))
    return tuple(np.clip(mean + np.array([-1, 1]) * norm.isf(alpha / 2) * se, 0, 100))


def _stability(s, dose, plugin):
    return {
        "selected": dose,
        "plugin": plugin,
        "bssi": s.selection_probs[dose] if dose else np.nan,
        "selection_probs": s.selection_probs,
        "n_valid_replicates": int(np.count_nonzero(s.selected)),
        "backend_used": s.backend_used,
        "bootstrap_selected": s.selected,
    }


def _summary(n, y, x, z, doses, truth, alpha, kind, config, groups, scores=None):
    """Use unit-scale endpoints for inference. Row zero is the observed trial."""
    if not 0 < alpha < 1:
        raise ValueError("Invalid alpha")
    scale = 100.0 if kind == "utility" else 1.0
    i = np.arange(len(doses))
    j = doses - 1
    size = n[i, j]
    if scores is None:
        raw = (y if kind == "p_tox" else x)[i, j] / size
    else:
        cells = _cells(size, y[i, j], x[i, j], z[i, j])
        raw = cells @ scores / size
    smooth = (size * raw + 0.5) / (size + 1)
    binary_var = smooth * (1 - smooth)
    if scores is None:
        variance = binary_var
        effective = size
    else:
        weights = (cells + 0.25) / (size[:, None] + 1)
        variance = np.maximum(weights @ (scores**2) - smooth**2, 1e-12)
        effective = size * binary_var / variance
    se = np.sqrt(variance / size)

    target = truth[groups, j[1:]]
    errors = raw[1:] - target
    bias = errors.mean()
    null_sd = np.sqrt(np.clip(target * (1 - target), 1e-6, 0.25))
    z = np.sqrt(effective[1:]) * errors / null_sd
    m = effective[0]

    def quant(v):
        return np.quantile(v, [alpha / 2, 1 - alpha / 2])

    def score_interval(observed, critical):
        low, high = critical
        lo = solve_score_bound(observed, m, high)
        hi = solve_score_bound(observed, m, low)
        return tuple(sorted((scale * lo, scale * hi)))

    critical = quant(z)
    # Preserve the replay midpoint and apply the Bessel correction to the floor only.
    q_lo, q_hi = critical
    z_mid = 0.5 * (q_lo + q_hi)
    z_norm = float(norm.ppf(1 - alpha / 2))
    z_floor = z_norm * np.sqrt(m / max(m - 1.0, 1.0))
    z_half = max(0.5 * (q_hi - q_lo), z_floor)
    z_crit_floored = (z_mid - z_half, z_mid + z_half)
    ci = Record(
        score_cc=score_interval(raw[0], z_crit_floored),
        score=score_interval(raw[0], critical),
    )

    # Legacy diagnostics use the same selected replay rows.
    phase1 = isinstance(config, (BOINConfig, CFOConfig))
    if kind == "p_tox":
        if phase1:
            a, b = (
                (0.05, 0.05)
                if isinstance(config, BOINConfig)
                else priors(config.target, config.alp_prior, config.bet_prior)
            )
            means = (y + a) / (n + a + b)
            weights = np.where(n > 0, (n + a + b + 1) / (means * (1 - means)), 0.0)
        else:
            means = y / np.maximum(n, 1)
            weights = (n > 0).astype(float)
        fitted = _isotonic(means, weights)[i, j]
    elif kind == "q_eff":
        fitted = _eb(n, x, config.target_e)[i, j]
    else:
        a, b = config.utility_prior
        fitted = (raw * size + a) / (size + a + b)
    fit_errors = fitted[1:] - target
    bias_fit = fit_errors.mean()

    def factor(err, avg):
        g = np.count_nonzero(np.bincount(groups))
        if g > 1:
            residual = np.bincount(groups, weights=err - avg)
            mcvar = (residual @ residual) * g / (g - 1) / len(err) ** 2
        else:
            mcvar = err.var() / len(err)
        return avg**2 / (avg**2 + mcvar) if avg**2 + mcvar else 0.0

    shrink = factor(errors, bias)
    fit_shrink = factor(fit_errors, bias_fit)

    def clip(v):
        return scale * np.clip(v, 0, 1)

    logse = se / binary_var
    logerr = logit(smooth[1:]) - logit(target.clip(1e-12, 1 - 1e-12))
    prefix = {"p_tox": "pava", "q_eff": "eb", "utility": "post"}[kind]
    ci.update(
        pivot=tuple(clip(raw[0] - quant(errors)[::-1])),
        studentized=tuple(clip(raw[0] - se[0] * quant(errors / se[1:])[::-1])),
        logit_studentized=tuple(
            scale * expit(logit(smooth[0]) - logse[0] * quant(logerr / logse[1:])[::-1])
        ),
        percentile=tuple(scale * quant(raw[1:])),
    )
    ci[prefix + "_pivot"] = tuple(clip(fitted[0] - quant(fit_errors)[::-1]))
    ci[prefix + "_studentized"] = tuple(
        clip(fitted[0] - se[0] * quant(fit_errors / se[1:])[::-1])
    )
    if kind == "p_tox":
        ci["pava_score"] = score_interval(
            fitted[0], quant(np.sqrt(effective[1:]) * fit_errors / null_sd)
        )
    extra = (
        {}
        if kind == "p_tox"
        else {
            prefix: scale * fitted[0],
            "bc_" + prefix: clip(fitted[0] - bias_fit),
            "bootstrap_" + prefix: scale * fitted[1:],
        }
    )
    return DoseBootResult(
        **extra,
        primary_ci=ci.score_cc,
        m_eff=m,
        bootstrap_m_eff=effective[1:],
        bootstrap_z=z,
        bootstrap_n=size[1:],
        bc_pava_shrink=clip(fitted[0] - fit_shrink * bias_fit),
        bc_raw_shrink=clip(raw[0] - shrink * bias),
        raw=scale * raw[0],
        pava=scale * fitted[0],
        bc_raw=clip(raw[0] - bias),
        bc_pava=clip(fitted[0] - bias_fit),
        bc_shrink=clip(fitted[0] - fit_shrink * bias_fit)
        if phase1
        else clip(raw[0] - shrink * bias),
        shrinkage=fit_shrink if phase1 else shrink,
        bias_raw=scale * bias,
        bias_pava=scale * bias_fit,
        ci=ci,
        bootstrap_raw=scale * raw[1:],
        bootstrap_pava=scale * fitted[1:],
        bootstrap_errors=scale * errors,
        bootstrap_truth=scale * target,
        **ci,
    )


def _data(s, dose, observed):
    valid = s.selected > 0
    if not dose:
        raise ValueError("Post-selection inference requires an observed recommendation")
    if not valid.any():
        raise ValueError("No bootstrap replicate selected a dose")
    return [np.vstack([v, s[k][valid]]) for v, k in zip(observed, "nyxz")] + [
        np.r_[dose, s.selected[valid]]
    ]


def _groups(B, two_stage, n_stage1):
    if not isinstance(B, (int, np.integer)) or B < 1:
        raise ValueError("Invalid B")
    g = n_stage1 if n_stage1 is not None else min(B, 50)
    if not two_stage:
        g = 1
    if not isinstance(g, (int, np.integer)) or not 1 <= g <= B:
        raise ValueError("Invalid n_stage1")
    return g, np.repeat(np.arange(g), B // g + (np.arange(g) < B % g))


def doseboot_phase1(
    n_pts,
    n_tox,
    design,
    config,
    B=1000,
    alpha=0.05,
    seed=12345,
    smoothed=True,
    fixed_allocation=False,
    backend="auto",
    cfo_table=None,
    *,
    rng_uniforms=None,
    two_stage=True,
    n_stage1=None,
    kappa=0.5,
    kappa_t=None,
):
    c = config
    g, idx = _groups(B, two_stage, n_stage1)
    n, y = counts(n_pts, n_tox)
    if design.upper() == "BOIN" and isinstance(c, BOINConfig):
        dose = select_boin_mtd(
            c.target,
            n,
            y,
            c.cutoff_eli,
            c.extrasafe,
            c.offset,
            c.bound_mtd,
            c.p_tox,
            backend=backend,
        ).mtd
    elif design.upper() == "CFO" and isinstance(c, CFOConfig):
        dose = select_cfo_mtd(
            c.target,
            n,
            y,
            c.alp_prior,
            c.bet_prior,
            c.cutoff_eli,
            c.early_stop,
            backend=backend,
        ).mtd
    else:
        raise ValueError("Design and config must agree")
    k = _weight(kappa, kappa_t, smoothed)
    m = n[n > 0]
    base = (y[n > 0] + k) / (m + 2 * k)
    p = _tox_curves(n, base[None], c.target, k, backend)[0]
    curves = p[None]
    if two_stage:
        draws = np.random.default_rng(seed).binomial(m, base, size=(g, len(m)))
        curves = _tox_curves(n, (draws + k) / (m + 2 * k), c.target, k, backend)
    s = batch(
        curves,
        c,
        B,
        seed,
        backend,
        rng_uniforms,
        table=cfo_table,
        fixed=n if fixed_allocation else None,
        bootstrap=True,
        group_idx=idx,
    )
    result = DoseBootResult(curves=curves, group_idx=idx, **_stability(s, dose, p))
    if dose and result.n_valid_replicates:
        data = _data(s, dose, [n, y, n * 0, n * 0])
        result.update(_summary(*data, curves, alpha, "p_tox", c, idx[s.selected > 0]))
    return result


def doseboot_phase12(
    n_pts,
    n_tox,
    n_resp,
    n_tox_resp,
    config,
    B=1000,
    alpha=0.05,
    seed=12345,
    smoothed=True,
    fixed_allocation=False,
    backend="auto",
    *,
    rng_uniforms=None,
    two_stage=True,
    eb_eff=None,
    shrink_eff=None,
    n_stage1=None,
    kappa=0.5,
    kappa_t=None,
):
    c = config
    g, idx = _groups(B, two_stage, n_stage1)
    n, y, x, z = counts(n_pts, n_tox, n_resp, n_tox_resp)
    dose = select_boin12_obd(n, y, x, z, c, backend=backend).obd
    k = _weight(kappa, kappa_t, smoothed)
    if shrink_eff is None:
        shrink_eff = two_stage if eb_eff is None else eb_eff
    pooled, weights = _pool(n, x, c.target_e)
    if not (two_stage and shrink_eff):
        weights.fill(0.0)
    m = n[n > 0]
    shrinkage = float(weights[dose - 1]) if dose > 0 else (
        float(weights[n > 0].mean()) if m.size else 0.0
    )
    base = (_cells(n, y, x, z)[n > 0] + k / 2) / (m[:, None] + 2 * k)
    pi = _joint_curves(n, base[None], c.target_t, k, pooled, 0.0, backend)[0]
    curves = pi[None]
    if two_stage:
        draws = np.random.default_rng(seed).multinomial(m, base, size=(g, len(m)))
        v = (draws + k / 2) / (m[:, None] + 2 * k)
        curves = _joint_curves(n, v, c.target_t, k, pooled, weights, backend)
    prob, _ = probabilities(curves.reshape(-1, 4), None, None, 0, "binary")
    prob = prob.reshape(3, g, len(n)).transpose(1, 0, 2)
    s = batch(
        prob,
        c,
        B,
        seed,
        backend,
        rng_uniforms,
        fixed=n if fixed_allocation else None,
        bootstrap=True,
        group_idx=idx,
    )
    result = DoseBoot12Result(
        efficacy_shrinkage=shrinkage,
        efficacy_shrinkage_weights=weights,
        curves=curves,
        group_idx=idx,
        **_stability(s, dose, pi),
    )
    if dose and result.n_valid_replicates:
        data = _data(s, dose, [n, y, x, z])
        valid = idx[s.selected > 0]
        scores = np.array([c.u00, c.u01, c.u10, c.u11]) / 100
        result.update(
            p_tox=_summary(
                *data, curves[..., 2] + curves[..., 3], alpha, "p_tox", c, valid
            ),
            q_eff=_summary(
                *data, curves[..., 1] + curves[..., 3], alpha, "q_eff", c, valid
            ),
            utility=_summary(
                *data, curves @ scores, alpha, "utility", c, valid, scores
            ),
        )
    return result


bootpsi_phase1 = doseboot_phase1
bootpsi_phase12 = doseboot_phase12
BootPSIResult = DoseBootResult
BootPSI12Result = DoseBoot12Result
