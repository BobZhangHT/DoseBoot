import numpy as np
import pytest
from scipy.stats import norm

import bootpsi as bp
from bootpsi import _backend, _numba_kernels
from bootpsi._engine import batch


@pytest.mark.parametrize(
    "cfg", [bp.BOINConfig(0.3, 4), bp.CFOConfig(0.3, 4), bp.BOIN12Config(0.35, 0.25, 4)]
)
def test_group_dispatch(cfg):
    idx = np.array([1, 0, 0, 1, 0, 1, 1], np.int32)
    prob = np.array([[0.0, 0.0], [1.0, 1.0]])
    if isinstance(cfg, bp.BOIN12Config):
        prob = np.stack((prob, 1 - prob, prob), axis=1)
    args = (prob, cfg, len(idx), 883)
    opts = {"group_idx": idx, "bootstrap": True, "fixed": np.array([3, 3])}
    ref = batch(*args, "python", **opts)
    np.testing.assert_array_equal(ref.y, idx[:, None] * ref.n)
    if prob.ndim == 3:
        np.testing.assert_array_equal(ref.x, ref.n)
        np.testing.assert_array_equal(ref.z, ref.y)
    for backend, enabled in [
        ("numba", _numba_kernels.compiled is not None),
        ("c", _backend.native()[0] is not None),
    ]:
        if enabled:
            result = batch(*args, backend, **opts)
            for key in [
                "n",
                "y",
                "x",
                "z",
                "selected",
                "uniforms_used",
                "selection_probs",
            ]:
                np.testing.assert_array_equal(result[key], ref[key])
    for bad in [None, idx[:2], idx - 1, idx + 1, idx.astype(float)]:
        with pytest.raises(ValueError, match="group_idx"):
            batch(*args, "python", group_idx=bad)


def test_eb_moments():
    np.testing.assert_allclose(
        bp.eb_shrink_efficacy([0, 3, 0], [0, 1, 0], 0.25), (1 + 2 * 1.25 / 4) / 5
    )
    for x, m in [([3, 0, 3], 20), ([0, 0, 10], 1.5)]:
        mu = (sum(x) + 0.25) / 21
        np.testing.assert_allclose(
            bp.eb_shrink_efficacy([10, 0, 10], x, 0.25),
            (np.array([x[0], x[0], x[2]]) + m * mu) / (10 + m),
        )
    n = np.array([12, 12])
    x = np.array([3, 8])
    mu = 11.25 / 25
    v = mu * (1 - mu)
    rho = (((x / n - mu) ** 2 * n).sum() - v) / 12 / v
    m = (1 - rho) / rho
    assert 1.5 < m < 20
    np.testing.assert_allclose(
        bp.eb_shrink_efficacy(n, x, 0.25), (x + m * mu) / (n + m)
    )


@pytest.mark.parametrize("kappa", [0.25, 0.5, 1.0])
def test_joint_stage1_reference(kappa):
    n = np.array([3, 0, 6, 9])
    data = (n, [0, 0, 1, 3], [1, 0, 4, 5], [0, 0, 1, 2])
    c = bp.BOIN12Config(0.35, 0.25, 6)
    s = bp.doseboot_phase12(
        *data, c, B=37, n_stage1=4, seed=83, kappa=kappa, shrink_eff=False
    )
    np.testing.assert_array_equal(np.bincount(s.group_idx), [10, 9, 9, 9])
    base = bp.build_phase12_plugin(*data, 0.35, 0.25, kappa_t=kappa)
    np.testing.assert_array_equal(base, s.plugin)
    cells = np.array([[2, 1, 0, 0], [2, 3, 0, 1], [3, 3, 1, 2]])
    m = n[n > 0]
    w = m + 2 * kappa
    pi = (cells + kappa / 2) / w[:, None]
    draws = np.random.default_rng(83).multinomial(m, pi, size=(4, 3))
    assert s.efficacy_shrinkage == 0.0
    for curve, draw in zip(s.curves, draws):
        a, b, t, h = (draw + kappa / 2).T
        p = bp.pava((t + h) / w, w)
        np.testing.assert_allclose(curve[[0, 2, 3], 2:].sum(1), p)
        for observed, cond in [
            (curve[:, 1] / curve[:, :2].sum(1), b / (a + b)),
            (curve[:, 3] / curve[:, 2:].sum(1), h / (t + h)),
        ]:
            np.testing.assert_allclose(observed, cond[[0, 0, 1, 2]])
    mask = s.bootstrap_selected > 0
    pi = s.curves[s.group_idx[mask], s.bootstrap_selected[mask] - 1]
    np.testing.assert_allclose(s.q_eff.bootstrap_truth, pi[:, 1] + pi[:, 3])
    np.testing.assert_allclose(s.utility.bootstrap_truth, pi @ [40, 100, 0, 60])
    assert s.q_eff.bc_shrink == s.q_eff.bc_raw_shrink
    for eb in [True, False]:
        single = bp.bootpsi_phase12(*data, c, B=37, two_stage=False, eb_eff=eb)
        assert single.efficacy_shrinkage == 0.0
        np.testing.assert_array_equal(single.efficacy_shrinkage_weights, np.zeros(len(n)))
        np.testing.assert_allclose(single.curves[0], bp.build_phase12_plugin(*data, 0.35, 0.25))


@pytest.mark.parametrize("design,a,b", [("BOIN", 0.05, 0.05), ("CFO", 0.7, 1.3)])
def test_pava_for_every_replay(design, a, b):
    c = (
        bp.BOINConfig(0.3, 6)
        if design == "BOIN"
        else bp.CFOConfig(0.3, 6, alp_prior=a, bet_prior=b)
    )
    n = np.array([3, 0, 6, 9])
    y = np.array([1, 0, 0, 4])
    s = bp.bootpsi_phase1(n, y, design, c, B=103, seed=51)
    assert len(s.curves) == 50
    draws = np.zeros((50, 4), dtype=int)
    draws[:, n > 0] = np.random.default_rng(51).binomial(
        n[n > 0], (y[n > 0] + 0.5) / (n[n > 0] + 1), size=(50, 3)
    )
    for draw, curve in zip(draws, s.curves):
        np.testing.assert_allclose(
            curve, bp.build_phase1_plugin(n, draw, 0.3), atol=1e-12, rtol=0
        )
    r = batch(s.curves, c, 103, 51, "python", group_idx=s.group_idx)

    def at(nn, yy, dose):
        mask = nn > 0
        total = nn[mask] + a + b
        m = (yy[mask] + a) / total
        return bp.pava(m, (total + 1) / (m * (1 - m)))[mask[:dose].sum() - 1]

    valid = r.selected > 0
    np.testing.assert_array_equal(s.bootstrap_n, r.n[valid, r.selected[valid] - 1])
    assert s.pava == pytest.approx(at(n, y, s.selected))
    np.testing.assert_allclose(
        s.bootstrap_pava,
        [at(nn, yy, j) for nn, yy, j in zip(r.n, r.y, r.selected) if j],
        atol=1e-12,
        rtol=0,
    )
    assert s.primary_ci == s.score_cc
    assert s.bc_shrink == s.bc_pava_shrink
    old = bp.bootpsi_phase1(n, y, design, c, B=103, two_stage=False)
    d = old.bootstrap_selected
    np.testing.assert_array_equal(old.bootstrap_truth, old.plugin[d[d > 0] - 1])


def test_score_bound():
    solve = bp.solve_score_bound
    assert solve(0, 3, 2) == 0
    assert solve(0, 3, -2) == pytest.approx(4 / 7)
    assert solve(1, 3, -2) == 1
    assert solve(1, 3, 2) == pytest.approx(3 / 7)
    for p in (0, 1 / 3, 1):
        assert solve(p, 3, 0) == p
    with pytest.raises(ValueError):
        solve(0, 0, 1)
    for z in (-2.1, 0.4):
        p = solve(1 / 3, 3, z)
        assert (1 / 3 - p) / np.sqrt(p * (1 - p) / 3) == pytest.approx(z)


@pytest.mark.parametrize("design", ["BOIN", "CFO", "BOIN12"])
def test_score_replays(design):
    pytest.importorskip("numba")
    n, y = [3, 6, 9], [0, 1, 3]
    joint = design == "BOIN12"
    alpha = 0.1

    def fit(backend):
        opts = {"B": 127, "seed": 51, "backend": backend, "alpha": alpha}
        if joint:
            return bp.bootpsi_phase12(
                n, y, [1, 4, 5], [0, 1, 2], bp.BOIN12Config(0.35, 0.25, 6), **opts
            )
        cfg = bp.BOINConfig if design == "BOIN" else bp.CFOConfig
        return bp.bootpsi_phase1(n, y, design, cfg(0.3, 6), **opts)

    ref, fast = fit("python"), fit("numba")
    assert fast.backend_used == "numba"
    assert ref.selected == fast.selected > 0
    for endpoint in ("p_tox", "q_eff", "utility") if joint else ("p_tox",):
        item, other = (ref[endpoint], fast[endpoint]) if joint else (ref, fast)
        assert len(item.bootstrap_n) == ref.n_valid_replicates
        assert np.all(item.bootstrap_n > 0)
        np.testing.assert_array_equal(item.bootstrap_n, other.bootstrap_n)
        assert item.primary_ci == item.score_cc == item.ci.score_cc
        scale = 100 if endpoint == "utility" else 1
        if scale == 1:
            assert item.m_eff == n[ref.selected - 1]
            np.testing.assert_array_equal(item.bootstrap_m_eff, item.bootstrap_n)
        target = item.bootstrap_truth / scale
        z = (item.bootstrap_raw / scale - target) * np.sqrt(
            item.bootstrap_m_eff / np.clip(target * (1 - target), 1e-6, 0.25)
        )
        np.testing.assert_allclose(item.bootstrap_z, z, atol=1e-12)
        lo, hi = np.quantile(z, [alpha / 2, 1 - alpha / 2])
        mid = (lo + hi) / 2
        m = item.m_eff
        floor = norm.ppf(1 - alpha / 2) * np.sqrt(m / max(m - 1.0, 1.0))
        half = max((hi - lo) / 2, floor)
        raw = item.raw / scale
        for interval, bounds in (
            (item.primary_ci, (mid + half, mid - half)),
            (item.score, (hi, lo)),
        ):
            expected = sorted(scale * bp.solve_score_bound(raw, m, v) for v in bounds)
            np.testing.assert_allclose(interval, expected, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(item.primary_ci, other.primary_ci)
        assert item.bc_raw == pytest.approx(
            np.clip(item.raw - item.bootstrap_errors.mean(), 0, scale)
        )
        if scale == 100:
            continue
        tox = endpoint == "p_tox"
        truth = item.bootstrap_truth
        se = np.sqrt(np.clip(truth * (1 - truth), 1e-6, 0.25) / item.bootstrap_n)
        for ci, point in [("score", "raw"), ("pava_score", "pava")]:
            if not tox and point == "pava":
                assert ci not in item.ci
                continue
            lo, hi = item[ci]
            assert 0 <= lo <= hi <= 1
            z = np.quantile((item["bootstrap_" + point] - truth) / se, [0.95, 0.05])
            expected = [
                bp.solve_score_bound(item[point], n[ref.selected - 1], v) for v in z
            ]
            np.testing.assert_allclose(item[ci], expected, rtol=0, atol=1e-12)
            assert np.max(np.abs(np.subtract(item[ci], other[ci]))) < 1e-12


@pytest.mark.parametrize("kappa", [0.5, 2.0])
def test_toxicity_regularization_both_stages(kappa):
    n = np.array([3, 6, 9])
    y = np.array([0, 1, 3])
    s = bp.bootpsi_phase1(
        n, y, "BOIN", bp.BOINConfig(0.3, 6), B=20, n_stage1=4, seed=71, kappa_t=kappa
    )
    expected = (y + kappa) / (n + 2 * kappa)
    np.testing.assert_array_equal(s.plugin, expected)
    draws = np.random.default_rng(71).binomial(n, expected, size=(4, 3))
    for draw, curve in zip(draws, s.curves):
        np.testing.assert_allclose(
            curve,
            bp.build_phase1_plugin(n, draw, 0.3, kappa_t=kappa),
            rtol=0,
            atol=1e-12,
        )
    data = n, y, [1, 4, 5], [0, 1, 2]
    joint = bp.bootpsi_phase12(
        *data, bp.BOIN12Config(0.35, 0.25, 6), B=20, n_stage1=4, seed=71, kappa_t=kappa
    )
    base = bp.build_phase12_plugin(*data, 0.35, 0.25, kappa_t=kappa)
    np.testing.assert_array_equal(joint.plugin, base)
    new = bp.doseboot_phase12(
        *data, bp.BOIN12Config(0.35, 0.25, 6), B=20, n_stage1=4, seed=71, kappa=kappa
    )
    np.testing.assert_array_equal(joint.curves, new.curves)


def test_utility_effective_sizes():
    n, y, x, z = [3, 6, 9], [0, 1, 3], [1, 4, 5], [0, 1, 2]
    c = bp.BOIN12Config(0.35, 0.25, 6, u00=30, u11=50)
    s = bp.doseboot_phase12(n, y, x, z, c, B=101, seed=41)
    pi = s.curves
    prob = np.stack(
        (
            pi[:, :, 2:].sum(-1),
            pi[:, :, 1] / pi[:, :, :2].sum(-1),
            pi[:, :, 3] / pi[:, :, 2:].sum(-1),
        ),
        axis=1,
    )
    r = batch(prob, c, 101, 41, "python", group_idx=s.group_idx)
    valid = r.selected > 0
    i = np.flatnonzero(valid)
    j = r.selected[valid] - 1
    m, t, e, h = [
        np.r_[obs[s.selected - 1], a[i, j]]
        for obs, a in zip((n, y, x, z), (r.n, r.y, r.x, r.z))
    ]
    cells = np.column_stack((m - t - e + h, e - h, t - h, h))
    scores = np.array([0.3, 1, 0, 0.5])
    u = (cells @ scores + 0.5) / (m + 1)
    var = ((cells + 0.25) @ (scores**2)) / (m + 1) - u**2
    expected = m * u * (1 - u) / np.maximum(var, 1e-12)
    np.testing.assert_allclose(
        np.r_[s.utility.m_eff, s.utility.bootstrap_m_eff], expected
    )
    np.testing.assert_allclose(
        np.r_[s.utility.raw, s.utility.bootstrap_raw], 100 * (cells @ scores) / m
    )


def test_experiment_settings(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments import run_full_ademp as full
    from experiments import run_real_trials as real

    grid = list(full.settings(True))
    assert len(grid) == 15
    assert {
        (d, s.name[:2], k) for _, (_, d, _, s), k, sweep in grid if sweep == "kappa"
    } == {
        (d, s, k)
        for d, s in [("BOIN", "S3"), ("CFO", "S6"), ("BOIN12", "E2"), ("BOIN12", "E4")]
        for k in (0.25, 0.5, 1.0)
    }
    assert {
        (s.name[:2], s.rho, k) for _, (_, _, _, s), k, sweep in grid if sweep == "rho"
    } == {("E6", rho, 0.5) for rho in (-0.4, 0.0, 0.4)}
    assert {
        ci for _, method, _, ci in full.pilot.keys("B") if method == "doseboot"
    } == {"primary_ci"}
    assert {
        ci for _, method, _, ci in full.pilot.keys("B") if method.endswith("_boot")
    } == {"doseboot"}
    assert [z for _, z in real.overlaps(real.TRIALS["Dalpi+Chid"], "orr")] == [
        (0, 0, 1, 0)
    ]
    assert {z for _, z in real.overlaps(real.TRIALS["Temab-A"], "orr")} == {
        (0, 0, i, 0, j, 1) for i in (0, 1) for j in (0, 1)
    }
