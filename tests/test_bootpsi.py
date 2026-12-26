import time

import numpy as np
import pytest
from scipy.special import betainc

import bootpsi as bp
from bootpsi import _backend
from bootpsi import _numba_kernels as kernels


def test_backend():
    assert bp.check_c_syntax_and_object()
    info = bp.get_backend_info()
    if info["c_available"]:
        assert info["backend"] == "c"
    else:
        assert info["backend"] == ("numba" if kernels.compiled else "python")
        assert info["c_failure_reason"]
        with pytest.raises(RuntimeError, match="C11"):
            bp.get_boin_oc([0.1, 0.2], bp.BOINConfig(0.3, 4), backend="c")


def test_beta():
    funcs = [kernels.betainc]
    if kernels.njit:
        funcs.append(kernels.njit(kernels.betainc))
    if _backend.native()[0]:
        funcs.append(_backend.native()[0].bootpsi_betainc)
    for fn in funcs:
        for a in [0.1, 1.0, 3.25, 17.0, 40.0]:
            for b in [0.2, 1.0, 5.0, 31.0]:
                for x in [0.0, 0.001, 0.2, 0.5, 0.705, 0.999, 1.0]:
                    assert abs(fn(a, b, x) - betainc(a, b, x)) < 1e-13


def test_pava():
    for b in {"python", _backend.resolve("auto")}:
        np.testing.assert_allclose(
            bp.pava([4, 2, 0, 5], [1, 1, 2, 1], backend=b), [1.5] * 3 + [5]
        )
        np.testing.assert_allclose(bp.pava_equal([3, 4, 1, 2], backend=b), [2.5] * 4)


def test_plugins():
    for y in [[0, 0, 0, 0, 0], [0, 3, 0, 0, 0], [0, 0, 0, 3, 0]]:
        n = [0, 3, 0, 3, 0]
        p = bp.build_phase1_plugin(n, y, 0.3)
        assert np.all((p >= 0.01) & (p <= 0.99)) and np.all(np.diff(p) >= 0)
        pi = bp.build_phase12_plugin(
            n, y, [0, 3, 0, 0, 0], [0, y[1], 0, 0, 0], 0.3, 0.25
        )
        assert np.all(pi > 0)
        np.testing.assert_allclose(pi.sum(1), 1)
        np.testing.assert_allclose(pi[:, 2:].sum(1), p, atol=1e-14)
        assert pi[1, [1, 3]].sum() > pi[3, [1, 3]].sum()
    np.testing.assert_array_equal(
        bp.build_phase1_plugin([3, 3], [0, 3], 0.3, smoothed=False), [0, 1]
    )


def replay(name, B, backend, fixed=False):
    n = [3, 3, 6, 12, 6]
    y = [0, 1, 1, 3, 3]
    kwargs = {"B": B, "backend": backend, "fixed_allocation": fixed}
    if name in ("BOIN", "CFO"):
        c = (bp.BOINConfig if name == "BOIN" else bp.CFOConfig)(0.3, 10)
        return bp.bootpsi_phase1(n, y, name, c, **kwargs)
    c = bp.BOIN12Config(
        0.35, 0.25, 10, **({"u00": 30, "u11": 50} if name == "joint" else {})
    )
    return bp.bootpsi_phase12(n, y, [0, 1, 2, 6, 3], [0, 0, 0, 1, 2], c, **kwargs)


@pytest.mark.parametrize("name", ["BOIN", "CFO", "BOIN12", "joint"])
@pytest.mark.parametrize("fixed", [False, True])
def test_parity(name, fixed):
    ref = replay(name, 150, "python", fixed)
    assert 0 < ref.n_valid_replicates <= 150 and 0 <= ref.bssi <= 1 and ref.selected
    assert abs(sum(ref.selection_probs) - 1) < 1e-14
    assert ref.bssi == np.mean(ref.bootstrap_selected == ref.selected)
    for backend in {"auto", "numba" if kernels.njit else "python"}:
        result = replay(name, 150, backend, fixed)
        np.testing.assert_array_equal(result.bootstrap_selected, ref.bootstrap_selected)
        for key in ["p_tox", "q_eff", "utility"] if "utility" in ref else [None]:
            a, b = (result[key], ref[key]) if key else (result, ref)
            limit = 100 if key == "utility" else 1
            for k in (
                "raw",
                "pava",
                "bc_raw",
                "bc_pava",
                "bc_shrink",
                "bias_raw",
                "bias_pava",
                "bootstrap_raw",
                "bootstrap_pava",
                "bootstrap_truth",
                "bootstrap_errors",
                *a.ci,
            ):
                np.testing.assert_allclose(a[k], b[k], atol=1e-12, rtol=0)
            assert all(0 <= a[k] <= limit for k in ("bc_raw", "bc_pava", "bc_shrink"))
            assert all(0 <= lo <= hi <= limit for lo, hi in a.ci.values())


@pytest.mark.parametrize("name", ["BOIN", "CFO", "BOIN12"])
def test_benchmark(name):
    replay(name, 5, "auto")
    start = time.perf_counter()
    result = replay(name, 1000, "auto")
    print(name, result.backend_used, "B=1000", time.perf_counter() - start)
    assert len(result.bootstrap_selected) == 1000


def test_no_selection_and_comparators():
    a = bp.bootpsi_phase1([3, 0], [3, 0], "BOIN", bp.BOINConfig(0.3, 2), B=20)
    assert a.selected == 0 and "raw" not in a
    for fn in (bp.clopper_pearson_ci, bp.wilson_ci, bp.beta_credible_ci):
        for y in (0, 1, 3):
            l, h = fn(y, 3)
            assert 0 <= l <= h <= 1
    l, h = bp.utility_wald_ci(3, 1, 1, 0)
    assert 0 <= l <= h <= 100


def test_joint_correlation_and_draws():
    c = bp.BOIN12Config(0.35, 0.25, 8)
    u = np.linspace(0.01, 0.99, 48)
    pi = [[0.6, 0.2, 0.1, 0.1]] * 3
    s = bp.simulate_boin12_trial(pi, c, u)
    t = bp.simulate_boin12_trial(
        [0.2] * 3,
        c,
        u,
        p_resp=[0.3] * 3,
        resp_cor_type="binary",
        resp_cor=0.04 / np.sqrt(0.16 * 0.21),
    )
    for k in "nyxz":
        np.testing.assert_array_equal(s[k], t[k])
    with pytest.raises(ValueError):
        bp.simulate_boin12_trial(pi, c, u[:2])
    with pytest.raises(ValueError):
        bp.simulate_boin12_trial(
            [0.1] * 3, c, p_resp=[0.9] * 3, resp_cor=0.9, resp_cor_type="binary"
        )


def test_seeded_trajectories_and_copula():
    from scipy.special import ndtr, ndtri

    from bootpsi import get_boin12_oc, get_boin_oc, get_cfo_oc

    p = [0.1, 0.25, 0.4]
    q = [0.2, 0.3, 0.4]
    for f, c, kwargs in [
        (get_boin_oc, bp.BOINConfig(0.3, 8), {}),
        (get_cfo_oc, bp.CFOConfig(0.3, 8), {}),
        (
            get_boin12_oc,
            bp.BOIN12Config(0.35, 0.25, 8, u00=30, u11=50, tie_break="random"),
            {"p_resp": q, "resp_cor": 0.45},
        ),
    ]:
        ref = f(p, c, 80, seed=291, backend="python", **kwargs)
        for backend in {"auto", "numba" if kernels.njit else "python"}:
            s = f(p, c, 80, seed=291, backend=backend, **kwargs)
            for key in (
                "n",
                "y",
                "x",
                "z",
                "selected",
                "cohortdose",
                "uniforms_used",
                "stop_reason",
            ):
                np.testing.assert_array_equal(s[key], ref[key])
    u = np.random.default_rng(76).random(60)
    v = ndtr(0.45 * ndtri(u[::2]) + np.sqrt(1 - 0.45**2) * ndtri(u[1::2]))
    c = bp.BOIN12Config(0.35, 0.25, 10)
    a = bp.simulate_boin12_trial(p, c, u, p_resp=q, resp_cor=0.45)
    u[1::2] = v
    b = bp.simulate_boin12_trial(p, c, u, p_resp=q)
    for key in "nyxz":
        np.testing.assert_array_equal(a[key], b[key])


def test_next_dose_and_ties():
    z = [0] * 3
    c = bp.BOIN12Config(0.35, 0.25, 10, tie_break="random")
    for name in ("auto", "python"):
        for draw, expected in [(0.0, 1), (0.75, 3)]:
            assert (
                bp.boin12_next_dose(2, [0, 3, 0], z, z, z, c, [draw], backend=name)
                == expected
            )
        assert bp.boin12_next_dose(1, [3, 0, 0], [3, 0, 0], z, z, c, backend=name) == 0
        assert (
            bp.boin12_next_dose(
                1, [3, 0, 0], [3, 0, 0], z, z, c, backend=name, reference="escalation"
            )
            == 1
        )


def test_random_target_pivot():
    s = replay("BOIN", 300, "auto")
    d = s.bootstrap_selected
    np.testing.assert_array_equal(
        s.bootstrap_truth, s.curves[s.group_idx[d > 0], d[d > 0] - 1]
    )
    np.testing.assert_allclose(
        s.pivot,
        np.clip(
            s.raw - np.quantile(s.bootstrap_raw - s.bootstrap_truth, [0.975, 0.025]),
            0,
            1,
        ),
    )


def test_doseboot_aliases_and_boundary():
    assert bp.bootpsi_phase1 is bp.doseboot_phase1
    assert bp.bootpsi_phase12 is bp.doseboot_phase12
    assert bp.BootPSIResult is bp.DoseBootResult
    assert bp.BootPSI12Result is bp.DoseBoot12Result
    for smooth in (True, False):
        r = bp.doseboot_phase1(
            [3, 6, 0], [0, 0, 0], "BOIN", bp.BOINConfig(0.3, 3), B=100, smoothed=smooth
        )
        assert r.raw == 0
        assert r.primary_ci[0] == 0
        assert 0 < r.primary_ci[1] <= 1
        assert np.isfinite(r.bootstrap_z).all()


def test_weighted_pool_and_logit_extension():
    from scipy.special import logit

    p = bp.build_phase1_plugin([0, 3, 6, 0, 9, 0], [0, 2, 0, 0, 6, 0], 0.3)
    a, b = 3 / 11, 6.5 / 10
    np.testing.assert_allclose(
        logit(p),
        [
            logit(a) - 0.5,
            logit(a),
            logit(a),
            (logit(a) + logit(b)) / 2,
            logit(b),
            logit(b) + 0.5,
        ],
    )


@pytest.mark.parametrize("j", range(6))
def test_pool_flat_rates(j):
    from bootpsi.bootstrap import _pool

    n = np.array([10] * j + [0] * (5 - j))
    pooled, weight = _pool(n, n // 2, 0.25)
    assert pooled == (0.5 if j else 0.25)
    np.testing.assert_array_equal(weight, (n > 0).astype(float) if j > 1 else np.zeros(5))


@pytest.mark.parametrize("toxic", [False, True])
def test_unequal_pooling_and_carry(toxic):
    n = np.array([6, 0, 12])
    x = np.array([0, 0, 12])
    y = n if toxic else np.zeros_like(n)
    data = (n, y, x, x if toxic else y, bp.BOIN12Config(0.35, 0.25, 6))
    r = bp.doseboot_phase12(*data, B=40)
    # Q = 18, C = 36, tau^2 = 17/36 and v0 = 2/9.
    weights = r.efficacy_shrinkage_weights
    np.testing.assert_allclose(weights, [8 / 110, 0, 8 / 212])
    assert 0 < weights[2] < weights[0] < 1
    assert bool(r.selected) != toxic
    expected = weights[[0, 2]].mean() if toxic else weights[r.selected - 1]
    assert r.efficacy_shrinkage == expected
    unshrunk = bp.doseboot_phase12(*data, B=40, shrink_eff=False)
    np.testing.assert_array_equal(unshrunk.efficacy_shrinkage_weights, np.zeros(3))
    assert unshrunk.efficacy_shrinkage == 0.0
    w = weights[[0, 0, 2], None]

    def conditional(pi):
        return pi[..., 1::2] / (pi[..., ::2] + pi[..., 1::2])

    np.testing.assert_allclose(
        conditional(r.curves), (1 - w) * conditional(unshrunk.curves) + w * (2 / 3)
    )


@pytest.mark.parametrize("j", [4, 5])
def test_shrinkage_observed_flat_and_peaked(j):
    c = bp.BOIN12Config(0.35, 0.25, 10)
    # One all-response dose and j-1 zero-response doses give chi-square = 10j.
    for x, weight in [([4] * j, 1), ([10] + [0] * (j - 1), (j - 1) / (10 * j))]:
        data = ([10] * j, [0] * j, x, [0] * j, c)
        r = bp.doseboot_phase12(*data, B=80)
        unshrunk = bp.doseboot_phase12(*data, B=80, shrink_eff=False)
        assert 0 < r.efficacy_shrinkage <= 1
        assert r.efficacy_shrinkage == pytest.approx(weight)

        def conditional(pi):
            return pi[..., 1::2] / (pi[..., ::2] + pi[..., 1::2])

        np.testing.assert_allclose(
            conditional(r.curves),
            (1 - weight) * conditional(unshrunk.curves) + weight * sum(x) / (10 * j),
        )
        assert bp.doseboot_phase12(*data, B=20, two_stage=False).efficacy_shrinkage == 0


def test_unsmoothed_empty_strata_use_pooled_response():
    pi = bp.build_phase12_plugin(
        [3, 0, 3], [3, 0, 0], [1, 0, 2], [1, 0, 0], 0.35, 0.25, smoothed=False
    )
    np.testing.assert_allclose(pi[:, 2:].sum(1), 0.5)
    np.testing.assert_allclose(pi[:, 1] * 2, [0.5, 0.5, 2 / 3])
    np.testing.assert_allclose(pi[:, 3] * 2, [1 / 3, 1 / 3, 0.5])
