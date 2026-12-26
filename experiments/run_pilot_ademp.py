"""Matched pilot of selected-dose estimation, interval coverage and stability."""

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

if __name__ in ("__main__", "__mp_main__"):
    for var in (
        "OMP_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[var] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from scipy.stats import rankdata

import bootpsi as bp

if __package__:
    from .scenarios import cells
else:
    from scenarios import cells


VARIANTS = {
    "fixed_m_boot": {"fixed_allocation": True},
    "unsmoothed_boot": {"smoothed": False},
    "single_stage_boot": {"two_stage": False},
    "doseboot": {},
}


def interval_name(method):
    return "primary_ci" if method == "doseboot" else "doseboot"


@lru_cache(None)
def baseline(n, y, x, z, endpoint, design):
    if endpoint == "utility":
        events = bp.boin12_quasi_events(n, y, x, z)
        intervals = {"utility_wald": bp.utility_wald_ci(n, y, x, z)}
        scale = 100
    else:
        events = y if endpoint == "p_tox" else x
        intervals = {
            "clopper_pearson": bp.clopper_pearson_ci(events, n),
            "wilson": bp.wilson_ci(events, n),
        }
        scale = 1
    a, b = {"BOIN": (0.05, 0.05), "CFO": (0.30, 0.70), "BOIN12": (1, 1)}[design]
    credible = np.array(bp.beta_credible_ci(events, n, a=a, b=b)) * scale
    return scale * events / n, intervals, scale * (events + a) / (n + a + b), credible


def evaluate(trial, design, config, table, scenario, B, seed, kappa=0.5):
    j = int(trial.selected) - 1
    truth = scenario.truth(j)
    joint = design == "BOIN12"
    data = trial.n, trial.y, trial.x, trial.z
    if not joint:
        treated = trial.n > 0
        a, b = (0.05, 0.05) if design == "BOIN" else (config.target, 1 - config.target)
        mu = (trial.y[treated] + a) / (trial.n[treated] + a + b)
        pava = bp.pava(mu, (trial.n[treated] + a + b + 1) / (mu * (1 - mu)))[
            treated[:j].sum()
        ]
    values = {}
    fallback = {}
    for endpoint, target in truth.items():
        raw, intervals, post, credible = baseline(
            *(int(v[j]) for v in data), endpoint, design
        )
        for ci, bounds in intervals.items():
            values[endpoint, "naive_raw", "raw", ci] = (raw, target, *bounds)
        method = "design_post" if joint else "design_pava"
        values[endpoint, method, method, "beta_credible"] = (
            post if joint else pava,
            target,
            *credible,
        )
        fallback[endpoint] = raw, next(iter(intervals.values()))

    failed = []
    # Common inner seed across variants on this trial.
    for method, options in VARIANTS.items():
        kwargs = {
            "B": B,
            "kappa": kappa,
            "seed": seed,
            **options,
            "backend": "auto",
        }
        if joint:
            result = bp.doseboot_phase12(*data, config, **kwargs)
        else:
            result = bp.doseboot_phase1(
                *data[:2], design, config, cfo_table=table, **kwargs
            )
        if result.backend_used != trial.backend_used:
            raise RuntimeError("Replay and outer backends differ")
        if result.selected != trial.selected:
            raise RuntimeError("Replay and outer selection disagree")
        if not result.n_valid_replicates:
            failed.append(method)
        for endpoint, target in truth.items():
            if result.n_valid_replicates:
                item = result[endpoint] if joint else result
                estimate, bounds = item.bc_raw, item.primary_ci
            else:
                estimate, bounds = fallback[endpoint]
            values[endpoint, method, "bc_raw", interval_name(method)] = (
                estimate,
                target,
                *bounds,
            )
        if method == "single_stage_boot":
            old_bssi = result.bssi
        if method == "doseboot":
            stability = {
                "bssi": result.bssi,
                "single_stage_bssi": old_bssi,
                "selection_probs": result.selection_probs.tolist(),
                "n_valid_replicates": result.n_valid_replicates,
            }
    return values, failed, stability


def mean(x):
    return float(np.mean(x)) if len(x) else None


def mcse(x):
    return float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else None


def metrics(samples, ci):
    # The estimand changes with selection, so measure dispersion of errors.
    a = np.asarray(samples).reshape(-1, 4 if ci else 2)
    error = a[:, 0] - a[:, 1]
    bias = mean(error)
    rmse = float(np.sqrt(mean(error**2))) if len(a) else None
    out = {
        "bias": bias,
        "bias_mcse": mcse(error),
        "abs_bias": abs(bias) if len(a) else None,
        "emp_se": float(error.std(ddof=1)) if len(a) > 1 else None,
        "rmse": rmse,
        "rmse_mcse": mcse(error**2) / (2 * rmse) if len(a) > 1 and rmse else None,
    }
    interval = dict.fromkeys(
        (
            "coverage",
            "coverage_mcse",
            "mean_width",
            "width_mcse",
            "median_width",
            "lower_noncov",
            "upper_noncov",
        )
    )
    if ci and len(a):
        _, truth, lo, hi = a.T
        width = hi - lo
        low, high = truth < lo, truth > hi
        cov = mean(~(low | high))
        interval.update(
            coverage=cov,
            coverage_mcse=np.sqrt(cov * (1 - cov) / len(a)),
            mean_width=mean(width),
            width_mcse=mcse(width),
            median_width=float(np.median(width)),
            lower_noncov=mean(low),
            upper_noncov=mean(high),
        )
    return out | interval


def diagnostics(records, optimal):
    doses = np.array([r["d_hat"] for r in records])
    counts = np.bincount(doses, minlength=6)
    selected = doses[doses > 0]
    correct = selected == optimal
    scores = np.array([r["bssi"] for r in records if r["d_hat"]])
    old = np.array([r["single_stage_bssi"] for r in records if r["d_hat"]])
    hits = int(correct.sum())
    misses = len(scores) - hits
    auc = None
    if hits and misses:
        auc = float(
            (rankdata(scores)[correct].sum() - hits * (hits + 1) / 2) / (hits * misses)
        )
    # Leave the observed trial out of its own unconditional selection frequency.
    calibration = (
        mean((counts[selected] - 1) / (len(doses) - 1)) if len(doses) > 1 else None
    )
    return dict(
        n_outer=len(doses),
        n_selected=len(scores),
        n_valid_outer=len(scores),
        selection_rate=len(scores) / len(doses),
        pct_correct_dose=100 * hits / len(doses),
        true_dose=optimal,
        mean_bssi=mean(scores),
        single_stage_bssi=mean(old),
        gap=mean(scores) - calibration if calibration is not None else None,
        single_stage_gap=mean(old) - calibration if calibration is not None else None,
        mean_bssi_when_correct=mean(scores[correct]),
        mean_bssi_when_wrong=mean(scores[~correct]),
        bssi_auc=auc,
        mean_true_sel_prob_at_dhat=calibration,
        **{f"outer_prob_{k}": v / len(doses) for k, v in enumerate(counts)},
    )


def keys(track):
    for endpoint in ("p_tox",) if track == "A" else ("p_tox", "q_eff", "utility"):
        for ci in (
            ("utility_wald",)
            if endpoint == "utility"
            else ("clopper_pearson", "wilson")
        ):
            yield endpoint, "naive_raw", "raw", ci
        design = "design_pava" if track == "A" else "design_post"
        yield endpoint, design, design, "beta_credible"
        for method in VARIANTS:
            yield endpoint, method, "bc_raw", interval_name(method)


def paired_metrics(samples, identity):
    """Matched DoseBoot minus single-stage differences conditional on outer selection."""
    rows = []
    for (endpoint, method, point, ci), values in samples.items():
        if method != "doseboot" or not values:
            continue
        v1 = np.asarray(samples[endpoint, "single_stage_boot", point, "doseboot"])
        v2 = np.asarray(values)

        def components(a):
            estimate, target, lo, hi = a.T
            error = estimate - target
            rmse = np.sqrt(np.mean(error**2))
            influence = (
                (error**2 - rmse**2) / (2 * rmse) if rmse else np.zeros_like(error)
            )
            lower, upper = (target < lo).astype(float), (target > hi).astype(float)
            return {
                "bias": error,
                "rmse": rmse + influence,
                "coverage": 1 - lower - upper,
                "tail_difference": lower - upper,
                "width": hi - lo,
            }

        old, new = components(v1), components(v2)
        row = {
            **identity,
            "estimand": endpoint,
            "point": point,
            "ci": ci,
            "n_selected": len(values),
        }
        for key in old:
            delta = new[key] - old[key]
            row[key] = mean(delta)
            row[key + "_mcse"] = mcse(delta)
        rows.append(row)
    return rows


def run_cell(job, kappa=0.5):
    (track, design, N, scenario), stream, R, B, table = job
    config = {"BOIN": bp.BOINConfig, "CFO": bp.CFOConfig}.get(design)
    cfg = config(0.30, N // 3) if config else bp.BOIN12Config(0.35, 0.25, N // 3)
    identity = {"track": track, "design": design, "N": N, "scenario": scenario.name}
    samples = {key: [] for key in keys(track)}
    failures = Counter()
    records = []
    for r, child in enumerate(stream.spawn(R), 1):
        seed, inner = map(int, child.generate_state(2, dtype=np.uint64))
        kwargs = {"seed": seed, "backend": "auto"}
        if track == "B":
            trial = bp.simulate_boin12_trial(
                config=cfg,
                p_true=scenario.p,
                p_resp=scenario.q,
                resp_cor=scenario.rho,
                resp_cor_type="copula",
                **kwargs,
            )
        elif design == "CFO":
            trial = bp.simulate_cfo_trial(scenario.p, cfg, table=table, **kwargs)
        else:
            trial = bp.simulate_boin_trial(scenario.p, cfg, **kwargs)
        record = dict(
            **identity,
            r=r,
            seed=seed,
            inner_seed=inner,
            d_hat=int(trial.selected),
            backend=trial.backend_used,
        )
        if trial.selected:
            values, failed, stability = evaluate(
                trial, design, cfg, table, scenario, B, inner, kappa
            )
            failures.update(failed)
            record.update(**stability, fallback=failed)
            for key, series in samples.items():
                series.append(values[key])
        records.append(record)
    diag = identity | diagnostics(records, scenario.optimal)
    base = {
        k: v
        for k, v in diag.items()
        if k in identity
        or k
        in (
            "n_outer",
            "n_selected",
            "n_valid_outer",
            "selection_rate",
            "pct_correct_dose",
            "true_dose",
        )
    }
    rows = [
        dict(
            **base,
            estimand=e,
            method=m,
            point=p,
            ci=c,
            n_boot_fallback=failures[m],
            **metrics(data, c),
        )
        for (e, m, p, c), data in samples.items()
    ]
    return rows, diag, records, paired_metrics(samples, identity)


def overview(rows, diagnostics):
    groups = defaultdict(list)
    for row in rows:
        groups[row["design"], row["estimand"], row["method"], row["ci"]].append(row)
    result = []
    for (design, e, m, c), group in groups.items():
        avg = {
            k: mean([r[k] for r in group if r[k] is not None])
            for k in (
                "bias",
                "abs_bias",
                "rmse",
                "coverage",
                "lower_noncov",
                "upper_noncov",
                "mean_width",
            )
        }
        bssi = mean(
            [
                d["mean_bssi"]
                for d in diagnostics
                if d["design"] == design and d["n_selected"]
            ]
        )
        result.append(
            dict(
                design=design,
                estimand=e,
                method=m,
                ci=c,
                **avg,
                mean_bssi=bssi if m == "doseboot" else None,
            )
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--R", type=int, default=500)
    parser.add_argument("--B", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--tracks", nargs="+", default=["A", "B"])
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--out-dir", type=Path, default=Path("results/pilot"))
    parser.add_argument("--cell", type=int, help="Run one cell by 1-based grid index")
    args = parser.parse_args()
    tracks = set(",".join(args.tracks).upper().split(","))
    if (
        not tracks <= {"A", "B"}
        or min(args.R, args.B, args.workers) < 1
        or args.seed < 0
    ):
        parser.error("Use tracks A,B, positive R/B/workers and a nonnegative seed")
    start = time.perf_counter()
    grid = list(cells())
    streams = np.random.SeedSequence(args.seed).spawn(len(grid))
    selected = [
        (cell, stream)
        for i, (cell, stream) in enumerate(zip(grid, streams), 1)
        if cell[0] in tracks and args.cell in (None, i)
    ]
    if not selected:
        parser.error("Choose a cell in the requested tracks")
    # Send precomputed CFO attributes to spawned workers.
    tables = {
        n: SimpleNamespace(**vars(bp.CFOTable(0.30, n, 3)))
        for n in {cell[2] for cell, _ in selected if cell[1] == "CFO"}
    }
    jobs = [
        (
            cell,
            stream,
            args.R,
            args.B,
            tables.get(cell[2]) if cell[1] == "CFO" else None,
        )
        for cell, stream in selected
    ]
    rows, diag, records, paired = [], [], [], []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        results = map(run_cell, jobs) if args.workers == 1 else pool.map(run_cell, jobs)
        for i, (summary, stats, trials, differences) in enumerate(results, 1):
            rows.extend(summary)
            diag.append(stats)
            records.extend(trials)
            paired.extend(differences)
            print(
                f"{i:2}/{len(jobs)} {stats['design']} N={stats['N']} {stats['scenario']} "
                f"selected {stats['n_selected']}/{args.R}  {time.perf_counter() - start:.1f}s",
                flush=True,
            )
    output = args.out_dir
    output.mkdir(parents=True, exist_ok=True)
    reports = {"summary": rows, "bssi": diag, "overview": overview(rows, diag)}
    if paired:
        reports["paired"] = paired
    for name, table in reports.items():
        with (output / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=table[0])
            writer.writeheader()
            writer.writerows(table)
    with (output / "trials.jsonl").open("w") as f:
        for record in records:
            print(json.dumps(record, allow_nan=False), file=f)
    with (output / "pilot.json").open("w") as f:
        json.dump(
            dict(
                R=args.R,
                B=args.B,
                seed=args.seed,
                tracks=sorted({cell[0] for cell, _ in selected}),
                cell=args.cell,
                kappa=0.5,
                backends=sorted({r["backend"] for r in records}),
                **reports,
            ),
            f,
            indent=2,
            allow_nan=False,
        )
    print(
        "Bootstrap fallbacks",
        Counter(m for r in records for m in r.get("fallback", [])),
    )
    print("BSSI calibration against leave-one-out reselection frequency")
    print("Design   N Scenario  Selected  Reference  Single  DoseBoot  SingleGap  Gap")
    for r in diag:
        print(
            *(
                r[k] if not isinstance(r[k], float) else round(r[k], 4)
                for k in (
                    "design",
                    "N",
                    "scenario",
                    "n_selected",
                    "mean_true_sel_prob_at_dhat",
                    "single_stage_bssi",
                    "mean_bssi",
                    "single_stage_gap",
                    "gap",
                )
            )
        )
    print("Equal cell means, 95% intervals")
    print(" ".join(f"{k:>18}" for k in reports["overview"][0]))
    for row in reports["overview"]:
        print(
            " ".join(
                f"{v:18.3f}" if isinstance(v, float) else f"{v or '-':>18}"
                for v in row.values()
            )
        )


if __name__ == "__main__":
    main()
