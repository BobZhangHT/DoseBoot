"""Matched production ADEMP, sensitivity sweeps and sequential timing."""

import argparse
import csv
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

if __name__ in ("__main__", "__mp_main__"):
    for var in (
        "OMP_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
    ):
        os.environ[var] = "1"

if __package__:
    from . import run_pilot_ademp as pilot
else:
    import run_pilot_ademp as pilot

bp, np = pilot.bp, pilot.np
PRIMARY = dict.fromkeys(("p_tox", "q_eff", "utility"), "score_cc")


def settings(sensitivity):
    for i, cell in enumerate(pilot.cells()):
        track, design, n, s = cell
        if not sensitivity:
            yield i, cell, 0.5, "full"
        elif n == 36:
            if s.name == "E6_corr_pos_d3":
                for rho in (-0.4, 0.0, 0.4):
                    yield i, (track, design, n, replace(s, rho=rho)), 0.5, "rho"
            elif (design, s.name) in {
                ("BOIN", "S3_d3_balanced"),
                ("CFO", "S6_offtarget_gap"),
                ("BOIN12", "E2_umbrella_d3"),
                ("BOIN12", "E4_flat_null_curse"),
            }:
                for k in (0.25, 0.5, 1.0):
                    yield i, cell, k, "kappa"


def quick_settings():
    for i, cell, k, _ in settings(False):
        track, design, n, scenario = cell
        if n != 36:
            continue
        if scenario.name == "S3_d3_balanced":
            yield i, cell, k, "quick"
        elif scenario.name == "E1_plateau_d2":
            # Shift the efficacy plateau for the smoke run only.
            plateau = replace(
                scenario, name="E1_plateau_d3", q=(0.15, 0.30, 0.45, 0.45, 0.45)
            )
            yield i, (track, design, n, plateau), k, "quick"


def compute(setting, seed, R, B, table):
    i, cell, k, sweep = setting
    stream = np.random.SeedSequence(seed, spawn_key=(i,))
    rows, diag, records, paired = pilot.run_cell((cell, stream, R, B, table), k)
    params = {"sweep": sweep, "rho": cell[3].rho, "kappa": k}
    for row in [*rows, diag, *paired]:
        row.update(params)
    diag["n_boot_fallback"] = sum(len(r.get("fallback", [])) for r in records)
    manifest = dict(
        design=cell[1], N=cell[2], scenario=asdict(cell[3]), spawn_key=[i], **params
    )
    backends = sorted({r["backend"] for r in records})
    return rows, diag, paired, manifest, backends


def save(folder, name, tables, **meta):
    folder.mkdir(parents=True, exist_ok=True)
    for key, rows in tables.items():
        if rows:
            with (folder / f"{key}.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
    with (folder / f"{name}.json").open("w") as f:
        json.dump(dict(**meta, **tables), f, allow_nan=False, indent=2)


def simulate(args, sensitivity):
    start = time.perf_counter()
    R = args.R or (1000 if sensitivity else 2000)
    name = "sensitivity" if sensitivity else "full"
    if args.quick:
        name = "quick"
        grid = list(quick_settings())
    else:
        grid = list(settings(sensitivity))
    tables = {
        n: SimpleNamespace(**vars(bp.CFOTable(0.30, n, 3)))
        for n in sorted({cell[2] for _, cell, _, _ in grid if cell[1] == "CFO"})
    }
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {}
        # Start expensive joint cells first, restore canonical order on output.
        for j in reversed(range(len(grid))):
            _, (_, d, n, _), _, _ = grid[j]
            table = tables[n] if d == "CFO" else None
            jobs[pool.submit(compute, grid[j], args.seed, R, args.B, table)] = j
        for future in as_completed(jobs):
            results[jobs[future]] = future.result()
            diag = results[jobs[future]][1]
            print(
                name,
                len(results),
                "/",
                len(grid),
                diag["design"],
                diag["N"],
                diag["scenario"],
                diag["n_selected"],
                "fallbacks",
                diag["n_boot_fallback"],
                round(time.perf_counter() - start, 1),
                "s",
                flush=True,
            )
    rows, stats, pairs, manifest, engines = zip(*(results[i] for i in range(len(grid))))
    summary = [r for group in rows for r in group]
    paired = [r for group in pairs for r in group]
    failures = sum(d["n_boot_fallback"] for d in stats)
    backends = sorted(set().union(*engines))
    packages = ["numpy", "scipy"] + (["numba"] if "numba" in backends else [])
    meta = {
        "R": R,
        "B": args.B,
        "seed": args.seed,
        "workers": args.workers,
        "seed_rule": "SeedSequence(seed, spawn_key=(*spawn_key, r-1)).generate_state(2, dtype=uint64): outer, inner; r=1..R",
        "manifest": manifest,
        "primary_ci": PRIMARY,
        "n_boot_fallback": failures,
        "backends": backends,
        "python": platform.python_version(),
        "versions": {pkg: version(pkg) for pkg in packages},
    }
    if sensitivity:
        main = [
            dict(**r, mean_bssi=d["mean_bssi"], gap=d["gap"])
            for group, d in zip(rows, stats)
            for r in group
            if r["method"] == "doseboot" and r["ci"] == "primary_ci"
        ]
        save(
            args.out_dir / name,
            name,
            {"sensitivity_summary": main},
            summary=summary,
            bssi=stats,
            paired=paired,
            **meta,
        )
    else:
        overview = pilot.overview(summary, stats)
        save(
            args.out_dir / name,
            name,
            {
                "summary": summary,
                "bssi": stats,
                "paired": paired,
                "overview": overview,
            },
            **meta,
        )
    print(name, "bootstrap fallbacks", failures, flush=True)
    if sensitivity:
        print_table(
            main,
            "design scenario rho kappa estimand ci n_selected bias rmse coverage coverage_mcse mean_width mean_bssi gap",
        )
    else:
        print_table(
            overview,
            "design estimand method ci bias abs_bias rmse coverage mean_width",
        )
        print_table(
            stats,
            "design N scenario n_selected mean_true_sel_prob_at_dhat single_stage_bssi mean_bssi gap bssi_auc",
        )


def cpu_name():
    if os.name == "nt":
        import winreg

        try:
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def benchmark(args):
    """Time complete fits on fixed selected trials with 36 participants."""
    from functools import partial

    n, y = [3, 6, 15, 9, 3], [0, 1, 4, 4, 2]
    x, z = [1, 2, 8, 3, 1], [0, 0, 2, 1, 1]
    metadata = {
        "cpu": cpu_name(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "OMP_NUM_THREADS": os.environ["OMP_NUM_THREADS"],
        "NUMBA_NUM_THREADS": os.environ["NUMBA_NUM_THREADS"],
    }
    fits = {
        "BOIN": partial(bp.doseboot_phase1, n, y, "BOIN", bp.BOINConfig(0.30, 12)),
        "CFO": partial(
            bp.doseboot_phase1,
            n,
            y,
            "CFO",
            bp.CFOConfig(0.30, 12),
            cfo_table=bp.CFOTable(0.30, 36, 3),
        ),
        "BOIN12": partial(
            bp.doseboot_phase12, n, y, x, z, bp.BOIN12Config(0.35, 0.25, 12)
        ),
    }
    rows, timings = [], []
    for design, fit in fits.items():
        warm = fit(B=250, seed=args.seed)
        if not warm.selected or not warm.n_valid_replicates:
            raise RuntimeError(f"Invalid benchmark input for {design}")
        for B in (250, 500, 1000, 2000):
            elapsed = []
            for i in range(1, 31):
                start = time.perf_counter_ns()
                result = fit(B=B, seed=args.seed + i)
                elapsed.append((time.perf_counter_ns() - start) / 1e6)
                if (
                    not result.n_valid_replicates
                    or result.backend_used != warm.backend_used
                ):
                    raise RuntimeError("Invalid timed fit")
            q1, median, q3 = map(float, np.quantile(elapsed, [0.25, 0.5, 0.75]))
            rows.append(
                dict(
                    design=design,
                    B=B,
                    n_fits=len(elapsed),
                    median_ms=median,
                    q1_ms=q1,
                    q3_ms=q3,
                    iqr_ms=q3 - q1,
                    backend=warm.backend_used,
                    **metadata,
                )
            )
            timings.append({"design": design, "B": B, "ms": elapsed})
    save(
        args.out_dir / "benchmark",
        "runtime",
        {"runtime": rows},
        timings=timings,
        inputs={"n": n, "y": y, "x": x, "z": z},
        warmup_per_design=1,
        seed=args.seed,
        timed_seeds=list(range(args.seed + 1, args.seed + 31)),
        **metadata,
    )
    print_table(rows, "design B n_fits median_ms q1_ms q3_ms iqr_ms backend")


def print_table(rows, columns):
    def fmt(x):
        if x is None:
            return "-"
        return f"{x:.4f}" if isinstance(x, float) else str(x)

    keys = columns.split()
    lines = [keys] + [[fmt(row[key]) for key in keys] for row in rows]
    widths = [max(map(len, col)) for col in zip(*lines)]
    for line in lines:
        print("  ".join(v.rjust(w) for v, w in zip(line, widths)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("full", "sensitivity", "benchmark", "all"), default="all"
    )
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--R", type=int)
    parser.add_argument("--B", type=int)
    parser.add_argument("--quick", action="store_true", help="Run three smoke cells")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.B is None:
        args.B = 100 if args.quick else 1000
    if args.quick and args.R is None:
        args.R = 10
    if (
        args.seed < 0
        or min(args.B, args.workers) < 1
        or (args.R is not None and args.R < 1)
    ):
        parser.error("Use positive R, B and workers and a nonnegative seed")
    if args.quick:
        return simulate(args, False)
    if args.mode in ("all", "full"):
        simulate(args, False)
    if args.mode in ("all", "sensitivity"):
        simulate(args, True)
    if args.mode in ("all", "benchmark"):
        benchmark(args)


if __name__ == "__main__":
    main()
