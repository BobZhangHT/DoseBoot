"""Replay published dose margins under specified designs, without patient reconstruction."""

import argparse
import csv
import json
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

if __package__:
    from .run_full_ademp import PRIMARY, bp, np, pilot
else:
    from run_full_ademp import PRIMARY, bp, np, pilot

from bootpsi.boin import boundaries

OUT = Path(__file__).resolve().parents[1] / "results" / "real_data"
B, G, SEED, ALPHA = 10000, 500, 20261226, 0.05
DRAWS = 200000
TRIALS = {
    "Temab-A": {
        "pmc": "PMC13340450",
        "trial": "NCT05029882",
        "source": "JCO 2026, Tables A3, A4 and 3, Fig A1",
        "doses": [f"{v} mg/kg" for v in ("1.6", "2.4", "3.0", "3.5", "4.0", "6.0")],
        "schedule": "Q3W, cycle 1 DLT assessment",
        "n": [3, 16, 18, 6, 9, 5],
        "y_dlt": [0, 0, 1, 3, 4, 5],
        "x_orr": [0, 6, 8, 0, 1, 1],
        "clinical_mtd": 3,
        "target": 0.30,
        "reported_deescalation": 0.333,
        "note": "A3 includes a DLT-like backfill event at dose 3. Replay uses a fixed grid without backfill or intermediate dose insertion.",
        "mcrc_table3": {
            "N": 122,
            "doses": ["1.6 mg/kg", "2.4 mg/kg", "3.0 mg/kg", ">3.0 mg/kg"],
            "n": [32, 40, 41, 9],
            "x_orr": [1, 7, 10, 1],
            "orr_percent": [3.1, 17.5, 24.4, 11.1],
            "ci95_percent": [[0.1, 16.2], [7.3, 32.8], [12.4, 40.3], [0.3, 48.2]],
            "note": "Descriptive comparison only. Combined mCRC cohort includes 29 escalation and 93 expansion patients.",
        },
    },
    "Dalpi+Chid": {
        "pmc": "PMC13254248",
        "trial": "NCT05586841",
        "source": "Nature Communications 2026, Tables 2 and 4, Methods",
        "doses": [
            "Group D (100/20)",
            "Group B (125/20)",
            "Group C (100/25)",
            "Group A (125/25)",
        ],
        "schedule": "Dalpiciclib mg/day and chidamide mg twice weekly, cycle 1 DLT assessment",
        "n": [3, 3, 12, 4],
        "y_dlt": [0, 0, 2, 1],
        "x_orr": [0, 0, 2, 0],
        "source_data": "Source Data 1 (41467_2026_70650_MOESM4_ESM.xlsx), Table2 and Table4 joined by No. and Group",
        "z_obs": [0, 0, 1, 0],
        "clinical_mtd": 3,
        "target": 0.33,
        "reported_escalation": 0.26,
        "max_per_dose": 12,
        "N_max": 30,
        "note": "All four Group A patients had treatment interruptions. DLT-only replay omits that clinical decision and uses equal cohorts.",
    },
}


def overlaps(t, endpoint):
    ranges = []
    for n, y, x in zip(t["n"], t["y_dlt"], t["x_" + endpoint], strict=True):
        ranges.append(range(max(0, y + x - n), min(y, x) + 1))
    for z in product(*ranges):
        if "z_obs" in t and list(z) != t["z_obs"]:
            continue
        label = "z_" + "".join(str(v) for v, r in zip(z, ranges) if len(r) > 1)
        yield label, z


def scenarios(t):
    first = t["trial"] == "NCT05029882"
    target, k, stop = t["target"], 19 if first else 10, 18 if first else 12
    c = bp.BOINConfig(target, k, n_earlystop=stop, bound_mtd=True)
    limits = {"n_earlystop": 100} if first else {"ncohort": 8}
    for name, opts in [("primary", {}), ("stop100" if first else "N24", limits)]:
        yield "BOIN", name, None, replace(c, **opts)
        yield "BOIN", name + "_unbound", None, replace(c, **opts, bound_mtd=False)
    yield "CFO", "companion", None, bp.CFOConfig(target, k)
    for e, s in product(
        ([0.20, 0.25] if first else [0.15, 0.20]), ([stop, 100] if first else [stop])
    ):
        yield (
            "BOIN12",
            f"orr{e:.2f}_stop{s}",
            "orr",
            bp.BOIN12Config(target, e, k, n_earlystop=s),
        )


def bias_se(errors, groups):
    if groups is None:
        return pilot.mcse(errors)
    residual = np.bincount(groups, weights=errors - errors.mean(), minlength=G)
    return np.linalg.norm(residual) * np.sqrt(G / (G - 1)) / len(errors)


def estimates(item, groups):
    return {
        "raw": item.raw,
        "bc_raw": item.bc_raw,
        "corrected": item.bc_raw,
        "bias": item.bias_raw,
        "bias_mcse": bias_se(item.bootstrap_errors, groups),
        "primary_ci": item.primary_ci,
    }


def reference(counts, kind, design, item):
    n, y, x, z = counts
    raw, ci, post, beta = pilot.baseline(n, y, x, z, kind, design)
    if not np.isclose(raw, item.raw):
        raise ValueError("Observed endpoint mismatch")
    ci = dict(ci, beta_credible=beta.tolist())
    if kind == "utility":
        cells = np.array([n - y - x + z, x - z, y - z, z])
        draws = np.random.default_rng(SEED).dirichlet(cells + 0.5, DRAWS)
        ci["dirichlet_mc"] = np.quantile(
            draws @ [40, 100, 0, 60], [ALPHA / 2, 1 - ALPHA / 2]
        ).tolist()
    return {"design_estimate": post if design == "BOIN12" else item.pava, "ci": ci}


def analyze(t, design, c, endpoint, z):
    n, y = t["n"], t["y_dlt"]
    x = t["x_" + endpoint] if endpoint else None
    methods = {}
    ref = {}
    observed = None
    for method in ("fixed_m_boot", "single_stage_boot", "doseboot"):
        options = pilot.VARIANTS[method]
        two = options.get("two_stage", True)
        opts = {
            "B": B,
            "alpha": ALPHA,
            "seed": SEED,
            "n_stage1": G,
            "backend": "auto",
            **options,
        }
        if endpoint:
            r = bp.doseboot_phase12(n, y, x, z, c, **opts)
        else:
            r = bp.doseboot_phase1(n, y, design, c, **opts)
        d = int(r.selected)
        if not d or not r.n_valid_replicates:
            raise ValueError(f"No selection for {design}, {endpoint}, {z}")
        if observed is not None and d != observed:
            raise ValueError("Inconsistent observed dose")
        observed = d
        counts = [v[d - 1] if v is not None else None for v in (n, y, x, z)]
        groups = r.group_idx[r.bootstrap_selected > 0] if two else None
        probs = r.selection_probs.tolist()
        if not np.allclose(
            np.bincount(r.bootstrap_selected, minlength=len(n) + 1) / B, probs
        ):
            raise ValueError("Invalid selection probabilities")
        stats = {}
        for kind in PRIMARY if endpoint else ("p_tox",):
            item = r[kind] if endpoint else r
            if method == "doseboot":
                ref[kind] = reference(counts, kind, design, item)
            stats[kind] = estimates(item, groups)
        methods[method] = {
            "backend": r.backend_used,
            "n_valid": r.n_valid_replicates,
            "selection_probs": probs,
            "bssi": r.bssi,
            "bssi_mcse": np.sqrt(r.bssi * (1 - r.bssi) / B),
            "bssi_cluster_mcse": bias_se(
                (r.bootstrap_selected == d).astype(float), r.group_idx
            )
            if two
            else None,
            "estimates": stats,
        }
    return {
        "z": z,
        "is_observed": z is not None and list(z) == t.get("z_obs"),
        "selected": d,
        "dose": t["doses"][d - 1],
        "m": counts[0],
        "y": counts[1],
        "x": counts[2],
        "overlap": counts[3],
        "baseline": ref,
        "methods": methods,
    }


def envelope(values):
    """Componentwise extrema, including both endpoints of every interval."""
    v = values[0]
    if isinstance(v, dict):
        return {k: envelope([a[k] for a in values]) for k in v}
    if isinstance(v, (tuple, list)):
        return [envelope(col) for col in zip(*values, strict=True)]
    if isinstance(v, (str, bool)) or v is None:
        return list(dict.fromkeys(values))
    return [min(values), max(values)]


def rows(name, scenario, case, result):
    for method, r in result["methods"].items():
        for kind, stats in r["estimates"].items():
            ref = result["baseline"][kind]
            row = {
                "trial": name,
                "scenario": scenario,
                "case": case,
                "is_observed": result["is_observed"],
                "method": method,
                "estimand": kind,
                "z": " ".join(map(str, result["z"] or [])),
                "design_estimate": ref["design_estimate"],
            }
            row.update(
                {k: result[k] for k in ("selected", "dose", "m", "y", "x", "overlap")}
            )
            row.update({k: v for k, v in stats.items() if k != "primary_ci"})
            row.update(
                {
                    k: r[k]
                    for k in (
                        "backend",
                        "n_valid",
                        "bssi",
                        "bssi_mcse",
                        "bssi_cluster_mcse",
                    )
                }
            )
            row.update({f"p{i}": p for i, p in enumerate(r["selection_probs"])})
            row["primary"] = PRIMARY[kind]
            for ci, (lo, hi) in (ref["ci"] | {"primary": stats["primary_ci"]}).items():
                row[ci + "_lo"], row[ci + "_hi"] = lo, hi
            yield row


def report(data, backends):
    lines = [
        f"DoseBoot | B={B}  G={G}  M={B // G}  seed={SEED}  95% intervals  backend=auto ({', '.join(backends)})",
        "Dose 0 means no selection. Probabilities and BSSI include all replays.",
        "Rates use 0-1 and utility uses 0-100. Ranges span feasible joint tables.",
        "DoseBoot corrects raw estimates for selection bias.",
        "All endpoints use the continuity-corrected adaptive Wilson interval.",
    ]

    def fmt(pair):
        a, b = pair
        return f"{a:.4f}" if a == b else f"{a:.4f}-{b:.4f}"

    for name in data:
        t = TRIALS[name]
        p, q = (2, 3) if name == "Temab-A" else (3, 4)
        lines.extend(
            [
                "",
                f"{name} | clinical MTD d3 | " + ", ".join(t["doses"]),
                t["note"],
                *(
                    [
                        f"Primary ORR analysis: observed overlap z = {t['z_obs']} ({t['source_data']})."
                    ]
                    if "z_obs" in t
                    else []
                ),
                f"{'Analysis':<30} d  m   BSSI one / two                  P(d{p}) two        P(d{q}) two",
            ]
        )
        for key, a in data[name].items():
            e = a["envelope"]
            one, two = e["methods"]["single_stage_boot"], e["methods"]["doseboot"]
            probs = two["selection_probs"]
            lines.append(
                f"{key:<30} {e['selected'][0]} {e['m'][0]:2}   {fmt(one['bssi']):<13} / {fmt(two['bssi']):<14} {fmt(probs[p]):<16} {fmt(probs[q])}"
            )
        lines.append(
            f"\n{'Analysis':<30} Endpoint     Raw      BC                Lower             Upper"
        )
        for key, a in data[name].items():
            for kind, v in a["envelope"]["methods"]["doseboot"]["estimates"].items():
                lo, hi = v["primary_ci"]
                lines.append(
                    f"{key:<30} {kind:<9} {fmt(v['raw']):>8}   {fmt(v['corrected']):<17} {fmt(lo):<17} {fmt(hi)}"
                )
        lines.append(
            "\nDoseBoot cluster-adjusted precision | analysis case endpoint bias_mcse bssi_cluster_mcse"
        )
        for key, a in data[name].items():
            for label in a["summary_cases"]:
                two = a["cases"][label]["methods"]["doseboot"]
                for kind, v in two["estimates"].items():
                    lines.append(
                        f"{key} {label} {kind} {v['bias_mcse']} {two['bssi_cluster_mcse']}"
                    )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument(
        "--cell", help="One trial/design setting, e.g. Dalpi+Chid/BOIN12_orr0.15_stop12"
    )
    args = parser.parse_args()
    output = args.out_dir
    meta = {
        "kappa": 0.5,
        "cell": args.cell,
        "B": B,
        "G": G,
        "M": B // G,
        "seed": SEED,
        "alpha": ALPHA,
        "backend": "auto",
        "primary_ci": PRIMARY,
        "selection_probs": "Index 0 denotes no recommendation. Estimation conditions on a recommendation.",
        "bias_mcse": "Group sandwich SE for two stages, sample SE otherwise. BSSI MCSE uses the binomial formula. Cluster SE also supplied.",
        "baseline": "run_pilot_ademp.baseline as imported by run_full_ademp. CFO beta prior fixed at (0.30,0.70), CFO PAVA prior follows target.",
        "utility_extra": {
            "prior": [0.5] * 4,
            "order": ["00", "01", "10", "11"],
            "draws": DRAWS,
            "seed": SEED,
        },
        "envelope": "Each numeric leaf gives [min,max] over summary_cases, with interval endpoints and probabilities handled separately.",
        "interpretation": "Replay settings are analysis assumptions. Published margins are fixed. Temab-A ranges span all feasible tables. Dalpi+Chid uses observed z only in summaries.",
        "sources": TRIALS,
    }
    data = {}
    flat = []
    for name, t in TRIALS.items():
        t["pdf"] = (
            f"https://pmc-oa-opendata.s3.amazonaws.com/{t['pmc']}.1/{t['pmc']}.1.pdf"
        )
        t["replay_escalation"], t["replay_deescalation"] = boundaries(
            t["target"], None, None
        )
        for design, variant, endpoint, c in scenarios(t):
            key = design + "_" + variant
            if args.cell and args.cell != f"{name}/{key}":
                continue
            cases = {}
            for label, z in overlaps(t, endpoint) if endpoint else [("marginal", None)]:
                result = analyze(t, design, c, endpoint, z)
                cases[label] = result
                flat.extend(rows(name, key, label, result))
            included = list(cases)
            if endpoint and "z_obs" in t:
                included = [k for k, v in cases.items() if v["is_observed"]]
                if len(included) != 1:
                    raise ValueError("Observed overlap must match one feasible table")
            entry = {
                "design": design,
                "config": asdict(c),
                "endpoint": endpoint,
                "cases": cases,
                "summary_cases": included,
                "envelope": envelope([cases[k] for k in included]),
            }
            data.setdefault(name, {})[key] = entry
    if not flat:
        parser.error("Unknown trial/design setting")
    meta["backends_used"] = sorted({row["backend"] for row in flat})
    payload = json.dumps(
        {"metadata": meta, "analyses": data},
        indent=2,
        allow_nan=False,
        default=lambda v: v.item(),
    )
    summary = report(data, meta["backends_used"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "real_trials.json").write_text(payload + "\n", encoding="utf-8")
    with (output / "real_trials_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in flat for k in row))
        )
        writer.writeheader()
        writer.writerows(flat)
    (output / "real_trials_report.txt").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
