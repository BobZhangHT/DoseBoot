"""Build the paper from frozen results. Requires pandas, matplotlib and Pillow."""

import json
import shutil
from itertools import combinations
from pathlib import Path
from types import MappingProxyType

import matplotlib as mpl

mpl.use("Agg")
import numpy as np
import pandas as pd
import scenarios
from matplotlib import pyplot as plt
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Annotation, Text
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
F = R / "figures"
M = ROOT / "manuscript"
T = M / "tables"
summary = pd.read_csv(R / "full/summary.csv")
overview = pd.read_csv(R / "full/overview.csv")
bssi = pd.read_csv(R / "full/bssi.csv")
sens = pd.read_csv(R / "sensitivity/sensitivity_summary.csv")
runtime = pd.read_csv(R / "benchmark/runtime.csv")
real = pd.read_csv(R / "real_data/real_trials_summary.csv")
data = json.loads((R / "real_data/real_trials.json").read_text(encoding="utf8"))
meta = data["metadata"]
tox, eff, util = meta["primary_ci"]
nominal = 1 - meta["alpha"]
tail = 100 * meta["alpha"] / 2
designs = ["BOIN", "CFO", "BOIN12"]
names = [
    "fig1_phase1_operating_chars",
    "fig2_phase12_winners_curse",
    "fig3_bssi_and_runtime",
    "fig4_real_trials",
]
comparators = ("naive", "design", "fixed", "doseboot")
styles = MappingProxyType(
    {
        "doseboot": ("#0072B2", "-", "o", 2.2, 10, ""),
        "naive": ("#D55E00", "--", "^", 1.6, 6, "///"),
        "design": ("#CC79A7", ":", "D", 1.6, 7, "..."),
        "fixed": ("#E69F00", (0, (4, 2, 1, 2)), "v", 1.5, 5, "\\\\"),
        "single": ("#56B4E9", (0, (5, 2)), "P", 1.6, 5, "++"),
    }
)
slate, grey, red, ink = "#2B5C8F", "#7F8C8D", "#B03A2E", "#4D4D4D"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": ink,
        "axes.linewidth": 0.65,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.alpha": 0.22,
        "grid.linewidth": 0.6,
        "pdf.fonttype": 42,
        "hatch.linewidth": 0.5,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "figure.dpi": 300,
    }
)


def keys(des, e):
    return {
        "cp": ("naive_raw", "clopper_pearson"),
        "naive": ("naive_raw", "utility_wald" if e == util else "wilson"),
        "design": (
            "design_post" if des == "BOIN12" else "design_pava",
            "beta_credible",
        ),
        "fixed": ("fixed_m_boot", "doseboot"),
        "unsmooth": ("unsmoothed_boot", "doseboot"),
        "single": ("single_stage_boot", "doseboot"),
        "doseboot": ("doseboot", "primary_ci"),
    }


def select(df, des, e, k):
    method, ci = keys(des, e)[k]
    return df[
        (df.design == des) & (df.estimand == e) & (df.method == method) & (df.ci == ci)
    ]


def one(df):
    if len(df) != 1:
        raise ValueError(df)
    return df.iloc[0]


def pooled(e, k):
    return one(select(overview, "BOIN12", e, k))


def trial(t, phase, method="doseboot", *, estimand=None):
    s = (
        ("BOIN12_orr0.20_stop18" if t == "Temab-A" else "BOIN12_orr0.15_stop12")
        if phase
        else "BOIN_primary"
    )
    df = real[
        (real.trial == t)
        & (real.scenario == s)
        & (real.method == method)
        & (real.estimand == (estimand or (eff if phase else tox)))
    ].sort_values("case")
    cases = data["analyses"][t][s]["cases"]
    assert set(df.case) == set(cases)
    for row in df.itertuples():
        case = cases[row.case]
        assert case["dose"] == row.dose and case["m"] == row.m
        np.testing.assert_allclose(row.bssi, case["methods"][method]["bssi"])
    if phase and t == "Dalpi+Chid":
        df = df.loc[df.is_observed]
        observed = one(df)
        assert observed["case"] == "z_1" and observed.z == "0 0 1 0"
    return df


def canvas(i, left=0.094, right=0.982, bottom=0.155, top=0.902, w=0.32, h=0.65):
    fig, axs = plt.subplots(2, 2, figsize=(7.2, [5.3, 5.5, 5.2, 5.4][i]))
    fig.subplots_adjust(
        left=left, right=right, bottom=bottom, top=top, wspace=w, hspace=h
    )
    return fig, axs.ravel()


def titles(axs, *labels):
    for a, l, s in zip(axs, "ABCD", labels, strict=True):
        a.set_title(f"{l}   {s}", pad=7)


def legend(fig, handles, labels):
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=len(labels),
        frameon=False,
        columnspacing=1.2,
        handlelength=1.8,
        handletextpad=0.5,
    )


def patch(k):
    c, _, _, _, _, h = styles[k]
    return Patch(facecolor=c, hatch=h, edgecolor="white")


def target(a, y):
    a.axhline(y, ls="--", lw=1, color=ink, zorder=2)


def label(a, x, y, s, offset=3, **kw):
    return a.annotate(
        s,
        (x, y),
        xytext=(0, offset),
        textcoords="offset points",
        ha="center",
        va="bottom" if offset >= 0 else "top",
        **kw,
    )


def bars(a, x, y, width, c, hatch="", z=4):
    a.bar(
        x,
        y,
        width,
        color=c,
        edgecolor="white",
        linewidth=0.4 if hatch else 0,
        hatch=hatch,
        zorder=z,
    )


def operating(axs, phase):
    n = 48 if phase else 36
    desc = (
        ["plateau", "arch", "rising", "flat", "toxic", "corr."]
        if phase
        else ["d1 tox.", "d2 st.", "d3 bal.", "d4 gr.", "d5 low", "gap"]
    )
    cases = scenarios.B if phase else scenarios.A
    x = np.arange(len(cases))
    for i, a in enumerate(axs):
        des, e = ("BOIN12", [eff, util][i]) if phase else (designs[i % 2], tox)
        for j, k in enumerate(comparators):
            d = (
                select(summary[summary.N == n], des, e, k)
                .set_index("scenario")
                .loc[[s.name for s in cases]]
            )
            c, _ls, m, _lw, z, h = styles[k]
            pos = x + (j - 1.5) * 0.216
            if i < 2:
                bars(a, pos, d.bias, 0.205, c, h, z)
            else:
                err = 1.96 * d.coverage_mcse
                assert (d.coverage - err >= 0.90).all() and (
                    d.coverage + err <= 1.00
                ).all()
                a.errorbar(
                    pos,
                    d.coverage,
                    yerr=err,
                    fmt=m,
                    ms=4.4,
                    color=c,
                    capsize=1.5,
                    elinewidth=1.15,
                    zorder=z,
                )
        a.set_xticks(x, [s.name[:2] + "\n" + v for s, v in zip(cases, desc)])
        a.set_xlim(-0.55, 5.55)
        if i < 2:
            target(a, 0)
            a.margins(y=0.12)
            a.set_ylabel("Signed bias → 0")
        else:
            a.axhspan(0.935, 0.965, color=slate, alpha=0.11)
            target(a, nominal)
            a.set(ylim=(0.90, 1.00), ylabel="Coverage → 0.95")


def fig1():
    f, a = canvas(0, top=0.92, h=0.55, w=0.31, bottom=0.188)
    f.text(
        0.5,
        0.082,
        "Coverage of nominal 95% intervals; error bars show ±1.96 MCSE. Shading marks 0.935–0.965.",
        ha="center",
    )
    titles(
        a,
        *[
            f"{d} (N = 36) · {metric}"
            for metric in ("Signed bias → 0", "Coverage → 0.95")
            for d in designs[:2]
        ],
    )
    operating(a, False)
    legend(
        f,
        [
            Line2D([], [], color=c, ls=ls, marker=m, lw=w, ms=5)
            for c, ls, m, w, *_ in (styles[k] for k in comparators)
        ],
        ["Naive (Wilson)", "Design (PAVA/Beta)", "Fixed-m Boot", "DoseBoot"],
    )
    return f


def fig2():
    f, a = canvas(1, top=0.895, bottom=0.17, h=0.72, w=0.34)
    titles(
        a,
        "BOIN12 efficacy (N = 48)\nSigned bias → 0",
        "BOIN12 utility (N = 48)\nSigned bias → 0",
        "Efficacy tail noncoverage → 2.5%",
        "Utility interval width ↓ vs. coverage",
    )
    a[3].title.set_fontsize(9)
    operating(a[:2], True)
    c, d = a[2:]
    for j, col in enumerate(["lower_noncov", "upper_noncov"]):
        y = [100 * pooled(eff, k)[col] for k in comparators]
        x = np.arange(len(y)) + (j - 0.5) * 0.42
        bars(c, x, y, 0.39, [slate, grey][j], ["", "///"][j])
        for u, v in zip(x, y):
            # Keep labels just below the target clear of the dashed line.
            anchor = tail if tail - 1 < v < tail else v
            label(c, u, anchor, f"{v:.1f}")
    c.set_xticks(range(4), ["Wilson", "Post", "Fixed", "DoseBoot"])
    c.set(xlim=(-0.55, 3.55), ylim=(0, 8.5), ylabel="Noncoverage (%)")
    target(c, tail)
    c.text(
        0.5,
        0.96,
        "Left: lower    /    Right: upper",
        transform=c.transAxes,
        ha="center",
        va="top",
    )
    target(d, nominal)
    d.set(
        xticks=[28, 32, 36, 40],
        yticks=[0.92, 0.94, 0.96, 0.98, 1],
        xlim=(25, 44),
        ylim=(0.907, 1.007),
        xlabel="Mean 95% interval width ↓",
        ylabel="Coverage → 0.95",
    )
    for k, name, x, y in [
        ("doseboot", "DoseBoot", 25.6, 0.980),
        ("single", "Single-stage", 33, 0.961),
        ("fixed", "Fixed", 26, 0.919),
        ("naive", "Wald", 34, 0.931),
        ("design", "Post", 34.5, 0.991),
    ]:
        r = pooled(util, k)
        col, _, m, _, z, _ = styles[k]
        # These two estimates are only about three points apart on the page.
        close_pair = k in ("doseboot", "single")
        d.plot(
            r.mean_width,
            r.coverage,
            m,
            color=col,
            ms=2.5 if close_pair else 5,
            mew=0 if close_pair else 1,
            zorder=z,
        )
        txt = f"{name}  {r.mean_width:.1f}"
        if k == "doseboot":
            txt += f" / {r.coverage:.1%}"
        d.annotate(
            txt,
            (r.mean_width, r.coverage),
            xytext=(x, y),
            va="center",
            arrowprops={
                "arrowstyle": "-",
                "color": ink,
                "lw": 0.65,
                "shrinkB": 2.5 if close_pair else 4,
            },
        )
    legend(
        f,
        [patch(k) for k in comparators],
        ["Naive", "Design (Post)", "Fixed-m Boot", "DoseBoot"],
    )
    return f


def fig3():
    f, axes = canvas(2, top=0.92, h=0.71, bottom=0.18)
    a, b, c, d = axes
    titles(
        axes,
        f"BSSI calibration · {len(bssi)} cells → y = x",
        "Mean calibration gap → 0",
        "BOIN12 discrimination · AUROC ↑",
        "Single-thread runtime ↓",
    )
    a.plot([0.2, 0.8], [0.2, 0.8], "--", lw=1, color=ink)
    a.tick_params(pad=5)
    a.set(
        xlim=(0.2, 0.8),
        ylim=(0.2, 0.8),
        xlabel="Mean empirical reselection probability",
        ylabel="Mean bootstrap BSSI",
        xticks=np.arange(0.2, 0.81, 0.1),
    )
    handles = []
    for j, k in enumerate(["single", "doseboot"]):
        col, ls, m, lw, z, h = styles[k]
        a.plot(
            bssi.mean_true_sel_prob_at_dhat,
            bssi[["single_stage_bssi", "mean_bssi"][j]],
            m,
            ms=4.2,
            mew=0.55,
            mec=col,
            mfc="none" if not j else col,
            alpha=0.85,
            zorder=z,
        )
        y = bssi.groupby("design")[["single_stage_gap", "gap"][j]].mean().loc[designs]
        x = np.arange(len(y)) + (j - 0.5) * 0.46
        bars(b, x, y, 0.425, col, h, z)
        for u, v in zip(x, y):
            label(b, u, v, f"{v:+.3f}", 3 if v >= 0 else -3, rotation=90)
        handles.append(Line2D([], [], color=col, marker=m, ls=ls, lw=lw))
    target(b, 0)
    b.set(
        xticks=range(3),
        xticklabels=designs,
        ylim=(-0.32, 0.50),
        ylabel="BSSI − reference",
    )
    ns = []
    for j, (n, g) in enumerate(bssi[bssi.design == "BOIN12"].groupby("N")):
        ns.append(f"N = {n}")
        x = np.arange(len(g)) + (j - 0.5) * 0.42
        y = g.sort_values("scenario").bssi_auc
        bars(c, x, y, 0.39, [slate, grey][j], ["", "///"][j])
        for u, v in zip(x, y):
            label(c, u, max(v, 0.5), f"{v:.2f}", rotation=90)
    c.set(
        xticks=range(6),
        xticklabels=[s.name[:2] for s in scenarios.B],
        ylim=(0, 1.31),
        yticks=np.arange(0, 1.01, 0.25),
        ylabel="AUROC ↑",
        xlim=(-0.55, 5.55),
    )
    target(c, 0.5)
    endpoints = []
    for des, col, ls, m in zip(
        designs, [slate, red, ink], ["-", "--", ":"], ["o", "s", "^"]
    ):
        g = runtime[runtime.design == des].sort_values("B")
        d.plot(g.B, g.median_ms, color=col, ls=ls, marker=m, ms=4, lw=1.5)
        d.fill_between(g.B, g.q1_ms, g.q3_ms, color=col, alpha=0.14)
        endpoints.append((g.median_ms.iloc[-1], des, col))
    d.set(
        xticks=g.B,
        xlim=(150, 2700),
        ylim=(0, max(19, float(runtime.q3_ms.max()) * 1.18)),
        xlabel="Bootstrap replicates (B)",
        ylabel="Median ms/fit ↓",
    )
    # Keep label centers at least 12 points apart at any runtime scale.
    top = d.get_ylim()[1]
    gap = 12 * top / (72 * f.get_figheight() * d.get_position().height)
    floor = gap / 2
    for i, (median, des, col) in enumerate(sorted(endpoints)):
        ceiling = top - (len(endpoints) - i - 0.5) * gap
        y = min(max(median, floor), ceiling)
        d.text(g.B.max() + 70, y, des, va="center", color=col)
        floor = y + gap
    legend(
        f,
        handles
        + [
            Patch(facecolor=slate),
            Patch(facecolor=grey, hatch="///", edgecolor="white"),
        ],
        ["Single-Stage Boot", "DoseBoot", *ns],
    )
    return f


def forest(a, row, k, y):
    pt, ci = {
        "naive": ("raw", "wilson"),
        "cp": ("raw", "clopper_pearson"),
        "design": ("design_estimate", "beta_credible"),
        "single": ("corrected", "primary"),
        "doseboot": ("corrected", "primary"),
    }[k]
    col, ls, m, lw, z, _ = styles[k] if k != "cp" else (ink, "--", "x", 1.5, 5, "")
    bounds = np.array([row[ci + "_lo"], row[ci + "_hi"]]) * 100
    a.plot(bounds, [y, y], ls=ls, color=col, lw=lw, marker="|", zorder=z)
    a.plot(row[pt] * 100, y, m, color=col, ms=5, zorder=z)


def fig4():
    f, axes = canvas(3, left=0.174, w=0.28, h=0.73, top=0.885, bottom=0.208)
    a, b, c, d = axes
    tem, dal = "Temab-A", "Dalpi+Chid"
    src = meta["sources"]
    t = trial(tem, True)
    r = t.iloc[0]
    assert r["case"] == "z_00"
    titles(
        axes,
        f"Temab-A (JCO 2026)\nEscalation ORR at {r.dose} ↑",
        "Temab-A · dose selection\nReplay selection probability",
        "Dalpiciclib + chidamide\nNat Commun 2026 · 95% intervals",
        "Dalpiciclib + chidamide\nReplay selection probability",
    )
    for y, k in enumerate(["doseboot", "single", "design", "naive", "cp"]):
        forest(
            a,
            trial(tem, True, "single_stage_boot").iloc[0] if k == "single" else r,
            k,
            y,
        )
    a.set_yticks(
        range(5),
        [
            "DoseBoot",
            "Single-stage",
            "Design (Post)",
            "Naive (Wilson)",
            "Clopper–Pearson",
        ],
    )
    a.set(
        xticks=range(0, 81, 20),
        xlim=(0, 82),
        ylim=(-0.65, 5.6),
        xlabel="Response rate (%, 95% interval)",
    )
    comp = src[tem]["mcrc_table3"]
    idx = comp["doses"].index(r.dose)
    ref = comp["orr_percent"][idx]
    a.axvline(ref, ymax=0.79, color=red, ls="--", lw=1.6)
    a.text(
        41,
        5.05,
        f"mCRC combined {comp['x_orr'][idx]}/{comp['n'][idx]} ({ref:.1f}%)",
        color=red,
        ha="center",
        va="center",
    )
    spread = t.corrected.max() - t.corrected.min()
    assert set(t.case) == {"z_00", "z_01", "z_10", "z_11"}
    f.text(
        0.5,
        0.086,
        f"A–B use z₀₀ ({len(t)} feasible tables, ORR spread {100 * spread:.2f} pp); "
        "C–D use observed overlap z = (0,0,1,0).",
        ha="center",
    )
    for phase, base in enumerate([4, 0]):
        row = one(trial(dal, phase))
        for i, k in enumerate(["doseboot", "design", "naive"]):
            forest(c, row, k, base + i)
        head = (
            f"C · ORR ↑ ({int(row.x)}/{int(row.m)})"
            if phase
            else f"A · DLT ↓ ({int(row.y)}/{int(row.m)})"
        )
        c.text(3, base + 3, head, va="center", weight="bold")
    c.set_yticks(
        [0, 1, 2, 4, 5, 6], ["DoseBoot", "Post", "Wilson", "DoseBoot", "PAVA/Beta", "Wilson"]
    )
    c.set(
        xticks=range(0, 81, 20),
        xlim=(0, 82),
        ylim=(-0.6, 7.65),
        xlabel="Event rate (%)",
    )
    for ax, name in [(b, tem), (d, dal)]:
        doses = src[name]["doses"]
        ticks = (
            [v.split()[0] for v in doses]
            if ax == b
            else ["None"] + [v.split()[1] for v in doses]
        )
        for j in range(2):
            g = trial(name, j)
            cols = [f"p{i}" for i in range(int(ax == b), len(doses) + 1)]
            y = g.iloc[0][cols].astype(float) * 100
            x = np.arange(len(y)) + (j - 0.5) * 0.43
            bars(ax, x, y, 0.40, [slate, grey][j], ["", "///"][j])
            for u, v in zip(x, y, strict=True):
                if v >= 20 and (ax == b or not j or v == y["p3"]):
                    label(ax, u, v, f"{v:.1f}", rotation=90)
        ax.set(
            yticks=range(0, 81, 20),
            xticks=range(len(ticks)),
            xticklabels=ticks,
            ylim=(0, 88),
            ylabel="Selection (%)",
            xlabel="Dose (mg/kg)" if ax == b else "Dose group",
        )
    d.text(0.03, 0.94, "Low BSSI at C", transform=d.transAxes, va="top", color=red)
    legend(
        f,
        [Patch(facecolor=slate), Patch(facecolor=grey, edgecolor="white", hatch="///")],
        ["Phase I BOIN", "Phase I/II BOIN12"],
    )
    return f


def audit(f):
    """Check text rectangles against each other, panel edges and rendered data ink."""
    f.canvas.draw()
    ren = f.canvas.get_renderer()
    boxes = []
    errors = []
    ticks = {
        t
        for a in f.axes
        for axis in [a.xaxis, a.yaxis]
        for tick in axis.get_major_ticks()
        for t in (tick.label1, tick.label2)
    }
    drawn = {
        t
        for a in f.axes
        for axis in (a.xaxis, a.yaxis)
        for tick in axis.get_major_ticks()
        if min(axis.get_view_interval()) - 1e-9
        <= tick.get_loc()
        <= max(axis.get_view_interval()) + 1e-9
        for t in (tick.label1, tick.label2)
    }
    for t in f.findobj(Text):
        if t in ticks and t not in drawn:
            continue
        if not t.get_visible() or not t.get_text():
            continue
        box = (
            Text.get_window_extent(t, ren)
            if isinstance(t, Annotation)
            else t.get_window_extent(ren)
        ).padded(0.5)
        boxes.append((t.get_text(), box))
        if not all(f.bbox.contains(*p) for p in box.get_points()):
            errors.append([t.get_text(), "canvas"])
    for (s, x), (t, y) in combinations(boxes, 2):
        if x.overlaps(y):
            errors.append([s, t])
    w, h = f.canvas.get_width_height()
    layer = RendererAgg(w, h, f.dpi)
    for a in f.axes:
        for obj in [*a.lines, *a.collections, *a.patches, *a.spines.values()]:
            if obj.get_visible():
                obj.draw(layer)
        for t in a.texts:
            if getattr(t, "arrow_patch", None):
                t.arrow_patch.draw(layer)
        for s, x in boxes:
            if x.overlaps(a.bbox) and not all(
                a.bbox.contains(*p) for p in x.get_points()
            ):
                errors.append([s, "panel edge"])
    for leg in f.legends:
        for handle in leg.legend_handles:
            handle.draw(layer)
    ink_mask = np.asarray(layer.buffer_rgba())[::-1, :, 3]
    for s, x in boxes:
        if ink_mask[
            max(0, int(x.y0)) : int(np.ceil(x.y1)),
            max(0, int(x.x0)) : int(np.ceil(x.x1)),
        ].any():
            errors.append([s, "data or spine"])
    for leg in f.legends:
        rect = leg.get_window_extent(ren)
        if not all(f.bbox.contains(*p) for p in rect.get_points()):
            errors.append(["legend", "canvas"])
        if any(rect.overlaps(a.bbox) for a in f.axes):
            errors.append(["legend", "panel"])
        for s, x in boxes:
            if s not in [t.get_text() for t in leg.texts] and rect.overlaps(x):
                errors.append([s, "legend"])
    return {
        "dpi": f.dpi,
        "panels": len(f.axes),
        "legends": len(f.legends),
        "checks": [
            "text pairs",
            "canvas bounds",
            "panel borders",
            "legend bounds",
            "text against rendered data, spines and handles",
        ],
        "text_boxes": len(boxes),
        "pairs": len(boxes) * (len(boxes) - 1) // 2,
        "collisions": len(errors),
        "overlaps": errors,
    }


def export():
    reports = {}
    for name, make in zip(names, [fig1, fig2, fig3, fig4]):
        f = make()
        report = reports[name] = audit(f)
        print(name, report)
        (F / "bbox_audit.json").write_text(
            json.dumps(reports, indent=2), encoding="utf8"
        )
        if report["collisions"]:
            raise ValueError(report)
        pdf, png, gray = [F / (name + ext) for ext in (".pdf", ".png", "_gray.png")]
        f.savefig(pdf)
        f.savefig(png, dpi=300)
        plt.close(f)
        # Relative luminance in linear sRGB, then restore the display transfer function.
        rgb = np.asarray(Image.open(png).convert("RGB"), dtype=np.float32) / 255
        linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        y = linear @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        lum = np.where(y <= 0.0031308, 12.92 * y, 1.055 * y ** (1 / 2.4) - 0.055)
        Image.fromarray(np.rint(255 * lum).astype("uint8")).save(gray, dpi=(300, 300))
        for path in (pdf, png, gray):
            shutil.copyfile(path, M / "figures" / path.name)


down = r"$\downarrow$"
up = r"$\uparrow$"
zero = r"$\to 0$"
cov = rf"Cov. (\%) $\to {100 * nominal:g}$"
ci_label = rf"{100 * nominal:g}\% CI"


def line(*cells):
    return " & ".join(map(str, cells)) + r" \\"


def table(name, title, fmt, header, rows, note):
    body = "\n".join(rows)
    size = r"\scriptsize" if name == "tabS4_full_cells" else r"\footnotesize"
    tabcolsep = {
        "tab3_real_trials": 1.5,
        "tabS4_full_cells": 1.6,
        "tabS5_boin12_tox_util": 1.8,
    }.get(name, 2)
    text = rf"""\begin{{table}}[htbp]
\centering
\caption{{{title}}}
\label{{tab:{name.split("_")[0][3:]}}}
{size}
\setlength{{\tabcolsep}}{{{tabcolsep}pt}}
\renewcommand{{\arraystretch}}{{1.10}}
\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}{fmt}@{{}}}}
\toprule
{header}
\midrule
{body}
\bottomrule
\end{{tabular*}}
\par\smallskip
\parbox{{\linewidth}}{{\raggedright {note}}}
\end{{table}}
"""
    (T / (name + ".tex")).write_text(text, encoding="utf8")


def fnum(v):
    return f"{v:.3f}" if abs(v) >= 0.0005 else "0.000"


def pct(v):
    return f"{100 * v:.1f}"


def summaries(phase):
    blocks = (
        [("BOIN12", e) for e in (tox, eff, util)]
        if phase
        else [(d, tox) for d in designs[:2]]
    )
    rows = []
    max_se = 0
    for des, e in blocks:
        if rows:
            rows.append(r"\addlinespace")
        group = (
            {
                tox: r"Toxicity $p_{\rm tox}$",
                eff: r"Efficacy $q_{\rm eff}$",
                util: "Utility $U$",
            }[e]
            if phase
            else des
        )
        for k in keys(des, e):
            if e == util and k == "cp":
                continue
            method = {
                "cp": "Naive (Clopper--Pearson)",
                "naive": "Naive (Wald)" if e == util else "Naive (Wilson)",
                "design": "Design (Post)" if phase else "Design (PAVA/Beta)",
                "fixed": "Fixed-$m$ Boot",
                "unsmooth": "Unsmoothed Boot",
                "single": "Single-Stage Boot",
                "doseboot": "DoseBoot",
            }[k]
            row = one(select(overview, des, e, k))
            cells = select(summary, des, e, k)
            np.testing.assert_allclose(cells.coverage.mean(), row.coverage)
            max_se = max(max_se, cells.coverage_mcse.max())
            stability = "--"
            if k == "single":
                stability = fnum(bssi[bssi.design == des].single_stage_bssi.mean())
            elif k == "doseboot":
                stability = fnum(row.mean_bssi)
            rows.append(
                line(
                    group,
                    method,
                    fnum(row.bias),
                    fnum(row.rmse),
                    pct(row.coverage),
                    pct(row.lower_noncov),
                    pct(row.upper_noncov),
                    fnum(row.mean_width),
                    stability,
                )
            )
            group = ""
    g = bssi[bssi.design.isin([d for d, e in blocks])]
    ns = ", ".join(str(v) for v in sorted(g.N.unique()))
    ids = sorted(set(g.scenario.str[:2]))
    title = (
        "Post-selection toxicity, efficacy, and utility inference under BOIN12"
        if phase
        else "Post-selection toxicity inference under BOIN and CFO"
    ) + rf" across {ids[0]}--{ids[-1]} ($N\in\{{{ns}\}}$, {g.n_outer.sum():,} trials)."
    note = "Rows give equally weighted averages across simulation cells"
    note += (
        r" ($\phi_T = 0.35, \phi_E = 0.25$). "
        r"Design (Post) uses a $\mathrm{Beta}(1, 1)$ prior for each binary probability and for standardized utility; given $m$ patients and event or quasi-event count $r$, the corresponding posterior or working posterior is $\mathrm{Beta}(1 + r, 1 + m - r)$. "
        r"Bias, RMSE, and width use the 0--1 scale for rates and 0--100 for utility. "
        r"Abbreviations follow Table~\ref{tab:1}. "
        if phase
        else ". Design (PAVA/Beta) pairs a weighted isotonic point estimate with an equal-tailed marginal Beta credible interval using Beta(0.05, 0.05) for BOIN and Beta(0.30, 0.70) for CFO. "
        "Lower and upper denote percentages of trials where the true value fell below the lower limit or above the upper limit. "
        "BSSI is the mean bootstrap selection stability index on 0--1; dashes indicate values not reported. "
    )
    note += rf"Maximum cell coverage MCSE was {100 * max_se:.2f} percentage points."
    head = line(
        "Estimand" if phase else "Design",
        "Method",
        "Bias " + zero,
        "RMSE " + down,
        cov,
        *[
            rf"\shortstack{{{s}\\$\to {tail:g}$}}" if phase else rf"{s} $\to {tail:g}$"
            for s in ("Lower", "Upper")
        ],
        "Width " + down,
        "BSSI",
    )
    table(
        "tab2_phase12_summary" if phase else "tab1_phase1_summary",
        title,
        "llrrrrrrr",
        head,
        rows,
        note,
    )


def span(values, scale=100):
    return "--".join(
        dict.fromkeys([f"{scale * v:.2f}" for v in [values.min(), values.max()]])
    )


def interval(g, prefix, scale):
    lo = span(g[f"{prefix}_lo"], scale)
    hi = span(g[f"{prefix}_hi"], scale)
    if "--" in lo or "--" in hi:
        return rf"{{\renewcommand{{\arraystretch}}{{0.95}}\begin{{tabular}}[c]{{@{{}}r@{{}}}}[{lo},\\{hi}]\end{{tabular}}}}"
    return f"[{lo}, {hi}]"


def clinical():
    rows = []
    max_mcse = 0.0
    for t in ["Temab-A", "Dalpi+Chid"]:
        title = (
            r"Dalpiciclib + chidamide (observed overlap $\mathbf{z}=(0,0,1,0)^\top$)"
            if t == "Dalpi+Chid"
            else f"{t} ({len(trial(t, True))} feasible joint tables)"
        )
        if t == "Dalpi+Chid":
            rows.append(r"\addlinespace[4pt]")
        rows.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
        for e, design in [
            (tox, "BOIN toxicity" if t == "Temab-A" else "BOIN DLT"),
            (eff, "BOIN12 ORR"),
            (util, "BOIN12 Utility"),
        ]:
            if t == "Temab-A" and e != tox:
                rows.append(r"\addlinespace[2pt]")
            phase = e != tox
            g = trial(t, phase, estimand=e)
            s = trial(t, phase, "single_stage_boot", estimand=e)
            max_mcse = max(max_mcse, g.bssi_cluster_mcse.max())
            row = g.iloc[0]
            dose = row.dose.split(" (")[0]
            scale = 1 if e == util else 100
            naive = "utility_wald" if e == util else "wilson"

            rows.append(
                line(
                    design,
                    dose,
                    span(g.raw, scale),
                    span(g.design_estimate, scale),
                    span(g.corrected, scale),
                    interval(g, naive, scale),
                    interval(g, "primary", scale),
                    span(s.bssi),
                    span(g.bssi),
                )
            )
    table(
        "tab3_real_trials",
        "Selected doses, outcome estimates, and selection stability in two phase I trials.",
        "llrrrrrrr",
        line(
            "Replay",
            "Dose",
            "Observed",
            "Design",
            "Adjusted",
            rf"\shortstack{{Naive\\{ci_label}}}",
            rf"\shortstack{{DoseBoot\\{ci_label}}}",
            r"\shortstack{Single-stage\\BSSI}",
            r"\shortstack{DoseBoot\\BSSI}",
        ),
        rows,
        "Rates and BSSI are percentages; utility uses 0--100. "
        "For Temab-A, BOIN toxicity counts the DLT-like acute kidney injury observed during backfill as a toxicity event. "
        "Design denotes the isotonic toxicity estimate under BOIN and the marginal posterior mean under BOIN12; Naive intervals use Wilson limits for binary rates and Wald limits for utility. "
        "For Temab-A, ranges span the minimum and maximum estimate or limit across the four feasible joint tables. "
        f"Maximum cluster-adjusted BSSI MCSE across displayed primary analyses was {100 * max_mcse:.2f} percentage points.",
    )


def truths():
    rows = []
    for s in scenarios.A + scenarios.B:

        def vector(a):
            return ", ".join(f"{x:.2f}" for x in a) or "--"

        rows.append(
            line(
                s.name[:2],
                vector(s.p),
                vector(s.q),
                f"{s.rho:g}" if s.q else "--",
                vector([s.truth(i)["utility"] for i in range(len(s.p))])
                if s.q
                else "--",
                s.optimal,
            )
        )
    table(
        "tabS1_scenarios",
        "True dose profiles and target doses in the simulation study.",
        "lllllr",
        line(
            "Cell",
            r"Toxicity $p_{\rm tox}$",
            r"Efficacy $q_{\rm eff}$",
            r"$\rho_{TE}$",
            "Utility $U$",
            "Target",
        ),
        rows,
        r"Phase I target minimizes $|p_k - 0.30|$; BOIN12 target maximizes expected utility $U_k$ among admissible doses ($p_k \le 0.35$, $q_k \ge 0.25$). $\rho_{TE}$ is the latent Gaussian copula correlation.",
    )


def sensitivity():
    rows = []
    for r in sens.sort_values(
        ["sweep", "design", "scenario", "estimand", "kappa", "rho"]
    ).itertuples():
        if r.sweep == "kappa":
            sweep = rf"$\kappa={r.kappa:g}$"
        elif r.sweep == "rho":
            rho = f"{r.rho:+g}" if r.rho else "0"
            sweep = rf"$\rho_{{TE}}={rho}$"
        else:
            raise ValueError(r.sweep)
        rows.append(
            line(
                r.design,
                r.N,
                r.scenario[:2],
                {tox: "Toxicity", eff: "Efficacy", util: "Utility"}[r.estimand],
                sweep,
                fnum(r.bias),
                pct(r.coverage),
                fnum(r.mean_width),
                fnum(r.mean_bssi),
            )
        )
    table(
        "tabS2_sensitivity",
        "Sensitivity of DoseBoot to smoothing strength and latent toxicity--efficacy correlation at $N = 36$.",
        "lrlllrrrr",
        line(
            "Design",
            "$N$",
            "Scenario",
            "Endpoint",
            "Setting",
            "Bias " + zero,
            cov,
            "Width " + down,
            "BSSI",
        ),
        rows,
        r"Each setting evaluated 1,000 trials ($B = 1{,}000$, $G = 50$) under common random streams across $\kappa$ with non-varied parameters held at defaults ($\kappa = 0.5$, $\rho_{TE} = 0$). Bias and width use 0--1 for rates and 0--100 for utility; $\rho_{TE}$ is the latent Gaussian copula correlation.",
    )


def runtime_table():
    rows = []
    for r in runtime.itertuples():
        assert r.OMP_NUM_THREADS == r.NUMBA_NUM_THREADS == 1
        rows.append(
            line(
                r.design,
                r.B,
                r.n_fits,
                r.NUMBA_NUM_THREADS,
                *[f"{v:.2f}" for v in (r.median_ms, r.q1_ms, r.q3_ms, r.iqr_ms)],
            )
        )
    table(
        "tabS3_runtime",
        "Single-thread DoseBoot runtime by design and replicate count (milliseconds per fit).",
        "lrrrrrrr",
        line(
            "Design",
            "$B$",
            "Fits",
            "Threads",
            "Median " + down,
            "Q1",
            "Q3",
            "IQR",
        ),
        rows,
        r"Each setting measured 30 warm-run fits on one processor thread via the compiled Numba backend with precomputed CFO decision tables ($B$ replicates per fit). Quartiles (Q1, Q3) and IQR $= \text{Q3} - \text{Q1}$ were computed before rounding.",
    )


def full_cells():
    rows = []
    for des in designs:
        e = eff if des == "BOIN12" else tox
        for r in bssi[bssi.design == des].sort_values(["N", "scenario"]).itertuples():
            subset = summary[(summary.scenario == r.scenario) & (summary.N == r.N)]
            vals = []
            for k in ["naive", "design", "doseboot"]:
                v = one(select(subset, des, e, k))
                vals.extend([fnum(v.bias), pct(v.coverage), fnum(v.mean_width)])
            rows.append(
                line(
                    des, r.N, r.scenario[:2], *vals, fnum(r.mean_bssi), fnum(r.bssi_auc)
                )
            )
    head = (
        line(
            "",
            "",
            "",
            *[
                rf"\multicolumn{{3}}{{c}}{{{v}}}"
                for v in ["Naive (Wilson)", "Design", "DoseBoot"]
            ],
            r"\multicolumn{2}{c}{Stability}",
        )
        + "\n"
        + r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}\cmidrule(lr){13-14}"
        + "\n"
        + line(
            "Design",
            "$N$",
            "Cell",
            *(["Bias " + zero, cov.replace(r" (\%)", ""), "Width " + down] * 3),
            "BSSI",
            "AUROC " + up,
        )
    )
    table(
        "tabS4_full_cells",
        r"Bias, coverage (\%) and interval width by simulation cell.",
        "lrl" + "r" * 11,
        head,
        rows,
        r"Entries show toxicity for BOIN and CFO (Design = PAVA point estimate with marginal Beta credible interval) and efficacy for BOIN12 (Design = marginal posterior summary). Target definitions follow Table~\ref{tab:S1}. AUROC measures how well BSSI distinguishes target-dose selections.",
    )


def boin12_tox_util_cells():
    rows = []
    for e, label in [(tox, r"Toxicity $p_{\rm tox}$"), (util, "Utility $U$")]:
        if rows:
            rows.append(r"\addlinespace")
        naive = select(summary, "BOIN12", e, "naive")
        cells = select(summary, "BOIN12", e, "doseboot").sort_values(["N", "scenario"])
        for v in cells.itertuples():
            comparator = one(naive[(naive.N == v.N) & (naive.scenario == v.scenario)])
            rows.append(
                line(
                    label,
                    v.N,
                    v.scenario[:2],
                    fnum(comparator.bias),
                    fnum(v.bias),
                    fnum(v.rmse),
                    pct(v.coverage),
                    pct(v.lower_noncov),
                    pct(v.upper_noncov),
                    fnum(v.mean_width),
                    f"{100 * v.coverage_mcse:.2f}",
                )
            )
            label = ""
    table(
        "tabS5_boin12_tox_util",
        r"Scenario-specific BOIN12 toxicity and utility performance across E1--E6 ($N \in \{36, 48\}$, 2,000 trials per cell).",
        "llrrrrrrrrr",
        line(
            "Endpoint",
            "$N$",
            "Cell",
            rf"\shortstack{{Naive\\Bias {zero}}}",
            rf"\shortstack{{DoseBoot\\Bias {zero}}}",
            "RMSE " + down,
            rf"\shortstack{{Cov. (\%)\\$\to {100 * nominal:g}$}}",
            rf"\shortstack{{Lower\\$\to {tail:g}$}}",
            rf"\shortstack{{Upper\\$\to {tail:g}$}}",
            "Width " + down,
            "MCSE",
        ),
        rows,
        r"Naive comparator uses unadjusted sample proportions for toxicity and sample utility means for utility. Bias, RMSE, and width use 0--1 for toxicity and 0--100 for utility. Lower, Upper, and coverage MCSE are in percentage points.",
    )


if __name__ == "__main__":
    for path in [F, M / "figures", T]:
        path.mkdir(exist_ok=True, parents=True)
    summaries(False)
    summaries(True)
    clinical()
    truths()
    sensitivity()
    runtime_table()
    full_cells()
    boin12_tox_util_cells()
    for obsolete in ("tabS2_sensitivity_runtime.tex", "tabS3_full_cells.tex"):
        (T / obsolete).unlink(missing_ok=True)
    export()
