# DoseBoot

Adaptive bootstrap post-selection inference for model-assisted (BOIN, BOIN12) and model-free (CFO) phase I and phase I/II dose-finding trials.

## Overview

Model-assisted and model-free dose-finding designs use accumulating toxicity and efficacy counts to guide cohort allocation, safety or futility elimination, and final dose recommendation. Standard fixed-sample estimates treat the selected dose and its sample size as predetermined, which introduces post-selection bias and asymmetric confidence interval tail errors.

DoseBoot runs three steps using only terminal counts and the locked design rules. First, it generates an ensemble of smoothed nonparametric dose-response curves that preserve toxicity monotonicity and apply DerSimonian-Laird empirical-Bayes shrinkage to sparse phase I/II efficacy counts. Second, it replays cohort allocation, stopping, and dose selection across the curve ensemble under exact BOIN, CFO, or BOIN12 rules. Third, it computes bias-corrected point estimates, one span-floored adaptive Wilson score confidence interval shared across toxicity, efficacy, and utility, and a bootstrap selection stability index (BSSI).

Core trajectory-replay routines are written in C11 with automatic fallback to compiled Numba or pure Python, verified for exact parity against public reference packages (`BOIN` v2.7.2, `CFO` v2.2.0, `simFastBOIN` v2.3.0, and Table 3 of Lin et al., 2020).

```text
DoseBoot/
├── src/
│   ├── doseboot/          # Public package namespace and --verify CLI
│   └── bootpsi/           # BOIN, CFO, BOIN12 rules, DoseBoot engine, and C11 kernel
├── experiments/
│   ├── scenarios.py       # Phase I (S1-S6) and Phase I/II (E1-E6) truth curves
│   ├── run_pilot_ademp.py # Matched trial runner and performance summaries
│   ├── run_full_ademp.py  # Full ADEMP simulations, sensitivity sweeps, and timing
│   ├── run_real_trials.py # Reanalyses of NCT05029882 and NCT05586841
│   └── build_paper_assets.py # Generates figures and LaTeX tables from saved results
├── tests/                 # Parity, backend, API, and numerical tests (with offline fixtures)
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## Quick start

Install in editable mode with Python 3.10 or newer and run the built-in self-check:

```bash
pip install -e .
python -m doseboot --verify
```

Analyze terminal counts from a BOIN12 trial with fewer than 20 lines of Python:

```python
import doseboot as db

config = db.BOIN12Config(target_t=0.35, target_e=0.25, ncohort=12, cohortsize=3)
fit = db.doseboot_phase12(
    n_pts=[3, 6, 15, 9, 3],
    n_tox=[0, 1, 2, 3, 2],
    n_resp=[0, 2, 8, 4, 1],
    n_tox_resp=[0, 0, 1, 1, 1],
    config=config,
    B=2000,
    n_stage1=100,
    seed=123,
)

print(f"Selected dose: d{fit.selected}, BSSI: {fit.bssi:.3f}")
print(f"Toxicity: raw={fit.p_tox.raw:.3f}, adj={fit.p_tox.bc_raw:.3f}, 95% CI={fit.p_tox.primary_ci}")
print(f"Efficacy: raw={fit.q_eff.raw:.3f}, adj={fit.q_eff.bc_raw:.3f}, 95% CI={fit.q_eff.primary_ci}")
print(f"Utility:  raw={fit.utility.raw:.2f}, adj={fit.utility.bc_raw:.2f}, 95% CI={fit.utility.primary_ci}")
```

For phase I BOIN or CFO trials, call `db.doseboot_phase1(n_pts, n_tox, design="BOIN", config=db.BOINConfig(0.30, 12))` or pass `design="CFO"` with `db.CFOConfig(0.30, 12)`.

## Reproducing the paper results

Install the plotting and test dependencies first:

```bash
pip install -r requirements.txt
pytest -q
```

Run a fast end-to-end smoke test (completes in under 15 seconds):

```bash
python experiments/run_full_ademp.py --quick --out-dir results
```

Reproduce the full ADEMP simulation study (36 factorial cells, 2,000 trials per cell), sensitivity sweeps, single-thread runtime benchmarks, two clinical trial reanalyses, and all figures and LaTeX tables:

```bash
python experiments/run_full_ademp.py --mode all --workers 8 --seed 20261226 --B 1000 --out-dir results
python experiments/run_real_trials.py
python experiments/build_paper_assets.py
```

Generated simulation outputs are written under `results/` and LaTeX tables under `manuscript/tables/` (both ignored by git).

## Contact, citation, and license

Authors: Hengtao Zhang (Guangdong Ocean University), Yuanke Qu (Guangdong Ocean University), and Xiaoya Xu (Shenzhen Polytechnic University, corresponding author: xuxiaoya@szpu.edu.cn). For code questions or bug reports, open an issue on GitHub at https://github.com/BobZhangHT/DoseBoot.

```bibtex
@article{zhang2026doseboot,
  author  = {Zhang, Hengtao and Qu, Yuanke and Xu, Xiaoya},
  title   = {DoseBoot: Adaptive bootstrap inference after dose selection in model-assisted clinical trials},
  journal = {Contemporary Clinical Trials},
  year    = {2026},
  note    = {Submitted manuscript; code available at https://github.com/BobZhangHT/DoseBoot}
}
```

This repository is released under the MIT License; see `LICENSE` for details.
