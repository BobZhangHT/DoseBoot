"""Run a deterministic numerical check of all three designs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np

import doseboot as db


def _check_values(result, reference=None):
    if reference is not None and result.keys() != reference.keys():
        raise AssertionError("Backend result fields differ")
    for key, value in result.items():
        if key == "backend_used":
            continue
        expected = None if reference is None else reference[key]
        if isinstance(value, dict):
            _check_values(value, expected)
        elif not np.isfinite(value).all():
            raise AssertionError(f"Nonfinite value in {key}")
        elif reference is not None:
            np.testing.assert_array_equal(value, expected, err_msg=key)


def verify():
    n, y = [3, 6, 6, 3], [0, 1, 2, 2]
    fits = {
        "BOIN": partial(db.doseboot_phase1, n, y, "BOIN", db.BOINConfig(0.30, 6)),
        "CFO": partial(
            db.doseboot_phase1,
            n,
            y,
            "CFO",
            db.CFOConfig(0.30, 6),
            cfo_table=db.CFOTable(0.30, 18, 3),
        ),
        "BOIN12": partial(
            db.doseboot_phase12,
            n,
            y,
            [1, 2, 4, 1],
            [0, 0, 1, 1],
            db.BOIN12Config(0.35, 0.25, 6),
        ),
    }
    options = {"B": 200, "n_stage1": 20, "seed": 42}
    # Run the reference fits while the backend probes local compilers.
    with ThreadPoolExecutor(max_workers=1) as pool:
        probe = pool.submit(db.get_backend_info)
        references = {
            name: fit(backend="python", **options) for name, fit in fits.items()
        }
        info = probe.result()
    print("Backend:", info["backend"])
    for design, fit in fits.items():
        result = references[design]
        _check_values(result)
        if not 0 <= result.bssi <= 1:
            raise AssertionError(f"{design}: invalid BSSI")
        endpoints = ("p_tox", "q_eff", "utility") if design == "BOIN12" else ("p_tox",)
        for endpoint in endpoints:
            summary = result[endpoint] if design == "BOIN12" else result
            limit = 100 if endpoint == "utility" else 1
            for name, (lo, hi) in summary.ci.items():
                if not 0 <= lo <= hi <= limit:
                    raise AssertionError(f"{design}: invalid {endpoint} {name}")
        if info["c_available"]:
            native = fit(backend="c", **options)
            if native.backend_used != "c" or result.backend_used != "python":
                raise AssertionError(f"{design}: unexpected backend")
            _check_values(native, result)
    parity = "exact C/Python parity" if info["c_available"] else "Python only"
    print(f"Verified BOIN, CFO, BOIN12 (B=200, G=20, seed=42): {parity}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Check numerical results")
    if parser.parse_args().verify:
        verify()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
