import json
import os
import subprocess
import sys
from pathlib import Path

import bootpsi
import doseboot

ROOT = Path(__file__).resolve().parents[1]


def test_public_api():
    assert doseboot.__version__ == bootpsi.__version__ == "0.1.0"
    assert doseboot.doseboot_phase1 is bootpsi.doseboot_phase1
    assert doseboot.doseboot_phase12 is bootpsi.doseboot_phase12
    for name in doseboot.__all__:
        assert getattr(doseboot, name) is getattr(bootpsi, name)


def run_cli(*args):
    process = subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        check=False,
        text=True,
        timeout=90,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    return process.stdout


def test_verify():
    output = run_cli("-m", "doseboot", "--verify")
    assert "Backend:" in output
    assert "Verified BOIN, CFO, BOIN12" in output


def test_quick(tmp_path):
    run_cli("experiments/run_full_ademp.py", "--quick", "--out-dir", tmp_path)
    folder = tmp_path / "quick"
    for table in ("summary", "bssi", "paired", "overview"):
        assert (folder / f"{table}.csv").stat().st_size > 0
    data = json.loads((folder / "quick.json").read_text())
    assert (data["R"], data["B"], data["seed"]) == (10, 100, 20261226)
    assert [
        (r["design"], r["scenario"], r["N"], r["true_dose"]) for r in data["bssi"]
    ] == [
        ("BOIN", "S3_d3_balanced", 36, 3),
        ("CFO", "S3_d3_balanced", 36, 3),
        ("BOIN12", "E1_plateau_d3", 36, 3),
    ]
