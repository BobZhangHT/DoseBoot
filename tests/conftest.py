import os
import shutil
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import pytest

scratch = Path(os.environ.get("BOOTPSI_SCRATCH", Path(__file__).parent / "fixtures"))
exe = shutil.which("Rscript")


@pytest.fixture(scope="session")
def r(request):
    if not exe:
        pytest.skip("Rscript unavailable")
    import tempfile

    directory = tempfile.TemporaryDirectory()
    request.addfinalizer(directory.cleanup)
    tmp = Path(directory.name)

    def run(code, data=None, package=None):
        if data is not None:
            np.savetxt(tmp / "input", data, fmt="%.17g")
        script = f""".libPaths(c('{scratch.as_posix()}/r_lib',.libPaths()))
options(digits=17)
emit=function(x)write.table(x,'output',row.names=FALSE,col.names=FALSE,quote=FALSE,na='-1')
"""
        if package == "BOIN":
            script += 'if(!requireNamespace("BOIN",quietly=TRUE))quit(status=42)\nlibrary(BOIN)\nstopifnot(packageVersion("BOIN")=="2.7.2")\n'
        elif package:
            names = (
                ["CFO.next", "CFO.selectmtd", "CFO.simu"]
                if package == "CFO"
                else ["boin12_logic", "boin12_rds"]
            )
            for name in names:
                path = scratch / "cran_src" / package / "R" / (name + ".R")
                if not os.path.isfile(path):
                    archive = (
                        scratch
                        / "cran_src"
                        / (
                            "CFO_2.2.0.tar.gz"
                            if package == "CFO"
                            else "escalation_0.2.3.tar.gz"
                        )
                    )
                    if archive.exists():
                        path = tmp / (name + ".R")
                        with tarfile.open(archive) as ar:
                            path.write_bytes(
                                ar.extractfile(f"{package}/R/{name}.R").read()
                            )
                    else:
                        path = (
                            scratch
                            / "refs"
                            / ("cran_CFO" if package == "CFO" else "escalation")
                            / (name + ".R")
                        )
                if not os.path.isfile(path):
                    pytest.skip(f"{name}.R missing")
                script += f"source('{path.as_posix()}')\n"
        (tmp / "ref.R").write_text(script + code)
        p = subprocess.run(
            [exe, "--vanilla", "ref.R"],
            cwd=tmp,
            capture_output=True,
            check=False,
            env={**os.environ, "LC_ALL": "C"},
        )
        if p.returncode == 42:
            pytest.skip("BOIN missing")
        assert p.returncode == 0, p.stderr.decode(errors="replace")
        return np.loadtxt(tmp / "output", ndmin=2)

    return run


def datasets(num):
    gen = np.random.default_rng(91)
    n = gen.integers(0, 7, (num, 5)) * 3
    y = gen.binomial(n, gen.random(n.shape) * 0.6)
    n[:5] = 3
    y[:5] = [[0] * 5, [1] * 5, [3] * 5, [0, 3, 0, 0, 0], [0, 1, 0, 1, 2]]
    return np.c_[gen.choice([0.2, 0.3], num), n, y]
