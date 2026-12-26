"""Lazy process-local native library selection."""

import ctypes as ct
import os
import shutil
import subprocess
import tempfile
from functools import cache
from pathlib import Path
from threading import RLock

SOURCE = Path(__file__).with_name("_bootpsi_c.c")
_lock = RLock()


def check_c_syntax_and_object():
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [
                "clang",
                "-std=c11",
                "-O3",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-c",
                str(SOURCE),
                "-o",
                str(Path(tmp) / "check.o"),
            ],
            check=True,
        )
    return True


@cache
def _native():
    errors = []
    tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    for name in ("gcc", "clang", "cc", "cl"):
        compiler = shutil.which(name)
        if not compiler:
            errors.append(name + " unavailable")
            continue
        dest = Path(tmp.name) / (name + (".dll" if os.name == "nt" else ".so"))
        opts = [
            "-std=c11",
            "-O3",
            "-ffp-contract=off",
            "-shared",
            "-fPIC",
            str(SOURCE),
            "-lm",
            "-o",
            str(dest),
        ]
        if os.name == "nt":
            opts.remove("-fPIC")
        if name == "cl":
            opts = [
                "/std:c11",
                "/LD",
                "/O2",
                "/fp:strict",
                str(SOURCE),
                "/Fe:" + str(dest),
            ]
        try:
            proc = subprocess.run(
                [compiler, *opts],
                cwd=tmp.name,
                capture_output=True,
                timeout=60,
                check=False,
            )
            if proc.returncode:
                errors.append(
                    name
                    + f" exit {proc.returncode}: "
                    + (proc.stderr or proc.stdout).decode(errors="replace")[-600:]
                )
                continue
            lib = ct.CDLL(str(dest))
            lib.bootpsi_betainc.argtypes = [ct.c_double] * 3
            lib.bootpsi_betainc.restype = ct.c_double
            lib.bootpsi_next12.argtypes = [ct.c_int] + [ct.c_void_p] * 9
            lib.bootpsi_next12.restype = ct.c_int
            for key in (
                "boin_simulate_batch",
                "cfo_simulate_batch",
                "boin12_simulate_batch",
                "bootstrap_phase1",
                "bootstrap_phase12",
            ):
                fn = getattr(lib, "bootpsi_" + key)
                fn.argtypes = [ct.c_void_p] * 13
                fn.restype = ct.c_int
            return lib, None, tmp
        except (OSError, AttributeError, subprocess.TimeoutExpired) as exc:
            errors.append(f"{name}: {exc}")
    tmp.cleanup()
    return None, " | ".join(errors), None


def native():
    with _lock:
        return _native()[:2]


def resolve(backend):
    if backend in ("auto", "c"):
        lib, why = native()
        if lib is not None:
            return "c"
        if backend == "c":
            raise RuntimeError("BootPSI C11 compilation/loading failed: " + why)
    if backend in ("auto", "numba"):
        from ._numba_kernels import compiled

        if compiled is not None:
            return "numba"
        if backend == "numba":
            raise RuntimeError("Numba unavailable")
    if backend in ("auto", "python"):
        return "python"
    raise ValueError("Expected auto, c, numba or python")


def get_backend_info():
    name = resolve("auto")
    return {
        "backend": name,
        "backend_used": name,
        "c_available": name == "c",
        "c_failure_reason": native()[1],
    }
