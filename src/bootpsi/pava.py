import ctypes as ct

import numpy as np

from ._backend import native, resolve


def pava(x, wt=None, *, backend="auto"):
    v = np.array(x, float, order="C", copy=True)
    w = np.ones_like(v) if wt is None else np.array(wt, float, order="C", copy=True)
    if (
        v.ndim != 1
        or v.shape != w.shape
        or not np.all(np.isfinite(v) & np.isfinite(w) & (w > 0))
    ):
        raise ValueError("Expected finite vectors with positive weights")
    name = resolve(backend)
    if name == "c":
        lib = native()[0]
        args = [ct.c_void_p(v.ctypes.data)]
        fn = lib.bootpsi_pava_equal
        if wt is not None:
            args.append(ct.c_void_p(w.ctypes.data))
            fn = lib.bootpsi_pava_weighted
        if fn(*args, len(v)):
            raise MemoryError
    else:
        from ._numba_kernels import compiled_pool, pool

        (pool if name == "python" else compiled_pool)(v, w, np.empty_like(v), len(v))
    return v


def pava_equal(x, *, backend="auto"):
    return pava(x, backend=backend)


def counts(*vectors):
    a = np.asarray(vectors, float)
    if (
        a.ndim != 2
        or not a.shape[1]
        or not np.all(np.isfinite(a) & (a >= 0) & (a == np.floor(a)) & (a <= a[0]))
    ):
        raise ValueError("Invalid dose counts")
    if len(a) == 4 and (
        np.any(a[3] > np.minimum(a[1], a[2])) or np.any(a[1] + a[2] - a[3] > a[0])
    ):
        raise ValueError("Inconsistent joint counts")
    return a.astype(np.int64)


class Record(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None
