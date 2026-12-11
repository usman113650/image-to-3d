"""Triangle-mesh simplification with meshoptimizer (MIT): edge collapses ordered by a quadric error on position.
Used to bring the shape model's 0.5-1.2 M triangles down to what the remesher takes (remesh.clean)."""
from __future__ import annotations

import ctypes

import numpy as np

_FN = {}
LOCK_BORDER = 1  # meshopt_SimplifyLockBorder


def _c(name: str):
    """meshoptimizer's C function, with its argument types declared (the Python binding leaves them out, so a
    float argument fails to convert)."""
    if name not in _FN:
        try:
            from meshoptimizer._loader import lib
        except ImportError as e:  # no wheel on PyPI: the installer builds it, which needs MSVC Build Tools
            raise RuntimeError("meshoptimizer is not installed (run installer/setup.ps1 again)") from e

        P, F, U, S = ctypes.c_void_p, ctypes.c_float, ctypes.c_uint, ctypes.c_size_t
        args = {"meshopt_simplify": [P, P, S, P, S, S, S, F, U, P]}[name]
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, S
        _FN[name] = fn
    return _FN[name]


def decimate(V, T, target: int, options: int = LOCK_BORDER):
    """Simplify to about `target` triangles: collapses onto existing vertices, open borders locked by default.
    Returns (V float64, T int32, error) with unused vertices dropped; error is meshoptimizer's estimate,
    relative to the mesh's size."""
    pos = np.ascontiguousarray(V, np.float32)
    idx = np.ascontiguousarray(np.asarray(T, np.uint32).ravel())
    out = np.zeros(idx.size, np.uint32)
    err = np.zeros(1, np.float32)
    n = _c("meshopt_simplify")(out.ctypes.data, idx.ctypes.data, idx.size, pos.ctypes.data, len(pos), 12,
                               int(target) * 3, 1.0, options, err.ctypes.data)
    used, Tc = np.unique(out[:n].reshape(-1, 3), return_inverse=True)
    return np.asarray(V, np.float64)[used], Tc.reshape(-1, 3).astype(np.int32), float(err[0])
