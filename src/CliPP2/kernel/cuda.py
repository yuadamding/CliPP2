"""Optional CUDA assembly of fixed-dose regional binomial log likelihoods."""

import ctypes as ct
import os
from pathlib import Path
from threading import Lock
from weakref import finalize

import numpy as np
from scipy.special import xlog1py, xlogy


def _library():
    path = os.environ.get("CLIPP2_CUDA_LIBRARY")
    if not path:
        raise RuntimeError("Set CLIPP2_CUDA_LIBRARY to the shared library built from fixed_emissions.cu.")
    try:
        native = ct.CDLL(str(Path(path).expanduser().resolve()))
        open_, evaluate, close, error = (getattr(native, f"clipp2_fixed_v1_{name}")
                                         for name in ("open", "eval", "close", "error"))
    except (OSError, AttributeError) as exc:
        raise RuntimeError(f"Cannot load the CliPP2 fixed-emissions CUDA library: {path}") from exc
    floats = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS,ALIGNED")
    indices = np.ctypeslib.ndpointer(dtype=np.uintp, flags="C_CONTIGUOUS,ALIGNED")
    open_.argtypes = [ct.POINTER(ct.c_void_p), ct.c_size_t, ct.c_size_t, indices, floats]
    open_.restype = evaluate.restype = ct.c_int
    evaluate.argtypes = [ct.c_void_p, floats, floats]
    close.argtypes, close.restype = [ct.c_void_p], None
    error.argtypes, error.restype = [ct.c_int], ct.c_char_p
    return open_, evaluate, close, error


class CudaEmissions:
    """One fit's resident counts, binomial constants, and slope-basis indices."""

    def __init__(self, scaling, constants, alt, ref, slope_tables):
        open_, self._evaluate, close, self._error = _library()
        self._shape = scaling.shape
        self._slopes = np.concatenate([values for values, _ in slope_tables])
        self._regions = np.repeat(np.arange(self._shape[1]), [len(v) for v, _ in slope_tables])
        index = np.empty(self._shape, dtype=np.uintp)
        offset = 0
        for region, (values, inverse) in enumerate(slope_tables):
            index[:, region] = inverse + offset
            offset += len(values)
        cells = np.stack((alt, ref, constants))
        self._lock = Lock()
        self._handle = ct.c_void_p()
        self._check(open_(ct.byref(self._handle), alt.size, offset, index, cells), "initialization")
        self._release = finalize(self, close, self._handle)

    def _check(self, status, operation):
        if status:
            raise RuntimeError(f"CliPP2 CUDA {operation} failed ({status}): {self._error(status).decode()}")

    def close(self):
        with self._lock:
            self._release()

    def regional_columns(self, center):
        center = np.broadcast_to(center, (self._shape[1],))
        p = np.minimum(1., self._slopes * center[self._regions])
        # Use SciPy for these values on both devices; CUDA libdevice log/log1p
        # need not round to the same bits. The GPU expands the compact basis.
        logs = np.stack((xlogy(1., p), xlog1py(1., -p)))
        result = np.empty(self._shape, dtype=np.float64)
        with self._lock:
            if not self._release.alive:
                raise RuntimeError("CliPP2 CUDA emissions have been closed.")
            self._check(self._evaluate(self._handle, logs, result), "emission evaluation")
        return result
