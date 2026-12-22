"""Optional CUDA assembly of fixed-dose regional binomial log likelihoods."""

import ctypes as ct
import os
from pathlib import Path
from threading import Lock
from weakref import finalize

import numpy as np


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

    def __init__(self, index, bases, alt, ref, constants):
        open_, self._evaluate, close, self._error = _library()
        self._shape, self._bases = alt.shape, bases
        index = np.ascontiguousarray(index, dtype=np.uintp)
        if index.shape != self._shape or index.max() >= bases:
            raise ValueError("Invalid CUDA slope index.")
        cells = np.stack((alt, ref, constants))
        self._lock = Lock()
        self._handle = ct.c_void_p()
        self._check(open_(ct.byref(self._handle), alt.size, bases, index, cells), "initialization")
        self._release = finalize(self, close, self._handle)

    def _check(self, status, operation):
        if status:
            raise RuntimeError(f"CliPP2 CUDA {operation} failed ({status}): {self._error(status).decode()}")

    def close(self):
        with self._lock:
            self._release()

    def assemble(self, log_p, log_ref):
        logs = np.stack((log_p, log_ref))
        if logs.shape != (2, self._bases):
            raise ValueError("Invalid CUDA log basis.")
        result = np.empty(self._shape, dtype=np.float64)
        with self._lock:
            if not self._release.alive:
                raise RuntimeError("CliPP2 CUDA emissions have been closed.")
            self._check(self._evaluate(self._handle, logs, result), "emission evaluation")
        return result
