"""Python binding for the real CompactNSearch library (extern/CompactNSearch).

The neighbour search is the part SPlisHSPlasH delegates to CompactNSearch: a CPU,
OpenMP-parallel, dynamically-sized grid search that can never overflow. We keep that
exactly as-is (their C++), run it per step on the host, and convert the resulting pair
list to JAX arrays only when handing it to the physics solve.

The native shared library is compiled from the vendored source on first use (or whenever
the source is newer), so there is no separate build step.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path

import jax.numpy as jnp
import numpy as np

_SEARCH_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SEARCH_DIR.parents[1]
_CN_DIR = _REPO_ROOT / "extern" / "CompactNSearch"
_WRAPPER_SRC = _SEARCH_DIR / "_cns_wrapper.cpp"
_CN_SRC = _CN_DIR / "src" / "CompactNSearch.cpp"
_LIB_PATH = _SEARCH_DIR / "_cns.so"

_INT_PP = ctypes.POINTER(ctypes.POINTER(ctypes.c_int))
_FLOAT_P = ctypes.POINTER(ctypes.c_float)


def _needs_build() -> bool:
    if not _LIB_PATH.exists():
        return True
    lib_mtime = _LIB_PATH.stat().st_mtime
    return any(src.stat().st_mtime > lib_mtime for src in (_WRAPPER_SRC, _CN_SRC, Path(__file__).resolve()))


def _build() -> None:
    cmd = [
        os.environ.get("CXX", "g++"), "-O3", "-DNDEBUG", "-march=native", "-fopenmp", "-shared", "-fPIC", "-std=c++11",
        f"-I{_CN_DIR / 'include'}",
        str(_WRAPPER_SRC), str(_CN_SRC),
        "-o", str(_LIB_PATH),
    ]
    subprocess.run(cmd, check=True, cwd=str(_REPO_ROOT))


_lib: ctypes.CDLL | None = None


def _load() -> ctypes.CDLL:
    global _lib
    if _lib is not None:
        return _lib
    if _needs_build():
        _build()
    lib = ctypes.CDLL(str(_LIB_PATH))
    lib.cns_create.restype = ctypes.c_void_p
    lib.cns_create.argtypes = [ctypes.c_float]
    lib.cns_destroy.argtypes = [ctypes.c_void_p]
    lib.cns_free.argtypes = [ctypes.c_void_p]
    lib.cns_max_threads.restype = ctypes.c_int
    lib.cns_last_find_seconds.restype = ctypes.c_double
    lib.cns_last_find_seconds.argtypes = [ctypes.c_void_p]
    lib.cns_last_extract_seconds.restype = ctypes.c_double
    lib.cns_last_extract_seconds.argtypes = [ctypes.c_void_p]
    lib.cns_query_pairs.restype = ctypes.c_long
    lib.cns_query_pairs.argtypes = [ctypes.c_void_p, _FLOAT_P, ctypes.c_long, _INT_PP, _INT_PP]
    _lib = lib
    return lib


class CompactNSearch:
    """Persistent CompactNSearch handle reused across steps (temporal coherence).

    ``query`` returns the unique fluid pairs ``(i, j)`` with ``i < j`` within the search
    radius, as int32 NumPy arrays. The search runs in single precision (pair membership
    only); the JAX solve recomputes displacements/dist2 in its own precision.
    """

    def __init__(self, support_radius: float, capacity: int) -> None:
        self._lib = _load()
        self._radius = float(support_radius)
        self._handle = self._lib.cns_create(ctypes.c_float(self._radius))
        self._n: int | None = None
        self.capacity = int(capacity)
        if not self._handle:
            raise RuntimeError("CompactNSearch handle allocation failed")

    def find_pairs(self, positions) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Fixed-size fluid pair list ``(i, j, valid)`` as JAX arrays.

        This is the one boundary between the host C++ search and JAX: the device->host
        copy, the ctypes call, and padding into the fixed capacity buffer all live here,
        so the solver stays free of numpy. A CUDA search would implement the same method
        on-device with no host transfer.
        """
        i, j = self.query(positions)
        n = int(i.shape[0])
        if n > self.capacity:
            self.capacity = n
        fluid_i = np.zeros(self.capacity, dtype=np.int32)
        fluid_j = np.zeros(self.capacity, dtype=np.int32)
        fluid_i[:n] = i
        fluid_j[:n] = j
        valid = np.arange(self.capacity, dtype=np.int32) < n
        return jnp.asarray(fluid_i), jnp.asarray(fluid_j), jnp.asarray(valid)

    def query(self, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pos = np.ascontiguousarray(positions, dtype=np.float32)
        n = int(pos.shape[0])
        # CompactNSearch reuses its grid across calls (temporal coherence). Reuse is only
        # valid while the point count is fixed; if it changes, rebuild from scratch so a
        # resize can never leave stale neighbour state.
        if self._n is not None and n != self._n:
            self._lib.cns_destroy(self._handle)
            self._handle = self._lib.cns_create(ctypes.c_float(self._radius))
        self._n = n
        out_i = ctypes.POINTER(ctypes.c_int)()
        out_j = ctypes.POINTER(ctypes.c_int)()
        count = self._lib.cns_query_pairs(
            self._handle,
            pos.ctypes.data_as(_FLOAT_P),
            ctypes.c_long(n),
            ctypes.byref(out_i),
            ctypes.byref(out_j),
        )
        count = int(count)
        if count == 0:
            empty = np.empty(0, dtype=np.int32)
            return empty, empty
        i = np.ctypeslib.as_array(out_i, shape=(count,)).copy()
        j = np.ctypeslib.as_array(out_j, shape=(count,)).copy()
        self._lib.cns_free(out_i)
        self._lib.cns_free(out_j)
        return i, j

    @property
    def max_threads(self) -> int:
        return int(self._lib.cns_max_threads())

    @property
    def last_timings(self) -> dict[str, float]:
        return {
            "find_s": float(self._lib.cns_last_find_seconds(self._handle)),
            "extract_s": float(self._lib.cns_last_extract_seconds(self._handle)),
        }

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.cns_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
