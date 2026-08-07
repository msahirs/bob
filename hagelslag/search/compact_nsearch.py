from __future__ import annotations

from dataclasses import dataclass
from itertools import count
import importlib.util
import os
import subprocess
import sysconfig
from pathlib import Path

from ..runtime.jax_flags import configure_jax_runtime_env

configure_jax_runtime_env()

import jax
import jax.numpy as jnp
import nanobind

from ..runtime.config import DamBreakConfig
from .utils import JaxSearchGrid, lattice_cell_capacity, make_grid


_SEARCH_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SEARCH_DIR.parents[1]
_DFSHP_DIR = _REPO_ROOT / "hagelslag" / "solvers" / "dfsph"
_SPH_DIR = _REPO_ROOT / "hagelslag" / "solvers" / "sph"
_BOUNDARIES_DIR = _REPO_ROOT / "hagelslag" / "boundaries"
_FORCES_DIR = _REPO_ROOT / "hagelslag" / "forces"
_CN_DIR = _REPO_ROOT / "extern" / "CompactNSearch"
_EXT_SUFFIX = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
_CACHE_IDS = count(1)
_REGISTERED: set[str] = set()


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, slots=True)
class CompactNSearch:
    """CompactNSearch metadata plus the native JAX FFI cache id.

    The actual neighbor lists remain inside the native CompactNSearch object.
    Python keeps only the static grid metadata needed by the existing boundary
    setup code and the cache id used by FFI calls.
    """

    grid: JaxSearchGrid
    support_radius: float
    cache_id: int

    def tree_flatten(self) -> tuple[tuple[JaxSearchGrid], tuple[float, int]]:
        return (self.grid,), (self.support_radius, self.cache_id)

    @classmethod
    def tree_unflatten(cls, aux_data: tuple[float, int], children: tuple[JaxSearchGrid]) -> "CompactNSearch":
        support_radius, cache_id = aux_data
        return cls(grid=children[0], support_radius=support_radius, cache_id=cache_id)

    @classmethod
    def from_config(cls, config: DamBreakConfig) -> "CompactNSearch":
        support_radius = float(config.support_radius)
        max_particles_per_cell = lattice_cell_capacity(
            support_radius,
            config.spacing_vec,
        )
        return cls(
            grid=make_grid(
                config,
                cell_size=support_radius,
                max_particles_per_cell=max_particles_per_cell,
                cell_radius=1,
            ),
            support_radius=support_radius,
            cache_id=next(_CACHE_IDS),
        )


def _sources() -> list[Path]:
    nanobind_root = Path(nanobind.__file__).resolve().parent
    return [
        _SEARCH_DIR / "_ffi_common.h",
        _SEARCH_DIR / "_compact_ffi.h",
        _SEARCH_DIR / "_compact_ffi.cpp",
        _SPH_DIR / "_kernels.h",
        _SPH_DIR / "_fluid_model.h",
        _BOUNDARIES_DIR / "_bender_boundary.h",
        _BOUNDARIES_DIR / "_bender_boundary.cpp",
        _SPH_DIR / "_neighbor_iteration.h",
        _FORCES_DIR / "viscosity" / "_viscosity.h",
        _FORCES_DIR / "viscosity" / "_viscosity.cpp",
        _DFSHP_DIR / "_simulation_data_dfsph.h",
        _SPH_DIR / "_time_step.h",
        _SPH_DIR / "_time_step.cpp",
        _DFSHP_DIR / "_time_step_dfsph.h",
        _DFSHP_DIR / "_time_step_dfsph.cpp",
        _DFSHP_DIR / "_ffi_bindings.cpp",
        _CN_DIR / "include" / "CompactNSearch.h",
        _CN_DIR / "include" / "PointSet.h",
        _CN_DIR / "src" / "CompactNSearch.cpp",
        nanobind_root / "src" / "nb_combined.cpp",
    ]


def precision_tag(dtype) -> str:
    dtype = jnp.dtype(dtype)
    if dtype == jnp.dtype(jnp.float64):
        return "f64"
    if dtype == jnp.dtype(jnp.float32):
        return "f32"
    raise TypeError(f"Unsupported FFI precision dtype: {dtype}")


def target_name(base: str, dtype) -> str:
    return f"{base}_{precision_tag(dtype)}"


def _lib_path(tag: str) -> Path:
    return _SEARCH_DIR / f"_compact_ffi_{tag}{_EXT_SUFFIX}"


def _needs_build(tag: str) -> bool:
    lib_path = _lib_path(tag)
    return not lib_path.exists() or any(path.stat().st_mtime > lib_path.stat().st_mtime for path in _sources())


def build_ffi_extension(dtype) -> Path:
    tag = precision_tag(dtype)
    lib_path = _lib_path(tag)
    if not _needs_build(tag):
        return lib_path

    include_py = sysconfig.get_config_var("INCLUDEPY")
    if not include_py:
        raise RuntimeError("Python include directory is unavailable")

    nanobind_root = Path(nanobind.__file__).resolve().parent
    nanobind_include = nanobind_root / "include"
    nanobind_src = nanobind_root / "src" / "nb_combined.cpp"
    jax_include = Path(jax.ffi.include_dir())
    module_name = f"_compact_ffi_{tag}"
    cmd = [
        os.environ.get("CXX", "g++"),
        "-std=c++17",
        "-O3",
        "-DNDEBUG",
        "-march=native",
        "-fopenmp",
        "-shared",
        "-fPIC",
        f"-I{include_py}",
        f"-I{nanobind_include}",
        f"-I{jax_include}",
        f"-I{_CN_DIR / 'include'}",
        f"-I{_REPO_ROOT}",
        f"-DHAGELSLAG_FFI_MODULE_NAME={module_name}",
        str(_SEARCH_DIR / "_compact_ffi.cpp"),
        str(_BOUNDARIES_DIR / "_bender_boundary.cpp"),
        str(_FORCES_DIR / "viscosity" / "_viscosity.cpp"),
        str(_SPH_DIR / "_time_step.cpp"),
        str(_DFSHP_DIR / "_time_step_dfsph.cpp"),
        str(_DFSHP_DIR / "_ffi_bindings.cpp"),
        str(_CN_DIR / "src" / "CompactNSearch.cpp"),
        str(nanobind_src),
        "-o",
        str(lib_path),
    ]
    if tag == "f64":
        cmd.insert(1, "-DUSE_DOUBLE")
    subprocess.run(cmd, check=True, cwd=str(_REPO_ROOT))
    return lib_path


def load_ffi_extension(dtype):
    tag = precision_tag(dtype)
    path = build_ffi_extension(dtype)
    spec = importlib.util.spec_from_file_location(f"hagelslag.search._compact_ffi_{tag}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load JAX FFI extension: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def release_search_cache(dtype, cache_id: int) -> None:
    """Release one solver's native neighbor-search and DFSPH work buffers."""
    load_ffi_extension(dtype).release_search_cache(int(cache_id))


def register_ffi_targets(dtype=jnp.float32) -> None:
    tag = precision_tag(dtype)
    if tag in _REGISTERED:
        return
    module = load_ffi_extension(dtype)
    for target in (
        "hagelslag_search_update",
        "hagelslag_bender_boundary_update_all",
        "hagelslag_dfsph_density_factor",
        "hagelslag_dfsph_divergence_solve",
        "hagelslag_nonpressure_forces",
        "hagelslag_cfl_update",
        "hagelslag_dfsph_pressure_solve",
        "hagelslag_integrate_emit_sort",
    ):
        jax.ffi.register_ffi_target(f"{target}_{tag}", getattr(module, target)(), platform="cpu")
    _REGISTERED.add(tag)
