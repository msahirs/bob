from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sysconfig

import jax
import jax.numpy as jnp
import nanobind


_BOUNDARIES_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _BOUNDARIES_DIR.parents[1]
_SEARCH_DIR = _REPO_ROOT / "hagelslag" / "search"
_COMPACT_NSEARCH_DIR = _REPO_ROOT / "extern" / "CompactNSearch"
_EXTENSION_SUFFIX = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
_REGISTERED_PRECISIONS: set[str] = set()


def _precision_tag(dtype: jnp.dtype) -> str:
    return {
        jnp.dtype(jnp.float32): "f32",
        jnp.dtype(jnp.float64): "f64",
    }[jnp.dtype(dtype)]


def rigid_contact_target_name(dtype: jnp.dtype) -> str:
    return f"hagelslag_rigid_only_contact_solve_{_precision_tag(dtype)}"


def _source_paths() -> tuple[Path, ...]:
    return (
        _SEARCH_DIR / "_ffi_common.h",
        _BOUNDARIES_DIR / "_rigid_contact_solver.h",
        _BOUNDARIES_DIR / "_rigid_contact_geometry.h",
        _BOUNDARIES_DIR / "_rigid_contact_geometry.cpp",
        _BOUNDARIES_DIR / "_rigid_contact_generator.h",
        _BOUNDARIES_DIR / "_rigid_contact_generator.cpp",
        _BOUNDARIES_DIR / "_rigid_contact_solver.cpp",
        _BOUNDARIES_DIR / "_rigid_contact_ffi.cpp",
    )


def _extension_path(tag: str) -> Path:
    return _BOUNDARIES_DIR / f"_rigid_contact_ffi_{tag}{_EXTENSION_SUFFIX}"


def _build_extension(dtype: jnp.dtype) -> Path:
    tag = _precision_tag(dtype)
    output = _extension_path(tag)
    if output.exists() and all(source.stat().st_mtime <= output.stat().st_mtime for source in _source_paths()):
        return output

    nanobind_root = Path(nanobind.__file__).resolve().parent
    module_name = f"_rigid_contact_ffi_{tag}"
    command = [
        os.environ.get("CXX", "g++"),
        "-std=c++17",
        "-O3",
        "-DNDEBUG",
        "-march=native",
        "-fopenmp",
        "-shared",
        "-fPIC",
        f"-I{sysconfig.get_config_var('INCLUDEPY')}",
        f"-I{nanobind_root / 'include'}",
        f"-I{jax.ffi.include_dir()}",
        f"-I{_COMPACT_NSEARCH_DIR / 'include'}",
        f"-I{_REPO_ROOT}",
        f"-DHAGELSLAG_RIGID_FFI_MODULE_NAME={module_name}",
        str(_BOUNDARIES_DIR / "_rigid_contact_ffi.cpp"),
        str(_BOUNDARIES_DIR / "_rigid_contact_geometry.cpp"),
        str(_BOUNDARIES_DIR / "_rigid_contact_generator.cpp"),
        str(_BOUNDARIES_DIR / "_rigid_contact_solver.cpp"),
        str(nanobind_root / "src" / "nb_combined.cpp"),
        "-o",
        str(output),
    ]
    if tag == "f64":
        command.insert(1, "-DUSE_DOUBLE")
    subprocess.run(command, check=True, cwd=_REPO_ROOT)
    return output


def register_rigid_contact_target(dtype: jnp.dtype) -> None:
    tag = _precision_tag(dtype)
    if tag in _REGISTERED_PRECISIONS:
        return
    path = _build_extension(dtype)
    module_name = f"hagelslag.boundaries._rigid_contact_ffi_{tag}"
    specification = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    jax.ffi.register_ffi_target(
        rigid_contact_target_name(dtype),
        module.hagelslag_rigid_only_contact_solve(),
        platform="cpu",
    )
    _REGISTERED_PRECISIONS.add(tag)
