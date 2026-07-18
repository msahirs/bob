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
        _BOUNDARIES_DIR / "_rigid_vec3.h",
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


_DIAGNOSTIC_SIZE = 32
_VEC = (0, 1)
_SCALAR = (0,)
_BATCH_MATRIX = (0, 1, 2)
_DT = ()


def solve_native_rigid_contacts(
    contact_plan,
    inverse_mass: jax.Array,
    world_inertia_inverse: jax.Array,
    positions: jax.Array,
    rotations: jax.Array,
    velocities: jax.Array,
    angular_velocities: jax.Array,
    dt: jax.Array,
    *,
    tolerance: float,
    max_iterations: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Native generate-and-solve of all rigid contacts (velocity level only).

    Runs the C++ ``SolveNativeRigidContacts`` generator+solver: builds contact
    rows from the volume-map/box geometry in ``contact_plan`` and projects the
    supplied body velocities onto the non-penetration constraint.  Returns the
    contact-resolved ``(velocities, angular_velocities, diagnostics)``; pose
    integration is left to the caller so the same solve serves the rigid-only
    stepper and the DFSPH coupling stage without duplicating constraint
    assembly in JAX.
    """
    dtype = positions.dtype
    body_count = int(positions.shape[0])
    body_aval = jax.ShapeDtypeStruct((body_count, 3), dtype)
    diag_aval = jax.ShapeDtypeStruct((_DIAGNOSTIC_SIZE,), dtype)
    register_rigid_contact_target(dtype)
    return jax.ffi.ffi_call(
        rigid_contact_target_name(dtype),
        (body_aval, body_aval, diag_aval),
        has_side_effect=True,
        vmap_method="sequential",
        input_layouts=(
            _SCALAR, _VEC, _VEC, _VEC, _VEC, _SCALAR, _SCALAR, _VEC, _SCALAR,
            _SCALAR, _VEC, _VEC, _VEC, _VEC, _VEC, _SCALAR, _VEC, _SCALAR,
            _SCALAR, _VEC, _BATCH_MATRIX, _SCALAR, _BATCH_MATRIX, _VEC, _VEC, _DT,
        ),
        output_layouts=(_VEC, _VEC, _SCALAR),
    )(
        contact_plan.geometry_kind,
        contact_plan.local_bounds_min,
        contact_plan.local_bounds_max,
        contact_plan.closed_faces,
        contact_plan.contact_points,
        contact_plan.contact_weights,
        contact_plan.contact_point_offsets,
        contact_plan.pair_contact_points,
        contact_plan.pair_contact_weights,
        contact_plan.pair_contact_point_offsets,
        contact_plan.map_domain_min,
        contact_plan.map_domain_max,
        contact_plan.map_resolution,
        contact_plan.map_cell_size,
        contact_plan.map_inv_cell_size,
        contact_plan.map_cell_offsets,
        contact_plan.map_cells,
        contact_plan.signed_distance_node_offsets,
        contact_plan.signed_distance_nodes,
        positions,
        rotations,
        inverse_mass,
        world_inertia_inverse,
        velocities,
        angular_velocities,
        dt,
        tolerance=float(tolerance),
        max_iterations=int(max_iterations),
    )
