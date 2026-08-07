"""JAX FFI mechanics shared by all SPH pressure solvers."""

from __future__ import annotations

import jax

from ...search.compact_nsearch import register_ffi_targets


DIAGNOSTIC_SIZE = 32
ROW_MAJOR_VEC = (0, 1)
ROW_MAJOR_BATCH_MATRIX = (0, 1, 2)
ROW_MAJOR_SCALAR = (0,)
ROW_MAJOR_DT = ()
ROW_MAJOR_MAP_CELLS = (0, 1)


def ffi_call(
    target_name: str,
    result_shape_dtypes,
    *args,
    dtype,
    attrs: dict[str, object],
    has_side_effect: bool,
    input_layouts,
    output_layouts,
    input_output_aliases: dict[int, int] | None = None,
):
    register_ffi_targets(dtype)
    return jax.ffi.ffi_call(
        target_name,
        result_shape_dtypes,
        has_side_effect=has_side_effect,
        vmap_method="sequential",
        input_layouts=input_layouts,
        output_layouts=output_layouts,
        input_output_aliases=input_output_aliases,
    )(*args, **attrs)
