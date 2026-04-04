from __future__ import annotations

import numpy as np


def _segment_sum_vector(values: np.ndarray, ptr: np.ndarray, count: int) -> np.ndarray:
    out = np.zeros((count, values.shape[1]), dtype=np.float64)
    if values.size == 0:
        return out
    counts = np.diff(ptr)
    nonempty = counts > 0
    out[nonempty] = np.add.reduceat(values, ptr[:-1][nonempty], axis=0)
    return out


def apply_standard_viscosity(
    velocities: np.ndarray,
    densities: np.ndarray,
    particle_mass: float,
    viscosity: float,
    boundary_volumes: np.ndarray,
    boundary_viscosity: float,
    density0: float,
    fluid_i: np.ndarray,
    fluid_j: np.ndarray,
    fluid_displacements: np.ndarray,
    fluid_gradients: np.ndarray,
    fluid_visc_scales: np.ndarray,
    boundary_owner: np.ndarray,
    boundary_neighbor: np.ndarray,
    boundary_ptr: np.ndarray,
    boundary_displacements: np.ndarray,
    boundary_gradients: np.ndarray,
    boundary_visc_scales: np.ndarray,
) -> np.ndarray:
    accel = np.zeros_like(velocities)

    if fluid_i.size:
        vel_diff = velocities[fluid_i] - velocities[fluid_j]
        vel_proj = np.einsum("ij,ij->i", vel_diff, fluid_displacements)
        coeff_i = fluid_visc_scales * vel_proj / np.maximum(densities[fluid_j], 1.0e-9)
        coeff_j = fluid_visc_scales * vel_proj / np.maximum(densities[fluid_i], 1.0e-9)
        np.add.at(accel, fluid_i, coeff_i[:, None] * fluid_gradients)
        np.add.at(accel, fluid_j, -coeff_j[:, None] * fluid_gradients)

    if boundary_owner.size:
        vel_proj = np.einsum("ij,ij->i", velocities[boundary_owner], boundary_displacements)
        coeff = (
            boundary_visc_scales
            * vel_proj
            / np.maximum(densities[boundary_owner], 1.0e-9)
        )
        accel += _segment_sum_vector(coeff[:, None] * boundary_gradients, boundary_ptr, velocities.shape[0])

    return accel
