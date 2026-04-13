from __future__ import annotations

import numpy as np

from .base import ViscosityModel
from ..solvers.kernels import cubic_kernel_gradient_and_value_array


def _segment_sum_vector(values: np.ndarray, ptr: np.ndarray, count: int) -> np.ndarray:
    out = np.zeros((count, values.shape[1]), dtype=np.float64)
    if values.size == 0:
        return out
    counts = np.diff(ptr)
    nonempty = counts > 0
    out[nonempty] = np.add.reduceat(values, ptr[:-1][nonempty], axis=0)
    return out


def _orthogonal_vectors(normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ref = np.zeros_like(normals)
    use_x = np.abs(normals[:, 0]) < 0.9
    ref[use_x, 0] = 1.0
    ref[~use_x, 1] = 1.0

    t1 = np.cross(normals, ref)
    t1_norm = np.linalg.norm(t1, axis=1)
    valid = t1_norm > 1.0e-12
    t1[valid] /= t1_norm[valid, None]
    t2 = np.cross(normals, t1)
    return t1, t2


class StandardViscosityModel(ViscosityModel):
    def apply(self, solver: object) -> np.ndarray:
        velocities = solver.velocities
        densities = solver.densities
        accel = np.zeros_like(velocities)
        h = solver.config.support_radius
        h2 = h * h
        dim_factor = 10.0

        if solver.fluid_i.size:
            vel_diff = velocities[solver.fluid_i] - velocities[solver.fluid_j]
            vel_proj = np.einsum("ij,ij->i", vel_diff, solver.fluid_displacements)
            coeff_i = solver.fluid_visc_scales * vel_proj / np.maximum(densities[solver.fluid_j], 1.0e-9)
            coeff_j = solver.fluid_visc_scales * vel_proj / np.maximum(densities[solver.fluid_i], 1.0e-9)
            np.add.at(accel, solver.fluid_i, coeff_i[:, None] * solver.fluid_gradients)
            np.add.at(accel, solver.fluid_j, -coeff_j[:, None] * solver.fluid_gradients)

        if solver.boundary_owner.size:
            if solver.boundary_model.uses_explicit_neighbors:
                boundary_vel_diff = velocities[solver.boundary_owner] - solver.boundary_pair_velocities
                vel_proj = np.einsum("ij,ij->i", boundary_vel_diff, solver.boundary_displacements)
                coeff = solver.boundary_visc_scales * vel_proj / np.maximum(densities[solver.boundary_owner], 1.0e-9)
                accel += _segment_sum_vector(
                    coeff[:, None] * solver.boundary_gradients,
                    solver.boundary_ptr,
                    velocities.shape[0],
                )
            else:
                xi = solver.positions[solver.boundary_owner]
                xj = solver.boundary_virtual_positions
                xixj = xi - xj
                nl = np.linalg.norm(xixj, axis=1)
                valid = nl > 1.0e-4
                if np.any(valid):
                    owner = solver.boundary_owner[valid]
                    xi = xi[valid]
                    xj = xj[valid]
                    Vj = solver.boundary_virtual_volumes[valid]
                    nl = nl[valid]

                    normal = -xixj[valid] / nl[:, None]
                    t1, t2 = _orthogonal_vectors(normal)
                    dist = np.maximum(h - nl, 0.0)

                    sample_points = np.empty((owner.shape[0], 4, 3), dtype=np.float64)
                    sample_points[:, 0] = xj - t1 * dist[:, None]
                    sample_points[:, 1] = xj + t1 * dist[:, None]
                    sample_points[:, 2] = xj - t2 * dist[:, None]
                    sample_points[:, 3] = xj + t2 * dist[:, None]

                    sample_displacements = xi[:, None, :] - sample_points
                    flat_displacements = sample_displacements.reshape(-1, 3)
                    flat_norms = np.linalg.norm(flat_displacements, axis=1)
                    flat_gradients, _ = cubic_kernel_gradient_and_value_array(flat_displacements, h, norms=flat_norms)
                    flat_velocities = solver.boundary_model.point_velocities(sample_points.reshape(-1, 3))

                    vi = velocities[owner][:, None, :]
                    vel_diff = vi - flat_velocities.reshape(-1, 4, 3)
                    vel_proj = np.einsum("nij,nij->ni", vel_diff, sample_displacements)
                    coeff = (
                        dim_factor
                        * solver.config.boundary_viscosity
                        * (0.25 * Vj)[:, None]
                        * vel_proj
                        / (np.sum(sample_displacements * sample_displacements, axis=2) + 0.01 * h2)
                    )
                    sample_accel = coeff[:, :, None] * flat_gradients.reshape(-1, 4, 3)
                    np.add.at(accel, owner, sample_accel.sum(axis=1))

        return accel
