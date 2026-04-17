from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace

import numpy as np

from ..boundaries.factory import create_boundary_model
from ..geometry.fluid_block import make_fluid_block
from ..runtime.config import DamBreakConfig
from ..runtime.state import SimulationState
from ..search.base import create_search_backend
from ..viscosity.standard import StandardViscosityModel
from .kernels import cubic_kernel_gradient_and_value_array, cubic_kernel_value


def _segment_sum_scalar(values: np.ndarray, ptr: np.ndarray, count: int) -> np.ndarray:
    out = np.zeros(count, dtype=np.float64)
    if values.size == 0:
        return out
    counts = np.diff(ptr)
    nonempty = counts > 0
    out[nonempty] = np.add.reduceat(values, ptr[:-1][nonempty])
    return out


def _segment_sum_vector(values: np.ndarray, ptr: np.ndarray, count: int) -> np.ndarray:
    out = np.zeros((count, values.shape[1] if values.ndim == 2 else 0), dtype=np.float64)
    if values.size == 0:
        return out
    counts = np.diff(ptr)
    nonempty = counts > 0
    out[nonempty] = np.add.reduceat(values, ptr[:-1][nonempty], axis=0)
    return out


def _build_pair_incidence(
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    particle_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if pair_i.size == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
            np.zeros(particle_count + 1, dtype=np.int64),
        )
    owners = np.concatenate((pair_i, pair_j))
    pair_index = np.concatenate(
        (
            np.arange(pair_i.size, dtype=np.int32),
            np.arange(pair_i.size, dtype=np.int32),
        )
    )
    signs = np.concatenate(
        (
            np.ones(pair_i.size, dtype=np.float64),
            -np.ones(pair_i.size, dtype=np.float64),
        )
    )
    order = np.argsort(owners, kind="stable")
    counts = np.bincount(owners, minlength=particle_count).astype(np.int64, copy=False)
    ptr = np.empty(particle_count + 1, dtype=np.int64)
    ptr[0] = 0
    ptr[1:] = np.cumsum(counts)
    return pair_index[order], signs[order], ptr


@dataclass(slots=True)
class _TimeStepBuffers:
    fluid_pair_capacity: int
    fluid_i_buf: np.ndarray
    fluid_j_buf: np.ndarray
    fluid_displacements_buf: np.ndarray
    fluid_gradients_buf: np.ndarray
    fluid_kernel_values_buf: np.ndarray
    fluid_dist2_buf: np.ndarray
    fluid_visc_scales_buf: np.ndarray
    fluid_pair_scalar_buf: np.ndarray
    fluid_inc_scalar_buf: np.ndarray
    fluid_inc_vector_buf: np.ndarray
    boundary_pair_capacity: int
    boundary_owner_buf: np.ndarray
    boundary_displacements_buf: np.ndarray
    boundary_gradients_buf: np.ndarray
    boundary_kernel_values_buf: np.ndarray
    boundary_dist2_buf: np.ndarray
    boundary_visc_scales_buf: np.ndarray
    boundary_pair_velocity_buf: np.ndarray
    fluid_density_sum: np.ndarray
    fluid_scalar_work: np.ndarray
    fluid_vector_work: np.ndarray

    @classmethod
    def allocate(cls, particle_count: int) -> _TimeStepBuffers:
        return cls(
            fluid_pair_capacity=0,
            fluid_i_buf=np.empty(0, dtype=np.int32),
            fluid_j_buf=np.empty(0, dtype=np.int32),
            fluid_displacements_buf=np.empty((0, 3), dtype=np.float64),
            fluid_gradients_buf=np.empty((0, 3), dtype=np.float64),
            fluid_kernel_values_buf=np.empty(0, dtype=np.float64),
            fluid_dist2_buf=np.empty(0, dtype=np.float64),
            fluid_visc_scales_buf=np.empty(0, dtype=np.float64),
            fluid_pair_scalar_buf=np.empty(0, dtype=np.float64),
            fluid_inc_scalar_buf=np.empty(0, dtype=np.float64),
            fluid_inc_vector_buf=np.empty((0, 3), dtype=np.float64),
            boundary_pair_capacity=0,
            boundary_owner_buf=np.empty(0, dtype=np.int32),
            boundary_displacements_buf=np.empty((0, 3), dtype=np.float64),
            boundary_gradients_buf=np.empty((0, 3), dtype=np.float64),
            boundary_kernel_values_buf=np.empty(0, dtype=np.float64),
            boundary_dist2_buf=np.empty(0, dtype=np.float64),
            boundary_visc_scales_buf=np.empty(0, dtype=np.float64),
            boundary_pair_velocity_buf=np.empty((0, 3), dtype=np.float64),
            fluid_density_sum=np.zeros(particle_count, dtype=np.float64),
            fluid_scalar_work=np.zeros(particle_count, dtype=np.float64),
            fluid_vector_work=np.zeros((particle_count, 3), dtype=np.float64),
        )

    def ensure_fluid_pair_capacity(self, needed: int) -> None:
        if needed <= self.fluid_pair_capacity:
            return
        new_capacity = max(needed, max(16, 2 * self.fluid_pair_capacity))
        self.fluid_i_buf = np.empty(new_capacity, dtype=np.int32)
        self.fluid_j_buf = np.empty(new_capacity, dtype=np.int32)
        self.fluid_displacements_buf = np.empty((new_capacity, 3), dtype=np.float64)
        self.fluid_gradients_buf = np.empty((new_capacity, 3), dtype=np.float64)
        self.fluid_kernel_values_buf = np.empty(new_capacity, dtype=np.float64)
        self.fluid_dist2_buf = np.empty(new_capacity, dtype=np.float64)
        self.fluid_visc_scales_buf = np.empty(new_capacity, dtype=np.float64)
        self.fluid_pair_scalar_buf = np.empty(new_capacity, dtype=np.float64)
        self.fluid_inc_scalar_buf = np.empty(2 * new_capacity, dtype=np.float64)
        self.fluid_inc_vector_buf = np.empty((2 * new_capacity, 3), dtype=np.float64)
        self.fluid_pair_capacity = new_capacity

    def ensure_boundary_pair_capacity(self, needed: int) -> None:
        if needed <= self.boundary_pair_capacity:
            return
        new_capacity = max(needed, max(16, 2 * self.boundary_pair_capacity))
        self.boundary_owner_buf = np.empty(new_capacity, dtype=np.int32)
        self.boundary_displacements_buf = np.empty((new_capacity, 3), dtype=np.float64)
        self.boundary_gradients_buf = np.empty((new_capacity, 3), dtype=np.float64)
        self.boundary_kernel_values_buf = np.empty(new_capacity, dtype=np.float64)
        self.boundary_dist2_buf = np.empty(new_capacity, dtype=np.float64)
        self.boundary_visc_scales_buf = np.empty(new_capacity, dtype=np.float64)
        self.boundary_pair_velocity_buf = np.empty((new_capacity, 3), dtype=np.float64)
        self.boundary_pair_capacity = new_capacity

    def reorder(self, order: np.ndarray) -> None:
        order = np.asarray(order, dtype=np.intp)
        self.fluid_density_sum = np.take(self.fluid_density_sum, order, axis=0)
        self.fluid_scalar_work = np.take(self.fluid_scalar_work, order, axis=0)
        self.fluid_vector_work = np.take(self.fluid_vector_work, order, axis=0)


@dataclass(slots=True)
class _NeighborhoodData:
    fluid_i: np.ndarray
    fluid_j: np.ndarray
    fluid_pair_index: np.ndarray
    fluid_pair_sign: np.ndarray
    fluid_pair_ptr: np.ndarray
    boundary_owner: np.ndarray
    boundary_ptr: np.ndarray
    boundary_sample_positions: np.ndarray
    boundary_sample_volumes: np.ndarray
    boundary_pair_velocities: np.ndarray
    fluid_displacements: np.ndarray
    boundary_displacements: np.ndarray
    fluid_gradients: np.ndarray
    boundary_gradients: np.ndarray
    fluid_kernel_values: np.ndarray
    boundary_kernel_values: np.ndarray
    fluid_dist2: np.ndarray
    boundary_dist2: np.ndarray
    fluid_visc_scales: np.ndarray
    boundary_visc_scales: np.ndarray
    fluid_grad_sum: np.ndarray
    boundary_grad_sum: np.ndarray
    fluid_grad_sq_sum: np.ndarray
    boundary_kernel_weighted_sum: np.ndarray
    boundary_velocity_grad_sum: np.ndarray
    total_neighbor_counts: np.ndarray

    @classmethod
    def allocate(cls, particle_count: int) -> _NeighborhoodData:
        return cls(
            fluid_i=np.empty(0, dtype=np.int32),
            fluid_j=np.empty(0, dtype=np.int32),
            fluid_pair_index=np.empty(0, dtype=np.int32),
            fluid_pair_sign=np.empty(0, dtype=np.float64),
            fluid_pair_ptr=np.zeros(particle_count + 1, dtype=np.int64),
            boundary_owner=np.empty(0, dtype=np.int32),
            boundary_ptr=np.zeros(particle_count + 1, dtype=np.int64),
            boundary_sample_positions=np.empty((0, 3), dtype=np.float64),
            boundary_sample_volumes=np.empty(0, dtype=np.float64),
            boundary_pair_velocities=np.empty((0, 3), dtype=np.float64),
            fluid_displacements=np.empty((0, 3), dtype=np.float64),
            boundary_displacements=np.empty((0, 3), dtype=np.float64),
            fluid_gradients=np.empty((0, 3), dtype=np.float64),
            boundary_gradients=np.empty((0, 3), dtype=np.float64),
            fluid_kernel_values=np.empty(0, dtype=np.float64),
            boundary_kernel_values=np.empty(0, dtype=np.float64),
            fluid_dist2=np.empty(0, dtype=np.float64),
            boundary_dist2=np.empty(0, dtype=np.float64),
            fluid_visc_scales=np.empty(0, dtype=np.float64),
            boundary_visc_scales=np.empty(0, dtype=np.float64),
            fluid_grad_sum=np.zeros((particle_count, 3), dtype=np.float64),
            boundary_grad_sum=np.zeros((particle_count, 3), dtype=np.float64),
            fluid_grad_sq_sum=np.zeros(particle_count, dtype=np.float64),
            boundary_kernel_weighted_sum=np.zeros(particle_count, dtype=np.float64),
            boundary_velocity_grad_sum=np.zeros(particle_count, dtype=np.float64),
            total_neighbor_counts=np.zeros(particle_count, dtype=np.int64),
        )

    def reorder(self, order: np.ndarray) -> None:
        order = np.asarray(order, dtype=np.intp)
        self.fluid_grad_sum = np.take(self.fluid_grad_sum, order, axis=0)
        self.boundary_grad_sum = np.take(self.boundary_grad_sum, order, axis=0)
        self.fluid_grad_sq_sum = np.take(self.fluid_grad_sq_sum, order, axis=0)
        self.boundary_kernel_weighted_sum = np.take(self.boundary_kernel_weighted_sum, order, axis=0)
        self.boundary_velocity_grad_sum = np.take(self.boundary_velocity_grad_sum, order, axis=0)
        self.total_neighbor_counts = np.take(self.total_neighbor_counts, order, axis=0)

    def reset_pair_ptrs(self, particle_count: int) -> None:
        self.fluid_pair_ptr = np.zeros(particle_count + 1, dtype=np.int64)
        self.boundary_ptr = np.zeros(particle_count + 1, dtype=np.int64)


class TimeStep(ABC):
    def __init__(self, config: DamBreakConfig):
        self.config = replace(config)
        self.search_backend = create_search_backend(self.config)
        self.viscosity_model = StandardViscosityModel()
        self.positions = make_fluid_block(config)
        self.velocities = np.zeros_like(self.positions)
        self.densities = np.full(self.positions.shape[0], config.density0, dtype=np.float64)
        self.boundary_model = create_boundary_model(self.config)
        self.boundary_model.initialize_fluid_state(self.positions.shape[0])
        self.boundary_positions = self.boundary_model.sample_positions
        self.boundary_volumes = self.boundary_model.sample_volumes
        self.search_backend.setup(self)
        self.dt = config.dt
        self.work_buffers = _TimeStepBuffers.allocate(self.positions.shape[0])
        self.neighborhood_data = _NeighborhoodData.allocate(self.positions.shape[0])

    def reorder_particles(self, order: np.ndarray) -> None:
        if order.size == 0:
            return
        canonical = np.arange(order.size, dtype=order.dtype)
        if np.array_equal(order, canonical):
            return
        order = np.asarray(order, dtype=np.intp)

        vector_attrs = (
            "positions",
            "velocities",
        )
        scalar_attrs = (
            "densities",
        )

        for name in vector_attrs:
            setattr(self, name, np.take(getattr(self, name), order, axis=0))
        for name in scalar_attrs:
            setattr(self, name, np.take(getattr(self, name), order, axis=0))

        if hasattr(self, "simulation_data"):
            self.simulation_data.reorder(order)
        self.work_buffers.reorder(order)
        self.neighborhood_data.reorder(order)

        count = self.positions.shape[0]
        self.neighborhood_data.reset_pair_ptrs(count)

    def _ensure_fluid_pair_capacity(self, needed: int) -> None:
        self.work_buffers.ensure_fluid_pair_capacity(needed)

    def _reduce_fluid_scalar_symmetric(self, values: np.ndarray, out: np.ndarray) -> np.ndarray:
        out.fill(0.0)
        if values.size == 0:
            return out
        ordered = self.work_buffers.fluid_inc_scalar_buf[: self.neighborhood_data.fluid_pair_index.size]
        np.take(values, self.neighborhood_data.fluid_pair_index, out=ordered)
        counts = np.diff(self.neighborhood_data.fluid_pair_ptr)
        nonempty = counts > 0
        out[nonempty] = np.add.reduceat(ordered, self.neighborhood_data.fluid_pair_ptr[:-1][nonempty])
        return out

    def _reduce_fluid_vector_antisymmetric(self, values: np.ndarray, out: np.ndarray) -> np.ndarray:
        out.fill(0.0)
        if values.size == 0:
            return out
        ordered = self.work_buffers.fluid_inc_vector_buf[: self.neighborhood_data.fluid_pair_index.size]
        np.take(values, self.neighborhood_data.fluid_pair_index, axis=0, out=ordered)
        ordered *= self.neighborhood_data.fluid_pair_sign[:, None]
        counts = np.diff(self.neighborhood_data.fluid_pair_ptr)
        nonempty = counts > 0
        out[nonempty] = np.add.reduceat(ordered, self.neighborhood_data.fluid_pair_ptr[:-1][nonempty], axis=0)
        return out

    def compute_densities(self) -> np.ndarray:
        density0 = self.config.density0
        h = self.config.support_radius
        fluid_volume = self.config.fluid_volume
        w0 = cubic_kernel_value(0.0, h)
        if self.neighborhood_data.fluid_i.size:
            fluid_sum = self._reduce_fluid_scalar_symmetric(
                self.neighborhood_data.fluid_kernel_values,
                self.work_buffers.fluid_density_sum,
            )
        else:
            self.work_buffers.fluid_density_sum.fill(0.0)
            fluid_sum = self.work_buffers.fluid_density_sum
        rho = fluid_volume * (w0 + fluid_sum) + self.neighborhood_data.boundary_kernel_weighted_sum
        return density0 * rho

    def _find_neighbors(self) -> None:
        pairs = self.search_backend.find_pairs(self)
        self._precompute_neighbor_data(pairs.fluid_pairs, pairs.boundary_owner, pairs.boundary_neighbor)

    def _precompute_neighbor_data(
        self,
        fluid_pairs: np.ndarray,
        boundary_owner: np.ndarray,
        boundary_neighbor: np.ndarray,
    ) -> None:
        buffers = self.work_buffers
        neighborhood = self.neighborhood_data
        h = self.config.support_radius
        h2 = h * h
        cfg = self.config
        count = self.positions.shape[0]
        if fluid_pairs.size:
            fluid_pairs = np.asarray(fluid_pairs, dtype=np.int32)
            fluid_count = fluid_pairs.shape[0]
            self._ensure_fluid_pair_capacity(fluid_count)
            buffers.fluid_i_buf[:fluid_count] = fluid_pairs[:, 0]
            buffers.fluid_j_buf[:fluid_count] = fluid_pairs[:, 1]
            neighborhood.fluid_i = buffers.fluid_i_buf[:fluid_count]
            neighborhood.fluid_j = buffers.fluid_j_buf[:fluid_count]
            neighborhood.fluid_displacements = buffers.fluid_displacements_buf[:fluid_count]
            np.subtract(
                self.positions[neighborhood.fluid_i],
                self.positions[neighborhood.fluid_j],
                out=neighborhood.fluid_displacements,
            )
            neighborhood.fluid_dist2 = buffers.fluid_dist2_buf[:fluid_count]
            np.einsum(
                "ij,ij->i",
                neighborhood.fluid_displacements,
                neighborhood.fluid_displacements,
                out=neighborhood.fluid_dist2,
            )
            neighborhood.fluid_pair_index, neighborhood.fluid_pair_sign, neighborhood.fluid_pair_ptr = _build_pair_incidence(
                neighborhood.fluid_i,
                neighborhood.fluid_j,
                count,
            )
        else:
            neighborhood.fluid_i = buffers.fluid_i_buf[:0]
            neighborhood.fluid_j = buffers.fluid_j_buf[:0]
            neighborhood.fluid_displacements = buffers.fluid_displacements_buf[:0]
            neighborhood.fluid_dist2 = buffers.fluid_dist2_buf[:0]
            neighborhood.fluid_pair_index = np.empty(0, dtype=np.int32)
            neighborhood.fluid_pair_sign = np.empty(0, dtype=np.float64)
            neighborhood.fluid_pair_ptr = np.zeros(count + 1, dtype=np.int64)
        neighborhood.total_neighbor_counts.fill(0)
        neighborhood.total_neighbor_counts += np.diff(neighborhood.fluid_pair_ptr)

        boundary_interactions = self.boundary_model.prepare_boundary_interactions(
            self.positions,
            boundary_owner,
            boundary_neighbor,
            count,
            buffers,
        )
        neighborhood.boundary_owner = boundary_interactions.owner
        neighborhood.boundary_ptr = boundary_interactions.ptr
        neighborhood.boundary_sample_positions = boundary_interactions.sample_positions
        neighborhood.boundary_sample_volumes = boundary_interactions.sample_volumes
        neighborhood.boundary_pair_velocities = boundary_interactions.pair_velocities
        neighborhood.boundary_displacements = boundary_interactions.displacements
        neighborhood.boundary_dist2 = boundary_interactions.dist2
        boundary_counts = np.diff(neighborhood.boundary_ptr)
        neighborhood.total_neighbor_counts += boundary_counts

        if neighborhood.fluid_i.size:
            norms = np.sqrt(neighborhood.fluid_dist2)
            neighborhood.fluid_gradients = buffers.fluid_gradients_buf[:neighborhood.fluid_i.size]
            neighborhood.fluid_kernel_values = buffers.fluid_kernel_values_buf[:neighborhood.fluid_i.size]
            cubic_kernel_gradient_and_value_array(
                neighborhood.fluid_displacements,
                h,
                norms=norms,
                out_gradients=neighborhood.fluid_gradients,
                out_values=neighborhood.fluid_kernel_values,
            )
            neighborhood.fluid_visc_scales = buffers.fluid_visc_scales_buf[:neighborhood.fluid_i.size]
            neighborhood.fluid_visc_scales[:] = (10.0 * cfg.viscosity * cfg.particle_mass) / (neighborhood.fluid_dist2 + 0.01 * h2)
            self._reduce_fluid_vector_antisymmetric(neighborhood.fluid_gradients, neighborhood.fluid_grad_sum)
            fluid_grad_sq = buffers.fluid_pair_scalar_buf[:neighborhood.fluid_i.size]
            np.einsum("ij,ij->i", neighborhood.fluid_gradients, neighborhood.fluid_gradients, out=fluid_grad_sq)
            self._reduce_fluid_scalar_symmetric(fluid_grad_sq, neighborhood.fluid_grad_sq_sum)
        else:
            neighborhood.fluid_grad_sum.fill(0.0)
            neighborhood.fluid_grad_sq_sum.fill(0.0)
            neighborhood.fluid_gradients = buffers.fluid_gradients_buf[:0]
            neighborhood.fluid_kernel_values = buffers.fluid_kernel_values_buf[:0]
            neighborhood.fluid_visc_scales = buffers.fluid_visc_scales_buf[:0]

        if neighborhood.boundary_owner.size:
            norms = np.sqrt(neighborhood.boundary_dist2)
            neighborhood.boundary_gradients = buffers.boundary_gradients_buf[:neighborhood.boundary_owner.size]
            neighborhood.boundary_kernel_values = buffers.boundary_kernel_values_buf[:neighborhood.boundary_owner.size]
            cubic_kernel_gradient_and_value_array(
                neighborhood.boundary_displacements,
                h,
                norms=norms,
                out_gradients=neighborhood.boundary_gradients,
                out_values=neighborhood.boundary_kernel_values,
            )
            neighborhood.boundary_visc_scales = buffers.boundary_visc_scales_buf[:neighborhood.boundary_owner.size]
            neighborhood.boundary_visc_scales[:] = (
                10.0
                * cfg.boundary_viscosity
                * cfg.density0
                * neighborhood.boundary_sample_volumes
                / (neighborhood.boundary_dist2 + 0.01 * h2)
            )
            weighted_boundary_grads = neighborhood.boundary_sample_volumes[:, None] * neighborhood.boundary_gradients
            neighborhood.boundary_grad_sum[:] = _segment_sum_vector(weighted_boundary_grads, neighborhood.boundary_ptr, count)
            neighborhood.boundary_kernel_weighted_sum[:] = _segment_sum_scalar(
                neighborhood.boundary_sample_volumes * neighborhood.boundary_kernel_values,
                neighborhood.boundary_ptr,
                count,
            )
            boundary_vel_dot_grad = neighborhood.boundary_sample_volumes * np.einsum(
                "ij,ij->i",
                neighborhood.boundary_pair_velocities,
                neighborhood.boundary_gradients,
            )
            neighborhood.boundary_velocity_grad_sum[:] = _segment_sum_scalar(boundary_vel_dot_grad, neighborhood.boundary_ptr, count)
        else:
            neighborhood.boundary_gradients = buffers.boundary_gradients_buf[:0]
            neighborhood.boundary_kernel_values = buffers.boundary_kernel_values_buf[:0]
            neighborhood.boundary_visc_scales = buffers.boundary_visc_scales_buf[:0]
            neighborhood.boundary_grad_sum.fill(0.0)
            neighborhood.boundary_kernel_weighted_sum.fill(0.0)
            neighborhood.boundary_velocity_grad_sum.fill(0.0)

    def _update_time_step_size_cfl(self, accelerations: np.ndarray, dt: float) -> float:
        cfg = self.config
        diameter = cfg.particle_diameter
        predicted = self.velocities + accelerations * dt
        max_vel_sq = float(np.max(np.sum(predicted * predicted, axis=1))) if predicted.size else 0.0
        max_vel_sq = max(max_vel_sq, 1.0e-9)
        h = cfg.cfl_factor * 0.4 * (diameter / np.sqrt(max_vel_sq))
        h = min(h, cfg.cfl_max_time_step_size)
        h = max(h, cfg.cfl_min_time_step_size)
        return float(h)

    def _snapshot_state(self, dt_used: float, step: int = 1) -> SimulationState:
        return SimulationState(
            positions=self.positions.copy(),
            velocities=self.velocities.copy(),
            densities=self.densities.copy(),
            time=dt_used,
            step=step,
        )

    @abstractmethod
    def step(self) -> SimulationState:
        raise NotImplementedError

    @abstractmethod
    def run(self, steps: int, save_every: int = 0, log_every: int = 0) -> list[SimulationState]:
        raise NotImplementedError