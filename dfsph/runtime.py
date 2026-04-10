from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass(slots=True)
class DamBreakConfig:
    domain_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
    domain_max: tuple[float, float, float] = (1.2, 0.9, 0.7)
    fluid_min: tuple[float, float, float] | None = None
    fluid_max: tuple[float, float, float] | None = None
    dam_break_fill_axis: int = 0
    particle_diameter: float = 0.08
    sampling_spacing: float | None = None
    fluid_block_mode: int = 0
    boundary_sampling_mode: int = 0
    boundary_sample_distance: float | None = None
    boundary_poisson_trials: int = 10
    boundary_poisson_distance_norm: int = 1
    boundary_sampling_seed: int = 12345
    boundary_cache_dir: Optional[str] = ".cache/dfsph_boundaries"
    neighbor_search_backend: str = "kdtree"
    steps_per_z_sort: int = 500
    support_radius: float = 0.16
    neighbor_cell_size_factor: float | None = None
    tree_nsearch_recursion_cap: int = 1000
    density0: float = 1000.0
    dt: float = 0.0015
    gravity: tuple[float, float, float] = (0.0, -9.81, 0.0)
    viscosity: float = 0.02
    boundary_viscosity: float = 0.04
    max_pressure_iterations: int = 32
    max_divergence_iterations: int = 32
    min_pressure_iterations: int = 2
    min_divergence_iterations: int = 1
    max_density_error_percent: float = 0.1
    max_divergence_error_percent: float = 0.2
    jacobi_omega: float = 0.5
    enable_pressure_warmstart: bool = True
    enable_divergence_warmstart: bool = True
    cfl_factor: float = 0.5
    cfl_min_time_step_size: float = 0.0001
    cfl_max_time_step_size: float = 0.005
    output_dir: str = "outputs/dambreak"

    def __post_init__(self) -> None:
        domain_min = np.asarray(self.domain_min, dtype=np.float64)
        domain_max = np.asarray(self.domain_max, dtype=np.float64)
        span = domain_max - domain_min
        axis = int(self.dam_break_fill_axis)
        if axis < 0 or axis > 2:
            raise ValueError("dam_break_fill_axis must be 0, 1, or 2")
        backend = str(self.neighbor_search_backend).lower()
        valid_backends = {"kdtree", "grid", "compactnsearch", "compactgrid", "compact", "treensearch", "tree"}
        if backend not in valid_backends:
            raise ValueError(f"Unsupported neighbor_search_backend: {self.neighbor_search_backend}")
        if self.steps_per_z_sort < 0:
            raise ValueError("steps_per_z_sort must be >= 0")
        if self.neighbor_cell_size_factor is not None and self.neighbor_cell_size_factor <= 0.0:
            raise ValueError("neighbor_cell_size_factor must be > 0")
        if self.tree_nsearch_recursion_cap <= 0:
            raise ValueError("tree_nsearch_recursion_cap must be > 0")

        if self.fluid_min is None:
            self.fluid_min = tuple(domain_min.tolist())

        if self.fluid_max is None:
            fluid_max = domain_max.copy()
            fluid_max[axis] = domain_min[axis] + 0.5 * span[axis]
            self.fluid_max = tuple(fluid_max.tolist())

    @property
    def spacing(self) -> float:
        if self.sampling_spacing is None:
            return self.particle_diameter
        return self.sampling_spacing

    @property
    def fluid_volume(self) -> float:
        return 0.8 * (self.particle_diameter ** 3)

    @property
    def particle_mass(self) -> float:
        return self.density0 * self.fluid_volume

    @property
    def particle_radius(self) -> float:
        return 0.5 * self.particle_diameter

    @property
    def boundary_spacing(self) -> float:
        if self.boundary_sample_distance is None:
            if self.boundary_sampling_mode == 0:
                return self.particle_radius
            return 1.5 * self.particle_radius
        return self.boundary_sample_distance

    @property
    def gravity_vec(self) -> np.ndarray:
        return np.asarray(self.gravity, dtype=np.float64)

    @property
    def output_path(self) -> Path:
        return Path(self.output_dir)

    @property
    def boundary_cache_path(self) -> Path | None:
        if self.boundary_cache_dir is None:
            return None
        return Path(self.boundary_cache_dir)


@dataclass(slots=True)
class SimulationState:
    positions: np.ndarray
    velocities: np.ndarray
    densities: np.ndarray
    time: float
    step: int
