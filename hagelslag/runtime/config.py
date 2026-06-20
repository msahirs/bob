from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass(slots=True)
class DamBreakConfig:
    domain_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
    domain_max: tuple[float, float, float] = (1.2, 0.6, 0.6)
    fluid_min: tuple[float, float, float] | None = None
    fluid_max: tuple[float, float, float] | None = None
    fluid_counts: tuple[int, int, int] | None = None
    dam_break_fill_axis: int = 0
    particle_diameter: float = 0.08
    particle_spacing: tuple[float, float, float] | None = None
    sampling_spacing: float | None = None
    fluid_block_mode: int = 0
    boundary_method: str = "bender2019"
    boundary_sample_distance: float | None = None
    boundary_cache_dir: Optional[str] = ".cache/hagelslag_boundaries"
    boundary_map_resolution: tuple[int, int, int] = (20, 20, 20)
    boundary_map_thickness: float = 0.0
    neighbor_search_backend: str = "compactnsearch"
    neighbor_max_particles_per_cell: int = 16
    boundary_max_particles_per_cell: int = 16
    neighbor_max_pairs_per_particle: int = 24
    boundary_max_pairs_per_particle: int = 96
    # Safety multiplier over the rest-density close-packing bound used to size the
    # fixed-shape neighbor buffers. >= ~1.5 makes overflow physically impossible for
    # incompressible flow; raise it if a violent scene ever reports overflow.
    neighbor_compression_safety: float = 2.0
    jax_device_count: int | None = None
    jax_compilation_cache_dir: Optional[str] = None
    jax_persistent_cache_min_compile_time_secs: float = 0.0
    solver_method: str = "dfsph"
    steps_per_z_sort: int = 1000
    support_radius: float | None = None
    neighbor_cell_size_factor: float | None = None
    tree_nsearch_recursion_cap: int = 1000
    density0: float = 1000.0
    dt: float = 0.0015
    gravity: tuple[float, float, float] = (0.0, -9.81, 0.0)
    viscosity: float = 0.02
    boundary_viscosity: float = 0.04
    max_pressure_iterations: int = 50
    max_divergence_iterations: int = 50
    min_pressure_iterations: int = 2
    min_divergence_iterations: int = 1
    max_density_error_percent: float = 0.5
    max_divergence_error_percent: float = 0.5
    jacobi_omega: float = 0.5
    enable_pressure_warmstart: bool = True
    enable_divergence_warmstart: bool = True
    cfl_factor: float = 0.5
    cfl_min_time_step_size: float = 0.0001
    cfl_max_time_step_size: float = 0.005
    bender_constraint_tolerance: float = 1.0e-6
    bender_constraint_max_iterations: int = 20
    output_dir: str = "outputs/dambreak"

    def __post_init__(self) -> None:
        def _isclose(a: float, b: float) -> bool:
            return bool(np.isclose(a, b, rtol=1.0e-9, atol=1.0e-12))

        domain_min = np.asarray(self.domain_min, dtype=np.float64)
        domain_max = np.asarray(self.domain_max, dtype=np.float64)
        span = domain_max - domain_min
        diam = float(self.particle_diameter)
        if diam <= 0.0:
            raise ValueError("particle_diameter must be > 0")
        axis = int(self.dam_break_fill_axis)
        if axis < 0 or axis > 2:
            raise ValueError("dam_break_fill_axis must be 0, 1, or 2")
        backend = str(self.neighbor_search_backend).lower()
        valid_backends = {"treensearch", "compactnsearch"}
        if backend not in valid_backends:
            raise ValueError(f"Unsupported neighbor_search_backend: {self.neighbor_search_backend}")
        self.neighbor_search_backend = backend
        solver_method = str(self.solver_method).lower()
        valid_solver_methods = {"dfsph"}
        if solver_method not in valid_solver_methods:
            raise ValueError(f"Unsupported solver_method: {self.solver_method}")
        boundary_method = str(self.boundary_method).lower()
        valid_boundary_methods = {"akinci2012", "bender2019"}
        if boundary_method not in valid_boundary_methods:
            raise ValueError(f"Unsupported boundary_method: {self.boundary_method}")
        if self.dt <= 0.0:
            raise ValueError("dt must be > 0")
        if self.viscosity < 0.0:
            raise ValueError("viscosity must be >= 0")
        if self.boundary_viscosity < 0.0:
            raise ValueError("boundary_viscosity must be >= 0")
        if self.bender_constraint_tolerance <= 0.0:
            raise ValueError("bender_constraint_tolerance must be > 0")
        if self.bender_constraint_max_iterations <= 0:
            raise ValueError("bender_constraint_max_iterations must be > 0")
        map_resolution = tuple(int(v) for v in self.boundary_map_resolution)
        if len(map_resolution) != 3 or any(v <= 0 for v in map_resolution):
            raise ValueError("boundary_map_resolution must contain three positive integers")
        self.boundary_map_resolution = map_resolution
        if self.boundary_map_thickness < 0.0:
            raise ValueError("boundary_map_thickness must be >= 0")
        if self.steps_per_z_sort < 0:
            raise ValueError("steps_per_z_sort must be >= 0")
        if self.neighbor_cell_size_factor is not None and self.neighbor_cell_size_factor <= 0.0:
            raise ValueError("neighbor_cell_size_factor must be > 0")
        if self.neighbor_max_particles_per_cell <= 0:
            raise ValueError("neighbor_max_particles_per_cell must be > 0")
        if self.boundary_max_particles_per_cell <= 0:
            raise ValueError("boundary_max_particles_per_cell must be > 0")
        if self.neighbor_max_pairs_per_particle <= 0:
            raise ValueError("neighbor_max_pairs_per_particle must be > 0")
        if self.boundary_max_pairs_per_particle <= 0:
            raise ValueError("boundary_max_pairs_per_particle must be > 0")
        if self.jax_device_count is not None and self.jax_device_count <= 0:
            raise ValueError("jax_device_count must be > 0")
        if self.jax_persistent_cache_min_compile_time_secs < 0.0:
            raise ValueError("jax_persistent_cache_min_compile_time_secs must be >= 0")
        if self.tree_nsearch_recursion_cap <= 0:
            raise ValueError("tree_nsearch_recursion_cap must be > 0")
        if self.fluid_min is None:
            # Mirror the SPlisHSPlasH dam-break scene layout more closely:
            # keep the block one particle diameter off the left/bottom walls,
            # and do not fill the full depth of the container.
            fluid_min = domain_min.copy()
            fluid_min[0] += diam
            fluid_min[1] += diam
            fluid_min[2] += span[2] / 6.0
            self.fluid_min = tuple(fluid_min.tolist())

        if self.fluid_max is None:
            fluid_min = np.asarray(self.fluid_min, dtype=np.float64)
            fluid_span = np.array(
                (
                    0.25 * span[0],
                    span[1] / 3.0,
                    2.0 * span[2] / 3.0,
                ),
                dtype=np.float64,
            )
            fluid_max = fluid_min + fluid_span
            self.fluid_max = tuple(fluid_max.tolist())

        fluid_min = np.asarray(self.fluid_min, dtype=np.float64)
        fluid_max = np.asarray(self.fluid_max, dtype=np.float64)
        if np.any(fluid_min < domain_min) or np.any(fluid_max > domain_max):
            raise ValueError("fluid block must lie inside the simulation domain")
        if self.fluid_counts is not None:
            counts = tuple(int(v) for v in self.fluid_counts)
            if len(counts) != 3 or any(v <= 0 for v in counts):
                raise ValueError("fluid_counts must contain three positive integers")
            self.fluid_counts = counts
            fluid_extent = fluid_max - fluid_min
            axis_spacing = fluid_extent / (np.asarray(counts, dtype=np.float64) + 1.0)
            if np.any(axis_spacing <= 0.0):
                raise ValueError("fluid block extent must be positive in all axes when fluid_counts is set")
            spacing_tuple = (float(axis_spacing[0]), float(axis_spacing[1]), float(axis_spacing[2]))
            reference_spacing = min(spacing_tuple)
            self.particle_spacing = spacing_tuple
            self.particle_diameter = reference_spacing
            self.sampling_spacing = reference_spacing
            expected_support = 2.0 * reference_spacing
            if self.support_radius is not None and not _isclose(float(self.support_radius), expected_support):
                raise ValueError(
                    "support_radius must equal 2 * particle_diameter derived from fluid_counts"
                )
            # SPlisHSPlasH convention for cubic-kernel neighborhood search: h = 4r = 2d.
            self.support_radius = expected_support
        else:
            if self.sampling_spacing is not None and self.sampling_spacing <= 0.0:
                raise ValueError("sampling_spacing must be > 0")
            expected_support = 2.0 * self.particle_diameter
            if self.support_radius is None:
                self.support_radius = expected_support
            else:
                if not _isclose(float(self.support_radius), expected_support):
                    raise ValueError("support_radius must equal 2 * particle_diameter")
                self.support_radius = float(self.support_radius)

        if self.boundary_sample_distance is not None and self.boundary_sample_distance <= 0.0:
            raise ValueError("boundary_sample_distance must be > 0")
        if self.boundary_sample_distance is not None and not _isclose(
            float(self.boundary_sample_distance),
            float(self.particle_diameter),
        ):
            raise ValueError("boundary_sample_distance must equal particle_diameter")
        self.boundary_sample_distance = self.particle_diameter

        if self.neighbor_compression_safety <= 0.0:
            raise ValueError("neighbor_compression_safety must be > 0")
        # The fixed-shape fluid neighbour buffers are sized authoritatively from the
        # deterministic close-packing bound (search.jax_utils) scaled by the single
        # neighbor_compression_safety knob. Any value carried in the scene config is
        # ignored: capacity is a function of the physics, not user-tweakable cruft.
        from ..search.jax_utils import (
            deterministic_cell_capacity,
            deterministic_pairs_per_particle,
        )

        support_radius = float(self.support_radius)
        self.neighbor_max_particles_per_cell = deterministic_cell_capacity(
            support_radius, self.spacing_vec, self.neighbor_compression_safety
        )
        self.neighbor_max_pairs_per_particle = deterministic_pairs_per_particle(
            support_radius, self.spacing_vec, self.neighbor_compression_safety
        )

    @property
    def spacing(self) -> float:
        if self.sampling_spacing is None:
            return self.particle_diameter
        return self.sampling_spacing

    @property
    def spacing_vec(self) -> tuple[float, float, float]:
        if self.particle_spacing is None:
            spacing = self.spacing
            return (spacing, spacing, spacing)
        return self.particle_spacing

    @property
    def fluid_volume(self) -> float:
        sx, sy, sz = self.spacing_vec
        return 0.8 * sx * sy * sz

    @property
    def particle_mass(self) -> float:
        return self.density0 * self.fluid_volume

    @property
    def particle_radius(self) -> float:
        return 0.5 * self.particle_diameter

    @property
    def boundary_spacing(self) -> float:
        value = self.boundary_sample_distance
        if value is None:
            raise RuntimeError("boundary_sample_distance must be initialized in __post_init__")
        return value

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
