from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy as np

if TYPE_CHECKING:
    from ..boundaries.rigid_geometry import RigidBodyDefinition


def _clean_path_string(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    return str(value).replace("\\", "/")


@dataclass(slots=True)
class DamBreakConfig:
    domain_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
    domain_max: tuple[float, float, float] = (1.2, 0.6, 0.6)
    fluid_min: tuple[float, float, float] | None = None
    fluid_max: tuple[float, float, float] | None = None
    fluid_counts: tuple[int, int, int] | None = None
    particle_diameter: float = 0.08
    particle_spacing: tuple[float, float, float] | None = None
    sampling_spacing: float | None = None
    fluid_block_mode: int = 0
    boundary_method: str = "bender2019"
    boundary_sample_distance: float | None = None
    boundary_cache_dir: Optional[str] = None
    boundary_map_resolution: tuple[int, int, int] = (20, 20, 20)
    boundary_map_thickness: float = 0.0
    jax_compilation_cache_dir: Optional[str] = None
    jax_persistent_cache_min_compile_time_secs: float = 0.0
    solver_method: str = "dfsph"
    # Mirrors SPlisHSPlasH Simulation::setSim2D. Storage remains [N, 3], but
    # the numerical model evolves the x/y plane and keeps z at zero.
    sim2d: bool = False
    # Deliberately NOT SPlisHSPlasH's m_stepsPerZSort = 500 (Simulation.cpp:84).
    # Measured at 216k particles, 400 steps, median over every step (noise floor
    # ~2% on TOTAL, established by repeat runs):
    #     z-sort never :  search 56.6   bndry 24.0   TOTAL 217.2 ms
    #     z-sort / 100 :  search 51.6   bndry 47.5   TOTAL 239.2 ms
    # Z-ordering does speed the neighbour gather up ~10%, but it roughly doubles
    # the Bender2019 boundary phase and loses ~9% overall.  The volume map is
    # indexed lexicographically (cell = mi.x + res.x*(mi.y + res.y*mi.z)), so the
    # particles' original creation order -- a lexicographic lattice -- is already
    # near-optimal for it, and Morton order scrambles exactly that.
    # Caveat: measured from a freshly-ordered lattice, which favours not sorting.
    # Sorting should become more attractive once a long run has mixed particles;
    # re-measure over a full run before raising this.
    steps_per_z_sort: int = 1000
    support_radius: float | None = None
    density0: float = 1000.0
    dt: float = 0.0015
    gravity: tuple[float, float, float] = (0.0, -9.81, 0.0)
    # Standard (XSPH) artificial-viscosity coefficient. NOTE: this is a numerical
    # damping constant, not water's physical kinematic viscosity (~1e-6 m^2/s) --
    # the XSPH coefficient is only proportional to, not equal to, physical
    # viscosity. boundary_viscosity drives the no-slip wall friction: it is
    # applied via SPlisHSPlasH's tangential 4-sample volume-map formulation
    # (Viscosity_Standard), which resists sliding along the wall. Set equal to the
    # fluid viscosity for approximate no-slip.
    viscosity: float = 1.0e-3
    boundary_viscosity: float = 1.0e-3
    viscosity_method: str = "standard"
    max_pressure_iterations: int = 100
    max_divergence_iterations: int = 100
    min_pressure_iterations: int = 2
    min_divergence_iterations: int = 1
    # DFSPH paper / supplied SPlisHSPlasH defaults: maintain average density
    # error below 0.01% and the density change induced by divergence below
    # 0.1%.  Both solvers additionally clamp negative stiffness to zero.
    max_density_error_percent: float = 0.01
    max_divergence_error_percent: float = 0.1
    jacobi_omega: float = 0.5
    enable_pressure_warmstart: bool = True
    enable_divergence_warmstart: bool = True
    cfl_factor: float = 0.5
    cfl_min_time_step_size: float = 0.0001
    cfl_max_time_step_size: float = 0.005
    bender_constraint_tolerance: float = 1.0e-5
    bender_constraint_max_iterations: int = 100
    rigid_bodies: tuple["RigidBodyDefinition", ...] = ()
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
        solver_method = str(self.solver_method).lower()
        if not solver_method:
            raise ValueError("solver_method must be non-empty")
        # Solver implementations are registered lazily in solvers.registry.
        # Keeping this scene/configuration object method-agnostic means a new
        # SPH method can be installed without editing runtime configuration.
        self.solver_method = solver_method
        boundary_method = str(self.boundary_method).lower()
        valid_boundary_methods = {"akinci2012", "bender2019"}
        if boundary_method not in valid_boundary_methods:
            raise ValueError(f"Unsupported boundary_method: {self.boundary_method}")
        if self.rigid_bodies and boundary_method != "bender2019":
            raise ValueError("rigid_bodies requires boundary_method='bender2019'")
        for definition in self.rigid_bodies:
            if definition.density <= 0.0:
                raise ValueError("rigid-body density must be positive")
            local_min_raw, local_max_raw = definition.geometry.local_bounds_host()
            local_min = np.asarray(local_min_raw, dtype=np.float64)
            local_max = np.asarray(local_max_raw, dtype=np.float64)
            corners = np.asarray(
                [[x, y, z] for x in (local_min[0], local_max[0])
                 for y in (local_min[1], local_max[1])
                 for z in (local_min[2], local_max[2])],
                dtype=np.float64,
            )
            rotation = np.eye(3, dtype=np.float64) if definition.rotation is None else np.asarray(definition.rotation)
            world_corners = corners @ rotation.T + np.asarray(definition.center, dtype=np.float64)
            if np.any(world_corners < domain_min) or np.any(world_corners > domain_max):
                raise ValueError("rigid body must start fully inside the boundary domain")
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
        if self.jax_persistent_cache_min_compile_time_secs < 0.0:
            raise ValueError("jax_persistent_cache_min_compile_time_secs must be >= 0")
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
            if self.sim2d and counts[2] != 1:
                raise ValueError("sim2d requires fluid_counts[2] == 1")
            self.fluid_counts = counts
            fluid_extent = fluid_max - fluid_min
            axis_spacing = fluid_extent / (np.asarray(counts, dtype=np.float64) + 1.0)
            if self.sim2d:
                axis_spacing[2] = min(axis_spacing[0], axis_spacing[1])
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
        self.output_dir = _clean_path_string(self.output_dir) or ""
        self.boundary_cache_dir = _clean_path_string(self.boundary_cache_dir)
        self.jax_compilation_cache_dir = _clean_path_string(self.jax_compilation_cache_dir)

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
        # SPlisHSPlasH FluidModel::initMasses: V = 0.8*d^3.  The 0.8 is NOT an
        # optional startup heuristic -- it is the volume fraction the Bender2019
        # volume map is calibrated against.  _build_boundary_volume_nodes scales
        # the boundary volume integral by the same 0.8, so dropping it here (and
        # only here) leaves the wall contributing ~13% less density than the
        # fluid does for the same geometry.  Particles then have to pack closer
        # to a wall than to each other to reach rho0, which is what destabilises
        # the solver on boundary contact.  Both factors must agree; keep them at
        # SPlisHSPlasH's value.  A rest lattice therefore starts at 0.8*rho0 and
        # settles, which also avoids a pressure shock on the first step.
        return 0.8 * sx * sy if self.sim2d else 0.8 * sx * sy * sz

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
    def output_path(self) -> Path:
        return Path(self.output_dir)

    @property
    def boundary_cache_path(self) -> Path | None:
        if self.boundary_cache_dir is None:
            return None
        return Path(self.boundary_cache_dir)


@dataclass(slots=True)
class RigidBodySimulationConfig:
    """Configuration for rigid-only dynamics.

    This intentionally contains no fluid, particle, pressure, viscosity, or
    neighbour-search settings. Contact geometry is supplied directly by each
    rigid-body definition.
    """

    domain_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
    domain_max: tuple[float, float, float] = (1.0, 1.5, 0.6)
    dt: float = 0.002
    gravity: tuple[float, float, float] = (0.0, -9.81, 0.0)
    contact_tolerance: float = 1.0e-5
    contact_max_iterations: int = 100
    jax_compilation_cache_dir: Optional[str] = None
    jax_persistent_cache_min_compile_time_secs: float = 0.0
    rigid_bodies: tuple["RigidBodyDefinition", ...] = ()
    output_dir: str = "outputs/rigid_blocks"

    def __post_init__(self) -> None:
        domain_min = tuple(float(value) for value in self.domain_min)
        domain_max = tuple(float(value) for value in self.domain_max)
        for definition in self.rigid_bodies:
            if definition.density <= 0.0:
                raise ValueError("rigid-body density must be positive")
            local_min, local_max = definition.geometry.local_bounds_host()
            rotation = definition.rotation or (
                (1.0, 0.0, 0.0),
                (0.0, 1.0, 0.0),
                (0.0, 0.0, 1.0),
            )
            for corner in (
                (x, y, z)
                for x in (local_min[0], local_max[0])
                for y in (local_min[1], local_max[1])
                for z in (local_min[2], local_max[2])
            ):
                world = tuple(
                    float(definition.center[axis])
                    + sum(float(rotation[axis][component]) * float(corner[component]) for component in range(3))
                    for axis in range(3)
                )
                if any(world[axis] < domain_min[axis] or world[axis] > domain_max[axis] for axis in range(3)):
                    raise ValueError("rigid body must start fully inside the boundary domain")
        if self.dt <= 0.0:
            raise ValueError("dt must be > 0")
        if self.contact_tolerance <= 0.0:
            raise ValueError("contact_tolerance must be > 0")
        if self.contact_max_iterations <= 0:
            raise ValueError("contact_max_iterations must be > 0")
        if self.jax_persistent_cache_min_compile_time_secs < 0.0:
            raise ValueError("jax_persistent_cache_min_compile_time_secs must be >= 0")
        self.output_dir = _clean_path_string(self.output_dir) or ""
        self.jax_compilation_cache_dir = _clean_path_string(self.jax_compilation_cache_dir)

    @property
    def output_path(self) -> Path:
        return Path(self.output_dir)
