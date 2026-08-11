from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True, slots=True)
class BoxFluidGeometry:
    minimum: tuple[float, float, float]
    maximum: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class SphereFluidGeometry:
    center: tuple[float, float, float]
    radius: float


@dataclass(frozen=True, slots=True)
class CylinderFluidGeometry:
    center: tuple[float, float, float]
    axis: tuple[float, float, float]
    radius: float
    half_height: float


@dataclass(frozen=True, slots=True)
class BooleanFluidGeometry:
    first: "FluidGeometry"
    second: "FluidGeometry"
    operation: str


FluidGeometry = (
    BoxFluidGeometry
    | SphereFluidGeometry
    | CylinderFluidGeometry
    | BooleanFluidGeometry
)


@dataclass(frozen=True, slots=True)
class BoundaryMapData:
    box_min: object
    box_max: object
    domain_min: object
    domain_max: object
    resolution: object
    cell_size: object
    inverse_cell_size: object
    cells: object
    signed_distance: object
    boundary_volume: object
    support_radius: float
    particle_radius: float
    thickness: float = 0.0
    solid_inside: bool = True
    closed_faces: tuple[bool, bool, bool, bool, bool, bool] = (
        True, True, True, True, True, True
    )
    contact_geometry_kind: int = 1


@dataclass(frozen=True, slots=True)
class BoxGeometry:
    size: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class SampledVolumeGeometry:
    boundary_map: BoundaryMapData
    surface_points: object
    surface_weights: object
    volume: float
    inertia_per_density: object
    pair_contact_points: object | None = None
    pair_contact_weights: object | None = None


RigidGeometry = BoxGeometry | SampledVolumeGeometry


@dataclass(frozen=True, slots=True)
class RigidBodyDefinition:
    geometry: RigidGeometry
    center: tuple[float, float, float]
    density: float
    rotation: tuple[tuple[float, float, float], ...] | None = None
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    angular_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)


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
    fluid_geometry: FluidGeometry | None = None
    boundary_method: str = "bender2019"
    boundary_sample_distance: float | None = None
    boundary_map_resolution: tuple[int, int, int] = (20, 20, 20)
    boundary_map_thickness: float = 0.0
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
    kernel_method: str = "cubic"
    max_viscosity_iterations: int = 50
    max_viscosity_error: float = 0.01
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
    rigid_bodies: tuple[RigidBodyDefinition, ...] = ()
    output_dir: str = "outputs/dambreak"

    def __post_init__(self) -> None:
        if len(self.domain_min) != 3 or len(self.domain_max) != 3:
            raise ValueError("domain bounds must contain three values")
        if any(float(lower) >= float(upper) for lower, upper in zip(self.domain_min, self.domain_max)):
            raise ValueError("domain_min must be below domain_max")
        if self.particle_diameter <= 0.0:
            raise ValueError("particle_diameter must be > 0")
        boundary_method = str(self.boundary_method).lower()
        valid_boundary_methods = {"akinci2012", "bender2019"}
        if boundary_method not in valid_boundary_methods:
            raise ValueError(f"Unsupported boundary_method: {self.boundary_method}")
        for definition in self.rigid_bodies:
            if definition.density <= 0.0:
                raise ValueError("rigid-body density must be positive")
        if self.dt <= 0.0:
            raise ValueError("dt must be > 0")
        if self.viscosity < 0.0:
            raise ValueError("viscosity must be >= 0")
        if self.boundary_viscosity < 0.0:
            raise ValueError("boundary_viscosity must be >= 0")
        self.viscosity_method = self.viscosity_method.lower()
        if self.viscosity_method not in {
            "none",
            "standard",
            "bender2017",
            "weiler2018",
        }:
            raise ValueError(f"Unsupported viscosity_method: {self.viscosity_method}")
        self.kernel_method = self.kernel_method.lower()
        if self.kernel_method not in {"cubic", "precomputed_cubic"}:
            raise ValueError(f"Unsupported kernel_method: {self.kernel_method}")
        if self.max_viscosity_iterations <= 0:
            raise ValueError("max_viscosity_iterations must be > 0")
        if self.max_viscosity_error <= 0.0:
            raise ValueError("max_viscosity_error must be > 0")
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
        if self.fluid_min is not None and len(self.fluid_min) != 3:
            raise ValueError("fluid_min must contain three values")
        if self.fluid_max is not None and len(self.fluid_max) != 3:
            raise ValueError("fluid_max must contain three values")
        if self.fluid_counts is not None:
            counts = tuple(int(v) for v in self.fluid_counts)
            if len(counts) != 3 or any(v <= 0 for v in counts):
                raise ValueError("fluid_counts must contain three positive integers")
            if self.sim2d and counts[2] != 1:
                raise ValueError("sim2d requires fluid_counts[2] == 1")
            self.fluid_counts = counts
        if self.particle_spacing is not None:
            spacing = tuple(float(value) for value in self.particle_spacing)
            if len(spacing) != 3 or any(value <= 0.0 for value in spacing):
                raise ValueError("particle_spacing must contain three positive values")
            self.particle_spacing = spacing
        if self.sampling_spacing is not None and self.sampling_spacing <= 0.0:
            raise ValueError("sampling_spacing must be > 0")
        if self.support_radius is not None and self.support_radius <= 0.0:
            raise ValueError("support_radius must be > 0")
        if self.boundary_sample_distance is not None and self.boundary_sample_distance <= 0.0:
            raise ValueError("boundary_sample_distance must be > 0")
        self.output_dir = _clean_path_string(self.output_dir) or ""

    @property
    def output_path(self) -> Path:
        return Path(self.output_dir)
