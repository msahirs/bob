from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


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
    # Centre as a function of time. A body with a path follows it whatever the
    # fluid does; its density is not used. `center` must be path(0).
    path: Callable[[float], tuple[float, float, float]] | None = None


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
    # SPlisHSPlasH Simulation::m_stepsPerZSort default.
    steps_per_z_sort: int = 500
    support_radius: float | None = None
    density0: float = 1000.0
    dt: float = 0.0015
    gravity: tuple[float, float, float] = (0.0, -9.81, 0.0)
    # Kinematic viscosity, in m^2/s. The default is far above water's ~1e-6: at
    # coarse resolution it acts as numerical damping.
    # boundary_viscosity / viscosity scales the tangential wall coupling of
    # "takahashi2015", and of "weiler2018" with scheme="divergence_free": 1 is
    # no-slip, 0 free-slip. "standard", and "weiler2018" with scheme="dfsph",
    # hold no-slip at the fluid viscosity and ignore it.
    viscosity: float = 1.0e-2
    boundary_viscosity: float = 0.0
    viscosity_method: str = "standard"
    vorticity_method: str = "none"
    vorticity_refinement_coefficient: float = 1.0
    vorticity_kinematic_viscosity: float = 0.05
    kernel_method: str = "precomputed_cubic"
    # Linearized RKPM gradient correction (Westhofen, Jeske & Bender, SCA
    # 2023, "A comparison of linear consistent correction methods for
    # first-order SPH derivatives", Eq. 29-34). Opt-in and off by default.
    # Corrects the neighborhood-deficiency error in the SPH gradient used by
    # viscosity, vorticity and the boundary pressure force; the fluid-fluid
    # pressure force keeps the plain gradient.
    gradient_correction: bool = False
    max_viscosity_iterations: int = 100
    max_viscosity_error: float = 1.0e-2
    weiler_tangential_distance_factor: float = 0.5
    max_pressure_iterations: int = 100
    max_divergence_iterations: int = 100
    min_pressure_iterations: int = 2
    min_divergence_iterations: int = 1
    # DFSPH paper / supplied SPlisHSPlasH defaults: maintain average density
    # error below 0.01% and the density change induced by divergence below
    # 0.1%.  Both solvers additionally clamp negative stiffness to zero.
    max_density_error_percent: float = 0.01
    # Mean relative volume change per step in percent. None selects 0.1 for
    # "dfsph" and 0.01 for "divergence_free", whose single projection is the
    # whole pressure solve; it also solves to a relative error of 0.1,
    # whatever this tolerance is.
    max_divergence_error_percent: float | None = None
    jacobi_omega: float = 0.5
    # "dfsph": Bender & Koschier's two Jacobi solves, both writing velocity.
    # "divergence_free": one exact divergence-free projection (preconditioned
    # CG, mirrored wall pressure) and a density constraint that moves positions
    # only. The divergence tolerance and iteration limits apply to the former,
    # the density/pressure ones to the latter. Not differentiable.
    scheme: str = "dfsph"
    # Weight of the new half step in the projected velocity of
    # "divergence_free" in domains without a free surface: 0.5 conserves energy
    # exactly but lets the pressure ring between steps, 1.0 is first order.
    projection_theta: float = 0.6
    enable_pressure_warmstart: bool = True
    enable_divergence_warmstart: bool = True
    # Whether the fluid has a free surface. With one, incompressibility is a
    # unilateral condition -- the fluid resists compression but nothing holds
    # it in tension -- so DFSPH clamps the pressure to p >= 0 and counts only
    # compression as error, which is what SPlisHSPlasH does and what every
    # scene it ships needs. A closed, fully submerged domain has no free
    # surface: the constraint is two-sided, the pressure is fixed only up to a
    # constant, and clamping it forbids solutions that genuinely need tension
    # (a lid-driven cavity's upstream top corner, for one, which otherwise
    # voids out).
    free_surface: bool = True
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
        if self.density0 <= 0.0:
            raise ValueError("density0 must be > 0")
        if self.cfl_factor <= 0.0:
            raise ValueError("cfl_factor must be > 0")
        if not 0.0 < self.cfl_min_time_step_size <= self.cfl_max_time_step_size:
            raise ValueError(
                "cfl_min_time_step_size must be > 0 and at most cfl_max_time_step_size"
            )
        if self.max_pressure_iterations <= 0 or self.max_divergence_iterations <= 0:
            raise ValueError("maximum solver iterations must be > 0")
        if self.viscosity < 0.0:
            raise ValueError("viscosity must be >= 0")
        if self.boundary_viscosity < 0.0:
            raise ValueError("boundary_viscosity must be >= 0")
        self.scheme = self.scheme.lower()
        if self.scheme not in {"dfsph", "divergence_free"}:
            raise ValueError(f"Unsupported scheme: {self.scheme}")
        if self.max_divergence_error_percent is None:
            self.max_divergence_error_percent = (
                0.01 if self.scheme == "divergence_free" else 0.1
            )
        if not 0.5 <= self.projection_theta <= 1.0:
            raise ValueError("projection_theta must be in [0.5, 1]")
        self.viscosity_method = self.viscosity_method.lower()
        if self.viscosity_method not in {
            "none",
            "standard",
            "bender2017",
            "weiler2018",
            "takahashi2015",
        }:
            raise ValueError(f"Unsupported viscosity_method: {self.viscosity_method}")
        self.vorticity_method = self.vorticity_method.lower()
        if self.vorticity_method not in {"none", "liu2021"}:
            raise ValueError(f"Unsupported vorticity_method: {self.vorticity_method}")
        if self.vorticity_refinement_coefficient < 0.0:
            raise ValueError("vorticity_refinement_coefficient must be >= 0")
        if self.vorticity_kinematic_viscosity < 0.0:
            raise ValueError("vorticity_kinematic_viscosity must be >= 0")
        self.kernel_method = self.kernel_method.lower()
        if self.kernel_method not in {"cubic", "precomputed_cubic"}:
            raise ValueError(f"Unsupported kernel_method: {self.kernel_method}")
        if self.max_viscosity_iterations <= 0:
            raise ValueError("max_viscosity_iterations must be > 0")
        if self.max_viscosity_error <= 0.0:
            raise ValueError("max_viscosity_error must be > 0")
        if self.weiler_tangential_distance_factor <= 0.0:
            raise ValueError("weiler_tangential_distance_factor must be > 0")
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
        self.output_dir = str(self.output_dir).replace("\\", "/")
