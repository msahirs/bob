from __future__ import annotations

from dataclasses import replace
from importlib import import_module
from time import perf_counter

import numpy as np

from . import _openmp_defaults
from .config import (
    BooleanFluidGeometry,
    BoxFluidGeometry,
    BoxGeometry,
    CylinderFluidGeometry,
    DamBreakConfig,
    SampledVolumeGeometry,
    SphereFluidGeometry,
)
from .report import DFSPHStepReport, SolverIterationReport
from .state import SimulationState


def _matrix_entries(matrix) -> tuple[float, ...]:
    if matrix is None:
        return (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    rows = tuple(matrix)
    if len(rows) == 9 and not hasattr(rows[0], "__iter__"):
        return tuple(float(value) for value in rows)
    entries = tuple(float(value) for row in rows for value in row)
    if len(entries) != 9:
        raise ValueError("rotation and inertia matrices must contain nine values")
    return entries


def _load_native_solver(precision: str):
    # Must run before the extension module is imported: the OpenMP runtime
    # reads its environment once, when it first initialises.
    _openmp_defaults.apply()
    return import_module(f".sim._native_{precision}", package=__package__)


def _native_fluid_geometry(native, geometry):
    if geometry is None:
        return None
    if isinstance(geometry, BoxFluidGeometry):
        return native.BoxGeometry(geometry.minimum, geometry.maximum)
    if isinstance(geometry, SphereFluidGeometry):
        return native.SphereGeometry(geometry.center, geometry.radius)
    if isinstance(geometry, CylinderFluidGeometry):
        return native.CylinderGeometry(
            geometry.center, geometry.axis, geometry.radius, geometry.half_height
        )
    if isinstance(geometry, BooleanFluidGeometry):
        operations = {
            "union": native.BooleanOperation.Union,
            "intersection": native.BooleanOperation.Intersection,
            "difference": native.BooleanOperation.Difference,
        }
        return native.BooleanGeometry(
            _native_fluid_geometry(native, geometry.first),
            _native_fluid_geometry(native, geometry.second),
            operations[geometry.operation.lower()],
        )
    raise TypeError(f"Unsupported fluid geometry: {type(geometry).__name__}")


def _native_boundary_map(native, data, geometry: SampledVolumeGeometry):
    boundary_map = native.BenderBoundaryMap()
    boundary_map.box_min = data.box_min
    boundary_map.box_max = data.box_max
    boundary_map.domain_min = data.domain_min
    boundary_map.domain_max = data.domain_max
    boundary_map.resolution = data.resolution
    boundary_map.cell_size = data.cell_size
    boundary_map.inverse_cell_size = data.inverse_cell_size
    boundary_map.cells = data.cells
    boundary_map.signed_distance = data.signed_distance
    boundary_map.boundary_volume = data.boundary_volume
    boundary_map.support_radius = data.support_radius
    boundary_map.particle_radius = data.particle_radius
    boundary_map.thickness = data.thickness
    boundary_map.solid_inside = data.solid_inside
    boundary_map.closed_faces = data.closed_faces
    boundary_map.contact_geometry_kind = data.contact_geometry_kind
    boundary_map.contact_local_points = geometry.surface_points
    boundary_map.contact_weights = geometry.surface_weights
    boundary_map.pair_contact_local_points = (
        geometry.surface_points
        if geometry.pair_contact_points is None
        else geometry.pair_contact_points
    )
    boundary_map.pair_contact_weights = (
        geometry.surface_weights
        if geometry.pair_contact_weights is None
        else geometry.pair_contact_weights
    )
    return boundary_map


class DFSPH:
    """Thin owner of the native C++ DFSPH simulation."""

    def __init__(self, config: DamBreakConfig, *, precision: str = "f32"):
        self.config = replace(config)
        self._native = _load_native_solver(precision)
        scene = self._scene_parameters()
        resolved_scene = self._native.resolve_dam_break_scene(scene)
        dynamic_bodies = self._dynamic_bodies(resolved_scene)
        self._simulation = self._native.create_dfsph_simulation(
            scene, dynamic_bodies, self._dfsph_parameters()
        )
        self._resolved_scene = resolved_scene
        self.last_step_report: DFSPHStepReport | None = None
        self.last_step_stats: dict[str, float] = {}
        self._time = 0.0
        self._step_offset = 0
        self._closed = False

    @classmethod
    def create_with_boundary_bodies(
        cls,
        config: DamBreakConfig,
        boundary_body_builder,
        *,
        precision: str = "f32",
    ) -> "DFSPH":
        """Create DFSPH from boundary bodies assembled through native APIs.

        The callback receives the loaded native module and the resolved scene.
        It performs scene composition only; sampling and numerics remain C++.
        """
        instance = cls.__new__(cls)
        instance.config = replace(config)
        instance._native = _load_native_solver(precision)
        scene = instance._scene_parameters()
        instance._resolved_scene = instance._native.resolve_dam_break_scene(scene)
        boundary_bodies = boundary_body_builder(
            instance._native, instance._resolved_scene
        )
        instance._simulation = (
            instance._native.create_dfsph_simulation_with_boundaries(
                scene, boundary_bodies, instance._dfsph_parameters()
            )
        )
        instance.last_step_report = None
        instance.last_step_stats = {}
        instance._time = 0.0
        instance._paths = {}
        # __new__ bypasses __init__, so every field __init__ establishes has to
        # be set here too. step_index subtracts this, so leaving it unset makes
        # the property raise for any scene built this way that skips the
        # rest-state relaxation (which is what otherwise assigns it).
        instance._step_offset = 0
        instance._closed = False
        return instance

    def _simulation_parameters(self):
        parameters = self._native.SimulationParameters()
        parameters.support_radius = float(self.config.support_radius or 0.0)
        parameters.rest_density = float(self.config.density0)
        parameters.viscosity = float(self.config.viscosity)
        parameters.boundary_viscosity = float(self.config.boundary_viscosity)
        parameters.boundary_contact_tolerance = float(
            self.config.bender_constraint_tolerance
        )
        parameters.maximum_boundary_contact_iterations = int(
            self.config.bender_constraint_max_iterations
        )
        parameters.particle_diameter = float(self.config.particle_diameter)
        parameters.cfl_factor = float(self.config.cfl_factor)
        parameters.minimum_time_step_size = float(
            self.config.cfl_min_time_step_size
        )
        parameters.maximum_time_step_size = float(
            self.config.cfl_max_time_step_size
        )
        parameters.sort_interval = int(self.config.steps_per_z_sort)
        viscosity_methods = {
            "none": self._native.ViscosityMethod.Disabled,
            "standard": self._native.ViscosityMethod.Standard,
            "bender2017": self._native.ViscosityMethod.Bender2017,
            "weiler2018": self._native.ViscosityMethod.Weiler2018,
            "takahashi2015": self._native.ViscosityMethod.Takahashi2015,
            "morris1997": self._native.ViscosityMethod.Morris1997,
        }
        parameters.viscosity_method = viscosity_methods[
            self.config.viscosity_method.lower()
        ]
        vorticity_methods = {
            "none": self._native.VorticityMethod.Disabled,
            "liu2021": self._native.VorticityMethod.Liu2021,
        }
        parameters.vorticity.method = vorticity_methods[
            self.config.vorticity_method.lower()
        ]
        parameters.vorticity.refinement_coefficient = float(
            self.config.vorticity_refinement_coefficient
        )
        parameters.vorticity.kinematic_viscosity = float(
            self.config.vorticity_kinematic_viscosity
        )
        kernel_methods = {
            "cubic": self._native.KernelMethod.Cubic,
            "precomputed_cubic": self._native.KernelMethod.PrecomputedCubic,
        }
        parameters.kernel_method = kernel_methods[self.config.kernel_method]
        parameters.maximum_viscosity_iterations = int(
            self.config.max_viscosity_iterations
        )
        parameters.maximum_viscosity_error = float(self.config.max_viscosity_error)
        parameters.weiler_tangential_distance_factor = float(
            self.config.weiler_tangential_distance_factor
        )
        parameters.gradient_correction_enabled = bool(
            self.config.gradient_correction
        )
        parameters.gravity = self.config.gravity
        return parameters

    def _scene_parameters(self):
        scene = self._native.DamBreakSceneParameters()
        scene.domain_minimum = self.config.domain_min
        scene.domain_maximum = self.config.domain_max
        if self.config.fluid_min is not None:
            scene.fluid_minimum = self.config.fluid_min
            scene.has_fluid_minimum = True
        if self.config.fluid_max is not None:
            scene.fluid_maximum = self.config.fluid_max
            scene.has_fluid_maximum = True
        if self.config.fluid_geometry is not None:
            scene.fluid_geometry = _native_fluid_geometry(
                self._native, self.config.fluid_geometry
            )
        if self.config.fluid_counts is not None:
            scene.fluid_particle_counts = self.config.fluid_counts
            scene.has_fluid_particle_counts = True
        if self.config.particle_spacing is not None:
            scene.particle_spacing = self.config.particle_spacing
            scene.has_particle_spacing = True
        if self.config.sampling_spacing is not None:
            scene.sampling_spacing = self.config.sampling_spacing
            scene.has_sampling_spacing = True
        sampling_modes = (
            self._native.VolumeSamplingMode.Cubic,
            self._native.VolumeSamplingMode.Staggered,
            self._native.VolumeSamplingMode.HexagonalClosePacked,
        )
        scene.volume_sampling_mode = sampling_modes[self.config.fluid_block_mode]
        boundary_methods = {
            "akinci2012": self._native.BoundaryHandlingMethod.Akinci2012,
            "bender2019": self._native.BoundaryHandlingMethod.Bender2019,
        }
        scene.boundary_handling_method = boundary_methods[
            self.config.boundary_method.lower()
        ]
        if self.config.boundary_sample_distance is not None:
            scene.boundary_particle_spacing = self.config.boundary_sample_distance
            scene.has_boundary_particle_spacing = True
        scene.boundary_map_resolution = self.config.boundary_map_resolution
        scene.boundary_map_thickness = self.config.boundary_map_thickness
        scene.simulation_parameters = self._simulation_parameters()
        scene.initial_time_step_size = self.config.dt
        scene.simulation_2d = self.config.sim2d
        return scene

    def _dynamic_bodies(self, resolved_scene):
        bodies = []
        # The container is body 0, so these are counted from 1.
        self._paths = {
            index: definition.path
            for index, definition in enumerate(self.config.rigid_bodies, start=1)
            if definition.path is not None
        }
        for definition in self.config.rigid_bodies:
            rigid_body = self._native.RigidBodyParameters()
            rigid_body.position = definition.center
            rigid_body.rotation = _matrix_entries(definition.rotation)
            rigid_body.velocity = definition.velocity
            rigid_body.angular_velocity = definition.angular_velocity
            if isinstance(definition.geometry, BoxGeometry):
                bodies.append(
                    self._native.create_box_rigid_boundary_body(
                        definition.geometry.size,
                        definition.density,
                        rigid_body,
                        resolved_scene.boundary_map_parameters,
                    )
                )
                continue
            geometry = definition.geometry
            sampled = self._native.SampledRigidBodyGeometry()
            sampled.boundary_map = _native_boundary_map(
                self._native, geometry.boundary_map, geometry
            )
            sampled.volume = geometry.volume
            sampled.inertia_per_unit_density = _matrix_entries(
                geometry.inertia_per_density
            )
            bodies.append(
                self._native.create_sampled_rigid_boundary_body(
                    sampled, definition.density, rigid_body
                )
            )
        for index in self._paths:
            body = bodies[index - 1]
            body.dynamic = False
            body.animated = body.travels = True
            body.inverse_mass = 0.0
        return bodies

    def _follow_paths(self, dt: float) -> None:
        """Give every body with a path the velocity that keeps it on the path."""
        for index, path in self._paths.items():
            now = np.asarray(self.rigid_body_positions[index], dtype=float)
            self.rigid_body_velocities[index] = (
                np.asarray(path(self._time + dt), dtype=float) - now
            ) / dt

    def _dfsph_parameters(self):
        parameters = self._native.DFSPHParameters()
        parameters.maximum_pressure_iterations = self.config.max_pressure_iterations
        parameters.minimum_pressure_iterations = self.config.min_pressure_iterations
        parameters.maximum_density_error_percent = (
            self.config.max_density_error_percent
        )
        parameters.maximum_divergence_iterations = (
            self.config.max_divergence_iterations
        )
        parameters.minimum_divergence_iterations = (
            self.config.min_divergence_iterations
        )
        parameters.maximum_divergence_error_percent = (
            self.config.max_divergence_error_percent
        )
        parameters.relaxation = self.config.jacobi_omega
        parameters.pressure_warmstart = self.config.enable_pressure_warmstart
        parameters.divergence_warmstart = self.config.enable_divergence_warmstart
        parameters.free_surface = self.config.free_surface
        parameters.divergence_free_scheme = self.config.scheme == "divergence_free"
        parameters.projection_theta = self.config.projection_theta
        return parameters

    @property
    def positions(self):
        return self._simulation.positions

    @property
    def velocities(self):
        return self._simulation.velocities

    @property
    def densities(self):
        return self._simulation.densities

    @property
    def neighbor_counts(self):
        """Fluid neighbours per particle, as DFSPH counts them.

        A particle with too few is on a free surface, where the kernel support
        is truncated and the density estimate carries no information.
        """
        return self._simulation.neighbor_counts

    @property
    def volumes(self):
        return self._simulation.volumes

    @property
    def pressure(self):
        return self._simulation.pressure

    @property
    def factors(self):
        return self._simulation.factors

    @property
    def boundary_positions(self):
        return self._simulation.boundary_positions

    @property
    def boundary_volumes(self):
        return self._simulation.boundary_volumes

    @property
    def rigid_body_positions(self):
        return self._simulation.body_positions

    @property
    def rigid_body_rotations(self):
        return self._simulation.body_rotations

    @property
    def rigid_body_velocities(self):
        return self._simulation.body_velocities

    @property
    def dt(self) -> float:
        return float(self._simulation.time_step_size)

    @dt.setter
    def dt(self, value: float) -> None:
        self._simulation.time_step_size = float(value)

    @property
    def step_index(self) -> int:
        # Setup passes (rest-state relaxation) advance the native counter but
        # are not part of the simulated run, so they are subtracted out.
        return int(self._simulation.step_index) - self._step_offset

    @property
    def resolved_particle_diameter(self) -> float:
        return float(self._resolved_scene.fluid_block.particle_diameter)

    @property
    def resolved_support_radius(self) -> float:
        return float(self._resolved_scene.simulation_parameters.support_radius)

    def record_step(self):
        time_step_size = self.dt
        self._follow_paths(time_step_size)
        record = self._simulation.record_step()
        self._time += time_step_size
        return record

    def step(self, *, debug: bool = False) -> SimulationState:
        return self.run_steps(1, debug=debug)

    def run_steps(self, steps: int, *, debug: bool = False) -> SimulationState:
        del debug
        if steps <= 0:
            raise ValueError("steps must be positive")
        last_dt_used = self.dt
        batch_start = perf_counter()
        last_step_elapsed_s = 0.0
        for _ in range(steps):
            last_dt_used = self.dt
            step_start = perf_counter()
            self._follow_paths(last_dt_used)
            self._simulation.step()
            last_step_elapsed_s = perf_counter() - step_start
            self._time += last_dt_used
        batch_elapsed_s = perf_counter() - batch_start
        self._record_step_report(
            last_step_elapsed_s, last_dt_used, steps, batch_elapsed_s
        )
        return self._snapshot_state()

    def _record_step_report(
        self,
        elapsed_s: float,
        dt_used: float,
        steps: int,
        batch_elapsed_s: float,
    ):
        diagnostics = self._simulation.diagnostics.copy()
        report = DFSPHStepReport(
            elapsed_s=elapsed_s,
            dt_used=dt_used,
            dt_next=self.dt,
            max_velocity=float(diagnostics[7]),
            pressure=SolverIterationReport(
                int(diagnostics[8]), [float(diagnostics[9])], float(diagnostics[9])
            ),
            divergence=SolverIterationReport(
                int(diagnostics[4]), [float(diagnostics[5])], float(diagnostics[5])
            ),
            pressure_eta=(
                self.config.max_density_error_percent
                * 0.01
                * self.config.density0
            ),
            divergence_eta=(
                self.config.max_divergence_error_percent
                * 0.01
                * self.config.density0
                / dt_used
            ),
            density0=self.config.density0,
        )
        self.last_step_report = report
        self.last_step_stats = report.as_stats() | {
            "steps": float(steps),
            "batch_elapsed_s": batch_elapsed_s,
            "average_step_elapsed_s": batch_elapsed_s / steps,
            "viscosity_iterations": float(diagnostics[6]),
            "native_search_s": float(diagnostics[0]),
            "native_omp_max_threads": float(diagnostics[2]),
            "native_density_s": float(diagnostics[3]),
            "native_divergence_s": float(diagnostics[14]),
            "native_nonpressure_s": float(diagnostics[15]),
            "native_cfl_s": float(diagnostics[16]),
            "native_pressure_s": float(diagnostics[17]),
            "native_integrate_s": float(diagnostics[19]),
            "native_sort_s": float(diagnostics[20]),
            "native_bender_boundary_s": float(diagnostics[21]),
        }

    def _snapshot_state(self) -> SimulationState:
        return SimulationState(
            positions=self.positions.copy(),
            velocities=self.velocities.copy(),
            densities=self.densities.copy(),
            pressure=self.pressure.copy(),
            time=self._time,
            step=self.step_index,
        )

    def run(
        self,
        steps: int,
        save_every: int = 0,
        log_every: int = 0,
        snapshot_callback=None,
    ) -> list[SimulationState]:
        states = []
        for step in range(1, steps + 1):
            time_step_size = self.dt
            step_start = perf_counter()
            self._simulation.step()
            elapsed_s = perf_counter() - step_start
            self._time += time_step_size
            self._record_step_report(elapsed_s, time_step_size, 1, elapsed_s)
            if self.last_step_report is not None and log_every and step % log_every == 0:
                print(
                    self.last_step_report.format_log_line(step, steps, self._time),
                    flush=True,
                )
            if save_every and step % save_every == 0:
                state = self._snapshot_state()
                if snapshot_callback is None:
                    states.append(state)
                else:
                    snapshot_callback(state)
        return states

    def close(self) -> None:
        if not self._closed:
            self._simulation = None
            self._closed = True

    def __enter__(self) -> "DFSPH":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
