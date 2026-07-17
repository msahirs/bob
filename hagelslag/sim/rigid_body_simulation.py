from __future__ import annotations

from dataclasses import dataclass, replace
from time import perf_counter

import jax
import jax.numpy as jnp

from ..boundaries.rigid_body import integrate_kinematics_batch, stack_kinematics
from ..boundaries.rigid_contact_body import build_rigid_contact_bodies
from ..boundaries.rigid_contact_constraints import RigidContactPlan, build_rigid_contact_plan
from ..boundaries.rigid_contact_ffi import register_rigid_contact_target, rigid_contact_target_name
from ..runtime.config import RigidBodySimulationConfig
from ..runtime.jax_execution import JaxExecution, configure_compilation_cache


_DIAGNOSTIC_SIZE = 32
_ROW_MAJOR_VEC = (0, 1)
_ROW_MAJOR_BATCH_MATRIX = (0, 1, 2)
_ROW_MAJOR_SCALAR = (0,)
_ROW_MAJOR_DT = ()


def _world_inertia_inverse(body_inertia_inverse: jax.Array, rotation: jax.Array) -> jax.Array:
    return rotation @ body_inertia_inverse @ rotation.T


def _advance_rigid_bodies(
    contact_plan: RigidContactPlan,
    bodies,
    inverse_mass: jax.Array,
    body_inertia_inverse: jax.Array,
    positions: jax.Array,
    rotations: jax.Array,
    velocities: jax.Array,
    angular_velocities: jax.Array,
    dt: jax.Array,
    *,
    tolerance: float,
    max_iterations: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Generate and solve contacts natively, then integrate one rigid-only step."""
    dtype = positions.dtype
    body_count = len(bodies)
    world_inertia_inverse = jnp.einsum(
        "bij,bjk,bkl->bil", rotations, body_inertia_inverse, jnp.swapaxes(rotations, 1, 2)
    )
    body_aval = jax.ShapeDtypeStruct((body_count, 3), dtype)
    diag_aval = jax.ShapeDtypeStruct((_DIAGNOSTIC_SIZE,), dtype)
    register_rigid_contact_target(dtype)
    velocities, angular_velocities, diagnostics = jax.ffi.ffi_call(
        rigid_contact_target_name(dtype),
        (body_aval, body_aval, diag_aval),
        has_side_effect=True,
        vmap_method="sequential",
        input_layouts=(
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_BATCH_MATRIX,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_BATCH_MATRIX,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_DT,
        ),
        output_layouts=(_ROW_MAJOR_VEC, _ROW_MAJOR_VEC, _ROW_MAJOR_SCALAR),
    )(
        contact_plan.geometry_kind,
        contact_plan.local_bounds_min,
        contact_plan.local_bounds_max,
        contact_plan.closed_faces,
        contact_plan.contact_points,
        contact_plan.contact_weights,
        contact_plan.contact_point_offsets,
        contact_plan.pair_contact_points,
        contact_plan.pair_contact_weights,
        contact_plan.pair_contact_point_offsets,
        contact_plan.map_domain_min,
        contact_plan.map_domain_max,
        contact_plan.map_resolution,
        contact_plan.map_cell_size,
        contact_plan.map_inv_cell_size,
        contact_plan.map_cell_offsets,
        contact_plan.map_cells,
        contact_plan.signed_distance_node_offsets,
        contact_plan.signed_distance_nodes,
        positions,
        rotations,
        inverse_mass,
        world_inertia_inverse,
        velocities,
        angular_velocities,
        dt,
        tolerance=float(tolerance),
        max_iterations=int(max_iterations),
    )
    dynamic = jnp.asarray([body.rigid_body.dynamic for body in bodies], dtype=jnp.bool_)
    positions, rotations = integrate_kinematics_batch(
        positions, rotations, velocities, angular_velocities, dynamic, dt
    )
    return positions, rotations, velocities, angular_velocities, diagnostics


@dataclass(frozen=True, slots=True)
class RigidBodySimulationState:
    positions: jax.Array
    rotations: jax.Array
    velocities: jax.Array
    angular_velocities: jax.Array
    time: float
    step: int


class RigidBodySimulation:
    """Rigid-only implicit impulse dynamics with no fluid solver state."""

    def __init__(self, config: RigidBodySimulationConfig) -> None:
        self.config = replace(config)
        configure_compilation_cache(
            self.config.jax_compilation_cache_dir,
            self.config.jax_persistent_cache_min_compile_time_secs,
        )
        self.execution = JaxExecution.create()
        self.dtype = jnp.asarray(0.0).dtype
        self.bodies = build_rigid_contact_bodies(self.config, self.dtype)
        self.geometries = (None, *(definition.geometry for definition in self.config.rigid_bodies))
        self.contact_plan = build_rigid_contact_plan(self.bodies, self.geometries, self.dtype)
        positions, rotations, velocities, angular_velocities = stack_kinematics(
            tuple(body.rigid_body for body in self.bodies), self.dtype
        )
        self._positions = self.execution.put_particles(positions)
        self._rotations = self.execution.put_particles(rotations)
        self._velocities = self.execution.put_particles(velocities)
        self._angular_velocities = self.execution.put_particles(angular_velocities)
        self._dynamic = jnp.asarray([body.rigid_body.dynamic for body in self.bodies], dtype=jnp.bool_)
        self._inverse_mass = jnp.asarray(
            [1.0 / float(body.rigid_body.mass) if body.rigid_body.dynamic else 0.0 for body in self.bodies],
            dtype=self.dtype,
        )
        self._body_inertia_inverse = jnp.stack(
            [jnp.asarray(body.rigid_body.body_inertia_inverse, dtype=self.dtype) for body in self.bodies]
        )
        self._dt = jnp.asarray(self.config.dt, dtype=self.dtype)
        self._gravity = jnp.asarray(self.config.gravity, dtype=self.dtype)
        self._solver_tolerance = float(self.config.contact_tolerance)
        self.step_index = 0
        self.simulation_time = 0.0
        self.last_step_stats: dict[str, float] = {}

    @property
    def positions(self) -> jax.Array:
        return self._positions[1:]

    @property
    def rotations(self) -> jax.Array:
        return self._rotations[1:]

    @property
    def velocities(self) -> jax.Array:
        return self._velocities[1:]

    @property
    def angular_velocities(self) -> jax.Array:
        return self._angular_velocities[1:]

    def _step_interval(
        self,
        carry: tuple[jax.Array, ...],
        dt: jax.Array,
    ) -> tuple[tuple[jax.Array, ...], jax.Array]:
        positions, rotations, velocities, angular_velocities = carry
        velocities = velocities + self._dynamic[:, None].astype(self.dtype) * dt * self._gravity[None, :]
        if len(self.bodies) == 1:
            return (positions, rotations, velocities, angular_velocities), jnp.zeros(
                (_DIAGNOSTIC_SIZE,), dtype=self.dtype
            )
        result = _advance_rigid_bodies(
            self.contact_plan,
            self.bodies,
            self._inverse_mass,
            self._body_inertia_inverse,
            positions,
            rotations,
            velocities,
            angular_velocities,
            dt,
            tolerance=self._solver_tolerance,
            max_iterations=int(self.config.contact_max_iterations),
        )
        return result[:4], result[4]

    def _step(self, carry: tuple[jax.Array, ...]) -> tuple[tuple[jax.Array, ...], jax.Array]:
        return self._step_interval(carry, self._dt)

    def step(self) -> RigidBodySimulationState:
        self.run_steps(1)
        return self.state()

    def run_steps(self, steps: int) -> None:
        carry = (self._positions, self._rotations, self._velocities, self._angular_velocities)
        diagnostics = jnp.zeros((_DIAGNOSTIC_SIZE,), dtype=self.dtype)
        start = perf_counter()
        for _ in range(int(steps)):
            carry, diagnostics = self._step(carry)
        self._positions, self._rotations, self._velocities, self._angular_velocities = carry
        self._positions.block_until_ready()
        elapsed = perf_counter() - start
        self.step_index += int(steps)
        self.simulation_time += int(steps) * float(self.config.dt)
        self._record_contact_diagnostics(diagnostics, elapsed, int(steps))

    def _record_contact_diagnostics(self, diagnostics: jax.Array, elapsed: float, steps: int) -> None:
        diagnostics = jax.device_get(diagnostics)
        self.last_step_stats = {
            "elapsed_s": float(elapsed),
            "steps": float(steps),
            "native_omp_max_threads": float(diagnostics[31]),
            "native_rigid_contact_iterations": float(diagnostics[27]),
            "native_rigid_contact_residual": float(diagnostics[28]),
            "native_rigid_contact_s": float(diagnostics[29]),
            "native_rigid_contact_count": float(diagnostics[30]),
            "native_rigid_candidate_pair_count": float(diagnostics[24]),
            "native_rigid_max_residual_body_a": float(diagnostics[25]),
            "native_rigid_max_residual_body_b": float(diagnostics[26]),
            "native_rigid_interface_iterations": float(diagnostics[23]),
        }

    def state(self) -> RigidBodySimulationState:
        return RigidBodySimulationState(
            positions=self.positions,
            rotations=self.rotations,
            velocities=self.velocities,
            angular_velocities=self.angular_velocities,
            time=self.simulation_time,
            step=self.step_index,
        )

    def run(
        self,
        steps: int,
        save_every: int = 0,
        log_every: int = 0,
    ) -> list[RigidBodySimulationState]:
        states: list[RigidBodySimulationState] = []
        for _ in range(int(steps)):
            state = self.step()
            if save_every > 0 and state.step % save_every == 0:
                states.append(state)
            if log_every > 0 and state.step % log_every == 0:
                stats = self.last_step_stats
                print(
                    f"step={state.step} time={state.time:.6f} "
                    f"contacts={int(stats['native_rigid_contact_count'])} "
                    f"iterations={int(stats['native_rigid_contact_iterations'])} "
                    f"residual={stats['native_rigid_contact_residual']:.6e}",
                    flush=True,
                )
        return states
