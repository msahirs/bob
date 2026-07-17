from __future__ import annotations

import jax.numpy as jnp

from hagelslag.boundaries import BoxGeometry, RigidBodyDefinition
from hagelslag.runtime.config import RigidBodySimulationConfig
from hagelslag.sim.rigid_body_simulation import RigidBodySimulation


def test_rigid_only_cube_resting_on_floor_remains_at_rest() -> None:
    size = 0.06
    config = RigidBodySimulationConfig(
        domain_min=(0.0, 0.0, 0.0),
        domain_max=(1.0, 1.0, 1.0),
        dt=0.004,
        contact_tolerance=1.0e-5,
        contact_max_iterations=200,
        rigid_bodies=(
            RigidBodyDefinition(
                BoxGeometry((size, size, size)),
                (0.5, 0.5 * size, 0.5),
                700.0,
            ),
        ),
    )
    simulation = RigidBodySimulation(config)
    initial_position = simulation.positions
    initial_rotation = simulation.rotations
    simulation.run_steps(40)

    machine_epsilon = jnp.finfo(simulation.positions.dtype).eps
    assert bool(jnp.max(jnp.abs(simulation.positions - initial_position)) <= machine_epsilon)
    assert bool(jnp.max(jnp.abs(simulation.rotations - initial_rotation)) <= 8.0 * machine_epsilon)
    assert bool(jnp.max(jnp.abs(simulation.velocities)) <= 8.0 * machine_epsilon)
    assert bool(jnp.max(jnp.abs(simulation.angular_velocities)) <= 8.0 * machine_epsilon)
    assert simulation.last_step_stats["native_rigid_contact_residual"] <= config.contact_tolerance


def test_coupled_stack_impact_converges_without_intersection() -> None:
    size = 0.06
    geometry = BoxGeometry((size, size, size))
    bodies = tuple(
        RigidBodyDefinition(
            geometry,
            (0.5, size * (level + 0.5), 0.5),
            700.0,
            velocity=(0.0, -3.0, 0.0),
        )
        for level in range(5)
    )
    config = RigidBodySimulationConfig(
        domain_min=(0.0, 0.0, 0.0),
        domain_max=(1.0, 1.0, 1.0),
        gravity=(0.0, 0.0, 0.0),
        dt=0.004,
        contact_tolerance=1.0e-5,
        contact_max_iterations=200,
        rigid_bodies=bodies,
    )
    simulation = RigidBodySimulation(config)
    simulation.run_steps(1)

    separation = simulation.positions[1:, 1] - simulation.positions[:-1, 1]
    assert bool(simulation.positions[0, 1] >= 0.5 * size - config.contact_tolerance)
    assert bool(jnp.all(separation >= size - config.contact_tolerance))
    assert simulation.last_step_stats["native_rigid_contact_iterations"] < config.contact_max_iterations
    assert simulation.last_step_stats["native_rigid_contact_residual"] <= config.contact_tolerance
