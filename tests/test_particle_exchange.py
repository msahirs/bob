from __future__ import annotations

import jax.numpy as jnp

from hagelslag.runtime.particle_exchange import pack_particles


def test_pack_particles_preserves_selected_order() -> None:
    positions = jnp.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    velocities = positions + 10.0
    densities = jnp.asarray([1000.0, 1001.0, 1002.0, 1003.0], dtype=jnp.float32)
    packed = pack_particles(
        positions,
        velocities,
        densities,
        jnp.asarray([False, True, False, True]),
        capacity=3,
    )

    assert bool(jnp.allclose(packed.positions[:2], jnp.asarray([[1.0, 0.0, 0.0], [3.0, 0.0, 0.0]])))
    assert bool(jnp.allclose(packed.velocities[:2], jnp.asarray([[11.0, 10.0, 10.0], [13.0, 10.0, 10.0]])))
    assert bool(jnp.allclose(packed.densities[:2], jnp.asarray([1001.0, 1003.0])))
    assert int(packed.count) == 2
    assert not bool(packed.overflow)


def test_pack_particles_reports_overflow() -> None:
    positions = jnp.arange(15, dtype=jnp.float32).reshape(5, 3)
    velocities = positions + 1.0
    densities = jnp.ones((5,), dtype=jnp.float32)
    packed = pack_particles(
        positions,
        velocities,
        densities,
        jnp.asarray([True, True, True, False, False]),
        capacity=2,
    )

    assert bool(jnp.allclose(packed.positions, jnp.asarray([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])))
    assert int(packed.count) == 2
    assert bool(packed.overflow)
