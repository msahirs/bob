from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from hagelslag.boundaries.rigid_geometry import BoxGeometry, RigidGeometry, SampledVolumeGeometry


def test_box_primitive_surface_and_mass_properties_are_exact():
    geometry = BoxGeometry((0.2, 0.3, 0.4))
    points, weights = geometry.surface_quadrature(jnp.float32)
    mass, inertia_inverse = geometry.mass_properties(500.0, jnp.float32)
    expected_area = 2.0 * (0.2 * 0.3 + 0.2 * 0.4 + 0.3 * 0.4)
    expected_mass = 500.0 * 0.2 * 0.3 * 0.4
    assert isinstance(geometry, RigidGeometry)
    assert points.shape == (6 * 8 * 8, 3)
    np.testing.assert_allclose(float(jnp.sum(weights)), expected_area, rtol=2.0e-6)
    np.testing.assert_allclose(float(mass), expected_mass, rtol=2.0e-6)
    np.testing.assert_allclose(inertia_inverse, inertia_inverse.T, rtol=0.0, atol=0.0)


def test_sampled_geometry_uses_supplied_surface_and_mass_data():
    class MapData:
        box_min = jnp.asarray((-1.0, -1.0, -1.0), dtype=jnp.float32)
        box_max = jnp.asarray((1.0, 1.0, 1.0), dtype=jnp.float32)

        def clone_with_fresh_query_buffers(self):
            return self

    surface_points = jnp.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)), dtype=jnp.float32)
    surface_weights = jnp.asarray((0.25, 0.75), dtype=jnp.float32)
    inertia_per_density = jnp.diag(jnp.asarray((2.0, 3.0, 4.0), dtype=jnp.float32))
    geometry = SampledVolumeGeometry(MapData(), surface_points, surface_weights, 2.0, inertia_per_density)
    points, weights = geometry.surface_quadrature(jnp.float32)
    mass, inertia_inverse = geometry.mass_properties(5.0, jnp.float32)
    np.testing.assert_array_equal(points, surface_points)
    np.testing.assert_array_equal(weights, surface_weights)
    np.testing.assert_allclose(float(mass), 10.0)
    np.testing.assert_allclose(inertia_inverse, jnp.diag(jnp.asarray((0.1, 1.0 / 15.0, 0.05))))
