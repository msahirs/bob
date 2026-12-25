from __future__ import annotations

import sys
from dataclasses import replace

import numpy as np
import pytest

from hagelslag import (
    BoxGeometry,
    DamBreakConfig,
    DFSPH,
    RigidBodyDefinition,
    SphereFluidGeometry,
)
from hagelslag.config import BooleanFluidGeometry, BoxFluidGeometry
from hagelslag.scenes import channel_flow, dam_break_lobovsky, standing_wave


def uniform_configuration(*, simulation_2d: bool) -> DamBreakConfig:
    return DamBreakConfig(
        domain_max=(1.0, 1.0, 0.2 if simulation_2d else 1.0),
        fluid_min=(0.15, 0.15, 0.01 if simulation_2d else 0.15),
        fluid_max=(0.85, 0.85, 0.19 if simulation_2d else 0.85),
        particle_diameter=0.1,
        sim2d=simulation_2d,
        boundary_method="bender2019",
        boundary_map_resolution=(10, 10, 1 if simulation_2d else 10),
        gravity=(0.0, 0.0, 0.0),
    )


@pytest.mark.parametrize("simulation_2d, dimension", [(True, 2), (False, 3)])
def test_uniform_initialization_has_exact_mass_and_rest_density(
    simulation_2d: bool, dimension: int
) -> None:
    simulation = DFSPH(uniform_configuration(simulation_2d=simulation_2d))
    positions = np.asarray(simulation.positions)
    densities = np.asarray(simulation.densities)
    diameter = simulation.resolved_particle_diameter
    support_radius = simulation.resolved_support_radius

    np.testing.assert_allclose(
        simulation.volumes,
        diameter**dimension,
        rtol=2.0e-6,
        atol=0.0,
    )
    if simulation_2d:
        np.testing.assert_allclose(positions[:, 2], 0.0, atol=1.0e-7)

    minimum = positions.min(axis=0)
    maximum = positions.max(axis=0)
    interior = np.ones(len(positions), dtype=bool)
    for axis in range(dimension):
        interior &= positions[:, axis] > minimum[axis] + 0.99 * support_radius
        interior &= positions[:, axis] < maximum[axis] - 0.99 * support_radius
    assert interior.any()

    # A particle owns its whole lattice cell (V = d^dim), so the interior of a
    # regular lattice starts at rest density.
    effective_density_percent = 100.0 * densities[interior].mean() / 1000.0
    assert effective_density_percent == pytest.approx(100.0, abs=0.2)


@pytest.mark.parametrize("simulation_2d", [True, False])
def test_spherical_fluid_sampling_covers_irregular_domain(
    simulation_2d: bool,
) -> None:
    center = (0.5, 0.5, 0.0 if simulation_2d else 0.5)
    radius = 0.32
    simulation = DFSPH(
        DamBreakConfig(
            domain_max=(1.0, 1.0, 0.2 if simulation_2d else 1.0),
            fluid_geometry=SphereFluidGeometry(center, radius),
            particle_diameter=0.08,
            sim2d=simulation_2d,
            boundary_method="bender2019",
            boundary_map_resolution=(8, 8, 1 if simulation_2d else 8),
            gravity=(0.0, 0.0, 0.0),
        )
    )
    positions = np.asarray(simulation.positions)
    dimension = 2 if simulation_2d else 3
    distances = np.linalg.norm(
        positions[:, :dimension] - np.asarray(center[:dimension]), axis=1
    )

    assert len(positions) > 40
    assert distances.max() <= radius + 1.0e-6
    for axis in range(dimension):
        assert positions[:, axis].min() < center[axis] - 0.85 * radius
        assert positions[:, axis].max() > center[axis] + 0.85 * radius

    for _ in range(3):
        simulation.step()
    assert np.isfinite(simulation.positions).all()
    assert np.isfinite(simulation.velocities).all()
    assert np.isfinite(simulation.densities).all()
    compression_error_percent = (
        100.0
        * np.maximum(np.asarray(simulation.densities) - 1000.0, 0.0).mean()
        / 1000.0
    )
    assert compression_error_percent <= simulation.config.max_density_error_percent


def test_bender_step_pullback_matches_finite_difference() -> None:
    def create_simulation() -> DFSPH:
        simulation = DFSPH(
            DamBreakConfig(
                domain_max=(0.8, 0.8, 0.8),
                fluid_min=(0.08, 0.08, 0.08),
                fluid_max=(0.4, 0.4, 0.4),
                fluid_counts=(3, 3, 3),
                particle_diameter=0.08,
                boundary_method="bender2019",
                boundary_map_resolution=(8, 8, 8),
                kernel_method="cubic",
                gravity=(0.0, -1.0, 0.0),
                viscosity=0.01,
                dt=2.0e-4,
                min_pressure_iterations=2,
                max_pressure_iterations=2,
                min_divergence_iterations=1,
                max_divergence_iterations=1,
                enable_pressure_warmstart=False,
                enable_divergence_warmstart=False,
            ),
            precision="f64",
        )
        simulation.positions[0] = (0.045, 0.22, 0.22)
        simulation.velocities[0] = (-0.08, 0.03, 0.01)
        return simulation

    simulation = create_simulation()
    generator = np.random.default_rng(5)
    position_cotangent = generator.normal(size=simulation.positions.shape)
    velocity_cotangent = generator.normal(size=simulation.velocities.shape)
    record = simulation.record_step()
    gradients = record.pullback(position_cotangent, velocity_cotangent)

    def loss(position_offset: float) -> float:
        perturbed = create_simulation()
        perturbed.positions[0, 0] += position_offset
        perturbed.step()
        return float(
            np.sum(perturbed.positions * position_cotangent)
            + np.sum(perturbed.velocities * velocity_cotangent)
        )

    epsilon = 1.0e-6
    finite_difference = (loss(epsilon) - loss(-epsilon)) / (2.0 * epsilon)
    assert gradients.positions[0, 0] == pytest.approx(
        finite_difference, rel=2.0e-7, abs=2.0e-7
    )


def test_public_solver_import_does_not_load_jax() -> None:
    assert "jax" not in sys.modules


def test_run_steps_separates_last_step_and_batch_timings() -> None:
    simulation = DFSPH(uniform_configuration(simulation_2d=True))
    simulation.run_steps(2)
    stats = simulation.last_step_stats

    assert stats["steps"] == 2.0
    assert stats["elapsed_s"] > 0.0
    assert stats["batch_elapsed_s"] >= stats["elapsed_s"]
    assert stats["average_step_elapsed_s"] == pytest.approx(
        stats["batch_elapsed_s"] / 2.0
    )


def test_precomputed_cubic_bender2017_step_is_differentiable() -> None:
    def create_simulation(viscosity: float) -> DFSPH:
        result = DFSPH(
            DamBreakConfig(
                domain_max=(0.8, 0.8, 0.8),
                fluid_min=(0.12, 0.12, 0.12),
                fluid_max=(0.44, 0.44, 0.44),
                fluid_counts=(3, 3, 3),
                particle_diameter=0.08,
                boundary_method="bender2019",
                boundary_map_resolution=(8, 8, 8),
                kernel_method="precomputed_cubic",
                viscosity_method="bender2017",
                viscosity=viscosity,
                gravity=(0.0, -1.0, 0.0),
                dt=2.0e-4,
                min_pressure_iterations=2,
                max_pressure_iterations=2,
                min_divergence_iterations=1,
                max_divergence_iterations=1,
                enable_pressure_warmstart=False,
                enable_divergence_warmstart=False,
            ),
            precision="f64",
        )
        result.velocities[0] = (0.2, -0.1, 0.05)
        return result

    simulation = create_simulation(0.02)
    simulation.velocities[0] = (0.2, -0.1, 0.05)
    generator = np.random.default_rng(12)
    position_cotangent = generator.normal(size=simulation.positions.shape)
    velocity_cotangent = generator.normal(size=simulation.velocities.shape)
    record = simulation.record_step()
    gradients = record.pullback(position_cotangent, velocity_cotangent)
    assert np.isfinite(simulation.positions).all()
    assert np.isfinite(simulation.velocities).all()
    assert np.isfinite(gradients.positions).all()
    assert np.isfinite(gradients.velocities).all()
    assert np.isfinite(gradients.volumes).all()
    assert np.isfinite(gradients.viscosity)

    def loss(viscosity: float) -> float:
        perturbed = create_simulation(viscosity)
        perturbed.step()
        return float(
            np.sum(perturbed.positions * position_cotangent)
            + np.sum(perturbed.velocities * velocity_cotangent)
        )

    epsilon = 1.0e-5
    finite_difference = (loss(0.02 + epsilon) - loss(0.02 - epsilon)) / (
        2.0 * epsilon
    )
    assert gradients.viscosity == pytest.approx(
        finite_difference, rel=2.0e-6, abs=2.0e-8
    )


@pytest.mark.parametrize("boundary_method", ["akinci2012", "bender2019"])
def test_weiler2018_viscosity_supports_native_boundary_models(
    boundary_method: str,
) -> None:
    simulation = DFSPH(
        DamBreakConfig(
            domain_max=(0.8, 0.8, 0.8),
            fluid_min=(0.16, 0.16, 0.16),
            fluid_max=(0.48, 0.48, 0.48),
            fluid_counts=(3, 3, 3),
            particle_diameter=0.08,
            boundary_method=boundary_method,
            boundary_map_resolution=(8, 8, 8),
            kernel_method="precomputed_cubic",
            viscosity_method="weiler2018",
            viscosity=0.02,
            boundary_viscosity=0.003,
            max_viscosity_iterations=20,
            max_viscosity_error=1.0e-8,
            steps_per_z_sort=1,
            gravity=(0.0, 0.0, 0.0),
            dt=2.0e-4,
            min_pressure_iterations=2,
            max_pressure_iterations=2,
            min_divergence_iterations=1,
            max_divergence_iterations=1,
            enable_pressure_warmstart=False,
            enable_divergence_warmstart=False,
        ),
        precision="f64",
    )
    simulation.velocities[0] = (0.2, -0.1, 0.05)
    simulation.velocities[1] = (-0.12, 0.03, 0.08)
    simulation.step()
    simulation.step()

    assert np.isfinite(simulation.positions).all()
    assert np.isfinite(simulation.velocities).all()
    assert 0 <= simulation.last_step_stats["viscosity_iterations"] <= 20


def test_weiler2018_viscosity_gradient_matches_finite_difference() -> None:
    def create_simulation(viscosity: float) -> DFSPH:
        simulation = DFSPH(
            DamBreakConfig(
                domain_max=(0.8, 0.8, 0.8),
                fluid_min=(0.16, 0.16, 0.16),
                fluid_max=(0.48, 0.48, 0.48),
                fluid_counts=(3, 3, 3),
                particle_diameter=0.08,
                boundary_method="bender2019",
                boundary_map_resolution=(8, 8, 8),
                kernel_method="precomputed_cubic",
                viscosity_method="weiler2018",
                viscosity=viscosity,
                boundary_viscosity=0.003,
                max_viscosity_iterations=20,
                max_viscosity_error=1.0e-8,
                gravity=(0.0, 0.0, 0.0),
                dt=2.0e-4,
                min_pressure_iterations=2,
                max_pressure_iterations=2,
                min_divergence_iterations=1,
                max_divergence_iterations=1,
                enable_pressure_warmstart=False,
                enable_divergence_warmstart=False,
            ),
            precision="f64",
        )
        simulation.velocities[0] = (0.2, -0.1, 0.05)
        simulation.velocities[1] = (-0.12, 0.03, 0.08)
        return simulation

    simulation = create_simulation(0.02)
    generator = np.random.default_rng(18)
    position_cotangent = generator.normal(size=simulation.positions.shape)
    velocity_cotangent = generator.normal(size=simulation.velocities.shape)
    gradients = simulation.record_step().pullback(
        position_cotangent, velocity_cotangent
    )

    def loss(viscosity: float) -> float:
        perturbed = create_simulation(viscosity)
        perturbed.step()
        return float(
            np.sum(perturbed.positions * position_cotangent)
            + np.sum(perturbed.velocities * velocity_cotangent)
        )

    epsilon = 1.0e-5
    finite_difference = (loss(0.02 + epsilon) - loss(0.02 - epsilon)) / (
        2.0 * epsilon
    )
    assert np.isfinite(gradients.viscosity)
    assert gradients.viscosity == pytest.approx(
        finite_difference, rel=3.0e-6, abs=2.0e-8
    )


def test_liu2021_vorticity_refinement_gradient_matches_finite_difference() -> None:
    def create_simulation(coefficient: float) -> DFSPH:
        simulation = DFSPH(
            DamBreakConfig(
                domain_max=(0.8, 0.8, 0.8),
                fluid_min=(0.16, 0.16, 0.16),
                fluid_max=(0.48, 0.48, 0.48),
                fluid_counts=(3, 3, 3),
                particle_diameter=0.08,
                boundary_method="bender2019",
                boundary_map_resolution=(8, 8, 8),
                kernel_method="cubic",
                vorticity_method="liu2021",
                vorticity_refinement_coefficient=coefficient,
                vorticity_kinematic_viscosity=0.05,
                viscosity_method="none",
                gravity=(0.0, 0.0, 0.0),
                dt=2.0e-4,
                min_pressure_iterations=2,
                max_pressure_iterations=2,
                min_divergence_iterations=1,
                max_divergence_iterations=1,
                enable_pressure_warmstart=False,
                enable_divergence_warmstart=False,
            ),
            precision="f64",
        )
        positions = np.asarray(simulation.positions)
        center = positions.mean(axis=0)
        relative = positions - center
        simulation.velocities[:, 0] = -relative[:, 1]
        simulation.velocities[:, 1] = relative[:, 0]
        simulation.velocities[:, 2] = 0.2 * relative[:, 0]
        return simulation

    coefficient = 0.7
    simulation = create_simulation(coefficient)
    generator = np.random.default_rng(29)
    position_cotangent = generator.normal(size=simulation.positions.shape)
    velocity_cotangent = generator.normal(size=simulation.velocities.shape)
    gradients = simulation.record_step().pullback(
        position_cotangent, velocity_cotangent
    )

    def loss(value: float) -> float:
        perturbed = create_simulation(value)
        perturbed.step()
        return float(
            np.sum(perturbed.positions * position_cotangent)
            + np.sum(perturbed.velocities * velocity_cotangent)
        )

    epsilon = 1.0e-5
    finite_difference = (
        loss(coefficient + epsilon) - loss(coefficient - epsilon)
    ) / (2.0 * epsilon)
    assert np.isfinite(gradients.vorticity_refinement_coefficient)
    assert gradients.vorticity_refinement_coefficient == pytest.approx(
        finite_difference, rel=5.0e-6, abs=2.0e-8
    )


def test_dynamic_akinci_body_uses_native_rigid_state() -> None:
    def create_simulation(body_velocity_x: float) -> DFSPH:
        body = RigidBodyDefinition(
            geometry=BoxGeometry((0.12, 0.12, 0.12)),
            center=(0.43, 0.22, 0.22),
            density=600.0,
            velocity=(body_velocity_x, 0.0, 0.0),
        )
        return DFSPH(
            DamBreakConfig(
                domain_max=(0.8, 0.8, 0.8),
                fluid_min=(0.1, 0.1, 0.1),
                fluid_max=(0.34, 0.34, 0.34),
                fluid_counts=(2, 2, 2),
                particle_diameter=0.08,
                boundary_method="akinci2012",
                boundary_map_resolution=(8, 8, 8),
                rigid_bodies=(body,),
                gravity=(0.0, -1.0, 0.0),
                dt=2.0e-4,
                min_pressure_iterations=2,
                max_pressure_iterations=2,
                min_divergence_iterations=1,
                max_divergence_iterations=1,
                enable_pressure_warmstart=False,
                enable_divergence_warmstart=False,
            ),
            precision="f64",
        )

    simulation = create_simulation(0.03)
    initial_center = np.asarray(simulation.rigid_body_positions[1]).copy()
    initial_samples = np.asarray(simulation.boundary_positions).copy()
    generator = np.random.default_rng(32)
    position_cotangent = generator.normal(size=simulation.positions.shape)
    velocity_cotangent = generator.normal(size=simulation.velocities.shape)
    record = simulation.record_step()
    gradients = record.pullback(position_cotangent, velocity_cotangent)
    assert np.isfinite(gradients.positions).all()

    def loss(body_velocity_x: float) -> float:
        perturbed = create_simulation(body_velocity_x)
        perturbed.step()
        return float(
            np.sum(perturbed.positions * position_cotangent)
            + np.sum(perturbed.velocities * velocity_cotangent)
        )

    epsilon = 1.0e-6
    finite_difference = (loss(0.03 + epsilon) - loss(0.03 - epsilon)) / (
        2.0 * epsilon
    )
    assert gradients.body_velocities[1, 0] == pytest.approx(
        finite_difference, rel=3.0e-6, abs=2.0e-7
    )
    for _ in range(2):
        simulation.step()
    assert simulation.rigid_body_positions[1, 1] < initial_center[1]
    assert np.isfinite(simulation.rigid_body_velocities).all()
    assert not np.array_equal(initial_samples, np.asarray(simulation.boundary_positions))


def _filled_tank(dimension, height_fraction=1.0, **overrides):
    """A tank with a particle lattice resting half a spacing from every wall."""
    count = 20 if dimension == 2 else 12
    d = 0.5 / count
    two = dimension == 2
    z = (-d / 2, d / 2) if two else (0.0, 0.5)
    rows = int(round(count * height_fraction))
    settings = dict(
        domain_min=(0.0, 0.0, z[0]),
        domain_max=(0.5, 0.5 / height_fraction if height_fraction < 1 else 0.5, z[1]),
        fluid_min=(-d / 2, -d / 2, z[0] if two else -d / 2),
        fluid_max=(0.5 + d / 2, rows * d + d / 2, z[1] if two else 0.5 + d / 2),
        fluid_counts=(count, rows, 1 if two else count),
        particle_diameter=d,
        sim2d=two,
        kernel_method="cubic",
        boundary_map_resolution=(20, 20, 1 if two else 20),
    )
    settings.update(overrides)
    return DFSPH(DamBreakConfig(**settings), precision="f64")


@pytest.mark.parametrize("boundary_method", ["bender2019", "akinci2012"])
@pytest.mark.parametrize("dimension", [2, 3])
def test_density_is_uniform_up_to_walls_edges_and_corners(dimension, boundary_method):
    simulation = _filled_tank(
        dimension, gravity=(0.0, 0.0, 0.0), boundary_method=boundary_method
    )
    np.testing.assert_allclose(simulation.densities, 1000.0, rtol=2.0e-3)


@pytest.mark.parametrize(
    "scheme, boundary_method",
    [
        ("dfsph", "bender2019"),
        ("divergence_free", "bender2019"),
        ("divergence_free", "akinci2012"),
    ],
)
@pytest.mark.parametrize("dimension", [2, 3])
def test_water_at_rest_keeps_hydrostatic_pressure(scheme, boundary_method, dimension):
    simulation = _filled_tank(
        dimension,
        boundary_method=boundary_method,
        height_fraction=0.5,
        gravity=(0.0, -9.81, 0.0),
        dt=1.0e-3,
        scheme=scheme,
    )
    initial_top = simulation.positions[:, 1].max()
    time = 0.0
    while time < 0.4:
        time += simulation.dt
        simulation.step()
    height = simulation.positions[:, 1]
    lower = height < 0.15  # the bottom 60% of the column
    slope = np.polyfit(height[lower], simulation.pressure[lower], 1)[0]
    assert slope == pytest.approx(-1000.0 * 9.81, rel=0.15)
    assert np.linalg.norm(simulation.velocities, axis=1).max() < 0.2
    assert height.max() == pytest.approx(initial_top, abs=0.015)


def _still_water(rows, columns=20, **overrides):
    """Water of depth 1 at rest in 2D, on `rows` rows."""
    d = 1.0 / rows
    settings = dict(
        domain_min=(0.0, 0.0, -d / 2),
        domain_max=(columns * d, 1.5, d / 2),
        fluid_min=(-d / 2, -d / 2, -d / 2),
        fluid_max=((columns + 0.5) * d, 1.0 + d / 2, d / 2),
        fluid_counts=(columns, rows, 1),
        particle_diameter=d,
        sim2d=True,
        kernel_method="cubic",
        boundary_map_resolution=(20, 20, 1),
        viscosity=0.0,
        viscosity_method="none",
        dt=0.06 * d,
        scheme="divergence_free",
    )
    settings.update(overrides)
    return DFSPH(DamBreakConfig(**settings), precision="f64")


def test_pressure_carries_the_weight_of_deep_water() -> None:
    """Neither the iterations nor the error grow with the number of rows."""
    for rows in (20, 80, 160):
        simulation = _still_water(rows)
        expected = 9810.0 * (1.0 - 0.5 / rows)
        iterations = []
        for _ in range(30):
            low = np.asarray(simulation.positions)[:, 1] < 0.75 / rows
            simulation.step()
            iterations.append(simulation._simulation.diagnostics[4])
            pressure = np.asarray(simulation.pressure)[low].mean()
            # The accepted error of the pressure acceleration.
            assert pressure == pytest.approx(expected, rel=0.1)
        assert max(iterations) <= 20
        assert np.mean(iterations) <= 3


def test_scattered_drops_need_no_more_memory_than_a_pool() -> None:
    d = 0.05
    far = 2000.0
    simulation = DFSPH(
        DamBreakConfig(
            domain_min=(-1.0e4,) * 3,
            domain_max=(1.0e4,) * 3,
            fluid_min=(0.175,) * 3,
            fluid_max=(0.2 + 6.5 * d,) * 3,
            fluid_counts=(6, 6, 6),
            particle_diameter=d,
            kernel_method="cubic",
            boundary_map_resolution=(10, 10, 10),
            dt=1.0e-3,
            scheme="divergence_free",
        ),
        precision="f64",
    )
    # Two elements that collide far away from the rest: the coarse level of the
    # pressure solve must not store the empty space between.
    simulation.positions[0] = far
    simulation.positions[1] = (far + 0.8 * d, far, far)
    simulation.velocities[1, 0] = -1.0
    simulation.run_steps(3)
    distant = np.asarray(simulation.positions)[:, 0] > 0.5 * far
    speeds = np.asarray(simulation.velocities)[distant, 0]
    assert speeds == pytest.approx([-0.5, -0.5], abs=1.0e-6)


@pytest.mark.parametrize("interval", [1, 7])
def test_reordering_the_elements_changes_nothing(interval) -> None:
    reference, sorted_often = (
        # Converged, because the path of the solver does depend on the order.
        _still_water(
            20,
            steps_per_z_sort=n,
            max_divergence_error_percent=1.0e-9,
            max_density_error_percent=1.0e-9,
            max_divergence_iterations=2000,
            max_pressure_iterations=2000,
        )
        for n in (0, interval)
    )
    for simulation in (reference, sorted_often):
        positions = np.asarray(simulation.positions)
        # A smooth motion that depends on the place only, not on the order.
        simulation.velocities[:, 0] = 0.3 * np.sin(3.0 * positions[:, 1])
        simulation.run_steps(8)
    results = []
    for simulation in (reference, sorted_often):
        x, v = np.asarray(simulation.positions), np.asarray(simulation.velocities)
        order = np.lexsort((x[:, 1].round(6), x[:, 0].round(6)))
        results.append((x[order], v[order]))
    assert results[0][0] == pytest.approx(results[1][0], abs=1.0e-6)
    assert results[0][1] == pytest.approx(results[1][1], abs=1.0e-4)


@pytest.mark.parametrize(
    "settings",
    [
        {"cfl_factor": 0.0},
        {"cfl_min_time_step_size": 0.01, "cfl_max_time_step_size": 0.001},
        {"cfl_min_time_step_size": 0.0},
        {"density0": 0.0},
        {"max_pressure_iterations": 0},
        {"max_divergence_iterations": 0},
    ],
)
def test_configuration_rejects_settings_without_a_solution(settings) -> None:
    with pytest.raises(ValueError):
        DamBreakConfig(**settings)


@pytest.mark.parametrize("iterations", [1, 2, 100])
def test_pressure_does_no_work_however_early_the_solver_stops(iterations) -> None:
    # Water colliding with itself, away from walls and without gravity.
    d = 0.05
    simulation = _still_water(
        20,
        gravity=(0.0, 0.0, 0.0),
        domain_min=(-1.0, -1.0, -d / 2),
        domain_max=(2.0, 2.0, d / 2),
        max_divergence_iterations=iterations,
    )
    x, y = np.asarray(simulation.positions)[:, :2].T
    before = np.zeros((x.size, 3))
    before[:, 0] = np.sin(7.0 * x + 2.0) * np.cos(5.0 * y)
    before[:, 1] = np.sin(3.0 * x * y)
    simulation.velocities[:] = before
    simulation.step()
    after = np.asarray(simulation.velocities)
    energy = (before**2).sum()
    change = after - before
    assert (change**2).sum() > 0.05 * energy
    # The impulse is orthogonal to the velocity it leaves behind.
    assert abs((change * after).sum()) < 1.0e-12 * energy
    assert np.abs(change.sum(axis=0)).max() < 1.0e-12 * np.abs(before).sum()


def _viscous_layers(dimension, method, profile, slip=1.0, scheme="dfsph"):
    """Viscous acceleration of u_x(y) above a long floor, layer by layer."""
    two = dimension == 2
    count = 24 if two else 12
    spacing = 0.5 / count
    z = (-spacing / 2, spacing / 2) if two else (0.0, 0.5)
    results = []
    for viscosity in (1.0e-2, 0.0):
        # The side walls are far from the block, so the pressure projection
        # does not answer the imposed flow where it is measured.
        configuration = DamBreakConfig(
            domain_min=(-1.0, 0.0, z[0]),
            domain_max=(2.0, 2.0, z[1]),
            fluid_min=(0.25, -spacing / 2, z[0] if two else -spacing / 2),
            fluid_max=(
                0.75 + spacing / 2,
                0.5 + spacing / 2,
                z[1] if two else 0.5 + spacing / 2,
            ),
            fluid_counts=(count, count, 1 if two else count),
            particle_diameter=spacing,
            sim2d=two,
            kernel_method="cubic",
            gravity=(0.0, 0.0, 0.0),
            dt=1.0e-4,
            boundary_map_resolution=(20, 20, 1 if two else 20),
            viscosity_method=method,
            viscosity=viscosity,
            boundary_viscosity=slip * viscosity,
            max_viscosity_iterations=200,
            scheme=scheme,
        )
        simulation = DFSPH(configuration, precision="f64")
        positions = np.array(simulation.positions)
        velocities = np.zeros_like(positions)
        velocities[:, 0] = profile(positions[:, 1])
        simulation.velocities[:] = velocities
        simulation.step()
        results.append(np.array(simulation.velocities)[:, 0])
    change = (results[0] - results[1]) / 1.0e-4
    middle = np.abs(positions[:, 0] - 0.5) < 1.5 * spacing
    if not two:
        middle &= np.abs(positions[:, 2] - 0.25) < 1.5 * spacing
    height = positions[:, 1] / spacing - 0.5
    return [
        change[middle & (np.abs(height - layer) < 0.1)].mean() for layer in range(4)
    ]


@pytest.mark.parametrize("dimension", [2, 3])
def test_strain_rate_viscosity_has_exact_no_slip_and_free_slip_walls(dimension):
    nu = 1.0e-2
    # Couette flow u = y over a resting no-slip floor feels no net force; a
    # wall that does not mirror the velocity gives order nu / spacing = 0.4.
    for value in _viscous_layers(dimension, "takahashi2015", lambda y: y):
        assert abs(value) < 0.02
    # u = y^2 has nu u'' = 2 nu away from the wall.
    parabola = _viscous_layers(dimension, "takahashi2015", lambda y: y * y)
    np.testing.assert_allclose(parabola[1:], 2 * nu, rtol=0.13)
    # A uniform stream over a free-slip floor keeps its speed.
    for value in _viscous_layers(
        dimension, "takahashi2015", np.ones_like, slip=0.0
    ):
        assert abs(value) < 1.0e-6


@pytest.mark.parametrize("dimension", [2, 3])
def test_weiler2018_applies_viscosity_at_default_tolerance(dimension):
    parabola = _viscous_layers(dimension, "weiler2018", lambda y: y * y)
    assert parabola[2] > 0.5 * 2.0e-2


@pytest.mark.parametrize("dimension", [2, 3])
def test_corrected_weiler2018_has_exact_no_slip_and_free_slip_walls(dimension):
    def layers(profile, slip=1.0):
        return _viscous_layers(
            dimension, "weiler2018", profile, slip, scheme="divergence_free"
        )

    for value in layers(lambda y: y):
        assert abs(value) < 0.02
    np.testing.assert_allclose(layers(lambda y: y * y)[1:], 2.0e-2, rtol=0.13)
    for value in layers(np.ones_like, slip=0.0):
        assert abs(value) < 1.0e-6


@pytest.mark.parametrize("dimension", [2, 3])
def test_corrected_weiler2018_on_a_disordered_free_blob(dimension):
    """No friction in rotation, exact dissipation of a shear flow, momentum kept."""
    flat = dimension == 2
    d, nu, dt = 0.05, 1.0e-2, 1.0e-5
    center = np.array([1.0, 1.0, 0.0 if flat else 1.0])

    def viscous_change(gradient, stretch=0.03, disorder=0.05):
        velocities = []
        for method in ("weiler2018", "none"):
            simulation = DFSPH(
                DamBreakConfig(
                    domain_max=(2.0, 2.0, d if flat else 2.0),
                    fluid_geometry=SphereFluidGeometry(tuple(center), 0.4),
                    particle_diameter=d,
                    sim2d=flat,
                    boundary_method="bender2019",
                    kernel_method="cubic",
                    gravity=(0.0, 0.0, 0.0),
                    viscosity=nu,
                    viscosity_method=method,
                    dt=dt,
                    cfl_max_time_step_size=dt,
                    cfl_min_time_step_size=dt / 10,
                    scheme="divergence_free",
                ),
                precision="f64",
            )
            x = np.asarray(simulation.positions)
            noise = np.random.default_rng(0).uniform(-disorder * d, disorder * d, x.shape)
            # Below the rest density, so that the step does not rearrange them.
            simulation.positions[:, :dimension] += (stretch * (x - center) + noise)[
                :, :dimension
            ]
            simulation.velocities[:] = (x - center) @ np.transpose(gradient)
            simulation.step()  # may sort the elements
            velocities.append(np.array(simulation.velocities))
            arm = np.array(simulation.positions) - center
            mass = np.array(simulation.volumes)
        return velocities[0] - velocities[1], velocities[1], arm, mass

    spin = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    shear = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    tilted = np.diag([0.5, -0.5, 0.0])
    # Also when it is torn into drops and filaments.
    for stretch, disorder in ((0.03, 0.05), (0.5, 0.4)):
        change, _, _, _ = viscous_change(spin, stretch, disorder)
        assert np.abs(change).max() < 1.0e-9
    for gradient in (shear, tilted):  # nu |grad v + grad v^T|^2 / 2 = nu for both
        change, velocity, arm, mass = viscous_change(gradient)
        loss = -(mass * (change * velocity).sum(axis=1)).sum() / (dt * mass.sum())
        assert loss == pytest.approx(nu, rel=0.02)
        size = (mass * np.linalg.norm(change, axis=1)).sum()
        # The arm is taken after the elements moved by dt v.
        assert np.abs(mass @ change).max() < 1.0e-9 * size
        assert np.abs(mass @ np.cross(arm, change)).max() < 1.0e-6 * size


def _taylor_green(particles, viscosity, end_time):
    """Vortex between free-slip walls; decays as exp(-2 pi^2 nu t)."""
    d = 1.0 / particles
    simulation = DFSPH(
        DamBreakConfig(
            domain_min=(0.0, 0.0, -0.5 * d),
            domain_max=(1.0, 1.0, 0.5 * d),
            fluid_min=(-0.5 * d, -0.5 * d, -0.5 * d),
            fluid_max=(1.0 + 0.5 * d, 1.0 + 0.5 * d, 0.5 * d),
            fluid_counts=(particles, particles, 1),
            particle_diameter=d,
            sim2d=True,
            boundary_method="bender2019",
            gravity=(0.0, 0.0, 0.0),
            dt=0.2 * d,
            cfl_max_time_step_size=0.2 * d,
            cfl_min_time_step_size=1.0e-7,
            viscosity=viscosity,
            boundary_viscosity=0.0,
            viscosity_method="weiler2018" if viscosity else "none",
            kernel_method="cubic",
            scheme="divergence_free",
            free_surface=False,
        ),
        precision="f64",
    )

    def mode():
        x, y = np.pi * np.asarray(simulation.positions)[:, :2].T
        return np.stack([np.sin(x) * np.cos(y), -np.cos(x) * np.sin(y)], axis=1)

    simulation.velocities[:, :2] = mode()
    energy = (np.asarray(simulation.velocities) ** 2).sum(axis=1).mean()
    while simulation._time < end_time - 1.0e-9:
        simulation.step()
    velocities = np.asarray(simulation.velocities)[:, :2]
    exact = np.exp(-2.0 * np.pi**2 * viscosity * simulation._time) * mode()
    return (
        (velocities**2).sum(axis=1).mean() / energy,
        np.sqrt(((velocities - exact) ** 2).sum(axis=1).mean()),
        np.asarray(simulation.densities),
        simulation._time,
    )


def test_divergence_free_vortex_keeps_energy_and_density() -> None:
    energy, _, densities, _ = _taylor_green(40, 0.0, 1.0)
    # Nothing dissipates in the equations, and nothing may add energy.
    assert 0.95 < energy <= 1.001
    assert 930.0 < densities.min() and densities.max() < 1070.0


def test_vortex_decays_at_the_viscous_rate() -> None:
    def numerical_viscosity(particles):
        energy, error, _, time = _taylor_green(particles, 1.0e-3, 1.0)
        return -np.log(energy) / (4.0 * np.pi**2 * time) - 1.0e-3, error

    coarse, coarse_error = numerical_viscosity(40)
    fine, fine_error = numerical_viscosity(80)
    # At both resolutions a few percent of the real viscosity, 1e-3.
    assert abs(coarse) < 5.0e-5
    assert abs(fine) < 5.0e-5
    assert coarse_error < 0.008
    assert fine_error < 0.8 * coarse_error


@pytest.mark.parametrize("dimension", [2, 3])
def test_enclosed_fluid_stays_at_rest_under_gravity(dimension) -> None:
    simulation = _filled_tank(
        dimension, scheme="divergence_free", free_surface=False
    )
    simulation.run_steps(50)
    # Gravity must not stir a full tank at all, not even at particle scale.
    assert np.abs(np.asarray(simulation.velocities)).max() < 1.0e-5
    y = np.asarray(simulation.positions)[:, 1]
    slope = np.polyfit(y, np.asarray(simulation.pressure), 1)[0]
    assert slope == pytest.approx(-9810.0, rel=1.0e-3)


@pytest.mark.parametrize("free_surface", [False, True])
@pytest.mark.parametrize("density", [100.0, 1000.0, 3000.0])
def test_submerged_cube_accelerates_with_its_added_mass(density, free_surface) -> None:
    d, side = 0.05, 0.2
    low, high = 0.5 - side / 2, 0.5 + side / 2
    simulation = DFSPH(
        DamBreakConfig(
            domain_max=(1.0, 1.0, 1.0),
            fluid_counts=(20, 20, 20),
            fluid_geometry=BooleanFluidGeometry(
                BoxFluidGeometry((-d / 2,) * 3, (1 + d / 2,) * 3),
                BoxFluidGeometry((low,) * 3, (high,) * 3),
                "difference",
            ),
            particle_diameter=d,
            boundary_map_resolution=(20, 20, 20),
            rigid_bodies=(
                RigidBodyDefinition(
                    geometry=BoxGeometry((side,) * 3),
                    center=(0.5, 0.5, 0.5),
                    density=density,
                ),
            ),
            viscosity=1.0e-3,
            dt=1.0e-3,
            cfl_max_time_step_size=1.0e-3,
            scheme="divergence_free",
            free_surface=free_surface,
        ),
        precision="f64",
    )
    simulation.run_steps(60)
    ratio = density / 1000.0
    # A cube carries about 0.64 of its volume of fluid along; the nearby walls
    # add some more.
    expected = 9.81 * (1.0 - ratio) / (ratio + 0.64) * simulation._time**2 / 2
    moved = simulation.rigid_body_positions[1][1] - 0.5
    if density == 1000.0:
        assert abs(moved) < 1.0e-3
    else:
        assert 0.5 < moved / expected < 1.1


@pytest.mark.parametrize("boundary_method", ["bender2019", "akinci2012"])
def test_gate_holds_the_water_until_it_follows_its_path(boundary_method) -> None:
    configuration = dam_break_lobovsky.build_configuration(
        20, boundary_method=boundary_method
    )
    (gate,) = configuration.rigid_bodies
    release = 0.03
    held = replace(gate, path=lambda t: gate.path(max(t - release, 0.0)))
    simulation = DFSPH(replace(configuration, rigid_bodies=(held,)), precision="f64")
    d = configuration.particle_diameter

    def front():
        return simulation.positions[:, 0].max()

    while simulation._time + simulation.dt < release:
        simulation.step()
    assert front() < dam_break_lobovsky.RESERVOIR
    while simulation._time < release + 0.05:
        simulation.step()
    lift = simulation.rigid_body_positions[1][1] - gate.center[1]
    expected = dam_break_lobovsky.GATE_SPEED * (simulation._time - release)
    assert lift == pytest.approx(expected, rel=1.0e-9)
    # The water escapes below the gate and nowhere else.
    beyond = simulation.positions[:, 0] > (
        dam_break_lobovsky.RESERVOIR + dam_break_lobovsky.GATE_THICKNESS
    )
    assert beyond.any()
    assert simulation.positions[beyond, 1].max() < lift + d


def test_weiler2018_vortex_decays_at_the_exact_rate() -> None:
    energy, error, _, time = _taylor_green(40, 0.01, 1.0)
    assert energy == pytest.approx(np.exp(-4.0 * np.pi**2 * 0.01 * time), rel=0.06)
    assert error < 0.02


@pytest.mark.parametrize("dimension", [2, 3])
def test_divergence_free_pressure_conserves_momentum(dimension) -> None:
    d = 0.05
    flat = dimension == 2
    center = (1.0, 1.0, 0.0 if flat else 1.0)
    simulation = DFSPH(
        DamBreakConfig(
            domain_max=(2.0, 2.0, d if flat else 2.0),
            fluid_geometry=SphereFluidGeometry(center, 0.3),
            particle_diameter=d,
            sim2d=flat,
            boundary_method="bender2019",
            gravity=(0.0, 0.0, 0.0),
            viscosity=0.0,
            viscosity_method="none",
            dt=1.0e-3,
            cfl_max_time_step_size=1.0e-3,
            scheme="divergence_free",
        ),
        precision="f64",
    )
    # A squeezed blob: strong pressure, no net momentum change.
    offset = np.asarray(simulation.positions) - np.asarray(center)
    simulation.velocities[:, 0] = 0.3 - offset[:, 0] - 0.5 * offset[:, 1]
    simulation.velocities[:, 1] = 0.1 + 2.0 * offset[:, 0]
    masses = np.asarray(simulation.volumes)[:, None]

    def momenta():
        x = np.asarray(simulation.positions)
        v = np.asarray(simulation.velocities)
        return (masses * v).sum(axis=0), (masses * np.cross(x, v)).sum(axis=0)

    linear, angular = momenta()
    scale = np.abs(linear).max()
    simulation.step()
    assert np.asarray(simulation.pressure).max() > 1.0
    linear_after, angular_after = momenta()
    np.testing.assert_allclose(linear_after, linear, atol=1.0e-10 * scale)
    # The position correction moves particles after the projection; it is
    # small, central and carries no momentum.
    np.testing.assert_allclose(angular_after, angular, atol=1.0e-3 * scale)


def test_cavity_density_is_uniform_where_the_lid_meets_the_walls() -> None:
    from hagelslag.scenes.lid_driven_cavity import create_simulation

    simulation = create_simulation(
        particles_per_axis=20,
        boundary_method="bender2019",
        viscosity_method="weiler2018",
        scheme="divergence_free",
    )
    densities = np.asarray(simulation.densities)
    assert np.ptp(densities) < 0.003 * densities.mean()


def test_collapsing_column_stays_incompressible_at_high_resolution() -> None:
    # The first step violates the constraint in the bottom row only. A solver
    # that stops on the mean residual lets fine columns fall through it.
    from hagelslag.scenes.dam_break_lobovsky import build_configuration

    simulation = DFSPH(build_configuration(100), precision="f64")
    simulation.run_steps(60)
    assert np.asarray(simulation.densities).max() < 1060.0


def test_dam_break_matches_the_measured_levels() -> None:
    from hagelslag.scenes.dam_break_lobovsky import (
        build_configuration,
        compare,
        simulate,
    )

    result = simulate(build_configuration(30), 4.5, verbose=False)
    errors = compare(result)
    # RMS distance in units of the initial depth.
    for gauge in ("h1", "h2", "h3"):
        assert errors[gauge] < 0.03
    # One spacing. The error here is 0.026 to 0.028 at every resolution: the
    # measured level and the measured front disagree at this gauge.
    assert errors["h4"] < 1.0 / 30.0
    assert np.diff(result["energy"]).max() < 0.003 * result["energy"][0]


def test_channel_flow_has_the_exact_profile_and_pressure_gradient() -> None:
    result = channel_flow.simulate(20, end_time=5.0, start=3.0)
    assert result["velocity_error"] < 0.02
    assert result["pressure_gradient"] == pytest.approx(1.0, abs=0.05)


def test_wave_theory_reduces_to_lamb_at_small_viscosity() -> None:
    k = standing_wave.WAVENUMBER
    n = standing_wave.growth(1.0e-6)
    assert n.imag == pytest.approx((k * np.tanh(k)) ** 0.5, rel=1.0e-4)
    assert n.real == pytest.approx(-2.0e-6 * k * k, rel=0.01)
    # Without the transposed gradient a surface has half the dissipation.
    half = standing_wave.growth(1.0e-6, stress_free=False)
    assert half.real == pytest.approx(0.5 * n.real, rel=0.01)


def test_standing_wave_has_the_exact_frequency_and_viscous_damping() -> None:
    viscous = standing_wave.simulate(25)
    inviscid = standing_wave.simulate(25, viscosity_method="none")
    assert viscous["growth"].imag == pytest.approx(viscous["exact"].imag, rel=0.005)
    # What the viscosity adds to the damping by the scheme.
    added = viscous["growth"].real - inviscid["growth"].real
    assert added == pytest.approx(viscous["exact"].real, rel=0.15)
