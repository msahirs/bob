from __future__ import annotations

import sys

import numpy as np
import pytest

from hagelslag import (
    BoxGeometry,
    DamBreakConfig,
    DFSPH,
    RigidBodyDefinition,
    SphereFluidGeometry,
)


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
def test_uniform_initialization_matches_splishsplash_effective_volume(
    simulation_2d: bool, dimension: int
) -> None:
    simulation = DFSPH(uniform_configuration(simulation_2d=simulation_2d))
    positions = np.asarray(simulation.positions)
    densities = np.asarray(simulation.densities)
    diameter = simulation.resolved_particle_diameter
    support_radius = simulation.resolved_support_radius

    np.testing.assert_allclose(
        simulation.volumes,
        0.8 * diameter**dimension,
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

    # SPlisHSPlasH FluidModel::initModel assigns V=0.8*d^dim. A regular
    # lattice therefore starts around 80% of rho0; DFSPH only corrects positive
    # compression, not free-surface under-density.
    effective_density_percent = 100.0 * densities[interior].mean() / 1000.0
    assert effective_density_percent == pytest.approx(80.0, abs=0.15)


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
