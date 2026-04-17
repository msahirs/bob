from __future__ import annotations

from dataclasses import replace

import numpy as np

from .runtime.config import DamBreakConfig
from .simulation import Simulation
from .solvers.time_step import TimeStep
from .geometry.fluid_block import make_fluid_block


def _check_regular_block_seeding() -> None:
    config = DamBreakConfig(
        domain_max=(1.6, 0.8, 0.8),
        fluid_min=(0.0, 0.0, 0.1),
        fluid_max=(0.5985, 0.5985, 0.6985),
        fluid_counts=(20, 20, 20),
        particle_diameter=0.0285,
        support_radius=0.057,
    )
    points = make_fluid_block(config)
    assert points.shape[0] == 8000
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    assert np.allclose(mins, np.array([0.0285, 0.0285, 0.1285]))
    assert np.allclose(maxs, np.array([0.57, 0.57, 0.67]))


def _source_like_config() -> DamBreakConfig:
    return DamBreakConfig(
        domain_max=(1.2, 0.6, 0.6),
        fluid_min=(0.0285, 0.0285, 0.1),
        fluid_max=(0.342, 0.228, 0.456),
        particle_diameter=0.0285,
        support_radius=0.057,
        dt=0.003,
        viscosity=1e-3,
        boundary_viscosity=1e-3,
        max_pressure_iterations=16,
        max_divergence_iterations=16,
        cfl_min_time_step_size=0.003,
        cfl_max_time_step_size=0.003,
    )


def _initial_density_state(config: DamBreakConfig, boundary_method: str) -> tuple[np.ndarray, TimeStep]:
    time_step = Simulation(replace(config, boundary_method=boundary_method)).time_step
    time_step.boundary_model.project_particles(time_step.positions, time_step.velocities)
    time_step.boundary_model.update_for_fluid(time_step.positions, time_step.velocities)
    time_step._find_neighbors()
    densities = time_step.compute_densities()
    return densities, time_step


def _check_source_like_startup_density_bounds() -> None:
    config = _source_like_config()
    # Akinci2012 and Bender2019 use different boundary approximations, so
    # exact startup parity is not a stable invariant. Keep the smoke check on
    # source-like boundedness and finite boundary contributions instead.
    for boundary_method in ("akinci2012", "bender2019"):
        rho, time_step = _initial_density_state(config, boundary_method)
        assert np.isfinite(rho).all(), boundary_method
        assert float(rho.max()) <= config.density0, boundary_method
        boundary_sum = time_step.neighborhood_data.boundary_kernel_weighted_sum
        assert np.isfinite(boundary_sum).all(), boundary_method
        assert float(boundary_sum.max()) > 0.0, boundary_method


def _check_source_like_startup_response() -> None:
    config = _source_like_config()
    particle_solver = Simulation(config).time_step
    particle_solver.step()

    bender_solver = Simulation(replace(config, boundary_method="bender2019")).time_step
    bender_solver.step()

    particle_vmax = particle_solver.last_step_stats["max_velocity"]
    bender_vmax = bender_solver.last_step_stats["max_velocity"]
    expected_gravity_step = abs(config.gravity[1]) * config.dt
    assert abs(particle_vmax - expected_gravity_step) <= 1.0e-12
    assert abs(bender_vmax - particle_vmax) <= 1.0e-12


def _check_source_like_short_run_stays_inside() -> None:
    config = _source_like_config()
    domain_min = np.asarray(config.domain_min, dtype=np.float64)
    domain_max = np.asarray(config.domain_max, dtype=np.float64)
    for boundary_method in ("akinci2012", "bender2019"):
        time_step = Simulation(replace(config, boundary_method=boundary_method)).time_step
        for _ in range(25):
            time_step.step()
            outside = ((time_step.positions < domain_min[None, :]) | (time_step.positions > domain_max[None, :])).any(axis=1)
            assert not np.any(outside), boundary_method


def main() -> None:
    _check_regular_block_seeding()
    _check_source_like_startup_density_bounds()
    _check_source_like_startup_response()
    _check_source_like_short_run_stays_inside()
    config = DamBreakConfig(
        domain_max=(0.6, 0.45, 0.45),
        fluid_max=(0.24, 0.32, 0.28),
        particle_diameter=0.05,
        support_radius=0.1,
        dt=0.001,
        max_pressure_iterations=16,
        max_divergence_iterations=16,
        output_dir="outputs/smoke",
    )
    time_step = Simulation(config).time_step
    time_step.run(steps=5)
    assert np.isfinite(time_step.positions).all()
    assert np.isfinite(time_step.velocities).all()
    assert np.isfinite(time_step.densities).all()
    print(
        f"ok particles={time_step.positions.shape[0]} "
        f"boundary={time_step.boundary_positions.shape[0]} "
        f"rho=[{time_step.densities.min():.2f}, {time_step.densities.max():.2f}]"
    )


if __name__ == "__main__":
    main()
