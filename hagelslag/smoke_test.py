from __future__ import annotations

from dataclasses import replace

import numpy as np

from .runtime.config import DamBreakConfig
from .solvers.dfsph import DFSPHSolver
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


def _initial_density_state(config: DamBreakConfig, boundary_method: str) -> tuple[np.ndarray, DFSPHSolver]:
    solver = DFSPHSolver(replace(config, boundary_method=boundary_method))
    solver.boundary_model.project_particles(solver.positions, solver.velocities)
    solver.boundary_model.update_for_fluid(solver.positions, solver.velocities)
    solver._find_neighbors()
    densities = solver._compute_densities()
    return densities, solver


def _check_source_like_startup_density_parity() -> None:
    config = _source_like_config()
    rho_particle, particle_solver = _initial_density_state(config, "akinci2012")
    rho_bender, bender_solver = _initial_density_state(config, "bender2019")
    assert abs(float(rho_particle.max()) - float(rho_bender.max())) <= 1.0e-12
    assert float(rho_particle.max()) <= config.density0
    assert float(rho_bender.max()) <= config.density0
    assert (
        float(bender_solver.boundary_kernel_weighted_sum.max())
        <= float(particle_solver.boundary_kernel_weighted_sum.max()) + 1.0e-12
    )


def _check_source_like_startup_response() -> None:
    config = _source_like_config()
    particle_solver = DFSPHSolver(config)
    particle_solver.step()

    bender_solver = DFSPHSolver(replace(config, boundary_method="bender2019"))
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
        solver = DFSPHSolver(replace(config, boundary_method=boundary_method))
        for _ in range(25):
            solver.step()
            outside = ((solver.positions < domain_min[None, :]) | (solver.positions > domain_max[None, :])).any(axis=1)
            assert not np.any(outside), boundary_method


def main() -> None:
    _check_regular_block_seeding()
    _check_source_like_startup_density_parity()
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
    solver = DFSPHSolver(config)
    solver.run(steps=5)
    assert np.isfinite(solver.positions).all()
    assert np.isfinite(solver.velocities).all()
    assert np.isfinite(solver.densities).all()
    print(
        f"ok particles={solver.positions.shape[0]} "
        f"boundary={solver.boundary_positions.shape[0]} "
        f"rho=[{solver.densities.min():.2f}, {solver.densities.max():.2f}]"
    )


if __name__ == "__main__":
    main()
