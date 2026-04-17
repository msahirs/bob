from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from ...runtime.config import DamBreakConfig
from ...runtime.state import SimulationState
from ..time_step import TimeStep
from .simulation_data import DFSPHSimulationData


@dataclass(slots=True)
class SolverIterationReport:
    iterations: int
    history: list[float]
    actual_error: float

    @property
    def final_residual(self) -> float:
        return float(self.history[-1] if self.history else 0.0)


@dataclass(slots=True)
class DFSPHStepReport:
    elapsed_s: float
    dt_used: float
    dt_next: float
    max_velocity: float
    pressure: SolverIterationReport
    divergence: SolverIterationReport
    pressure_eta: float
    divergence_eta: float
    density0: float

    @property
    def pressure_actual_percent(self) -> float:
        return 100.0 * self.pressure.actual_error / self.density0

    @property
    def divergence_actual_density_delta(self) -> float:
        return self.divergence.actual_error * self.dt_used

    @property
    def divergence_actual_percent(self) -> float:
        return 100.0 * self.divergence_actual_density_delta / self.density0

    def as_stats(self) -> dict[str, float]:
        return {
            "pressure_iterations": float(self.pressure.iterations),
            "divergence_iterations": float(self.divergence.iterations),
            "max_velocity": self.max_velocity,
            "elapsed_s": self.elapsed_s,
            "dt_used": self.dt_used,
            "dt_next": self.dt_next,
            "pressure_residual_final": self.pressure.final_residual,
            "pressure_actual_error": self.pressure.actual_error,
            "pressure_actual_percent": self.pressure_actual_percent,
            "pressure_eta": self.pressure_eta,
            "divergence_residual_final": self.divergence.final_residual,
            "divergence_actual_error": self.divergence.actual_error,
            "divergence_actual_density_delta": self.divergence_actual_density_delta,
            "divergence_actual_percent": self.divergence_actual_percent,
            "divergence_eta": self.divergence_eta,
        }

    def as_diagnostics(self) -> dict[str, object]:
        return {
            "pressure_history": self.pressure.history,
            "divergence_history": self.divergence.history,
            "pressure_actual_error": self.pressure.actual_error,
            "divergence_actual_error": self.divergence.actual_error,
        }

    def format_log_line(self, step: int, total_steps: int, sim_time: float) -> str:
        return (
            f"step={step}/{total_steps} "
            f"time={sim_time:.4f} "
            f"dt={self.dt_used:.6f} "
            f"step_s={self.elapsed_s:.3f} "
            f"vmax={self.max_velocity:.4f} "
            f"p_iter={self.pressure.iterations:d} "
            f"d_iter={self.divergence.iterations:d} "
            f"p_pct={self.pressure_actual_percent:.4f}% "
            f"div_pct={self.divergence_actual_percent:.4f}%"
        )


class DFSPH(TimeStep):
    def __init__(self, config: DamBreakConfig):
        super().__init__(config)
        self.simulation_data = DFSPHSimulationData.allocate(self.positions.shape[0])
        self.last_step_report: DFSPHStepReport | None = None
        self.last_step_stats: dict[str, float] = {}
        self.last_step_diagnostics: dict[str, object] = {}

    def compute_factors(self) -> np.ndarray:
        fluid_volume = self.config.fluid_volume
        grad_p_i = fluid_volume * self.neighborhood_data.fluid_grad_sum + self.neighborhood_data.boundary_grad_sum
        sum_grad_p_k = (fluid_volume * fluid_volume) * self.neighborhood_data.fluid_grad_sq_sum
        sum_grad_p_k += np.einsum("ij,ij->i", grad_p_i, grad_p_i)
        factors = np.zeros_like(sum_grad_p_k)
        valid = sum_grad_p_k > 1.0e-9
        factors[valid] = 1.0 / sum_grad_p_k[valid]
        return factors

    def compute_density_change(self, velocities: np.ndarray) -> np.ndarray:
        fluid_volume = self.config.fluid_volume
        change = np.zeros(velocities.shape[0], dtype=np.float64)
        if self.neighborhood_data.fluid_i.size:
            vel_diff = velocities[self.neighborhood_data.fluid_i] - velocities[self.neighborhood_data.fluid_j]
            contrib = fluid_volume * np.einsum("ij,ij->i", vel_diff, self.neighborhood_data.fluid_gradients)
            change += self._reduce_fluid_scalar_symmetric(contrib, self.work_buffers.fluid_scalar_work)
        if self.neighborhood_data.boundary_owner.size:
            change += np.einsum("ij,ij->i", velocities, self.neighborhood_data.boundary_grad_sum)
            change -= self.neighborhood_data.boundary_velocity_grad_sum
        return change

    def compute_pressure_accel(self, pressure_rho2: np.ndarray) -> np.ndarray:
        fluid_volume = self.config.fluid_volume
        accel = np.zeros((pressure_rho2.shape[0], 3), dtype=np.float64)
        if self.neighborhood_data.fluid_i.size:
            coeff = -fluid_volume * (
                pressure_rho2[self.neighborhood_data.fluid_i] + pressure_rho2[self.neighborhood_data.fluid_j]
            )
            fluid_terms = coeff[:, None] * self.neighborhood_data.fluid_gradients
            accel += self._reduce_fluid_vector_antisymmetric(fluid_terms, self.work_buffers.fluid_vector_work)
        if self.neighborhood_data.boundary_owner.size:
            accel -= pressure_rho2[:, None] * self.neighborhood_data.boundary_grad_sum
        return accel

    def compute_aij_pj(self, accel: np.ndarray) -> np.ndarray:
        fluid_volume = self.config.fluid_volume
        result = np.zeros(accel.shape[0], dtype=np.float64)
        if self.neighborhood_data.fluid_i.size:
            accel_diff = accel[self.neighborhood_data.fluid_i] - accel[self.neighborhood_data.fluid_j]
            contrib = fluid_volume * np.einsum("ij,ij->i", accel_diff, self.neighborhood_data.fluid_gradients)
            result += self._reduce_fluid_scalar_symmetric(contrib, self.work_buffers.fluid_scalar_work)
        if self.neighborhood_data.boundary_owner.size:
            result += np.einsum("ij,ij->i", accel, self.neighborhood_data.boundary_grad_sum)
        return result

    def compute_pressure_accel_and_aij_pj(self, pressure_rho2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fluid_volume = self.config.fluid_volume
        count = pressure_rho2.shape[0]
        accel = np.zeros((count, 3), dtype=np.float64)

        if self.neighborhood_data.fluid_i.size:
            fluid_coeff = -fluid_volume * (
                pressure_rho2[self.neighborhood_data.fluid_i] + pressure_rho2[self.neighborhood_data.fluid_j]
            )
            fluid_accel_terms = fluid_coeff[:, None] * self.neighborhood_data.fluid_gradients
            accel += self._reduce_fluid_vector_antisymmetric(fluid_accel_terms, self.work_buffers.fluid_vector_work)

        if self.neighborhood_data.boundary_owner.size:
            accel -= pressure_rho2[:, None] * self.neighborhood_data.boundary_grad_sum

        result = np.zeros(count, dtype=np.float64)
        if self.neighborhood_data.fluid_i.size:
            accel_diff = accel[self.neighborhood_data.fluid_i] - accel[self.neighborhood_data.fluid_j]
            fluid_contrib = fluid_volume * np.einsum("ij,ij->i", accel_diff, self.neighborhood_data.fluid_gradients)
            result += self._reduce_fluid_scalar_symmetric(fluid_contrib, self.work_buffers.fluid_scalar_work)
        if self.neighborhood_data.boundary_owner.size:
            result += np.einsum("ij,ij->i", accel, self.neighborhood_data.boundary_grad_sum)
        return accel, result

    def _divergence_solve(self) -> tuple[int, list[float], float]:
        cfg = self.config
        dt = self.dt
        density_change = np.maximum(self.compute_density_change(self.velocities), 0.0)
        valid = self.neighborhood_data.total_neighbor_counts >= 20
        density_change = np.where(valid, density_change, 0.0)
        factor = self.simulation_data.factors / dt
        if cfg.enable_divergence_warmstart:
            pressure = np.zeros_like(density_change)
            warmstart_valid = density_change > 0.0
            pressure[warmstart_valid] = 0.5 * np.minimum(self.simulation_data.pressure_rho2_v[warmstart_valid], 0.5) / dt
        else:
            pressure = density_change * factor
        iterations = 0
        eta = (cfg.max_divergence_error_percent * 0.01 * cfg.density0) / dt
        avg_error = np.inf
        history: list[float] = []
        while (iterations < cfg.min_divergence_iterations) or (
            iterations < cfg.max_divergence_iterations and avg_error > eta
        ):
            accel, aij = self.compute_pressure_accel_and_aij_pj(pressure)
            aij_pj = dt * aij
            residual = np.minimum(-density_change - aij_pj, 0.0)
            residual = np.where(valid, residual, 0.0)
            pressure = np.maximum(pressure - cfg.jacobi_omega * (-density_change - aij_pj) * factor, 0.0)
            avg_error = float(np.mean(-cfg.density0 * residual))
            history.append(avg_error)
            iterations += 1
        self.simulation_data.pressure_accel = self.compute_pressure_accel(pressure)
        self.velocities += dt * self.simulation_data.pressure_accel
        if cfg.enable_divergence_warmstart:
            self.simulation_data.pressure_rho2_v.fill(0.0)
            self.simulation_data.pressure_rho2_v[valid] = pressure[valid] * dt
        final_divergence = np.maximum(self.compute_density_change(self.velocities), 0.0)
        final_divergence = np.where(valid, final_divergence, 0.0)
        actual_error = float(np.mean(cfg.density0 * final_divergence))
        return iterations, history, actual_error

    def _pressure_solve(self) -> tuple[int, list[float], float]:
        cfg = self.config
        dt = self.dt
        self.simulation_data.density_adv = self.densities / cfg.density0 + dt * self.compute_density_change(self.velocities)
        factor = self.simulation_data.factors / (dt * dt)
        if cfg.enable_pressure_warmstart:
            pressure = np.zeros_like(self.simulation_data.density_adv)
            warmstart_valid = self.simulation_data.density_adv > 1.0
            pressure[warmstart_valid] = 0.5 * np.minimum(self.simulation_data.pressure_rho2[warmstart_valid], 0.00025) / (dt * dt)
        else:
            pressure = np.maximum(self.simulation_data.density_adv - 1.0, 0.0) * factor
        iterations = 0
        eta = cfg.max_density_error_percent * 0.01 * cfg.density0
        avg_error = np.inf
        history: list[float] = []
        while (iterations < cfg.min_pressure_iterations) or (
            iterations < cfg.max_pressure_iterations and avg_error > eta
        ):
            accel, aij = self.compute_pressure_accel_and_aij_pj(pressure)
            aij_pj = dt * dt * aij
            residual = np.minimum(1.0 - self.simulation_data.density_adv - aij_pj, 0.0)
            pressure = np.maximum(
                pressure - cfg.jacobi_omega * (1.0 - self.simulation_data.density_adv - aij_pj) * factor,
                0.0,
            )
            avg_error = float(np.mean(-cfg.density0 * residual))
            history.append(avg_error)
            iterations += 1
        self.simulation_data.pressure_accel = self.compute_pressure_accel(pressure)
        self.velocities += dt * self.simulation_data.pressure_accel
        if cfg.enable_pressure_warmstart:
            self.simulation_data.pressure_rho2.fill(0.0)
            compressed = self.simulation_data.density_adv > 1.0
            self.simulation_data.pressure_rho2[compressed] = pressure[compressed] * (dt * dt)
        final_density_adv = self.densities / cfg.density0 + dt * self.compute_density_change(self.velocities)
        actual_error = float(np.mean(np.maximum(final_density_adv - 1.0, 0.0) * cfg.density0))
        return iterations, history, actual_error

    def _build_iteration_report(
        self,
        iterations: int,
        history: list[float],
        actual_error: float,
    ) -> SolverIterationReport:
        return SolverIterationReport(
            iterations=iterations,
            history=history,
            actual_error=actual_error,
        )

    def _store_step_report(self, report: DFSPHStepReport) -> None:
        self.last_step_report = report
        self.last_step_stats = report.as_stats()
        self.last_step_diagnostics = report.as_diagnostics()

    def step(self) -> SimulationState:
        cfg = self.config
        t0 = perf_counter()
        dt_used = self.dt
        self.boundary_model.project_particles(self.positions, self.velocities)
        self.boundary_model.update_for_fluid(self.positions, self.velocities)
        self._find_neighbors()
        self.densities = self.compute_densities()
        self.simulation_data.factors = self.compute_factors()
        divergence = self._build_iteration_report(*self._divergence_solve())
        accel = np.repeat(cfg.gravity_vec[None, :], self.positions.shape[0], axis=0)
        accel += self.viscosity_model.apply(self)
        dt_next = self._update_time_step_size_cfl(accel, dt_used)
        self.velocities += dt_used * accel
        self.dt = dt_next
        pressure = self._build_iteration_report(*self._pressure_solve())
        self.positions += dt_used * self.velocities
        report = DFSPHStepReport(
            elapsed_s=perf_counter() - t0,
            dt_used=dt_used,
            dt_next=dt_next,
            max_velocity=float(np.max(np.linalg.norm(self.velocities, axis=1))),
            pressure=pressure,
            divergence=divergence,
            pressure_eta=cfg.max_density_error_percent * 0.01 * cfg.density0,
            divergence_eta=(cfg.max_divergence_error_percent * 0.01 * cfg.density0) / dt_used,
            density0=cfg.density0,
        )
        self._store_step_report(report)
        return self._snapshot_state(dt_used)

    def run(self, steps: int, save_every: int = 0, log_every: int = 0) -> list[SimulationState]:
        states: list[SimulationState] = []
        sim_time = 0.0
        for step in range(1, steps + 1):
            state = self.step()
            report = self.last_step_report
            if report is None:
                raise RuntimeError("DFSPH step report was not recorded")
            sim_time += report.dt_used
            state.time = sim_time
            state.step = step
            if log_every > 0 and (step % log_every == 0):
                print(report.format_log_line(step, steps, sim_time), flush=True)
            if save_every and step % save_every == 0:
                states.append(state)
        return states