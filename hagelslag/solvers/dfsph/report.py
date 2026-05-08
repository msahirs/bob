from __future__ import annotations

from dataclasses import dataclass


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
