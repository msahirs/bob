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
    def pressure_tolerance_percent(self) -> float:
        """Configured SPlisHSPlasH average-density tolerance, in percent."""
        return 100.0 * self.pressure_eta / self.density0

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
            "pressure_tolerance_percent": self.pressure_tolerance_percent,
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
            "pressure_actual_percent": self.pressure_actual_percent,
            "pressure_tolerance_percent": self.pressure_tolerance_percent,
            "divergence_actual_error": self.divergence.actual_error,
        }

    @staticmethod
    def format_timing_line(stats: dict[str, float]) -> str:
        """Per-phase native timings from the solver's own instrumentation.

        Every one of these is already measured inside the FFI kernels and stashed
        in the diagnostics buffer; nothing here adds work.  Percentages are of
        the summed phases, not of wall time, so a large gap between the two
        indicates time spent outside the native step (host sync, Python, IO).
        """
        phases = (
            ("search", "native_search_s"),
            ("bndry", "native_bender_boundary_s"),
            ("dens", "native_density_s"),
            ("div", "native_divergence_s"),
            ("npf", "native_nonpressure_s"),
            ("cfl", "native_cfl_s"),
            ("press", "native_pressure_s"),
            ("integ", "native_integrate_s"),
            ("sort", "native_sort_s"),
        )
        vals = [(name, float(stats.get(key, 0.0))) for name, key in phases]
        total = sum(v for _, v in vals) or 1.0
        wall = float(stats.get("elapsed_s", 0.0))
        threads = int(stats.get("native_omp_max_threads", 0))
        body = "  ".join(f"{n}={1e3*v:6.2f}ms({100*v/total:4.1f}%)" for n, v in vals)
        return (
            f"    native={1e3*total:7.2f}ms  wall={1e3*wall:7.2f}ms  "
            f"other={1e3*(wall-total):6.2f}ms  threads={threads}\n"
            f"    {body}"
        )

    @staticmethod
    def summarise_timing(samples: list[dict[str, float]], warmup: int = 5) -> str:
        """Median per-phase cost over a whole run.

        Sampling the breakdown at a few log points is far too noisy to compare
        builds -- step-to-step wall time on this workload varies by well over
        10%.  The median across every step is stable enough to attribute a
        change to a code edit rather than to scheduling noise.  The first
        `warmup` steps are dropped (JIT, first-touch page faults, cold caches).
        """
        import statistics

        rows = samples[warmup:] or samples
        phases = [
            ("search", "native_search_s"), ("bndry", "native_bender_boundary_s"),
            ("dens", "native_density_s"), ("div", "native_divergence_s"),
            ("npf", "native_nonpressure_s"), ("cfl", "native_cfl_s"),
            ("press", "native_pressure_s"), ("integ", "native_integrate_s"),
            ("sort", "native_sort_s"),
        ]
        med = {n: statistics.median([float(r.get(k, 0.0)) for r in rows]) for n, k in phases}
        tot = sum(med.values()) or 1.0
        wall = statistics.median([float(r.get("elapsed_s", 0.0)) for r in rows])
        nz = {n: sum(1 for r in rows if float(r.get(k, 0.0)) > 0) for n, k in phases}
        out = [f"\n=== per-phase median over {len(rows)} steps (warmup {warmup} dropped) ==="]
        out.append(f"{'phase':>8} {'median ms':>11} {'share':>7} {'steps>0':>9}")
        for n, _ in phases:
            out.append(f"{n:>8} {1e3*med[n]:11.2f} {100*med[n]/tot:6.1f}% {nz[n]:9d}")
        out.append(f"{'TOTAL':>8} {1e3*tot:11.2f}   median wall {1e3*wall:.2f} ms")
        return "\n".join(out)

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
