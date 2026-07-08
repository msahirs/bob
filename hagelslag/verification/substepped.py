from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from hagelslag.runtime.jax_flags import configure_jax_runtime_env


def _rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _thread_env(threads: int) -> dict[str, str]:
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(int(threads))
    env.setdefault("OMP_PROC_BIND", "close")
    env.setdefault("OMP_PLACES", "cores")
    return env


def _config(args: argparse.Namespace):
    configure_jax_runtime_env()
    from hagelslag.runtime.config import DamBreakConfig

    count = int(args.fluid_count)
    return DamBreakConfig(
        domain_min=(0.0, 0.0, 0.0),
        domain_max=(1.2, 0.6, 0.6),
        fluid_min=(0.08, 0.08, 0.1),
        fluid_max=(1.08, 0.58, 0.5),
        fluid_counts=(count, count, count),
        boundary_method="bender2019",
        boundary_map_resolution=(int(args.boundary_resolution),) * 3,
        boundary_cache_dir=None,
        jax_compilation_cache_dir=str(args.output_dir / "jax_cache"),
        steps_per_z_sort=int(args.sort_interval),
        dt=float(args.dt),
        output_dir=str(args.output_dir),
    )


def _stats_payload(solver, *, label: str, elapsed_s: float, steps: int, rss_before_mb: float) -> dict[str, object]:
    stats = dict(solver.last_step_stats)
    diagnostics = {
        key: float(value)
        for key, value in stats.items()
        if key.startswith("native_") or key in {"pressure_iterations", "divergence_iterations"}
    }
    return {
        "label": label,
        "steps": int(steps),
        "elapsed_s": float(elapsed_s),
        "step_s": float(elapsed_s / max(int(steps), 1)),
        "rss_before_mb": float(rss_before_mb),
        "rss_peak_mb": _rss_mb(),
        "native": diagnostics,
    }


def run_case(args: argparse.Namespace) -> dict[str, object]:
    if args.omp_threads is not None:
        os.environ.update(_thread_env(int(args.omp_threads)))

    configure_jax_runtime_env()
    import jax

    from hagelslag.solvers.dfsph import DFSPH

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = _config(args)

    construct_rss = _rss_mb()
    t0 = perf_counter()
    solver = DFSPH(config)
    construct_s = perf_counter() - t0
    particle_count = int(solver.positions.shape[0])

    run_results: list[dict[str, object]] = []
    profile_dir = args.output_dir / "jax_profile" if args.jax_profile else None
    if profile_dir is not None:
        profile_dir.mkdir(parents=True, exist_ok=True)

    for run_index in range(int(args.repeats)):
        label = "first_compile_execute" if run_index == 0 else f"steady_{run_index}"
        rss_before = _rss_mb()
        t1 = perf_counter()
        if profile_dir is not None and run_index == 0:
            with jax.profiler.trace(str(profile_dir), create_perfetto_link=False):
                state = solver.run_steps(int(args.steps))
        else:
            state = solver.run_steps(int(args.steps))
        state.positions.block_until_ready()
        elapsed_s = perf_counter() - t1
        run_results.append(
            _stats_payload(
                solver,
                label=label,
                elapsed_s=elapsed_s,
                steps=int(args.steps),
                rss_before_mb=rss_before,
            )
        )

    output = {
        "verification": "substepped_dfsph_bender2019",
        "particles": particle_count,
        "requested_fluid_count": int(args.fluid_count),
        "steps_per_run": int(args.steps),
        "repeats": int(args.repeats),
        "omp_threads": os.environ.get("OMP_NUM_THREADS", "default"),
        "jax_devices": [str(device) for device in jax.devices("cpu")],
        "construct_s": float(construct_s),
        "construct_rss_before_mb": float(construct_rss),
        "construct_rss_peak_mb": _rss_mb(),
        "boundary": "bender2019_static_rigid_container",
        "config": asdict(config),
        "runs": run_results,
        "jax_profile_dir": None if profile_dir is None else str(profile_dir),
    }
    result_path = args.output_dir / "substepped_verification.json"
    result_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2), flush=True)
    return output


def run_thread_sweep(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, object]] = []
    for threads in [int(item) for item in args.thread_sweep.split(",") if item.strip()]:
        output_dir = args.output_dir / f"omp_{threads}"
        cmd = [
            sys.executable,
            "-m",
            "hagelslag.verification.substepped",
            "--worker",
            "--fluid-count",
            str(int(args.fluid_count)),
            "--steps",
            str(int(args.steps)),
            "--repeats",
            str(int(args.repeats)),
            "--sort-interval",
            str(int(args.sort_interval)),
            "--boundary-resolution",
            str(int(args.boundary_resolution)),
            "--dt",
            str(float(args.dt)),
            "--output-dir",
            str(output_dir),
            "--omp-threads",
            str(threads),
        ]
        if args.jax_profile:
            cmd.append("--jax-profile")
        completed = subprocess.run(cmd, env=_thread_env(threads), text=True, capture_output=True)
        print(completed.stdout, end="", flush=True)
        if completed.returncode != 0:
            print(completed.stderr, end="", file=sys.stderr, flush=True)
            return
        summaries.append(json.loads((output_dir / "substepped_verification.json").read_text(encoding="utf-8")))
    (args.output_dir / "thread_sweep.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Substepped production DFSPH verification.")
    parser.add_argument("--fluid-count", type=int, default=150)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--omp-threads", type=int, default=None)
    parser.add_argument("--thread-sweep", type=str, default="")
    parser.add_argument("--sort-interval", type=int, default=1000)
    parser.add_argument("--boundary-resolution", type=int, default=20)
    parser.add_argument("--dt", type=float, default=0.0015)
    parser.add_argument("--jax-profile", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs") / "verification" / "substepped_dfsph")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.thread_sweep and not args.worker:
        run_thread_sweep(args)
    else:
        run_case(args)


if __name__ == "__main__":
    main()
