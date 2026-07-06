from __future__ import annotations

import cProfile
from dataclasses import fields
import json
import pstats
from pathlib import Path
from time import perf_counter

from hagelslag.runtime.jax_flags import configure_jax_runtime_env

configure_jax_runtime_env()

import jax

from hagelslag.runtime.config import DamBreakConfig
from hagelslag.solvers.dfsph import DFSPH


SOURCE_CONFIG = Path("outputs") / "dambreak_15cubed_dt0002_500steps_verification_pgs_contact" / "config.json"
PROFILE_STEPS = 20
_CONFIG_FIELDS = {item.name for item in fields(DamBreakConfig)}


def make_config() -> DamBreakConfig:
    payload = {
        key: value
        for key, value in json.loads(SOURCE_CONFIG.read_text(encoding="utf-8")).items()
        if key in _CONFIG_FIELDS
    }
    payload.pop("particle_diameter", None)
    payload.pop("support_radius", None)
    payload.pop("sampling_spacing", None)
    payload.pop("boundary_sample_distance", None)
    payload.update(
        boundary_method="bender2019",
        fluid_counts=(20, 20, 20),
        output_dir=str(Path("outputs") / "profiles" / "dambreak_dt0002_20cubed_bender_compactnsearch"),
    )
    return DamBreakConfig(**payload)


def profile_construct() -> DFSPH:
    return DFSPH(make_config())


def run_steps(solver: DFSPH, steps: int) -> None:
    for _ in range(steps):
        solver.step()
    solver.positions.block_until_ready()


def profile_steady_steps(label: str, runner) -> None:
    out_dir = Path("outputs") / "profiles"
    solver = DFSPH(make_config())
    solver.step()
    solver.positions.block_until_ready()
    solver.step()
    solver.positions.block_until_ready()

    steps = PROFILE_STEPS
    profile_path = out_dir / f"jax_20cubed_steps_{label}.prof"
    text_path = out_dir / f"jax_20cubed_steps_{label}.txt"
    profiler = cProfile.Profile()
    t0 = perf_counter()
    profiler.runcall(runner, solver, steps)
    elapsed = perf_counter() - t0
    profiler.dump_stats(str(profile_path))
    write_stats(profile_path, text_path)
    print(
        f"{label}: steps={steps} elapsed_s={elapsed:.4f} "
        f"step_s={elapsed / steps:.5f} -> {text_path} last_step_stats={solver.last_step_stats}"
    )


def write_stats(profile_path: Path, text_path: Path) -> None:
    with text_path.open("w", encoding="utf-8") as fh:
        stats = pstats.Stats(str(profile_path), stream=fh)
        stats.strip_dirs().sort_stats("cumtime").print_stats(80)
        fh.write("\n--- internal time ---\n")
        stats.sort_stats("tottime").print_stats(80)


def main() -> None:
    out_dir = Path("outputs") / "profiles"
    out_dir.mkdir(parents=True, exist_ok=True)

    construct_profile = out_dir / "jax_20cubed_construct.prof"
    construct_txt = out_dir / "jax_20cubed_construct.txt"
    construct_profiler = cProfile.Profile()
    t0 = perf_counter()
    solver = construct_profiler.runcall(profile_construct)
    construct_elapsed = perf_counter() - t0
    construct_profiler.dump_stats(str(construct_profile))
    write_stats(construct_profile, construct_txt)

    devices = ", ".join(str(device) for device in jax.devices("cpu"))
    print(f"construct_s={construct_elapsed:.4f} -> {construct_txt}")
    print(f"source_config={SOURCE_CONFIG}")
    print(f"profile_steps={PROFILE_STEPS}")
    print(f"cpu_devices={devices}")
    del solver
    profile_steady_steps("step_api", run_steps)


if __name__ == "__main__":
    main()
