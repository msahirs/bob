"""A 5x5x5 airborne lattice of equal cubes falling into a rigid pile.

Run on CPU with native contact-loop threading:
    JAX_PLATFORMS=cpu OMP_NUM_THREADS=8 python -m hagelslag.scenes.rigid_blocks
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ..boundaries import BoxGeometry, RigidBodyDefinition
from ..runtime.config import RigidBodySimulationConfig
from ..sim import Simulation


CUBE_SIZE = (0.06, 0.06, 0.06)
LATTICE_SPACING = 0.115
POSITION_JITTER = 0.004
DEFAULT_SEED = 7
LATTICE_SHAPE = (5, 5, 5)  # (nx, ny, nz) -> 125 bodies


def _uniform_rotation(generator: random.Random) -> tuple[tuple[float, float, float], ...]:
    first = generator.random()
    second = 2.0 * math.pi * generator.random()
    third = 2.0 * math.pi * generator.random()
    x = math.sqrt(1.0 - first) * math.sin(second)
    y = math.sqrt(1.0 - first) * math.cos(second)
    z = math.sqrt(first) * math.sin(third)
    w = math.sqrt(first) * math.cos(third)
    return (
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
        (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
        (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
    )


def build_config(
    output_dir: str,
    dt: float,
    seed: int = DEFAULT_SEED,
    lattice_shape: tuple[int, int, int] = LATTICE_SHAPE,
) -> RigidBodySimulationConfig:
    geometry = BoxGeometry(CUBE_SIZE)
    generator = random.Random(seed)
    nx, ny, nz = lattice_shape
    lattice_min_x = 0.5 * (0.8 - (nx - 1) * LATTICE_SPACING)
    lattice_min_z = 0.5 * (0.8 - (nz - 1) * LATTICE_SPACING)
    bodies = []
    for iy in range(ny):
        for iz in range(nz):
            for ix in range(nx):
                jitter = tuple(
                    generator.uniform(-POSITION_JITTER, POSITION_JITTER) for _ in range(3)
                )
                bodies.append(
                    RigidBodyDefinition(
                        geometry=geometry,
                        center=(
                            lattice_min_x + LATTICE_SPACING * ix + jitter[0],
                            0.62 + LATTICE_SPACING * iy + jitter[1],
                            lattice_min_z + LATTICE_SPACING * iz + jitter[2],
                        ),
                        density=700.0,
                        rotation=_uniform_rotation(generator),
                    )
                )
    return RigidBodySimulationConfig(
        domain_min=(0.0, 0.0, 0.0),
        domain_max=(0.8, 1.5, 0.8),
        dt=dt,
        contact_tolerance=1.0e-5,
        contact_max_iterations=200,
        rigid_bodies=tuple(bodies),
        output_dir=output_dir,
    )


def run(
    steps: int,
    dt: float,
    output_dir: str,
    save_every: int,
    log_every: int,
    seed: int,
    lattice_shape: tuple[int, int, int] = LATTICE_SHAPE,
) -> None:
    config = build_config(output_dir, dt, seed, lattice_shape)
    body_count = len(config.rigid_bodies)
    simulation = Simulation(config)
    time_step = simulation.time_step
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(asdict(config), indent=2))

    frames: list[np.ndarray] = [np.asarray(jax.device_get(time_step.positions), dtype=np.float32)]
    rotations: list[np.ndarray] = [np.asarray(jax.device_get(time_step.rotations), dtype=np.float32)]
    times: list[float] = [0.0]
    start = time.perf_counter()
    print(
        f"rigid_bodies={body_count} fluid_particles=0 steps={steps} dt={dt} output_dir={output}",
        flush=True,
    )
    for step in range(1, steps + 1):
        simulation.step()
        if save_every > 0 and (step % save_every == 0 or step == steps):
            frames.append(np.asarray(jax.device_get(time_step.positions), dtype=np.float32))
            rotations.append(np.asarray(jax.device_get(time_step.rotations), dtype=np.float32))
            times.append(time_step.simulation_time)
        if log_every > 0 and (step == 1 or step % log_every == 0 or step == steps):
            stats = time_step.last_step_stats
            half_size = jnp.asarray(CUBE_SIZE, dtype=time_step.positions.dtype) * 0.5
            floor_clearance = time_step.positions[:, 1] - jnp.sum(
                jnp.abs(time_step.rotations[:, 1, :]) * half_size[None, :], axis=1
            )
            minimum_floor_clearance = float(jax.device_get(floor_clearance.min()))
            print(
                f"step {step:4d}/{steps} t={time_step.simulation_time:.3f}s "
                f"min_floor_clearance={minimum_floor_clearance:.5f} "
                f"contacts={int(stats['native_rigid_contact_count'])} "
                f"iterations={int(stats['native_rigid_contact_iterations'])} "
                f"residual={stats['native_rigid_contact_residual']:.3e}",
                flush=True,
            )

    np.savez_compressed(
        output / "rigid_trajectory.npz",
        times=np.asarray(times, dtype=np.float64),
        positions=np.asarray(frames, dtype=np.float32),
        rotations=np.asarray(rotations, dtype=np.float32),
        size=np.asarray(CUBE_SIZE, dtype=np.float32),
    )
    elapsed = time.perf_counter() - start
    print(
        f"done wall={elapsed:.2f}s threads={int(time_step.last_step_stats['native_omp_max_threads'])} "
        f"wrote={output / 'rigid_trajectory.npz'}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="125-cube rigid-only contact simulation.")
    parser.add_argument("--steps", type=int, default=780)
    parser.add_argument("--dt", type=float, default=0.004)
    parser.add_argument("--output-dir", type=str, default="outputs/rigid_cubes_125")
    parser.add_argument("--save-every", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    run(args.steps, args.dt, args.output_dir, args.save_every, args.log_every, args.seed)


if __name__ == "__main__":
    main()
