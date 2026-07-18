"""24-cube variant of the rigid_blocks scene (4x3x2 airborne lattice).

Same physics, output bundle, and video pipeline as rigid_blocks; only the
lattice shape and body count differ.

    JAX_PLATFORMS=cpu OMP_NUM_THREADS=8 python -m hagelslag.scenes.rigid_blocks_24
"""

from __future__ import annotations

import argparse

from .rigid_blocks import DEFAULT_SEED, run


LATTICE_SHAPE = (4, 3, 2)  # (nx, ny, nz) -> 24 bodies


def main() -> None:
    parser = argparse.ArgumentParser(description="24-cube rigid-only contact simulation.")
    parser.add_argument("--steps", type=int, default=780)
    parser.add_argument("--dt", type=float, default=0.004)
    parser.add_argument("--output-dir", type=str, default="outputs/rigid_cubes_24")
    parser.add_argument("--save-every", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    run(
        args.steps,
        args.dt,
        args.output_dir,
        args.save_every,
        args.log_every,
        args.seed,
        lattice_shape=LATTICE_SHAPE,
    )


if __name__ == "__main__":
    main()
