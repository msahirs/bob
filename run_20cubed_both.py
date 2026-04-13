"""
Run 20-cubed dam-break at dt=0.01 for 500 steps with:
  - Bender2019 volume-map BC
  - Akinci2012 particle BC

Both run concurrently via multiprocessing.
Saves every step as .npz, renders PNG frames, encodes MP4.
"""
from __future__ import annotations

import multiprocessing
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ── shared config values ─────────────────────────────────────────────────────

COMMON = dict(
    domain_min=(0.0, 0.0, 0.0),
    domain_max=(1.6, 0.8, 0.8),
    fluid_min=(0.0, 0.0, 0.1),
    fluid_max=(0.5985, 0.5985, 0.6985),
    fluid_counts=(20, 20, 20),
    particle_diameter=0.0285,
    support_radius=0.057,
    dt=0.01,
    cfl_min_time_step_size=0.01,
    cfl_max_time_step_size=0.01,
    viscosity=0.001,
    boundary_viscosity=0.001,
    density0=1000.0,
    gravity=(0.0, -9.81, 0.0),
    max_pressure_iterations=16,
    max_divergence_iterations=16,
    min_pressure_iterations=2,
    min_divergence_iterations=1,
    max_density_error_percent=0.1,
    max_divergence_error_percent=0.2,
    jacobi_omega=0.5,
    enable_pressure_warmstart=True,
    enable_divergence_warmstart=True,
    cfl_factor=0.5,
    neighbor_search_backend="kdtree",
    boundary_map_resolution=(40, 20, 20),
    boundary_cache_dir=".cache/hagelslag_boundaries",
    steps_per_z_sort=500,
)

STEPS = 500
OUTPUT_ROOT = Path("outputs")

RUNS = [
    dict(boundary_method="bender2019",
         output_dir=str(OUTPUT_ROOT / "20cubed_bender_500steps")),
    dict(boundary_method="akinci2012",
         output_dir=str(OUTPUT_ROOT / "20cubed_akinci_500steps")),
]


# ── rendering helpers ─────────────────────────────────────────────────────────

def _configure_axes(ax: plt.Axes, domain_min, domain_max) -> None:
    ax.set_xlim(domain_min[0], domain_max[0])
    ax.set_ylim(domain_min[2], domain_max[2])
    ax.set_zlim(domain_min[1], domain_max[1])
    ax.set_box_aspect((
        domain_max[0] - domain_min[0],
        domain_max[2] - domain_min[2],
        domain_max[1] - domain_min[1],
    ))
    ax.set_xlabel("x")
    ax.set_ylabel("z")
    ax.set_zlabel("y")
    ax.view_init(elev=18.0, azim=-120.0)


def _save_frame(frames_dir: Path, positions: np.ndarray, step: int,
                domain_min, domain_max, label: str) -> None:
    fig = plt.figure(figsize=(8, 5))
    ax = fig.add_subplot(111, projection="3d")
    _configure_axes(ax, domain_min, domain_max)
    ax.scatter(
        positions[:, 0],
        positions[:, 2],
        positions[:, 1],
        s=4,
        c=positions[:, 1],
        cmap="viridis",
        depthshade=False,
    )
    ax.set_title(f"{label}  step {step:04d}  (t={step*0.01:.2f}s)")
    fig.tight_layout()
    fig.savefig(frames_dir / f"frame_{step:05d}.png", dpi=120)
    plt.close(fig)


def _encode_mp4(frames_dir: Path, out_mp4: Path, fps: int = 25) -> None:
    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-i", str(frames_dir / "frame_%05d.png"),
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "20",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    print(f"[encode] saved {out_mp4}", flush=True)


# ── worker ────────────────────────────────────────────────────────────────────

def _run_simulation(run_cfg: dict) -> None:
    # Import inside the worker so multiprocessing spawns cleanly on Windows
    from hagelslag.runtime.config import DamBreakConfig
    from hagelslag.api import HagelslagSimulation

    cfg_kwargs = {**COMMON, **run_cfg}
    cfg = DamBreakConfig(**cfg_kwargs)
    label = run_cfg["boundary_method"]
    out_dir = Path(run_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(exist_ok=True)

    print(f"[{label}] starting {STEPS} steps, saving all frames …", flush=True)
    sim = HagelslagSimulation(cfg)

    domain_min = list(cfg.domain_min)
    domain_max = list(cfg.domain_max)

    # Run step-by-step so we can save and render every single frame
    sim_time = 0.0
    for step in range(1, STEPS + 1):
        state = sim.step()
        sim_time += sim.solver.last_step_stats.get("dt_used", cfg.dt)

        # Save compressed snapshot every step
        np.savez_compressed(
            out_dir / f"snapshot_{step:05d}.npz",
            positions=state.positions,
            velocities=state.velocities,
            densities=state.densities,
            time=np.float64(sim_time),
            step=np.int32(step),
        )

        # Render frame
        _save_frame(frames_dir, state.positions, step,
                    domain_min, domain_max, label)

        if step % 50 == 0:
            stats = sim.solver.last_step_stats
            print(
                f"[{label}] step={step}/{STEPS} t={sim_time:.3f}s "
                f"p_iter={stats.get('pressure_iterations',0):.0f} "
                f"d_iter={stats.get('divergence_iterations',0):.0f} "
                f"vmax={stats.get('max_velocity',0):.3f}",
                flush=True,
            )

    # Save final state
    sim.write_output_bundle(output_dir=out_dir)

    # Encode MP4
    mp4_path = out_dir / f"dambreak_{label}_500steps.mp4"
    _encode_mp4(frames_dir, mp4_path, fps=25)
    print(f"[{label}] done → {mp4_path}", flush=True)


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Windows requires spawn (default), so the entry-point guard is mandatory.
    multiprocessing.set_start_method("spawn", force=True)

    processes = []
    for run_cfg in RUNS:
        p = multiprocessing.Process(target=_run_simulation, args=(run_cfg,))
        p.start()
        processes.append((run_cfg["boundary_method"], p))

    for label, p in processes:
        p.join()
        if p.exitcode != 0:
            print(f"[main] {label} exited with code {p.exitcode}", file=sys.stderr)
        else:
            print(f"[main] {label} finished OK", flush=True)
