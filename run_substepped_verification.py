from __future__ import annotations

import argparse
import cProfile
import inspect
import json
import pstats
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from hagelslag.runtime.config import DamBreakConfig
from hagelslag.simulation import Simulation
from hagelslag.boundaries.rigid_body import RigidBodyState
from hagelslag.boundaries.volume_map import BoxVolumeMap
from hagelslag.boundaries.bender2019 import Bender2019BoundarySet, Bender2019RuntimeData, volume_map_surface_samples


DEFAULT_PROFILE_DIR = Path("outputs") / "profiles"
DEFAULT_PROFILE_PREFIX = "run_substepped_verification"
DEFAULT_BOUNDARY_CACHE_DIR = Path(".cache") / "hagelslag_boundaries"
DEFAULT_JAX_COMPILATION_CACHE_DIR = Path(".cache") / "jax_compilation"

def _bender_runtime_from_cube_spec(
    spec: dict,
    support_radius: float,
    particle_radius: float,
    dtype: jnp.dtype | None = None,
    cache_dir: Path | None = None,
) -> Bender2019RuntimeData:
    dtype = jnp.asarray(0.0).dtype if dtype is None else dtype
    center = jnp.asarray(spec["center"], dtype=dtype)
    size = jnp.asarray(spec["size"], dtype=dtype)
    density = float(spec["density"])
    resolution = jnp.asarray(spec["volume_map_resolution"], dtype=jnp.int32)
    
    body = RigidBodyState.dynamic_box(
        center=center,
        size=size,
        density=density,
    )
    
    vmap = BoxVolumeMap(
        box_min=-0.5 * size,
        box_max=0.5 * size,
        support_radius=support_radius,
        particle_radius=particle_radius,
        map_resolution=resolution,
        solid_inside=True,
        cache_dir=None if cache_dir is None else str(cache_dir),
    )
    
    grid = vmap.m_map
    surface_local_points, surface_weights = volume_map_surface_samples(vmap, dtype)
    
    return Bender2019RuntimeData(
        rigid_body=body,
        box_min=jnp.asarray(vmap.box_min, dtype=dtype),
        box_max=jnp.asarray(vmap.box_max, dtype=dtype),
        map_domain_min=jnp.asarray(grid.m_domain_min, dtype=dtype),
        map_domain_max=jnp.asarray(grid.m_domain_max, dtype=dtype),
        map_resolution=jnp.asarray(grid.m_resolution, dtype=jnp.int32),
        map_cell_size=jnp.asarray(grid.m_cell_size, dtype=dtype),
        map_inv_cell_size=jnp.asarray(grid.m_inv_cell_size, dtype=dtype),
        map_cells=jnp.asarray(grid.m_cells, dtype=jnp.int32),
        signed_distance_nodes=jnp.asarray(grid.m_nodes[vmap.m_signed_distance_field_id], dtype=dtype),
        boundary_volume_nodes=jnp.asarray(grid.m_nodes[vmap.m_boundary_volume_field_id], dtype=dtype),
        surface_local_points=surface_local_points,
        surface_weights=surface_weights,
        support_radius=float(support_radius),
        particle_radius=float(particle_radius),
        map_thickness=float(vmap.map_thickness),
        solid_inside=True,
        closed_faces=(True, True, True, True, True, True),
    )


def write_stats(profile_path: Path, text_path: Path) -> None:
    with text_path.open("w", encoding="utf-8") as fh:
        stats = pstats.Stats(str(profile_path), stream=fh)
        stats.strip_dirs().sort_stats("cumtime").print_stats(80)
        fh.write("\n--- internal time ---\n")
        stats.sort_stats("tottime").print_stats(80)


def configure_axes(ax: plt.Axes, config: DamBreakConfig) -> None:
    ax.set_xlim(config.domain_min[0], config.domain_max[0])
    ax.set_ylim(config.domain_min[2], config.domain_max[2])
    ax.set_zlim(config.domain_min[1], config.domain_max[1])
    ax.set_box_aspect(
        (
            config.domain_max[0] - config.domain_min[0],
            config.domain_max[2] - config.domain_min[2],
            config.domain_max[1] - config.domain_min[1],
        )
    )
    ax.set_xlabel("x")
    ax.set_ylabel("z")
    ax.set_zlabel("y")
    ax.view_init(elev=18.0, azim=-120.0)

def save_frame(output_dir: Path, step: int, positions: np.ndarray, velocities: np.ndarray, bender: Bender2019BoundarySet, config: DamBreakConfig) -> None:
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    configure_axes(ax, config)
    
    # Calculate speeds for coloring
    speeds = np.linalg.norm(velocities, axis=1)
    # Map speeds to color: Blue to White. 
    # Custom cmap: Blue (min) -> White (max)
    from matplotlib.colors import LinearSegmentedColormap
    colors_bw = ["#0000FF", "#FFFFFF"] 
    cmap_bw = LinearSegmentedColormap.from_list("blue_white", colors_bw)
    
    # Plot fluid
    ax.scatter(
        positions[:, 0],
        positions[:, 2],
        positions[:, 1],
        s=8, # Bigger particles
        c=speeds,
        cmap=cmap_bw,
        alpha=0.9,
        edgecolors='none',
        depthshade=True,
    )
    
    # Plot cube if present
    if len(bender.bodies) > 1:
        body_data = bender.bodies[1]
        rb = body_data.rigid_body
        
        box_min = np.asarray(body_data.box_min)
        box_max = np.asarray(body_data.box_max)
        corners_local = np.array([
            [box_min[0], box_min[1], box_min[2]],
            [box_max[0], box_min[1], box_min[2]],
            [box_max[0], box_max[1], box_min[2]],
            [box_min[0], box_max[1], box_min[2]],
            [box_min[0], box_min[1], box_max[2]],
            [box_max[0], box_min[1], box_max[2]],
            [box_max[0], box_max[1], box_max[2]],
            [box_min[0], box_max[1], box_max[2]],
        ])
        
        # Transform corners to world space
        # RigidBodyState.local_to_world is a JAX function, we can use numpy here for plotting
        pos = np.array(rb.position)
        rot = np.array(rb.rotation)
        corners_world = (corners_local @ rot.T) + pos
        
        # Swap Y and Z for plotting (Matplotlib: X, Z, Y)
        def swap_yz(pts):
            return pts[:, [0, 2, 1]]
        
        c_plot = swap_yz(corners_world)
        
        # Define the 6 faces
        faces = [
            [c_plot[0], c_plot[1], c_plot[2], c_plot[3]],
            [c_plot[4], c_plot[5], c_plot[6], c_plot[7]],
            [c_plot[0], c_plot[1], c_plot[5], c_plot[4]],
            [c_plot[2], c_plot[3], c_plot[7], c_plot[6]],
            [c_plot[0], c_plot[3], c_plot[7], c_plot[4]],
            [c_plot[1], c_plot[2], c_plot[6], c_plot[5]]
        ]
        
        ax.add_collection3d(Poly3DCollection(faces, facecolors='gray', linewidths=1, edgecolors='black', alpha=0.8))

    ax.set_title(f"Step {step:05d}")
    fig.tight_layout()
    fig.savefig(output_dir / f"frame_{step:05d}.png", dpi=100)
    plt.close(fig)

def create_video(output_dir: Path, pattern: str = "frame_*.png"):
    frames = sorted(output_dir.glob(pattern))
    if not frames:
        raise RuntimeError(f"No frames matched {output_dir / pattern}")

    video_frames = output_dir / "video_frames"
    video_frames.mkdir(exist_ok=True)
    for old_frame in video_frames.glob("frame_*.png"):
        old_frame.unlink()
    for index, frame in enumerate(frames, start=1):
        shutil.copy2(frame, video_frames / f"frame_{index:05d}.png")

    output_video = output_dir / "simulation.mp4"
    if output_video.exists():
        output_video.unlink()

    cmd = [
        "ffmpeg", "-y",
        "-framerate", "30",
        "-i", str(video_frames / "frame_%05d.png"),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        str(output_video),
    ]
    subprocess.run(cmd, check=True)
    print(f"Video saved to {output_video}")


def load_scene(args: argparse.Namespace) -> tuple[DamBreakConfig, dict | None]:
    with open(args.config, "r", encoding="utf-8") as f:
        config_dict = json.load(f)

    rigid_cube_spec = config_dict.pop("rigid_cube", None)
    config_dict.pop("source_config", None)
    config_dict.pop("notes", None)
    config_dict.pop("particle_diameter", None)
    config_dict.pop("support_radius", None)
    config_dict.pop("sampling_spacing", None)
    config_dict.pop("boundary_sample_distance", None)
    config_dict["output_dir"] = str(args.output_dir)
    config_dict["fluid_counts"] = (args.fluid_count, args.fluid_count, args.fluid_count)
    config_dict["neighbor_search_backend"] = "compactnsearch"
    config_dict["support_radius"] = None
    config_dict["neighbor_max_particles_per_cell"] = 8
    config_dict["neighbor_max_pairs_per_particle"] = 24
    if args.cpu_devices is not None:
        config_dict["jax_device_count"] = int(args.cpu_devices)
    if config_dict.get("boundary_cache_dir") is None:
        config_dict["boundary_cache_dir"] = str(DEFAULT_BOUNDARY_CACHE_DIR)
    if config_dict.get("jax_compilation_cache_dir") is None:
        config_dict["jax_compilation_cache_dir"] = str(DEFAULT_JAX_COMPILATION_CACHE_DIR)

    valid_keys = set(inspect.signature(DamBreakConfig).parameters.keys())
    config_dict = {k: v for k, v in config_dict.items() if k in valid_keys}
    return DamBreakConfig(**config_dict), rigid_cube_spec


def make_solver(args: argparse.Namespace):
    config, rigid_cube_spec = load_scene(args)
    sim = Simulation(config)
    solver = sim.time_step

    if rigid_cube_spec:
        tank_runtime = solver._params.bender
        cube_runtime = _bender_runtime_from_cube_spec(
            rigid_cube_spec,
            config.support_radius,
            config.particle_radius,
            dtype=solver.dtype,
            cache_dir=config.boundary_cache_path,
        )
        bender_set = Bender2019BoundarySet((tank_runtime, cube_runtime))
        solver._set_bender_runtime(bender_set)

    return config, rigid_cube_spec, solver


def advance_verification_case(solver, steps: int, save_every: int, checkpoint_callback=None):
    if checkpoint_callback is None:
        save_steps = [steps]
    else:
        save_steps = sorted({1, steps, *range(save_every, steps + 1, save_every)})
    completed_steps = 0
    final_state = None

    for step in save_steps:
        advance = step - completed_steps
        if advance == 1:
            final_state = solver.step()
        else:
            final_state = solver.run_steps(advance)
        completed_steps = step
        if checkpoint_callback is not None:
            checkpoint_callback(step, final_state)

    final_state.positions.block_until_ready()
    return final_state


def build_profile_paths(output_dir: Path) -> tuple[Path, Path]:
    profile_dir = output_dir / DEFAULT_PROFILE_DIR.name
    profile_dir.mkdir(parents=True, exist_ok=True)
    return (
        profile_dir / f"{DEFAULT_PROFILE_PREFIX}.prof",
        profile_dir / f"{DEFAULT_PROFILE_PREFIX}.txt",
    )


def save_checkpoint(
    output_dir: Path,
    step: int,
    state,
    bender: Bender2019BoundarySet,
    config: DamBreakConfig,
    rigid_cube_spec: dict | None,
    save_frames: bool,
) -> None:
    print(f"Saving data at step {step}")
    if save_frames:
        save_frame(output_dir, step, state.positions, state.velocities, bender, config)
    np.savez_compressed(
        output_dir / f"snapshot_{step:05d}.npz",
        positions=state.positions,
        velocities=state.velocities,
        densities=state.densities,
        time=np.asarray(state.time, dtype=np.float64),
        step=np.asarray(step, dtype=np.int32),
        cube_position=bender.bodies[1].rigid_body.position if rigid_cube_spec else None,
        cube_velocity=bender.bodies[1].rigid_body.velocity if rigid_cube_spec else None,
        cube_angular_velocity=bender.bodies[1].rigid_body.angular_velocity if rigid_cube_spec else None,
    )


def run_profiled_advance(args: argparse.Namespace, solver, output_dir: Path, checkpoint_callback=None):
    profile_path, text_path = build_profile_paths(output_dir)
    profiler = cProfile.Profile()
    t0 = perf_counter()
    final_state = profiler.runcall(
        advance_verification_case,
        solver,
        args.steps,
        args.save_every,
        checkpoint_callback,
    )
    elapsed_s = perf_counter() - t0
    profiler.dump_stats(str(profile_path))
    write_stats(profile_path, text_path)
    return final_state, elapsed_s, text_path


def save_config(output_dir: Path, config: DamBreakConfig, rigid_cube_spec: dict | None) -> None:
    full_config = asdict(config)
    if rigid_cube_spec:
        full_config["rigid_cube"] = rigid_cube_spec
    (output_dir / "config.json").write_text(json.dumps(full_config, indent=2))

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("outputs/dambreak_15cubed_dt0002_500steps_verification_pgs_contact/config.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/dambreak_60cubed_dt0002_100steps_iterative_fix"),
    )
    parser.add_argument("--fluid-count", type=int, default=60)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--cpu-devices", type=int, default=None)
    parser.add_argument("--no-frames", action="store_true")
    parser.add_argument("--no-snapshots", action="store_true")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if args.fluid_count <= 0:
        parser.error("--fluid-count must be positive")
    if args.steps <= 0:
        parser.error("--steps must be positive")
    if args.save_every <= 0:
        parser.error("--save-every must be positive")
    if args.cpu_devices is not None and args.cpu_devices <= 0:
        parser.error("--cpu-devices must be positive")
    return args


def run_verification(args: argparse.Namespace) -> None:
    if args.cpu_devices is not None:
        jax.config.update("jax_num_cpu_devices", int(args.cpu_devices))
    config, rigid_cube_spec, solver = make_solver(args)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    devices = ", ".join(str(device) for device in jax.devices("cpu"))
    print(f"source_config={args.config}")
    print(f"fluid_count={args.fluid_count}")
    print(f"steps={args.steps}")
    print(f"save_every={args.save_every}")
    print(f"particles={solver.positions.shape[0]}")
    print(f"neighbor_backend={config.neighbor_search_backend}")
    print(f"neighbor_max_particles_per_cell={config.neighbor_max_particles_per_cell}")
    print(f"neighbor_max_pairs_per_particle={config.neighbor_max_pairs_per_particle}")
    print(f"bender_constraint_tolerance={config.bender_constraint_tolerance}")
    print(f"bender_constraint_max_iterations={config.bender_constraint_max_iterations}")
    print(f"rigid_cube={'yes' if rigid_cube_spec is not None else 'no'}")
    print(f"cpu_devices={devices}")
    print(f"profiling={'full_cprofile' if args.profile else 'off'}")
    print(f"save_frames={'no' if args.no_frames else 'yes'}")
    print(f"save_snapshots={'no' if args.no_snapshots else 'yes'}")

    print(f"Starting simulation with {args.steps} steps, saving every {args.save_every} frames...")
    checkpoint_callback = None
    if not args.no_snapshots:
        def checkpoint_callback(step: int, state) -> None:
            save_checkpoint(
                output_dir,
                step,
                state,
                solver._params.bender,
                config,
                rigid_cube_spec,
                not args.no_frames,
            )

    if args.profile:
        _, elapsed_s, profile_txt = run_profiled_advance(args, solver, output_dir, checkpoint_callback)
        profile_msg = f" profile={profile_txt}"
    else:
        t0 = perf_counter()
        advance_verification_case(solver, args.steps, args.save_every, checkpoint_callback=checkpoint_callback)
        elapsed_s = perf_counter() - t0
        profile_msg = ""

    print(
        f"verification_case: steps={args.steps} save_every={args.save_every} elapsed_s={elapsed_s:.4f} "
        f"step_s={elapsed_s / args.steps:.5f}{profile_msg} last_step_stats={solver.last_step_stats}"
    )

    save_config(output_dir, config, rigid_cube_spec)

    if not args.no_frames:
        print("Simulation complete. Creating video...")
        create_video(output_dir)


def main() -> None:
    args = parse_args()
    run_verification(args)

if __name__ == "__main__":
    main()
