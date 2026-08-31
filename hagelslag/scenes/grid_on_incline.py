"""Grid on an inclined plane: Westhofen, Jeske & Bender (SCA 2023) Fig. 5.

A flat grid of fluid particles slides down an inclined, particle-sampled
plane. Nothing but the boundary handling of Eqs. (32)/(34) shapes its motion:
apart from itself, a particle's neighbourhood is essentially all boundary
samples (Sec. 6, Grid Model).

The uncorrected SPH normal of a sampled plane is slightly wrong wherever the
fluid particle is not aligned with the boundary lattice (Sec. 5.1, Fig. 3).
Those tilted normals push the pressure force off-plane, which the paper
reports as "drift and small particle jumps" that break the grid up. The RKPM
correction fits the plane exactly, so the grid slides down intact.

Two deliberate choices in the setup:

* The plane is kept horizontal and gravity is tilted instead. In the plane's
  own frame that is the same problem, and it avoids needing a rotated fluid
  block, which the scene config cannot express.

* The fluid particles are spaced further apart than the support radius, so
  that "apart from itself, the neighborhood of each particle consists of only
  boundary particles" (Sec. 6). That is not a detail of the scene, it is what
  makes the experiment exact. Linear consistency gives

      sum_k grad Phi_k(x_i) (x) (x_k - x_i) = I,

  and with every boundary sample in the plane y = 0 we can write
  x_k - x_i = t_k - h e_y with t_k in-plane. Taking the y column leaves

      sum_k grad Phi_k(x_i) = -(1/h) e_y,

  exactly -- direction *and* magnitude, set by the height h alone and
  independent of where the particle sits relative to the boundary sampling.
  So every corrected particle at a given height feels an identical force, the
  grid translates rigidly, and the spread is zero. That is what Sec. 5.1 means
  by "completely eliminates any non-physical drift or jumping".

  Let the fluid particles see each other and the identity no longer holds:
  the sum then runs over fluid neighbours too, edge particles lose theirs, and
  the grid frays at its border for reasons that have nothing to do with the
  boundary handling.

  Uncorrected, none of this applies. Each particle samples the boundary
  lattice at its own phase, reads its own slightly wrong normal, and is pushed
  in its own slightly wrong direction -- so a perfectly regular boundary is
  enough to break the grid up, which is the point of Fig. 5.

Run:
    OMP_NUM_THREADS=8 python -m hagelslag.scenes.grid_on_incline --steps 600
    OMP_NUM_THREADS=8 python -m hagelslag.scenes.grid_on_incline --steps 600 \
        --gradient-correction
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ..config import DamBreakConfig
from ..simulation import DFSPH

GRID = 20                 # 20 x 20 fluid particles, one layer
DIAMETER = 0.05
# Wider than the support radius (2d), so no fluid particle sees another and
# the neighbourhood is boundary-only, as the paper's Grid Model requires.
FLUID_SPACING = 2.2       # in fluid diameters
INITIAL_HEIGHT = 0.51     # above the plane, in diameters; near equilibrium
INCLINE_DEGREES = 20.0
GRAVITY = 9.81
PLANE_HALF = 2.0          # boundary plane half-extent, in metres
UPHILL_MARGIN = 1.5       # plane extent behind the grid's start, in metres
TIME_STEP = 4.0e-4        # fixed, so cfl_min == cfl_max below
# One layer, which is what an Akinci boundary is: a sampling of the object's
# *surface*, with the pseudo-mass Psi_k = rho0 V_k standing in for the solid
# behind it. Sec. 5.1's exactness rests on it -- "since all particles of the
# boundary object lie in one plane, the fit exactly equals the surface". Add
# a second layer and the samples no longer lie in a plane, there is nothing
# for the shape function to fit exactly, and the corrected normal stops being
# exact: measured over 60 phases on this wall, one layer gives 0 deg error and
# |n| = rho0/height to 6e-16, while four layers give 0.14 deg and a 20% error
# in |n|.
WALL_SPACING = 1.0        # boundary sample spacing, in fluid diameters
WALL_LAYERS = 1
BOUNDARY_JITTER = 0.35    # in-plane sampling irregularity, in diameters


def slide_distance(steps: int) -> float:
    """How far the grid slides in `steps`, from constant acceleration.

    a = g sin(theta) down the slope and it starts at rest, so the distance
    grows as t^2: five times the steps is twenty-five times the plane.
    """
    t = steps * TIME_STEP
    return 0.5 * GRAVITY * math.sin(math.radians(INCLINE_DEGREES)) * t * t


def build_configuration(output_dir: str = "outputs/grid_on_incline", *,
                        gradient_correction: bool = False,
                        viscosity_method: str = "weiler2018",
                        viscosity: float = 0.0,
                        boundary_viscosity: float = 0.0,
                        viscosity_error: float = 1.0e-6,
                        viscosity_iterations: int = 200,
                        plane_half: float = PLANE_HALF,
                        plane_downhill: float = PLANE_HALF) -> DamBreakConfig:
    d = DIAMETER
    theta = math.radians(INCLINE_DEGREES)
    span = (GRID + 1) * FLUID_SPACING * d
    # One layer of fluid, resting one diameter above the plane at y = 0.
    y = INITIAL_HEIGHT * d
    return DamBreakConfig(
        domain_min=(-UPHILL_MARGIN - 1.0, -0.5, -plane_half - 1.0),
        domain_max=(plane_downhill + 1.0, 1.0, plane_half + 1.0),
        # The scene resolver derives the particle diameter from the fluid
        # block as min over axes of extent/(count+1), so every axis has to be
        # sized for that formula -- including the single-particle y axis. The
        # y extent of 2d (count 1 -> spacing d) is what sets the diameter,
        # since the in-plane axes are deliberately spaced wider; get it wrong
        # and the thin axis silently halves the diameter for the whole
        # simulation, and with it the support radius.
        fluid_min=(-0.5 * span, y - d, -0.5 * span),
        fluid_max=(0.5 * span, y + d, 0.5 * span),
        fluid_counts=(GRID, 1, GRID),
        particle_diameter=d,
        fluid_volume_factor=1.0,
        boundary_method="akinci2012",
        boundary_sample_distance=WALL_SPACING * d,
        density0=1000.0,
        # Tilted gravity == inclined plane, in the plane's frame.
        gravity=(GRAVITY * math.sin(theta), -GRAVITY * math.cos(theta), 0.0),
        dt=TIME_STEP,
        cfl_factor=0.5,
        cfl_min_time_step_size=TIME_STEP,
        cfl_max_time_step_size=TIME_STEP,
        # Spatial re-sorting permutes the particle array, which would make any
        # per-particle comparison against the initial grid compare different
        # particles at each step. 400 particles gain nothing from the ordering.
        steps_per_z_sort=0,
        # The paper states it used Weiler et al. [2018] for every scene, so
        # that is the model here -- but with nu = 0, which is what the Grid
        # Model actually implies. The neighbourhood is boundary-only, so the
        # fluid-fluid term has no neighbours and is identically empty; the only
        # way viscosity could act is a fluid-boundary coupling, and in
        # SPlisHSPlasH that is gated by an explicit boundary coefficient which
        # is zero unless a scene sets it. Weiler is therefore enabled and
        # contributes nothing, which is the point: Fig. 5 isolates the boundary
        # handling of Sec. 5.1, independently of the viscosity of Sec. 5.2.
        #
        # A nonzero nu is not a closer match to the paper, it is a different
        # scene. This repo coupled an Akinci wall as an Adami no-slip wall at
        # the *fluid* viscosity (see wallDynamicViscosity in
        # _viscosity_weiler2018.cpp), so nu = 1e-2 turns the plane into a
        # friction surface: the slide collapses from 12.1d to 0.85d and the
        # wall shear, which is not corrected and does not need to be, injects
        # its own tangential error that swamps the ghost force being measured.
        viscosity_method=viscosity_method,
        viscosity=viscosity,
        boundary_viscosity=boundary_viscosity,
        # The default 1e-2 relative tolerance lets the implicit solve exit at
        # zero iterations while the residual is already under it, so the
        # viscosity is silently skipped entirely for small nu and only engages
        # -- badly under-converged -- past a threshold. An under-converged
        # viscous solve leaves a residual that is not a symmetric viscous
        # stress, which shows up here as distortion larger than the ghost force
        # the scene is meant to measure.
        max_viscosity_error=viscosity_error,
        max_viscosity_iterations=viscosity_iterations,
        vorticity_method="none",
        gradient_correction=gradient_correction,
        max_pressure_iterations=100,
        max_divergence_iterations=100,
        max_density_error_percent=0.05,
        output_dir=output_dir,
    )


def make_plane_builder(jitter: float = BOUNDARY_JITTER, seed: int = 4,
                       layers: int = WALL_LAYERS,
                       half_extent: float = PLANE_HALF,
                       downhill: float | None = None,
                       z_half: float | None = None):
    """Boundary plane at y = 0, jittered in-plane so the sampling is irregular.

    The jitter is applied to x and z only, never y, so the sampled surface is
    still exactly the y = 0 plane and the exact normal is exactly +y.
    """
    def build_plane(native, scene):
        d = DIAMETER
        spacing = WALL_SPACING * d
        # The grid only ever travels downhill, so a plane centred on the start
        # wastes half its samples behind it -- and at these run lengths that is
        # tens of thousands of particles the neighbour search would carry for
        # nothing.
        x_lo = -half_extent if downhill is None else -UPHILL_MARGIN
        x_hi = half_extent if downhill is None else downhill
        z_lo = -(half_extent if z_half is None else z_half)
        nx = int((x_hi - x_lo) / spacing)
        nz = int(-2 * z_lo / spacing)
        rng = np.random.default_rng(seed)
        points = []
        for layer in range(layers):
            for a in range(nx + 1):
                for b in range(nz + 1):
                    dx, dz = (rng.uniform(-jitter, jitter, 2) * spacing
                              if jitter else (0.0, 0.0))
                    points.extend((x_lo + a * spacing + dx,
                                   -layer * spacing,
                                   z_lo + b * spacing + dz))
        body = native.RigidBoundaryBody()
        body.akinci_boundary_particles = points
        body.position = (0.0, 0.0, 0.0)
        body.dynamic = False
        return [body]
    return build_plane


def create_simulation(output_dir: str = "outputs/grid_on_incline", *,
                      precision: str = "f64",
                      gradient_correction: bool = False,
                      boundary_jitter: float = BOUNDARY_JITTER,
                      wall_layers: int = WALL_LAYERS,
                      viscosity_method: str = "weiler2018",
                      viscosity: float = 0.0,
                      boundary_viscosity: float = 0.0,
                      viscosity_error: float = 1.0e-6,
                      viscosity_iterations: int = 200,
                      plane_half: float = PLANE_HALF,
                      plane_downhill: float | None = None) -> DFSPH:
    if plane_downhill is None:
        plane_downhill = plane_half
    return DFSPH.create_with_boundary_bodies(
        build_configuration(output_dir, gradient_correction=gradient_correction,
                            plane_half=plane_half,
                            plane_downhill=plane_downhill,
                            viscosity_method=viscosity_method,
                            viscosity=viscosity,
                            boundary_viscosity=boundary_viscosity,
                            viscosity_error=viscosity_error,
                            viscosity_iterations=viscosity_iterations),
        make_plane_builder(boundary_jitter, layers=wall_layers,
                           half_extent=plane_half,
                           downhill=plane_downhill, z_half=plane_half),
        precision=precision)


def to_world(points: np.ndarray) -> np.ndarray:
    """Rotate the simulation frame into one where the plane looks inclined.

    The scene keeps the plane at y = 0 and tilts gravity instead, which is the
    same problem in the plane's frame but renders as a flat floor with the
    particles sliding sideways for no visible reason. Rotating by -theta about
    z sends gravity (g sin t, -g cos t, 0) to (0, -g, 0) and the plane normal
    (0, 1, 0) to (sin t, cos t, 0), so gravity points down the screen and the
    plane is tilted by theta -- the view of Fig. 5. Rigid rotation, so it
    changes nothing measured, only what is drawn.
    """
    a = math.radians(-INCLINE_DEGREES)
    c, s = math.cos(a), math.sin(a)
    out = np.empty_like(points)
    out[:, 0] = c * points[:, 0] - s * points[:, 1]
    out[:, 1] = s * points[:, 0] + c * points[:, 1]
    out[:, 2] = points[:, 2]
    return out


def flatness(positions: np.ndarray) -> float:
    """RMS departure from the plane the grid started on (y = const)."""
    return float(np.sqrt(np.mean((positions[:, 1] - positions[:, 1].mean()) ** 2)))


def distortion(positions: np.ndarray, initial: np.ndarray) -> float:
    """RMS departure from a rigid translation of the initial grid.

    This is the quantity Fig. 5 is about, and the one an out-of-plane measure
    misses. A normal tilted by an angle a puts a tan(a) fraction of the
    boundary force in the *tangential* direction, so the ghost force is mostly
    in-plane: the grid shears and scrambles while staying flat.

    Measured against the nearest site of the translated initial grid rather
    than against particle i's own initial position, because the neighbour
    search re-sorts the particle array into spatial order whenever the fastest
    particle has moved half a support radius -- which no configuration flag
    turns off, since that trigger is independent of the sort interval. Indexing
    into the initial array after such a sort compares different particles and
    reports a distortion of tens of diameters for a grid that is in fact
    perfectly rigid. Both the mean translation and a nearest-site lookup are
    invariant to that permutation.
    """
    translated = initial + (positions.mean(axis=0) - initial.mean(axis=0))
    residual = positions - translated[cKDTree(translated).query(positions)[1]]
    in_plane = np.sqrt(np.mean(residual[:, 0] ** 2 + residual[:, 2] ** 2))
    normal = np.sqrt(np.mean(residual[:, 1] ** 2))
    return float(np.sqrt(in_plane ** 2 + normal ** 2)), float(in_plane), float(normal)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--gradient-correction", action="store_true")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--boundary-jitter", type=float, default=BOUNDARY_JITTER,
                    help="in-plane boundary sampling jitter, in diameters; "
                         "0 gives the paper's symmetric case")
    ap.add_argument("--viscosity-method", default="weiler2018")
    ap.add_argument("--viscosity-error", type=float, default=1.0e-6)
    ap.add_argument("--viscosity-iterations", type=int, default=200)
    ap.add_argument("--viscosity", type=float, default=0.0)
    ap.add_argument("--boundary-viscosity", type=float, default=0.0)
    ap.add_argument("--wall-layers", type=int, default=WALL_LAYERS,
                    help="boundary layers; 1 is a surface sampling")
    ap.add_argument("--plane-half", type=float, default=1.4,
                    help="plane half-width across the slope, in metres")
    ap.add_argument("--plane-downhill", type=float, default=None,
                    help="plane length down the slope; defaults to the "
                         "distance the grid will actually cover")
    ap.add_argument("--save-every", type=int, default=0,
                    help="write snapshot_*.npz every N steps for play_particles")
    ap.add_argument("--output-dir", default="outputs/grid_on_incline")
    a = ap.parse_args()

    out = Path(a.output_dir)
    sim = create_simulation(a.output_dir,
                            gradient_correction=a.gradient_correction,
                            boundary_jitter=a.boundary_jitter,
                            wall_layers=a.wall_layers,
                            viscosity_method=a.viscosity_method,
                            viscosity=a.viscosity,
                            boundary_viscosity=a.boundary_viscosity,
                            viscosity_error=a.viscosity_error,
                            viscosity_iterations=a.viscosity_iterations,
                            plane_half=a.plane_half,
                            plane_downhill=(a.plane_downhill
                                            if a.plane_downhill is not None
                                            else slide_distance(a.steps)
                                                 + 0.5 * (GRID + 1)
                                                   * FLUID_SPACING * DIAMETER
                                                 + 1.0))
    d = DIAMETER
    p0 = np.asarray(sim.positions, dtype=np.float64).copy()

    travelled = None
    if a.save_every > 0:
        out.mkdir(parents=True, exist_ok=True)
        for stale in out.glob("snapshot_*.npz"):
            stale.unlink()
        travelled = [to_world(p0).min(axis=0), to_world(p0).max(axis=0)]

    def save(step: int) -> None:
        world = to_world(np.asarray(sim.positions, dtype=np.float64))
        travelled[0] = np.minimum(travelled[0], world.min(axis=0))
        travelled[1] = np.maximum(travelled[1], world.max(axis=0))
        np.savez_compressed(
            out / f"snapshot_{step:05d}.npz",
            positions=world,
            velocities=to_world(np.asarray(sim.velocities, dtype=np.float64)),
            time=np.asarray(step * TIME_STEP, dtype=np.float64),
            step=np.asarray(step, dtype=np.int32))

    def save_boundary() -> None:
        """Written after the run, so the strip can follow the whole trajectory.

        The plane has to be long enough for the grid to slide on -- the drift
        being measured accumulates with distance -- but drawing all of it would
        frame the camera on an expanse of empty wall. Keep only the band the
        grid actually crosses.
        """
        lo, hi = travelled
        b = to_world(np.asarray(sim.boundary_positions, dtype=np.float64))
        keep = ((b[:, 0] > lo[0] - 0.2) & (b[:, 0] < hi[0] + 0.2) &
                (b[:, 2] > lo[2] - 0.2) & (b[:, 2] < hi[2] + 0.2))
        b = b[keep]
        np.savez_compressed(out / "boundary.npz", positions=b)
        shown = np.vstack([b, lo[None, :], hi[None, :]])
        (out / "config.json").write_text(json.dumps({
            "domain_min": shown.min(axis=0).tolist(),
            "domain_max": shown.max(axis=0).tolist(),
            "particle_diameter": d,
        }, indent=2))

    if a.save_every > 0:
        save(0)
    print(f"particles={len(p0)} incline={INCLINE_DEGREES} deg "
          f"jitter={a.boundary_jitter}d layers={a.wall_layers} "
          f"visc={a.viscosity_method}({a.viscosity},bnd={a.boundary_viscosity}) "
          f"gradient_correction={a.gradient_correction}", flush=True)
    for step in range(1, a.steps + 1):
        sim.step()
        if a.save_every > 0 and step % a.save_every == 0:
            save(step)
        if step % a.log_every == 0 or step == 1:
            p = np.asarray(sim.positions, dtype=np.float64)
            total, in_plane, normal = distortion(p, p0)
            print(f"step={step:5d} distortion={total/d:9.6f}d "
                  f"[in-plane {in_plane/d:9.6f}d | normal {normal/d:9.6f}d]  "
                  f"slide={np.mean(p[:,0]-p0[:,0])/d:7.3f}d", flush=True)
    if a.save_every > 0:
        save_boundary()
    sim.close()


if __name__ == "__main__":
    main()
