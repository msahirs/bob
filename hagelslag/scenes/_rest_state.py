"""Bring a closed scene to a genuine rest state before the simulation starts.

A free-surface scene tolerates almost any sampling mass: gravity compacts the
fluid until it reaches rest density and the surface absorbs whatever volume is
left over. SPlisHSPlasH relies on that, which is why FluidModel::initMasses can
hardcode ``m_V = 0.8 * diam^d`` -- "mass is slightly reduced to prevent
pressure at the beginning of the simulation". That mass is never revisited:
initMasses is called only from initModel and setDensity0.

A closed, gravity-free box has neither escape route, so the sampling itself has
to be the rest state, and neither the mass nor the particle positions are right
out of the sampler:

  * too little mass and every particle sits below rho0. DFSPH's density
    constraint is one-sided -- it only resists compression -- so the pressure
    solve never switches on and the fluid drifts apart into voids.
  * too much mass and no arrangement reaches rho0, so the solve runs to its
    iteration cap on every step without ever meeting its error target.
  * even at the right mass, a lattice sampled up to a wall is over-dense in the
    first row or two, because every boundary model over-weights the layer it
    stands in for.

Both are fixed here without assuming anything about the boundary model. The
positions are relaxed by stepping the solver with the velocities zeroed after
each step, which turns the pressure solve into a pure position relaxation; the
mass is then rescaled to whatever density that relaxed arrangement actually
settles at. Iterating the two converges to rho = rho0 at every particle.

Because it measures the assembled simulation rather than modelling the wall, it
calibrates Akinci sample sheets, Bender volume maps and anything added later
alike -- each converges to its own mass, which is the point.
"""

from __future__ import annotations

import numpy as np


def relax_to_rest_state(
    simulation,
    *,
    settle_steps: int = 200,
    passes: int = 4,
    tolerance: float = 1.0e-4,
    verbose: bool = False,
) -> dict:
    """Relax positions and calibrate mass until the scene is at rest density.

    Returns a summary of the converged state. The simulation is left at t=0
    with zero velocity, ready to run.
    """
    velocities = np.asarray(simulation.velocities)
    volumes = np.asarray(simulation.volumes)
    density0 = float(simulation.config.density0)
    if not (velocities.flags.writeable and volumes.flags.writeable):
        raise RuntimeError("simulation state buffers are not writable")

    # A prescribed-motion wall would drive a flow instead of letting the
    # scene settle, so every boundary velocity is held at zero for the
    # relaxation and restored afterwards.
    body_velocity = np.asarray(simulation.rigid_body_velocities)
    saved_velocity = body_velocity.copy()
    body_velocity[:] = 0.0

    def settle() -> None:
        for _ in range(settle_steps):
            simulation.run(1, save_every=0)
            # Discarding the velocity each step leaves only the displacement the
            # pressure solve asked for, so this relaxes positions instead of
            # simulating a flow that would have to be damped out afterwards.
            velocities[:] = 0.0

    scale = float("inf")
    used = 0
    for used in range(1, passes + 1):
        settle()
        scale = density0 / float(np.asarray(simulation.densities).mean())
        volumes *= scale
        if abs(scale - 1.0) < tolerance:
            break
    settle()

    body_velocity[:] = saved_velocity
    velocities[:] = 0.0
    simulation._time = 0.0
    simulation._step_offset = int(simulation._simulation.step_index)
    density = np.asarray(simulation.densities)
    summary = {
        "passes": used,
        "volume_factor": float(volumes.mean() / simulation.config.particle_diameter ** 2),
        "density_mean": float(density.mean()),
        "density_max": float(density.max()),
        "mean_error": float(np.abs(density / density0 - 1.0).mean()),
    }
    if verbose:
        print(
            f"rest state: {summary['passes']} passes  "
            f"rho={summary['density_mean']:.2f} (max {summary['density_max']:.2f})  "
            f"mean|err|={summary['mean_error']:.2e}  "
            f"V/d^2={summary['volume_factor']:.5f}",
            flush=True,
        )
    return summary
