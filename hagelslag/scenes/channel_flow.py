"""Plane Poiseuille flow between two pistons.

Fluid fills a channel of height H between two pistons that move at the mean
velocity U. The run is made in the frame of the pistons: a closed box whose top
and bottom walls slide backwards at U. Away from the pistons the flow is plane
Poiseuille flow, an exact solution of the Navier-Stokes equations:

    u / U = 6 eta (1 - eta) - 1,  eta = y / H
    dp/dx = -12 rho nu U / H^2

Both are measured, the pressure gradient included: nothing drives the flow but
the walls, so the gradient is an outcome of the pressure projection.

With `width` the channel is three-dimensional, a rectangular duct whose side walls
slide with the other two.

Run:
    python -m hagelslag.scenes.channel_flow --resolution 20 40
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from ..config import DamBreakConfig
from ..simulation import DFSPH
from ._rest_density import calibrate_rest_density

HEIGHT = 1.0
LENGTH = 8.0
MEAN_SPEED = 1.0
REYNOLDS = 50.0  # U H / nu
DENSITY = 1000.0
# The flow develops within about 2.5 H of the rear piston and feels the front one
# over about H.
WINDOW = (4.5, 6.5)


def exact_velocity(y: np.ndarray) -> np.ndarray:
    eta = y / HEIGHT
    return MEAN_SPEED * (6.0 * eta * (1.0 - eta) - 1.0)


def exact_pressure_gradient(reynolds: float = REYNOLDS) -> float:
    return -12.0 * DENSITY * MEAN_SPEED**2 / (reynolds * HEIGHT)


def create_simulation(
    resolution: int,
    *,
    reynolds: float = REYNOLDS,
    viscosity_method: str = "weiler2018",
    precision: str = "f64",
    length: float = LENGTH,
    width: float | None = None,
) -> DFSPH:
    """`resolution` is the number of elements over the height."""
    d = HEIGHT / resolution
    flat = width is None
    z = (-0.5 * d, 0.5 * d) if flat else (0.0, width)
    viscosity = MEAN_SPEED * HEIGHT / reynolds
    dt = 0.4 * d / MEAN_SPEED  # The walls are the fastest.
    configuration = DamBreakConfig(
        domain_min=(0.0, 0.0, z[0]),
        domain_max=(length, HEIGHT, z[1]),
        fluid_min=(-0.5 * d, -0.5 * d, -0.5 * d),
        fluid_max=(
            length + 0.5 * d,
            HEIGHT + 0.5 * d,
            0.5 * d if flat else width + 0.5 * d,
        ),
        fluid_counts=(
            round(length / d),
            resolution,
            1 if flat else round(width / d),
        ),
        particle_diameter=d,
        sim2d=flat,
        density0=DENSITY,
        gravity=(0.0, 0.0, 0.0),
        dt=dt,
        cfl_factor=1.0,
        cfl_min_time_step_size=1.0e-5,
        cfl_max_time_step_size=dt,
        kernel_method="cubic",
        viscosity_method=viscosity_method,
        viscosity=viscosity,
        boundary_viscosity=viscosity,
        max_density_error_percent=0.1,
        free_surface=False,
        scheme="divergence_free",
    )

    def walls(native, scene):
        def surface(closed_faces):
            return native.create_bender_box_boundary_surface(
                scene.domain_minimum,
                scene.domain_maximum,
                scene.boundary_map_parameters,
                closed_faces,
            )

        pistons = surface([1, 1, 0, 0, 0, 0])
        plates = surface([2, 2, 1, 1, *((0, 0) if flat else (1, 1))])  # 2: the pistons continue there.
        plates.animated = True
        plates.velocity = (-MEAN_SPEED, 0.0, 0.0)
        return [pistons, plates]

    simulation = DFSPH.create_with_boundary_bodies(
        configuration, walls, precision=precision
    )
    calibrate_rest_density(simulation)
    return simulation


def simulate(
    resolution: int, end_time: float = 10.0, start: float = 5.0, **options
) -> dict:
    """Run to `end_time` (in H / U) and average from `start` on."""
    simulation = create_simulation(resolution, **options)
    bins = np.linspace(0.0, HEIGHT, 21)
    total, exact, weight = (np.zeros(bins.size - 1) for _ in range(3))
    gradients, iterations = [], []
    begin, steps, next_sample = time.time(), 0, start
    while simulation._time < end_time - 1.0e-9:
        simulation.step()
        steps += 1
        iterations.append(simulation.last_step_report.divergence.iterations)
        if simulation._time < next_sample:
            continue
        next_sample += 0.05
        x, y = np.asarray(simulation.positions)[:, :2].T
        inside = (x > WINDOW[0]) & (x < WINDOW[1])
        u = np.asarray(simulation.velocities)[inside, 0]
        pressure = np.asarray(simulation.pressure)[inside]
        row = np.clip(np.digitize(y[inside], bins) - 1, 0, bins.size - 2)
        total += np.bincount(row, u, bins.size - 1)
        exact += np.bincount(row, exact_velocity(y[inside]), bins.size - 1)
        weight += np.bincount(row, minlength=bins.size - 1)
        gradients.append(np.polyfit(x[inside], pressure, 1)[0])
    reynolds = options.get("reynolds", REYNOLDS)
    profile, reference = total / weight, exact / weight
    return {
        "y": 0.5 * (bins[1:] + bins[:-1]),
        "u": profile,
        "exact": reference,
        "velocity_error": float(np.sqrt(np.mean((profile - reference) ** 2)))
        / MEAN_SPEED,
        "centre_velocity": float(profile[9:11].mean() / reference[9:11].mean()),
        "pressure_gradient": float(
            np.mean(gradients) / exact_pressure_gradient(reynolds)
        ),
        "pressure_gradient_spread": float(
            np.std(gradients) / abs(exact_pressure_gradient(reynolds))
        ),
        "iterations": float(np.mean(iterations)),
        "steps": steps,
        "wall_seconds": time.time() - begin,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=int, nargs="+", default=[20, 40])
    parser.add_argument("--end-time", type=float, default=10.0)
    parser.add_argument("--reynolds", type=float, default=REYNOLDS)
    parser.add_argument("--viscosity-model", default="weiler2018")
    arguments = parser.parse_args()
    for resolution in arguments.resolution:
        r = simulate(
            resolution,
            arguments.end_time,
            0.5 * arguments.end_time,
            reynolds=arguments.reynolds,
            viscosity_method=arguments.viscosity_model,
        )
        print(
            f"H/d={resolution} {arguments.viscosity_model}: "
            f"velocity RMS error {r['velocity_error']:.4f} U, "
            f"centre velocity {r['centre_velocity']:.4f} of exact, "
            f"dp/dx {r['pressure_gradient']:.4f} of exact "
            f"(+-{r['pressure_gradient_spread']:.3f}), "
            f"{r['iterations']:.1f} iterations, {r['steps']} steps, "
            f"{r['wall_seconds']:.0f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
