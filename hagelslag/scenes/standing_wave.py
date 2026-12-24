"""Standing gravity wave of small amplitude in a tank, damped by viscosity.

Half a wavelength fits between the free-slip walls of a tank as wide as the water
is deep, k H = pi. The water starts with a flat surface and the velocity of the
linear wave. The amplitude then follows exp(n t) with n a root of the linearised
Navier-Stokes equations, which is known exactly (see `growth`). To first order
Im n = sqrt(g k tanh k H) and Re n = -2 nu k^2 (Lamb, Hydrodynamics, 349). The
decay is that of the water itself, for the walls have no friction.

Compare Antuono & Colagrossi, "The damping of viscous gravity waves", Wave Motion
50 (2013) 197-209.

Run:
    python -m hagelslag.scenes.standing_wave --resolution 25 50 100
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from ..config import DamBreakConfig
from ..simulation import DFSPH

DEPTH = 1.0
GRAVITY = 1.0
WAVENUMBER = np.pi / DEPTH
AMPLITUDE = 0.05 * DEPTH
REYNOLDS = 500.0  # H sqrt(g H) / nu


def growth(viscosity: float, stress_free: bool = True) -> complex:
    """Exponent n of the wave with free slip at the bed.

    With Y the height above the bed, the solution is

        velocity = grad(a cosh kY cos kx) + curl(b sinh mY sin kx),
        m^2 = k^2 + n / nu.

    At the surface the pressure carries the elevation and the viscous stress
    vanishes. `stress_free=False` replaces that stress by nu grad(v), which is
    what a Laplacian without the transposed gradient leaves at a surface.
    """
    k, h = WAVENUMBER, DEPTH

    def residual(n: complex) -> complex:
        m = np.sqrt(k * k + n / viscosity + 0j)
        ratio = 2.0 * k**2 / (m**2 + k**2) if stress_free else k**2 / m**2
        stress = (2.0 if stress_free else 1.0) * viscosity * k
        return (
            n**2
            + GRAVITY * k * np.tanh(k * h) * (1.0 - ratio)
            + n * stress * (k - ratio * m * np.tanh(k * h) / np.tanh(m * h))
        )

    n = 1j * np.sqrt(GRAVITY * k * np.tanh(k * h))
    for _ in range(50):
        step = 1.0e-6 * (1.0 + 1.0j)
        slope = (residual(n + step) - residual(n - step)) / (2.0 * step)
        n = n - residual(n) / slope
    return complex(n)


def wave_velocity(positions: np.ndarray) -> np.ndarray:
    """Velocity of the inviscid wave as the surface passes its mean level."""
    k = WAVENUMBER
    x, y = positions[:, 0], positions[:, 1]
    speed = AMPLITUDE * np.sqrt(GRAVITY * k * np.tanh(k * DEPTH))
    velocity = np.zeros_like(positions)
    velocity[:, 0] = -speed * np.sin(k * x) * np.cosh(k * y) / np.sinh(k * DEPTH)
    velocity[:, 1] = speed * np.cos(k * x) * np.sinh(k * y) / np.sinh(k * DEPTH)
    return velocity


def create_simulation(
    resolution: int,
    *,
    reynolds: float = REYNOLDS,
    viscosity_method: str = "takahashi2015",
    precision: str = "f64",
) -> DFSPH:
    """`resolution` is the number of elements over the depth."""
    d = DEPTH / resolution
    dt = 0.2 * d / (GRAVITY * DEPTH) ** 0.5
    simulation = DFSPH(
        DamBreakConfig(
            domain_min=(0.0, 0.0, -0.5 * d),
            domain_max=(DEPTH, 1.5 * DEPTH, 0.5 * d),
            fluid_min=(-0.5 * d, -0.5 * d, -0.5 * d),
            fluid_max=(DEPTH + 0.5 * d, DEPTH + 0.5 * d, 0.5 * d),
            fluid_counts=(resolution, resolution, 1),
            particle_diameter=d,
            sim2d=True,
            gravity=(0.0, -GRAVITY, 0.0),
            dt=dt,
            cfl_factor=1.0,
            cfl_min_time_step_size=1.0e-6,
            cfl_max_time_step_size=dt,
            kernel_method="cubic",
            viscosity_method=viscosity_method,
            viscosity=DEPTH * (GRAVITY * DEPTH) ** 0.5 / reynolds,
            boundary_viscosity=0.0,
            scheme="divergence_free",
        ),
        precision=precision,
    )
    simulation.velocities[:] = wave_velocity(np.asarray(simulation.positions))
    return simulation


def simulate(resolution: int, periods: float = 5.0, **options) -> dict:
    """Fit exp(n t) to the part of the velocity that has the shape of the wave."""
    simulation = create_simulation(resolution, **options)
    viscosity = simulation.config.viscosity
    end_time = periods * 2.0 * np.pi / growth(viscosity).imag
    times, amplitudes, iterations = [0.0], [1.0], []
    begin = time.time()
    while simulation._time < end_time:
        simulation.step()
        iterations.append(simulation._simulation.diagnostics[4])
        mode = wave_velocity(np.asarray(simulation.positions))
        velocity = np.asarray(simulation.velocities)
        times.append(simulation._time)
        amplitudes.append((velocity * mode).sum() / (mode**2).sum())
    t, a = np.array(times), np.array(amplitudes)

    def misfit(n: complex):
        basis = np.exp(n.real * t)[:, None] * np.stack(
            [np.cos(n.imag * t), np.sin(n.imag * t)], axis=1
        )
        return basis @ np.linalg.lstsq(basis, a, rcond=None)[0] - a

    n = growth(viscosity)
    for _ in range(20):  # Gauss-Newton
        r = misfit(n)
        jacobian = np.stack(
            [(misfit(n + s) - r) / 1.0e-6 for s in (1.0e-6, 1.0e-6j)], axis=1
        )
        change = np.linalg.lstsq(jacobian, -r, rcond=None)[0]
        n += complex(*change)
    return {
        "t": t,
        "amplitude": a,
        "growth": n,
        "exact": growth(viscosity),
        "misfit": float(np.sqrt(np.mean(misfit(n) ** 2))),
        "iterations": float(np.mean(iterations)),
        "steps": len(iterations),
        "wall_seconds": time.time() - begin,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=int, nargs="+", default=[25, 50, 100])
    parser.add_argument("--reynolds", type=float, default=REYNOLDS)
    parser.add_argument("--periods", type=float, default=5.0)
    parser.add_argument("--viscosity-model", default="takahashi2015")
    arguments = parser.parse_args()
    for resolution in arguments.resolution:
        r = simulate(
            resolution,
            arguments.periods,
            reynolds=arguments.reynolds,
            viscosity_method=arguments.viscosity_model,
        )
        print(
            f"H/d={resolution} {arguments.viscosity_model}: "
            f"frequency {r['growth'].imag / r['exact'].imag:.4f} of exact, "
            f"damping {r['growth'].real / r['exact'].real:.3f} of exact, "
            f"misfit {r['misfit']:.3f}, {r['iterations']:.1f} iterations, "
            f"{r['steps']} steps, {r['wall_seconds']:.0f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
