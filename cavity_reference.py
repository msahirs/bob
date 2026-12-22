"""Lid-driven-cavity reference tables and the profiles compared against them.

Reference data, digitised in data/: Ghia, Ghia & Shin (1982), Tables I and II,
and Botella & Peyret's spectral solution at Re = 1000. Both give u along the
vertical centre line and v along the horizontal one.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from plot_cavity_streamlines import cubic_kernel_2d

DATA = Path(__file__).parent / "data"
RE_COLUMN = {100: 1, 400: 2, 1000: 3, 3200: 4, 5000: 5, 7500: 6, 10000: 7}


def ghia_profile(component: str, reynolds: int) -> tuple[np.ndarray, np.ndarray]:
    """Ghia's (coordinate, velocity), sorted by coordinate."""
    rows = np.loadtxt(DATA / f"ghia1982_{component}_centreline.txt", comments="#")
    rows = rows[np.argsort(rows[:, 0])]
    return rows[:, 0], rows[:, RE_COLUMN[reynolds]]


def spectral_profile(component: str) -> tuple[np.ndarray, np.ndarray]:
    """Botella & Peyret's (coordinate, velocity) at Re = 1000."""
    rows = np.loadtxt(
        DATA / f"spectral_re1000_{component}_centreline.txt", comments="#"
    )
    return rows[:, 0], rows[:, 1]


def velocity_at(positions, velocities, support_radius, point) -> tuple[float, float]:
    """Shepard-normalised SPH velocity at a point; NaN where no fluid reaches."""
    offset = positions - np.asarray(point)
    radius = np.hypot(offset[:, 0], offset[:, 1])
    near = radius < support_radius
    weight = cubic_kernel_2d(radius[near], support_radius)
    total = weight.sum()
    if total <= 0.0:
        return np.nan, np.nan
    u, v = weight @ velocities[near] / total
    return u, v


def centreline_profiles(positions, velocities, support_radius, samples: int = 201):
    """(axis, u(y) on x = 0.5, v(x) on y = 0.5)."""
    axis = np.linspace(0.0, 1.0, samples)
    u = np.array([
        velocity_at(positions, velocities, support_radius, (0.5, y))[0] for y in axis
    ])
    v = np.array([
        velocity_at(positions, velocities, support_radius, (x, 0.5))[1] for x in axis
    ])
    return axis, u, v


def rms_error(reference, axis, profile) -> float:
    coordinate, value = reference
    return float(np.sqrt(np.mean((np.interp(coordinate, axis, profile) - value) ** 2)))


def combined_rms(rms_u: float, rms_v: float) -> float:
    return float(np.sqrt((rms_u**2 + rms_v**2) / 2))
