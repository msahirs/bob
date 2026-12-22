"""Dam break on a dry bed: the experiment of Lobovsky et al. (2014).

    L. Lobovsky, E. Botia-Vera, F. Castellana, J. Mas-Soler, A. Souto-Iglesias,
    "Experimental investigation of dynamic pressure loads during dam break",
    J. Fluids Struct. 48 (2014) 407-434, arXiv:1308.0115.

A 1610 x 150 mm tank holds water of depth H = 300 mm behind a gate 600 mm from
the left wall. The run records what was measured there: the surge front, the
water level at four gauges and the pressure at four sensors on the downstream
wall. The reference curves are in data/lobovsky2014_*.txt.

Every parameter is a measured property of water or a dimension of the tank.
There is no calibration. The gate is a wall that rises at its measured speed.
Its motion starts at t = 0, as in the experiment; the water flows out below it
until it leaves the surface. `--no-gate` removes it at once instead.

Run:
    python -m hagelslag.scenes.dam_break_lobovsky --resolution 60
    python -m hagelslag.scenes.dam_break_lobovsky --resolution 40 --three-d
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from ..config import BoxGeometry, DamBreakConfig, RigidBodyDefinition
from ..simulation import DFSPH

DEPTH = 0.3
RESERVOIR = 0.6
TANK_LENGTH = 1.61
TANK_WIDTH = 0.15
GRAVITY = 9.81
# Fresh water at 25 C (Sec. 2.4 of the paper).
WATER_DENSITY = 997.0
WATER_VISCOSITY = 8.9e-7
# PMMA plate, downstream of x = RESERVOIR. A falling weight jerks it up through
# a slack wire; it covered 240 mm in 0.069 s, the median of 100 runs (Sec. 4.2).
GATE_THICKNESS = 0.010
GATE_SPEED = 0.240 / 0.069
GAUGES = {
    "h1": RESERVOIR - 0.300,
    "h2": RESERVOIR + 0.265,
    "h3": RESERVOIR + 0.514,
    "h4": RESERVOIR + 0.7625,
}
SENSOR_HEIGHTS = (0.003, 0.015, 0.030, 0.080)
# Peak pressure in 100 runs in mbar: 2.5 %, median, 97.5 % (Table 2).
PEAK_PRESSURES = (
    (75.06, 91.44, 130.98),
    (53.26, 57.49, 63.31),
    (39.79, 43.76, 49.62),
    (24.18, 30.15, 36.32),
)
TIME_SCALE = (DEPTH / GRAVITY) ** 0.5
DATA = Path(__file__).resolve().parents[2] / "data"


def build_configuration(
    resolution: int = 60,
    *,
    three_d: bool = False,
    gate: bool = True,
    scheme: str = "divergence_free",
    viscosity_method: str = "morris1997",
    boundary_method: str = "bender2019",
    output_dir: str = "outputs/dam_break_lobovsky",
) -> DamBreakConfig:
    """`resolution` is the number of particles over the water depth."""
    d = DEPTH / resolution
    counts = (
        round(RESERVOIR / d),
        resolution,
        round(TANK_WIDTH / d) if three_d else 1,
    )
    width = counts[2] * d if three_d else d
    low_z = 0.0 if three_d else -0.5 * d
    # The step is limited by the front, about 2 sqrt(g H).
    dt = 0.4 * d / (2.0 * (GRAVITY * DEPTH) ** 0.5)
    height = 1.2  # Enough for the run-up; the lid is never reached.
    plate = DEPTH + 8.0 * d
    bodies = ()
    if gate:

        def path(t: float) -> tuple[float, float, float]:
            lift = min(GATE_SPEED * t, height - plate)
            return (
                RESERVOIR + 0.5 * GATE_THICKNESS,
                0.5 * plate + lift,
                low_z + 0.5 * width,
            )

        bodies = (
            RigidBodyDefinition(
                geometry=BoxGeometry((GATE_THICKNESS, plate, width)),
                center=path(0.0),
                density=1.0,
                path=path,
            ),
        )
    return DamBreakConfig(
        domain_min=(0.0, 0.0, low_z),
        domain_max=(TANK_LENGTH, height, low_z + width),
        rigid_bodies=bodies,
        density0=WATER_DENSITY,
        # One spacing outside the first particle, which rests half a spacing
        # from the walls: the water fills the reservoir exactly.
        fluid_min=(-0.5 * d, -0.5 * d, -0.5 * d),
        fluid_max=(
            RESERVOIR + 0.5 * d,
            DEPTH + 0.5 * d,
            width + 0.5 * d if three_d else 0.5 * d,
        ),
        fluid_counts=counts,
        particle_diameter=d,
        sim2d=not three_d,
        boundary_method=boundary_method,
        gravity=(0.0, -GRAVITY, 0.0),
        dt=dt,
        cfl_factor=1.0,
        cfl_min_time_step_size=1.0e-6,
        cfl_max_time_step_size=dt,
        scheme=scheme,
        viscosity_method=viscosity_method,
        viscosity=WATER_VISCOSITY,
        boundary_viscosity=WATER_VISCOSITY,
        max_density_error_percent=0.1,
        output_dir=output_dir,
    )


def surge_front(positions: np.ndarray, d: float) -> float:
    """Foremost water on the bed, ahead of the gate line, without spray."""
    x = np.sort(positions[positions[:, 1] < 2.0 * d, 0])
    if x.size == 0:
        return 0.0
    gaps = np.flatnonzero(np.diff(x) > 3.0 * d)
    front = x[gaps[0]] if gaps.size else x[-1]
    return front + 0.5 * d - RESERVOIR


def water_level(positions: np.ndarray, x: float, d: float) -> float:
    """Height of the unbroken water column at x."""
    y = np.sort(positions[np.abs(positions[:, 0] - x) < d, 1])
    if y.size == 0 or y[0] > 2.0 * d:
        return 0.0
    gaps = np.flatnonzero(np.diff(y) > 2.0 * d)
    return (y[gaps[0]] if gaps.size else y[-1]) + 0.5 * d


def highest_water(positions, densities, x: float, d: float, density0: float) -> float:
    """Highest point of coherent water at x, including a jet above an air pocket.

    This is what a side view of an overturning wave shows. Particles with less
    than half of the full density are spray.
    """
    column = (np.abs(positions[:, 0] - x) < d) & (densities > 0.5 * density0)
    return float(positions[column, 1].max() + 0.5 * d) if column.any() else 0.0


def wall_pressure(positions, pressure, height, d, z=None) -> float:
    """Kernel average of the pressure at a sensor on the downstream wall."""
    h = 2.0 * d
    offset = positions - np.array(
        [TANK_LENGTH, height, 0.0 if z is None else z]
    )
    if z is None:
        offset[:, 2] = 0.0
    q = np.sqrt((offset**2).sum(axis=1)) / h
    w = np.where(q < 0.5, 6 * (q**3 - q**2) + 1, 2 * np.maximum(1 - q, 0) ** 3)
    # Full wet wall: half of the kernel. Less than a quarter is spray.
    full = 1.4 * 2.0**2 / (40 / (7 * np.pi)) if z is None else (np.pi / 8) * 8
    total = w.sum()
    return float(w @ pressure / total) if total > 0.25 * full else 0.0


def simulate(
    configuration: DamBreakConfig,
    end_time: float = 7.0,
    *,
    precision: str = "f64",
    samples_per_unit: int = 50,
    snapshot_times: tuple[float, ...] = (),
    verbose: bool = True,
) -> dict:
    """Run to `end_time` (in units of sqrt(H/g)) and record the measurements."""
    d = configuration.particle_diameter
    z = None if configuration.sim2d else 0.5 * configuration.domain_max[2]
    record: dict[str, list] = {
        key: []
        for key in (
            "t",
            "front",
            *GAUGES,
            *(f"{name}_top" for name in GAUGES),
            "pressure",
            "energy",
        )
    }
    snapshots = []
    pending = sorted(snapshot_times)
    start = time.time()
    steps = 0
    scale = configuration.density0 * GRAVITY * DEPTH
    # In an incompressible fluid only the impulse, the integral of p dt, is
    # defined through an impact. The sensor value is its mean between samples.
    impulse = np.zeros(len(SENSOR_HEIGHTS))
    duration = 0.0
    with DFSPH(configuration, precision=precision) as simulation:
        next_sample = 0.0
        next_report = 1.0
        while True:
            t = simulation._time / TIME_SCALE
            if t >= next_sample:
                positions = np.array(simulation.positions)
                velocities = np.array(simulation.velocities)
                pressure = np.array(simulation.pressure)
                record["t"].append(t)
                record["front"].append(surge_front(positions, d) / DEPTH)
                for name, x in GAUGES.items():
                    record[name].append(water_level(positions, x, d) / DEPTH)
                    record[f"{name}_top"].append(
                        highest_water(
                            positions,
                            np.asarray(simulation.densities),
                            x,
                            d,
                            configuration.density0,
                        )
                        / DEPTH
                    )
                record["pressure"].append(impulse / max(duration, 1e-12) / scale)
                impulse = np.zeros(len(SENSOR_HEIGHTS))
                duration = 0.0
                record["energy"].append(
                    0.5 * (velocities**2).sum(axis=1).mean()
                    + GRAVITY * positions[:, 1].mean()
                )
                next_sample += 1.0 / samples_per_unit
                while pending and t >= pending[0]:
                    snapshots.append((pending.pop(0), positions, velocities, pressure))
                if verbose and t >= next_report:
                    density = np.asarray(simulation.densities)
                    print(
                        f"t={t:5.2f} step={steps} front={record['front'][-1]:.3f} "
                        f"E={record['energy'][-1]:.4f} "
                        f"rho_max={density.max():.0f} "
                        f"{(time.time() - start) / max(steps, 1) * 1e3:.1f} ms/step",
                        flush=True,
                    )
                    next_report += 1.0
            if t >= end_time:
                break
            dt = simulation.dt
            simulation.step()
            steps += 1
            positions = np.asarray(simulation.positions)
            wet = positions[:, 0] > TANK_LENGTH - 2.0 * d
            if wet.any():
                near, pressure = positions[wet], np.asarray(simulation.pressure)[wet]
                impulse += dt * np.array(
                    [wall_pressure(near, pressure, y, d, z) for y in SENSOR_HEIGHTS]
                )
            duration += dt
    result = {key: np.array(value) for key, value in record.items()}
    result["snapshots"] = snapshots
    result["wall_seconds"] = time.time() - start
    result["steps"] = steps
    return result


def compare(result: dict) -> dict[str, float]:
    """Root-mean-square distance to the measurements, in units of H."""
    errors = {}
    t = result["t"]
    reference = np.loadtxt(DATA / "lobovsky2014_front_h300.txt")
    inside = reference[:, 0] <= t[-1]
    errors["front"] = float(
        np.sqrt(np.mean((np.interp(reference[inside, 0], t, result["front"])
                         - reference[inside, 1]) ** 2))
    )
    for name in GAUGES:
        reference = np.loadtxt(DATA / f"lobovsky2014_level_{name}.txt")
        inside = reference[:, 0] <= t[-1]
        errors[name] = float(
            np.sqrt(np.mean((np.interp(reference[inside, 0], t, result[name])
                             - reference[inside, 1]) ** 2))
        )
    return errors


def plot(results: dict[str, dict], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(3, 3, figsize=(15, 11))
    colours = ["#1c4f80", "#c1553a", "#3f8f5b", "#8a5fb0"]
    panels = axes.ravel()
    reference = np.loadtxt(DATA / "lobovsky2014_front_h300.txt")
    panels[0].plot(*reference.T, "k", lw=2, label="Lobovsky et al. 2014")
    for name, marker in (("h057", "s"), ("h114", "o")):
        points = np.loadtxt(DATA / f"martin_moyce1952_front_{name}.txt")
        panels[0].plot(*points.T, marker, color="0.5", mfc="none", ms=5,
                       label=f"Martin & Moyce 1952, H = {int(name[1:])} mm")
    panels[0].set(title="Surge front", ylabel="x / H", xlim=(0, 3), ylim=(0, 3.6))
    for panel, (name, x) in zip(panels[1:5], GAUGES.items()):
        reference = np.loadtxt(DATA / f"lobovsky2014_level_{name}.txt")
        panel.plot(*reference.T, "k", lw=2, label="Lobovsky et al. 2014")
        panel.set(title=f"Water level {name.upper()}", ylabel="h / H")
    reference = np.loadtxt(DATA / "lobovsky2014_pressure_h300.txt")
    for k, panel in enumerate(panels[5:9]):
        panel.plot(reference[:, 0], reference[:, 1 + k], "k", lw=1.6,
                   label="Lobovsky et al. 2014, one test")
        low, median, high = (
            100.0 * value / (WATER_DENSITY * GRAVITY * DEPTH)
            for value in PEAK_PRESSURES[k]
        )
        panel.axhspan(low, high, color="0.88", lw=0, label="peaks of 95 of 100 tests")
        panel.axhline(median, color="0.6", lw=0.8, ls="--")
        panel.set(title=f"Pressure, {SENSOR_HEIGHTS[k] * 1e3:.0f} mm above the bed",
                  ylabel="p / (rho g H)", ylim=(-0.2, 4.6 if k == 0 else 3.0))
    for colour, (label, result) in zip(colours, results.items()):
        t = result["t"]
        panels[0].plot(t, result["front"], color=colour, lw=1.4, label=label)
        for panel, name in zip(panels[1:5], GAUGES):
            panel.plot(t, result[name], color=colour, lw=1.2, label=label)
            top = np.where(result[f"{name}_top"] > result[name] + 0.02,
                           result[f"{name}_top"], np.nan)
            if np.isfinite(top).any():
                panel.plot(t, top, ":", color=colour, lw=1.4,
                           label="  highest water, above air")
        for k, panel in enumerate(panels[5:9]):
            panel.plot(t, result["pressure"][:, k], color=colour, lw=1.0, label=label)
    last = max(result["t"][-1] for result in results.values())
    for panel in panels[1:]:
        panel.set_xlim(0, last)
    for panel in panels:
        panel.set_xlabel("t (g/H)$^{1/2}$")
        panel.grid(alpha=0.3)
        panel.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=140)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=int, nargs="+", default=[60])
    parser.add_argument("--three-d", action="store_true")
    parser.add_argument("--no-gate", action="store_true")
    parser.add_argument("--end-time", type=float, default=7.0)
    parser.add_argument(
        "--scheme", choices=("dfsph", "divergence_free"), default="divergence_free"
    )
    parser.add_argument("--viscosity-model", default="morris1997")
    parser.add_argument("--precision", choices=("f32", "f64"), default="f64")
    parser.add_argument("--output-dir", type=Path,
                        default=Path("outputs/dam_break_lobovsky"))
    arguments = parser.parse_args()
    results = {}
    for resolution in arguments.resolution:
        label = f"H/d = {resolution}, {'3D' if arguments.three_d else '2D'}"
        result = simulate(
            build_configuration(
                resolution,
                three_d=arguments.three_d,
                gate=not arguments.no_gate,
                scheme=arguments.scheme,
                viscosity_method=arguments.viscosity_model,
            ),
            arguments.end_time,
            precision=arguments.precision,
        )
        errors = compare(result)
        print(label, " ".join(f"{k}={v:.4f}" for k, v in errors.items()),
              f"{result['wall_seconds']:.0f}s", flush=True)
        results[label] = result
        arguments.output_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            arguments.output_dir
            / f"measurements_{'3d' if arguments.three_d else '2d'}_{resolution}.npz",
            **{k: v for k, v in result.items() if k != "snapshots"},
        )
    plot(results, arguments.output_dir / "comparison.png")


if __name__ == "__main__":
    main()
