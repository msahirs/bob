# The `divergence_free` scheme

`scheme="divergence_free"` solves the incompressible Navier-Stokes equations
with one exact discrete projection per step. It is an alternative to
`scheme="dfsph"` (Bender & Koschier 2015), whose solver is unchanged and which
is still the library default. The scheme adds no turbulence, vorticity or artificial
viscosity model and has no calibrated coefficient.

## Physical set of options

| option | value | why |
|---|---|---|
| `scheme` | `divergence_free` | see below |
| `boundary_method` | `bender2019` | flat walls are integrated exactly |
| `viscosity_method` | `morris1997` | Laplacian with the measured viscosity |
| `boundary_viscosity` | equal to `viscosity` | no slip; `0` is free slip |
| `vorticity_method` | `none` | refinement models add energy |
| `free_surface` | `False` for full, closed domains | pressure may be negative there |

## Discretisation

- **Divergence.** Zero for every translation and rotation and exact for linear
  velocity fields, for any particle arrangement. The plain SPH divergence is
  not zero for a rotation of disordered particles, so projecting on it removes
  real motion.
- **Pressure gradient.** The negative adjoint of that divergence. Pressure
  therefore acts in equal and opposite pairs and does no work on a
  divergence-free field.
- **Operators with a free surface.** SPH with kernel-corrected gradients.
- **Operators between walls** (`free_surface=False`). Virtual face areas after
  Chiu et al. (2012) and Trask et al. (2020): the areas closest to the SPH ones
  that close around every particle. A constant pressure then exerts no force.
  With kernel-corrected gradients it does, of order `p / h` times the
  disorder; the velocity noise this stirs dissipates energy at a rate that does
  not fall with resolution.
- **Pressure solve.** `D D^T kappa = -D v*/dt`, conjugate gradients in a closed
  domain. With a free surface the pressure is nonnegative and the solver is
  MPRGP. `p = rho0 kappa` is the physical pressure.
- **Gravity between walls.** Only adds the hydrostatic pressure, which is added
  analytically. Water filling a tank stays at rest to round-off.
- **Density.** Constrained by moving positions only. In a closed domain the
  moved particles take the velocity of the fluid at their new place.
- **Time.** Leapfrog. `projection_theta = 0.5` conserves energy exactly but
  lets the pressure ring between steps; the default is 0.6. With a free surface
  it is 1, because contact with a wall is an inelastic impact.
- **Walls.** The fluid is mirrored at each flat wall face, including the
  hydrostatic pressure difference over the wall distance. Corners shared by two
  bodies are marked `2` in `closed_faces`, so they are counted once.

The code is in `_face_areas`, `_corrected_projection` and
`_time_step_divergence_free` in `solvers/dfsph/`.

## Validation

Run the benchmarks with

```
python run_cavity_production.py --particles-per-axis 141 --end-time 70 --output-dir outputs/cavity
python -m hagelslag.scenes.dam_break_lobovsky --resolution 30 60 120
```

### Lid-driven cavity, Re = 1000

RMS error of the centreline velocities, averaged over the last fifth of the run
to `t = 70`, on 4 cores.

| particles | vs Ghia et al. (1982) | vs Botella & Peyret (1998) | time |
|---|---|---|---|
| 70 x 70 | 0.0356 | 0.0351 | |
| 100 x 100 | 0.0227 | 0.0216 | |
| 141 x 141 | 0.0158 | 0.0142 | 12 min |
| 200 x 200 | 0.0125 | 0.0102 | 33 min |

Earlier `dfsph` runs recorded in `outputs/`: 0.0342 against Ghia at 141 x 141
with `bender2019` walls (`cav20k_bender`, `t = 91`), 0.0195 at 316 x 316
(`cavity100k_novort`).

![Cavity](figures/cavity_re1000.png)

### Taylor-Green vortex, viscosity 1e-3, `t = 2`

| particles | numerical viscosity | relative L2 velocity error |
|---|---|---|
| 50 x 50 | 2.4e-4 | 0.0150 |
| 100 x 100 | 8.3e-5 | 0.0055 |
| 200 x 200 | 1.7e-5 | 0.0022 |

### Dam break of Lobovsky et al. (2014), `H = 300 mm`

RMS error of the water level at the four gauges, as a fraction of `H`, until the
returning wave arrives at `t sqrt(g/H) = 5`:

| `H / d` | H1 | H2 | H3 | H4 |
|---|---|---|---|---|
| 30, 2D | 0.005 | 0.018 | 0.019 | 0.018 |
| 60, 2D | 0.006 | 0.013 | 0.015 | 0.016 |
| 120, 2D | 0.007 | 0.011 | 0.012 | 0.016 |
| 30, 3D | 0.008 | 0.027 | 0.028 | 0.022 |

The surge hits the lowest wall sensor at 2.40 at `H / d` = 60, in the experiment
at 2.45. The impact peaks 3 and 15 mm above the bed match.

![Dam break](figures/dam_break_lobovsky.png)

## Limits

- `divergence_free` and `morris1997` cannot be differentiated. `record_step`
  raises an error; use `dfsph` with a differentiable viscosity.
- Bodies whose surface is sampled (`akinci2012`) or stored in a map get one
  averaged wall normal per particle. Flat container walls are exact.
- A body moves with the pressure of the last step. In a tank without free
  surface this explicit coupling is unstable unless the body is about three
  times denser than the fluid; `dfsph` also fails for light bodies there. With a
  free surface, bodies of half the density of water are stable.
- With a free surface the pressure gradient is not exact for a constant
  pressure, because closed face areas need a volume without gaps. Pressure
  signals there are noisier than between walls.
- Dam break: the surge front runs ahead of the experiment after `t = 1` and
  reaches the wall at about 2.4 instead of 2.6. The gate is not modelled. The
  pressure 80 mm above the bed is too low between `t = 3` and 4.5, at every
  resolution. After `t = 5` the overturning water traps air, which is not
  modelled.
- Fluid must not be seeded inside a body. Cut it out with
  `BooleanFluidGeometry(..., operation="difference")`.
