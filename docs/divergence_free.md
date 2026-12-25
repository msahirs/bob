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
| `viscosity_method` | `weiler2018` | one viscosity for walls and free surfaces, see below |
| `boundary_viscosity` | equal to `viscosity` | no slip; `0` is free slip |
| `vorticity_method` | `none` | refinement models add energy |
| `free_surface` | `False` for full, closed domains | pressure may be negative there |

## Discretisation

- **Divergence.** Zero for every translation and rotation and exact for linear
  velocity fields, for any particle arrangement. The plain SPH divergence is
  not zero for a volume-preserving strain of disordered particles, so projecting
  on it removes real motion.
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
- **Coarse level.** One iteration carries pressure across one kernel, so with a
  free surface the pressure is also solved on a grid of a few kernels, which
  carries it across the whole depth at once. It is a preconditioner: it changes
  the number of iterations, not the solution. A dam break takes 3 iterations per
  step on average at `H / d` = 30, 60 and 120, still water one.
- **Energy.** The computed pressure is scaled so that `kappa . D v = 0` holds to
  round-off. Pressure then does no work on the projected velocity and conserves
  momentum, however early the iteration stops.
- **Gravity between walls.** Only adds the hydrostatic pressure, which is added
  analytically. Water filling a tank stays at rest to round-off.
- **Density.** Constrained by moving positions only. In a closed domain the
  moved particles take the velocity of the fluid at their new place.
- **Time.** Leapfrog. `projection_theta = 0.5` conserves energy exactly but
  lets the pressure ring between steps; the default is 0.6. With a free surface
  it is 1, because contact with a wall is an inelastic impact.
- **Viscosity.** The pair force of Weiler et al. (2018), which acts along the line
  between two elements: it conserves linear and angular momentum, does not resist
  rotation and carries the right stress at a free surface. Its viscosity depends on
  how the elements are arranged: 0.66 `nu` along the axes of a square lattice,
  1.36 `nu` along the diagonals. Here the linear part of the flow gets its exact
  dissipation `2 nu D : D` instead, with the strain rate `D` from the same velocity
  gradient that the pressure projection uses, and the pair force acts on the rest.
  Between walls a uniform stress then exerts no net force, so plane shear flow is in
  exact equilibrium for any arrangement. A no-slip wall is a half space of fluid that
  continues the velocity linearly. Momentum is conserved to round-off however early
  the iteration stops. `scheme="dfsph"` uses the original model.
- **Rigid bodies.** The motion of a free body is solved together with the
  pressure, so bodies of any density are stable, also in a full tank.
- **Moving walls.** `RigidBodyDefinition(path=...)` gives the centre of a body as
  a function of time, for gates and paddles.
- **Walls.** The fluid is mirrored at each flat wall face, including the
  hydrostatic pressure difference over the wall distance. Corners shared by two
  bodies are marked `2` in `closed_faces`, so they are counted once. With a free
  surface, water that hits a wall is stopped one particle radius from it. In a
  closed domain nothing changes the velocity after the projection.

The code is in `_body_coupling`, `_coarse_pressure`, `_corrected_projection`,
`_face_areas` and `_time_step_divergence_free` in `solvers/dfsph/`.

## Validation

Run the benchmarks with

```
python run_cavity_production.py --particles-per-axis 141 --end-time 70 --output-dir outputs/cavity
python -m hagelslag.scenes.dam_break_lobovsky --resolution 30 60 120
python -m hagelslag.scenes.channel_flow --resolution 20 40 80
python -m hagelslag.scenes.standing_wave --resolution 25 50 100
```

### Lid-driven cavity, Re = 1000

RMS error of the centreline velocities, averaged over the last fifth of the run
to `t = 70`, on 4 cores.

| particles | vs Ghia et al. (1982) | vs Botella & Peyret (1998) | time |
|---|---|---|---|
| 70 x 70 | 0.0329 | 0.0326 | 3 min, 2 cores |
| 100 x 100 | 0.0196 | 0.0192 | 7 min, 2 cores |
| 141 x 141 | 0.0133 | 0.0122 | 14 min |

Earlier `dfsph` runs recorded in `outputs/`: 0.0342 against Ghia at 141 x 141
with `bender2019` walls (`cav20k_bender`, `t = 91`), 0.0195 at 316 x 316
(`cavity100k_novort`).

![Cavity](figures/cavity_re1000.png)

### Taylor-Green vortex, viscosity 1e-3, `t = 2`

| particles | numerical viscosity | relative L2 velocity error |
|---|---|---|
| 50 x 50 | 3.3e-5 | 0.0074 |
| 100 x 100 | 1.8e-5 | 0.0047 |

### Channel flow, Re = 50

Plane Poiseuille flow between two pistons that move at the mean velocity `U`,
computed in the frame of the pistons. `Re = U H / nu`. RMS error of the velocity
profile, and the pressure gradient relative to `-12 rho nu U / H^2`:

| `H / d` | velocity error / `U` | centre velocity error / `U` | pressure gradient |
|---|---|---|---|
| 20 | 0.0055 | -0.008 | 0.992 |
| 40 | 0.0022 | -0.003 | 0.999 |
| 80 | 0.0013 | -0.002 | 1.005 |

The viscosity that the flow feels, from the balance of stress and pressure, is
uniform across the channel to within 0.5 % at `H / d` = 20 and 40.

### Standing gravity wave, Re = 500

Tank as wide as the water is deep, `k H = pi`, free-slip walls, amplitude
`0.05 H`, 5 periods. `Re = H sqrt(g H) / nu`. Frequency and damping relative to the
exact solution of the linearised Navier-Stokes equations:

| `H / d` | frequency | damping | damping without viscosity |
|---|---|---|---|
| 25 | 1.000 | 1.36 | 0.40 |
| 50 | 1.000 | 1.16 | 0.21 |
| 100 | 1.000 | 1.06 | 0.15 |

The last column is the damping by the scheme itself.

![Channel flow and standing wave](figures/channel_and_wave.png)

### Dam break of Lobovsky et al. (2014), `H = 300 mm`

The gate is a wall that rises at its measured speed: 240 mm in 0.069 s, the
median of 100 runs. Nothing is fitted. RMS errors as a fraction of `H`; the water
levels until the returning wave arrives at `t sqrt(g/H) = 5`:

| `H / d` | front | H1 | H2 | H3 | H4 |
|---|---|---|---|---|---|
| 30, 2D | 0.041 | 0.011 | 0.011 | 0.012 | 0.028 |
| 60, 2D | 0.057 | 0.007 | 0.007 | 0.007 | 0.026 |
| 120, 2D | 0.071 | 0.004 | 0.007 | 0.005 | 0.026 |
| 30, 3D | 0.042 | 0.017 | 0.018 | 0.021 | 0.028 |
| 60, 2D, no gate (*) | 0.172 | 0.006 | 0.013 | 0.015 | 0.016 |

(*) Measured before the coarse level of the pressure solve and the present viscosity.

The measurements disagree among themselves at the far end. Gauge H4 gets wet at
1.87, but the measured front passes it at 2.11; the simulation does at 2.06. The
wall sensors respond at 2.45, but the measured front reaches the wall at 2.57; the
simulated front does at 2.50 to 2.56.

![Dam break](figures/dam_break_lobovsky.png)

## Limits

- `divergence_free` cannot be differentiated. `record_step`
  raises an error; use `dfsph` with a differentiable viscosity.
- Bodies whose surface is sampled (`akinci2012`) or stored in a map get one
  averaged wall normal per particle. Flat container walls are exact.
- A body in contact with another body or the container is held by contact
  forces that the pressure solve does not know. While it touches, its motion is
  coupled explicitly, as in `dfsph`.
- With a free surface the pressure gradient is not exact for a constant
  pressure. Disordered particles then feel a false acceleration of order
  `disorder * p / (rho h)`, which does not fall with resolution at a given depth:
  water that starts at rest in the arrangement a dam break leaves behind carries
  85 % of its weight in the first step at `H / d = 30` and 76 % at 60. Closed face
  areas would cure this, but they need at least `2 (1 + dimension)` neighbours
  per particle on average, which stretched and splashing water does not have
  with `h = 2 d`.
- Dam break: wall pressure in the run-up fluctuates by 23 to 29 % of `rho g H`
  at `H / d = 30` in the lower three sensors, by 10 to 16 % at 60 and by 6 to 7 %
  at 120, against 2 to 3 % in the experiment.
- With a free surface, elements that would come closer to a wall than their
  radius are stopped after the projection. That undoes part of `D v = 0` there,
  and the next step repairs it. In a dam break it costs 1.5 % of the energy at
  `H / d = 60` and causes about a fifth of the variance of the wall pressure.
  Without it, elements held at the wall keep a velocity they do not move with, and
  the pressure fluctuates two to three times as much.
- The density is held at the elements, where the kernel sum of a disordered
  arrangement is above its average. The water therefore swells while it deforms,
  by up to 1.0 % at `H / d = 30` and 0.5 % at 60.
- Dam break: the front error grows with resolution because the solution converges
  to that of nearly frictionless water, about 4 % faster than the experiment late
  in the run. At `t = 2.2` the front is at 2.72, 2.78 and 2.81 for `H / d` = 30, 60
  and 120, and at 2.70 in the experiment. The likely cause is the friction of the
  bed, whose boundary layer of about 0.6 mm is not resolved.
- Dam break: the pressure 80 mm above the bed is too low between `t = 3` and 4.5,
  at every resolution. After `t = 5` the overturning water traps air, which is not
  modelled.
- Fluid must not be seeded inside a body. Cut it out with
  `BooleanFluidGeometry(..., operation="difference")`.
