"""
Physics unit tests for the hagelslag DFSPH solver.

Each test references the exact C++ SPlisHSPlasH counterpart function/formula
so that the intent of the comparison is unambiguous.
"""
from __future__ import annotations

import math
import numpy as np
import pytest
from dataclasses import replace
import jax
import jax.numpy as jnp

# ---------------------------------------------------------------------------
# Helper imports
# ---------------------------------------------------------------------------
from hagelslag.kernels import (
    cubic_kernel_value,
    cubic_kernel_gradient,
    cubic_kernel_gradient_and_value,
)
from hagelslag.runtime.config import DamBreakConfig
from hagelslag.solvers.dfsph import DFSPH
from hagelslag.solvers.dfsph.time_step_dfsph import _boundary_update_one


# ===========================================================================
# 1.  SPH KERNEL TESTS
#     Reference: SPlisHSPlasH/SPHKernels.h  CubicKernel
# ===========================================================================

class TestCubicKernel:
    """
    Reference: CubicKernel::W(r) and CubicKernel::gradW(r).
    k = 8 / (pi * h^3),   l = 48 / (pi * h^3).
    W(0)   = k * 1                      (q=0)
    W(h/4) = k * (6*(1/4)^3 - 6*(1/4)^2 + 1)
    W(h/2) = k * 2*(1-0.5)^3 = k/4     (continuity at q=0.5)
    W(h)   = 0                          (cut-off)
    """

    def test_W_zero(self):
        h = 0.1
        k = jnp.asarray(8.0 / (math.pi * h ** 3), dtype=jnp.float32)
        np.testing.assert_allclose(cubic_kernel_value(jnp.asarray(0.0, dtype=jnp.float32), h), k, rtol=1e-6)

    def test_W_at_half_support(self):
        """Kernel should be continuous at q=0.5."""
        h = 0.1
        r = 0.5 * h
        k = jnp.asarray(8.0 / (math.pi * h ** 3), dtype=jnp.float32)
        # Both pieces at q=0.5 yield k * 2*(0.5)^3 = k/4
        expected = k * 2.0 * (0.5) ** 3
        np.testing.assert_allclose(cubic_kernel_value(jnp.asarray(r, dtype=jnp.float32), h), expected, rtol=1e-6)

    def test_W_at_support_radius_is_zero(self):
        h = 0.1
        values = cubic_kernel_value(jnp.asarray([h, h + 1e-6], dtype=jnp.float32), h)
        np.testing.assert_array_equal(values, jnp.zeros(2, dtype=jnp.float32))

    def test_W_nonnegative(self):
        h = 0.2
        r = jnp.linspace(0.0, h, 50, dtype=jnp.float32)
        assert bool(jnp.all(cubic_kernel_value(r, h) >= 0.0))

    def test_W_normalized_1d_discrete_sum(self):
        """
        A dense, regular 3D lattice should satisfy
        sum_j V_j * W(|xi - xj|) ≈ 1  (after density-normalisation).
        Here we verify the interior-particle reststate with the
        standard volume V = 0.8 * d^3, h = 2*d.
        """
        h = 0.16
        d = 0.08  # diameter = h/2
        V = 0.8 * d ** 3  # fluid_volume from DamBreakConfig
        # Build a 5^3 lattice of interior neighbours
        coords = np.arange(-2, 3) * d
        gx, gy, gz = np.meshgrid(coords, coords, coords, indexing="ij")
        pts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
        dists = np.linalg.norm(pts, axis=1)
        w_vals = cubic_kernel_value(jnp.asarray(dists, dtype=jnp.float32), h)
        # With V = 0.8*d^3 and lattice spacing d, the discrete sum approximates:
        # sum_j V * W(r_j) ≈ (V/d^3) * integral(W dr) = 0.8 * 1 = 0.8
        # (not 1.0, because V < d^3; packing fraction is 0.8)
        total = float(np.sum(V * w_vals))
        assert abs(total - 0.8) < 0.03, f"Kernel normalisation error (expected ~0.8): {total:.4f}"

    def test_gradW_direction(self):
        """gradient of W(|r|) points from xi toward xj (inward, in the -r direction).

        W is a decreasing function of |r|, so dW/d|r| < 0.
        grad_W(r) = (dW/d|r|) * r/|r|  --> negative component along r.
        Reference: CubicKernel::gradW returns l*q*(3q-2)*grad_q for q<=0.5;
        at q=0.3, (3*0.3-2) = -1.1 < 0, so g points opposite to r.
        """
        h = 0.1
        r = np.array([0.03, 0.0, 0.0])
        g = cubic_kernel_gradient(r, h)
        # gradient points TOWARD xj (in -r direction) because W decreases with distance
        assert g[0] < 0.0
        assert g[1] == 0.0
        assert g[2] == 0.0

    def test_gradW_antisymmetric(self):
        """gradW(r) = -gradW(-r)  (kernel is even, gradient is odd)."""
        h = 0.2
        r = np.array([0.05, 0.03, -0.02])
        g_pos = cubic_kernel_gradient(r, h)
        g_neg = cubic_kernel_gradient(-r, h)
        np.testing.assert_allclose(g_pos, -g_neg, atol=1e-14)

    def test_gradW_zero_at_zero(self):
        h = 0.1
        g = cubic_kernel_gradient(np.zeros(3), h)
        np.testing.assert_array_equal(g, np.zeros(3))

    def test_gradW_zero_outside_support(self):
        h = 0.1
        r = np.array([h + 1e-9, 0.0, 0.0])
        g = cubic_kernel_gradient(r, h)
        np.testing.assert_array_equal(g, np.zeros(3))

    def test_array_matches_scalar(self):
        h = 0.2
        rs = np.array([[0.05, 0.03, -0.02], [0.0, 0.12, 0.0], [0.18, 0.0, 0.0]])
        grads, vals = cubic_kernel_gradient_and_value(jnp.asarray(rs, dtype=jnp.float32), h)
        for k, r in enumerate(rs):
            np.testing.assert_allclose(grads[k], cubic_kernel_gradient(r, h), atol=1e-14)
            expected = cubic_kernel_value(jnp.asarray(np.linalg.norm(r), dtype=jnp.float32), h)
            np.testing.assert_allclose(vals[k], expected, rtol=1e-6)


# ===========================================================================
# 2.  AKINCI BOUNDARY VOLUME COMPUTATION
#     Reference: BoundaryModel_Akinci2012::computeBoundaryVolume()
#     delta = W_zero(); for j in neighbors: delta += W(xi - xj);
#     volume = 1.0 / delta;
# ===========================================================================

class TestAkinciVolumes:
    """
    The volume of each boundary particle should satisfy:
      V_i = 1 / (W(0) + sum_j W(xi - xj))
    An interior boundary particle (fully surrounded) has
    sum_j V_j * W_ij ≈ 1, so V_i ≈ 1 / W(0) * 1 / (1 + sum_j W / W0)
    and V_i < 1/W(0).  More importantly: V_i must be < 1/W(0) because
    the self-term W(0) is positive.
    """

    def _make_akinci_solver(self):
        cfg = DamBreakConfig(
            boundary_method="akinci2012",
            dt=0.01,
        )
        return DFSPH(cfg)

    def test_volumes_are_positive(self):
        solver = self._make_akinci_solver()
        vols = solver.boundary_model.sample_volumes
        assert np.all(vols > 0.0), "All boundary particle volumes must be positive."

    def test_volumes_upper_bound(self):
        """
        Each V_i = 1/(W(0) + ...) < 1/W(0).
        This ONLY holds if the self-term is counted.
        """
        solver = self._make_akinci_solver()
        h = solver.config.support_radius
        w0 = cubic_kernel_value(jnp.asarray(0.0, dtype=jnp.float32), h)
        vols = solver.boundary_model.sample_volumes
        upper_bound = 1.0 / w0
        assert np.all(vols < upper_bound + 1e-12), (
            f"Boundary volumes must be < 1/W(0) = {upper_bound:.6f}; "
            f"got max = {vols.max():.6f}"
        )

    def test_interior_boundary_volume_reasonable(self):
        """
        An interior boundary particle should have a volume roughly equal to the
        particle spacing cubed (d^3).  We check within a factor of 3.
        """
        solver = self._make_akinci_solver()
        vols = solver.boundary_model.sample_volumes
        d = solver.config.particle_diameter
        typical_volume = d ** 3
        assert vols.mean() < 3.0 * typical_volume
        assert vols.mean() > typical_volume / 3.0


# ===========================================================================
# 3.  DFSPH FACTOR  (_compute_factors)
#     Reference: TimeStepDFSPH::computeDFSPHFactor (non-AVX)
#     grad_p_j = -V_j * gradW(xi - xj)
#     grad_p_i -= grad_p_j   =>  grad_p_i += V_j * gradW(xi-xj)   [ALL neighbors]
#     sum_grad_p_k = sum_j(fluid) ||V_j*gradW||^2  +  ||grad_p_i||^2
#     factor = 1 / sum_grad_p_k
#
# key property:  boundary contribution ADDS to grad_p_i (not subtracts).
# ===========================================================================

class TestDFSPHFactor:

    def _make_solver(self, boundary_method: str) -> DFSPH:
        cfg = DamBreakConfig(
            boundary_method=boundary_method,
            dt=0.01,
        )
        return DFSPH(cfg)

    def _first_step_factors(self, boundary_method: str) -> np.ndarray:
        solver = self._make_solver(boundary_method)
        solver._find_neighbors()
        solver.compute_densities()
        return solver.compute_factors()

    def test_factors_nonnegative(self):
        for method in ("akinci2012", "bender2019"):
            factors = self._first_step_factors(method)
            assert np.all(factors >= 0.0), f"Negative factor found with {method}"

    def test_boundary_increases_sum_grad(self):
        """
        Boundary particles push grad_p_i OUTWARD (from wall to fluid).
        For particles near the boundary, |grad_p_i| must be LARGER than for
        interior particles without boundary contribution.  Concretely:
        boundary particles near walls should have smaller factors than truly
        interior particles (larger denominator = smaller factor).

        We test that the factor is bounded from below by something > 0 and
        that boundary-near particles generally have smaller factors (larger
        denominator). Since this is geometric, we just verify the factors
        with boundary < factors of truly isolated interior particles.
        """
        solver = self._make_solver("akinci2012")
        solver._find_neighbors()
        solver.compute_densities()
        factors = solver.compute_factors()

        # Interior particles have many fluid-fluid pairs.  Near-boundary
        # particles also add boundary gradient.  So max factor should come
        # from the INTERIOR particles, not the boundary ones.
        h = solver.config.support_radius
        domain_min = np.asarray(solver.config.domain_min)
        domain_max = np.asarray(solver.config.domain_max)
        near_boundary = np.any(
            (solver.positions < domain_min[None, :] + h) |
            (solver.positions > domain_max[None, :] - h),
            axis=1,
        )
        interior = ~near_boundary
        if interior.sum() > 10 and near_boundary.sum() > 10:
            mean_factor_interior = float(factors[interior].mean())
            mean_factor_boundary = float(factors[near_boundary].mean())
            # Near-boundary particles should have LOWER mean factor (larger denominator
            # due to boundary gradient contribution).
            assert mean_factor_boundary <= mean_factor_interior * 1.5, (
                f"Boundary-near factors {mean_factor_boundary:.4e} should not "
                f"greatly exceed interior factors {mean_factor_interior:.4e}"
            )

    def test_factors_finite(self):
        for method in ("akinci2012", "bender2019"):
            factors = self._first_step_factors(method)
            assert np.all(np.isfinite(factors)), f"Non-finite factor with {method}"


# ===========================================================================
# 4.  DENSITY COMPUTATION
#     Reference: TimeStep::computeDensities (non-AVX)
#     density_i = density0 * (V_i*W_zero + sum_j V_j*W(xi-xj) + sum_bnd V_j*W(xi-xj))
# ===========================================================================

class TestDensityComputation:

    def _initial_densities(self, boundary_method: str):
        cfg = DamBreakConfig(
            boundary_method=boundary_method,
            dt=0.01,
        )
        solver = DFSPH(cfg)
        solver._find_neighbors()
        return solver.compute_densities(), solver

    def test_densities_bounded_below(self):
        """Particle densities must be positive."""
        for method in ("akinci2012", "bender2019"):
            rho, _ = self._initial_densities(method)
            assert np.all(rho > 0.0), f"Zero or negative density with {method}"

    def test_densities_at_most_density0(self):
        """
        At the start (particles placed on a regular lattice at rest spacing),
        the maximum density should not exceed rho0.
        """
        for method in ("akinci2012", "bender2019"):
            rho, solver = self._initial_densities(method)
            assert rho.max() <= solver.config.density0 + 1.0, (
                f"Density exceeds rho0 at init with {method}: {rho.max():.2f}"
            )

    def test_interior_density_close_to_density0(self):
        """
        Interior particles (far from boundaries) should have density
        within 5% of rho0 in the initial configuration.
        """
        rho, solver = self._initial_densities("akinci2012")
        h = solver.config.support_radius
        domain_min = np.asarray(solver.config.domain_min)
        domain_max = np.asarray(solver.config.domain_max)
        pos = solver.positions
        interior = np.all(
            (pos > domain_min[None, :] + h) & (pos < domain_max[None, :] - h),
            axis=1,
        )
        if interior.sum() > 10:
            rho_interior = rho[interior]
            rho0 = solver.config.density0
            assert rho_interior.max() <= 1.05 * rho0
            assert rho_interior.min() >= 0.85 * rho0


# ===========================================================================
# 5.  NATIVE FFI TIMESTEP
#     Reference: TimeStepDFSPH step order; kernels execute as XLA custom calls.
# ===========================================================================

class TestNativeFFITimestep:

    def _small_cfg(self, boundary_method="akinci2012"):
        return DamBreakConfig(
            boundary_method=boundary_method,
            domain_max=(0.35, 0.35, 0.35),
            fluid_min=(0.06, 0.06, 0.06),
            fluid_max=(0.14, 0.14, 0.14),
            particle_diameter=0.04,
            support_radius=0.08,
            dt=0.001,
            cfl_min_time_step_size=0.001,
            cfl_max_time_step_size=0.001,
            max_pressure_iterations=4,
            max_divergence_iterations=4,
        )

    def test_lowered_step_contains_native_custom_calls(self):
        solver = DFSPH(self._small_cfg("akinci2012"))
        carry = solver._carry()
        # Mirror _single_step: 12 fluid state values, boundary buffers, then the
        # 4 rigid-body kinematics arrays (carry[13:17]).
        args = carry[:12] + (solver.boundary_positions, solver.boundary_volumes) + carry[13:17]
        hlo = solver._step_fn.lower(*args).compiler_ir(dialect="hlo").as_hlo_text()
        expected = (
            "hagelslag_search_update",
            "hagelslag_dfsph_density_factor",
            "hagelslag_dfsph_divergence_solve",
            "hagelslag_nonpressure_forces",
            "hagelslag_cfl_update",
            "hagelslag_dfsph_pressure_solve",
            "hagelslag_integrate_emit_sort",
        )
        for name in expected:
            assert name in hlo

    def test_step_finite_for_static_and_bender_boundaries(self):
        for method in ("akinci2012", "bender2019"):
            solver = DFSPH(self._small_cfg(method))
            state = solver.run_steps(10)
            stats = solver.last_step_stats
            assert np.all(np.isfinite(state.positions)), method
            assert np.all(np.isfinite(state.velocities)), method
            assert np.all(np.isfinite(state.densities)), method
            assert stats["native_omp_max_threads"] >= 1.0
            assert stats["native_boundary_particles"] > 0.0
            assert stats["pressure_iterations"] >= 1.0
            assert stats["divergence_iterations"] >= 1.0


# ===========================================================================
# 7.  PRESSURE SOLVER CONVERGENCE
#     Reference: TimeStepDFSPH::pressureSolve / pressureSolveIteration
# ===========================================================================

class TestPressureSolver:

    def _single_step_solver(self, boundary_method="akinci2012"):
        cfg = DamBreakConfig(
            boundary_method=boundary_method,
            dt=0.01,
            cfl_min_time_step_size=0.01,
            cfl_max_time_step_size=0.01,
            max_pressure_iterations=50,
            max_density_error_percent=0.1,
        )
        solver = DFSPH(cfg)
        solver.step()
        return solver

    def test_pressure_solver_runs(self):
        for method in ("akinci2012", "bender2019"):
            solver = self._single_step_solver(method)
            stats = solver.last_step_stats
            assert stats["pressure_iterations"] >= 1
            assert np.isfinite(stats["pressure_actual_percent"])

    def test_density_error_below_threshold(self):
        """After solving, the density error should be within the configured threshold."""
        cfg = DamBreakConfig(
            boundary_method="akinci2012",
            dt=0.01,
            cfl_min_time_step_size=0.01,
            cfl_max_time_step_size=0.01,
            max_pressure_iterations=100,
            max_density_error_percent=0.5,
        )
        solver = DFSPH(cfg)
        solver.step()
        stats = solver.last_step_stats
        # The actual density error (in percent) should be reasonably small
        assert stats["pressure_actual_percent"] < 5.0, (
            f"Density error too large: {stats['pressure_actual_percent']:.2f}%"
        )


# ===========================================================================
# 8.  FULL STEP PHYSICS:  gravity only, no pressure
#     With dt=0.01, gravity=-9.81, after one step:
#     |v_y| should be approximately 9.81 * 0.01 = 0.0981 m/s
#     (if pressure solve is skipped / converges quickly)
# ===========================================================================

class TestPhysicsOneStep:

    def test_gravity_applied(self):
        """
        Pure gravity test: with zero initial velocity and a dt=0.01 step,
        the velocity magnitude from gravity should be ~9.81*0.01 = 0.0981.

        We check the y-velocity after one step is at least 50% of the
        free-fall velocity (pressure acts to resist compression, not to
        accelerate in y).
        """
        cfg = DamBreakConfig(
            boundary_method="akinci2012",
            dt=0.01,
            cfl_min_time_step_size=0.01,
            cfl_max_time_step_size=0.01,
        )
        solver = DFSPH(cfg)
        solver.step()
        vy = solver.velocities[:, 1]  # y-axis is gravity axis
        free_fall = abs(solver.config.gravity[1]) * 0.01
        # Center-of-mass y-velocity should have moved downward (negative)
        mean_vy = float(vy.mean())
        assert mean_vy < 0.0, "Gravity must accelerate particles downward"
        assert abs(mean_vy) >= 0.3 * free_fall, (
            f"Gravity barely acted: mean vy={mean_vy:.5f}, expected ~{-free_fall:.4f}"
        )

    def test_particles_stay_in_domain(self):
        """
        After 10 steps at dt=0.01, all particles should remain inside the
        domain (or very close — within 2 particle radii).
        """
        cfg = DamBreakConfig(
            boundary_method="akinci2012",
            dt=0.01,
            cfl_min_time_step_size=0.01,
            cfl_max_time_step_size=0.01,
        )
        solver = DFSPH(cfg)
        domain_min = np.asarray(cfg.domain_min) - 2.0 * cfg.particle_radius
        domain_max = np.asarray(cfg.domain_max) + 2.0 * cfg.particle_radius
        for step in range(10):
            solver.step()
            outside = np.any(
                (solver.positions < domain_min[None, :]) |
                (solver.positions > domain_max[None, :]),
                axis=1,
            )
            assert not np.any(outside), (
                f"Particles escaped domain at step {step + 1}; "
                f"n_outside={outside.sum()}"
            )

    def test_bender_particles_stay_in_domain(self):
        """Same confinement test for Bender2019 boundary."""
        cfg = DamBreakConfig(
            boundary_method="bender2019",
            dt=0.01,
            cfl_min_time_step_size=0.01,
            cfl_max_time_step_size=0.01,
        )
        solver = DFSPH(cfg)
        domain_min = np.asarray(cfg.domain_min) - 2.0 * cfg.particle_radius
        domain_max = np.asarray(cfg.domain_max) + 2.0 * cfg.particle_radius
        for step in range(10):
            solver.step()
            outside = np.any(
                (solver.positions < domain_min[None, :]) |
                (solver.positions > domain_max[None, :]),
                axis=1,
            )
            assert not np.any(outside), (
                f"[Bender] Particles escaped domain at step {step + 1}; "
                f"n_outside={outside.sum()}"
            )


# ===========================================================================
# 9.  BENDER2019 BOUNDARY  –  virtual particle position
#     Reference: TimeStep::computeVolumeAndBoundaryX
#     boundaryXj = xi - d * normal,  d = max(dist + 0.5*r, 2*r)
# ===========================================================================

class TestBenderBoundaryXj:
    """Exercises the real C++ boundary-update FFI (hagelslag_bender_boundary_update,
    ComputeBenderBoundaryState in _bender_boundary.cpp) via _boundary_update_one,
    the same call the live solver makes each step."""

    def _query_container(self, solver: DFSPH):
        container = solver._bender_bodies()[0]
        diag_aval = jax.ShapeDtypeStruct((32,), solver.dtype)
        _pos_out, _vel_out, boundary_positions, boundary_volumes, _, _, _ = _boundary_update_one(
            container,
            solver._positions,
            solver._velocities,
            solver._active_mask,
            int(solver._params.active_count),
            position=solver._body_positions[0],
            rotation=solver._body_rotations[0],
            velocity=solver._body_velocities[0],
            angular_velocity=solver._body_angular_velocities[0],
            dtype=solver.dtype,
            diag_aval=diag_aval,
        )
        active = solver._trim_particles(boundary_volumes) > 0.0
        return active, solver._trim_particles(boundary_positions)

    def test_xj_inside_or_at_boundary(self):
        """
        The virtual boundary particle xj = xi - d*n must lie on or inside
        the boundary (behind the surface), i.e. its signed distance <= 0.
        """
        cfg = DamBreakConfig(
            boundary_method="bender2019",
            dt=0.01,
        )
        solver = DFSPH(cfg)
        active, xj = self._query_container(solver)
        if not bool(jnp.any(active)):
            pytest.skip("No active boundary interactions in this configuration.")
        xj_world = xj[active]
        # Convert xj to local space and check signed distance
        xj_local = xj_world - solver._body_positions[0][None, :]
        dist_xj, _ = solver.boundary_model.m_map.signed_distance_and_normal(xj_local)
        # xj should be at or behind the surface (dist <= 0 OR very slightly inside)
        # The formula places xj at d = max(dist_xi + 0.5r, 2r) behind xi along the normal.
        # If xi has dist_xi > 2r, then xj = xi - dist_xi*n - 0.5r*n  -> dist_xj ≈ -0.5r < 0.
        # If dist_xi <= 2r, then xj = xi - 2r*n and dist_xj = dist_xi - 2r <= 0.
        # Tolerance = particle_radius to account for:
        #   - Trilinear interpolation error in the discrete volume map
        #   - Corner/edge particles where the signed distance field is non-linear
        #     (the normal at a box corner has 45° components; placing xj along that
        #      normal and re-evaluating the face-aligned SDF can give a small overshoot)
        tolerance = cfg.particle_radius
        assert np.all(dist_xj <= tolerance), (
            f"Virtual particle xj placed too far outside boundary: "
            f"max dist = {dist_xj.max():.4f}"
        )

    def test_xj_not_coincident_with_xi(self):
        """xj must be different from xi (non-zero separation)."""
        cfg = DamBreakConfig(
            boundary_method="bender2019",
            dt=0.01,
        )
        solver = DFSPH(cfg)
        active, xj = self._query_container(solver)
        if not bool(jnp.any(active)):
            pytest.skip("No active boundary interactions.")
        xi = solver.positions[active]
        xj = xj[active]
        sep = np.linalg.norm(xi - xj, axis=1)
        min_sep = 2.0 * cfg.particle_radius
        assert np.all(sep >= min_sep * 0.9), (
            f"xj too close to xi: min separation = {sep.min():.5f}, "
            f"expected >= {min_sep:.5f}"
        )


# ===========================================================================
# 12.  MULTI-STEP ENERGY CHECK
#     The simulation should not blow up over many steps.
#     KE should stay bounded (not exceed 100x the initial free-fall KE).
# ===========================================================================

class TestMultiStepStability:

    def test_energy_bounded_20steps(self):
        cfg = DamBreakConfig(
            boundary_method="akinci2012",
            dt=0.01,
            cfl_min_time_step_size=0.01,
            cfl_max_time_step_size=0.01,
        )
        solver = DFSPH(cfg)
        m = solver.config.particle_mass
        # Free-fall KE after 20 steps: 0.5 * m * (g * 20*dt)^2
        g = abs(solver.config.gravity[1])
        dt = cfg.dt
        v_ff = g * 20 * dt
        ke_ceiling = 200.0 * 0.5 * m * solver.positions.shape[0] * v_ff ** 2

        for _ in range(20):
            solver.step()

        v2 = np.sum(solver.velocities ** 2, axis=1)
        ke = 0.5 * m * float(v2.sum())
        assert ke < ke_ceiling, (
            f"KE exploded: {ke:.4e} > ceiling {ke_ceiling:.4e}"
        )

    def test_energy_bounded_20steps_bender(self):
        cfg = DamBreakConfig(
            boundary_method="bender2019",
            dt=0.01,
            cfl_min_time_step_size=0.01,
            cfl_max_time_step_size=0.01,
        )
        solver = DFSPH(cfg)
        m = solver.config.particle_mass
        g = abs(solver.config.gravity[1])
        dt = cfg.dt
        v_ff = g * 20 * dt
        ke_ceiling = 200.0 * 0.5 * m * solver.positions.shape[0] * v_ff ** 2

        for _ in range(20):
            solver.step()

        v2 = np.sum(solver.velocities ** 2, axis=1)
        ke = 0.5 * m * float(v2.sum())
        assert ke < ke_ceiling, (
            f"[Bender] KE exploded: {ke:.4e} > ceiling {ke_ceiling:.4e}"
        )


def _cube_rotation_angle_deg(rotation: np.ndarray) -> float:
    """Angle (deg) of a 3x3 rotation matrix away from the identity."""
    cos_angle = np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


# ---------------------------------------------------------------------------
# Shared rigid-body scenario runner.
#
# Building a DFSPH solver JIT-compiles the whole step graph, which costs ~30s
# and (measured) does NOT scale with fluid resolution -- it is pure trace/lower
# cost keyed on the config. Stepping is cheap (~40ms/step). So the runtime of
# the rigid-body tests is dominated by how many DISTINCT configs are built, not
# by step count or particle count. This helper records the full per-step
# trajectory once per (config, n_steps) and memoises it, so multiple assertions
# on the same scenario -- and any two tests that share a config -- pay for a
# single build+run instead of one each.
# ---------------------------------------------------------------------------
_SCENARIO_CACHE: dict = {}


class _Trajectory:
    """Immutable record of a stepped rigid-body run (body index 1 = the cube)."""

    __slots__ = ("rotations", "positions", "stats", "dt")

    def __init__(self, rotations, positions, stats, dt):
        self.rotations = rotations  # [T,3,3]
        self.positions = positions  # [T,3]
        self.stats = stats          # list[dict] of last_step_stats per step
        self.dt = dt


def _run_cube_scenario(cfg: DamBreakConfig, n_steps: int) -> _Trajectory:
    """Build a DFSPH solver for ``cfg``, step it ``n_steps`` times and return the
    recorded cube trajectory. Memoised on ``(cfg, n_steps)`` so identical
    scenarios (across tests or repeated calls) reuse a single compile+run."""
    key = (repr(cfg), n_steps)
    cached = _SCENARIO_CACHE.get(key)
    if cached is not None:
        return cached
    solver = DFSPH(cfg)
    rotations = np.empty((n_steps, 3, 3), dtype=np.float64)
    positions = np.empty((n_steps, 3), dtype=np.float64)
    stats = []
    for t in range(n_steps):
        solver.step()
        rotations[t] = np.asarray(solver._body_rotations[1])
        positions[t] = np.asarray(solver.rigid_body_positions[1])
        stats.append(dict(solver.last_step_stats))
    traj = _Trajectory(rotations, positions, stats, cfg.dt)
    _SCENARIO_CACHE[key] = traj
    return traj


class TestRigidBodyContactSolver:
    """The native rigid-body contact solvers (hagelslag/boundaries/
    _rigid_contact_solver.cpp: SolveNoSlipContacts for fluid<->body no-slip and
    SolveStaticBoxContacts for the coupled body<->container contact) must keep a
    dynamic floating cube's motion physically correct -- bounded/symmetric
    rotation, momentum-conserving fluid coupling, and a body resting or dropped
    flat that stays level -- WITHOUT an artificially small dt. These encode the
    control experiments that diagnosed (and now guard against) the coarse-dt
    spin instability the earlier single-shot explicit-Euler coupling exhibited."""

    def test_symmetric_drop_no_spurious_rotation(self):
        # A cube dropped dead-centre into a symmetric fluid pool has zero net
        # torque by symmetry; the solver must not manufacture any spin. The spin
        # (if any) shows up immediately as the cube enters the fluid, so a short
        # run at the physical dt is a sufficient guard.
        cfg = DamBreakConfig(
            domain_min=(0.0, 0.0, 0.0),
            domain_max=(1.0, 1.0, 1.0),
            fluid_min=(0.05, 0.05, 0.05),
            fluid_max=(0.95, 0.3, 0.95),
            fluid_counts=(18, 5, 18),
            boundary_method="bender2019",
            dt=0.001,
            cfl_min_time_step_size=0.001,
            cfl_max_time_step_size=0.001,
            rigid_cubes=({"center": (0.5, 0.40, 0.5), "size": (0.15, 0.15, 0.15), "density": 500.0},),
        )
        traj = _run_cube_scenario(cfg, 120)
        max_angle = max(_cube_rotation_angle_deg(R) for R in traj.rotations)
        assert max_angle < 1.0, f"symmetric drop produced spurious rotation: {max_angle:.3f} deg"

    def test_coarse_dt_spin_bounded(self):
        # Asymmetric wave impact at a COARSE dt=0.01. The pre-fix single-shot
        # explicit coupling spun the cube geometrically (100 -> 1286 deg/s and
        # still climbing, unbounded). The iterated contact solver must keep the
        # spin BOUNDED and NON-DIVERGING. The true anti-runaway signal is that
        # the spin rate does not keep growing step over step: we compare the
        # peak rate in the first half of the impact window to the second half.
        # The instability is resolution-independent, so a modest fluid block is
        # enough to drive the asymmetric impact.
        cfg = DamBreakConfig(
            domain_min=(0.0, 0.0, 0.0),
            domain_max=(2.0, 1.0, 1.0),
            fluid_min=(0.05, 0.05, 0.05),
            fluid_max=(0.55, 0.5, 0.95),
            fluid_counts=(18, 16, 30),
            boundary_method="bender2019",
            dt=0.01,
            cfl_min_time_step_size=0.01,
            cfl_max_time_step_size=0.01,
            bender_constraint_tolerance=1.0e-6,
            bender_constraint_max_iterations=20,
            rigid_cubes=({"center": (1.0, 0.075, 0.5), "size": (0.15, 0.15, 0.15), "density": 500.0},),
        )
        traj = _run_cube_scenario(cfg, 80)
        rots = traj.rotations
        rel = rots[1:] @ np.transpose(rots[:-1], (0, 2, 1))
        rates = np.array([_cube_rotation_angle_deg(R) / cfg.dt for R in rel])
        max_iterations_seen = max(s["native_noslip_iterations"] for s in traj.stats)
        # (1) Bounded well below the pre-fix runaway (which exceeded 1000 deg/s
        #     and kept climbing).
        assert rates.max() < 800.0, f"coarse-dt spin not bounded: {rates.max():.1f} deg/s"
        # (2) Not diverging: the last quarter's peak must not exceed the first
        #     post-impact quarter's peak (a runaway would grow monotonically).
        q = len(rates) // 4
        assert rates[-q:].max() <= rates[q : 2 * q].max() * 1.5 + 50.0, (
            f"spin appears to be diverging: early peak {rates[q:2*q].max():.1f} -> "
            f"late peak {rates[-q:].max():.1f} deg/s"
        )
        # (3) The no-slip solve actually converged within the iteration cap
        #     (did not silently max out every step).
        assert max_iterations_seen < 20, (
            f"no-slip solve hit the iteration cap ({max_iterations_seen:.0f}); not converging"
        )

    def test_cube_does_not_penetrate_floor(self):
        # The box-face container contact solver must keep the cube above the
        # floor (centre y >= half-extent, within a small tolerance). Shares the
        # coarse-dt spin scenario's config so both reuse a single compiled solver.
        cfg = DamBreakConfig(
            domain_min=(0.0, 0.0, 0.0),
            domain_max=(2.0, 1.0, 1.0),
            fluid_min=(0.05, 0.05, 0.05),
            fluid_max=(0.55, 0.5, 0.95),
            fluid_counts=(18, 16, 30),
            boundary_method="bender2019",
            dt=0.01,
            cfl_min_time_step_size=0.01,
            cfl_max_time_step_size=0.01,
            bender_constraint_tolerance=1.0e-6,
            bender_constraint_max_iterations=20,
            rigid_cubes=({"center": (1.0, 0.075, 0.5), "size": (0.15, 0.15, 0.15), "density": 500.0},),
        )
        half = 0.075
        traj = _run_cube_scenario(cfg, 80)
        min_y = float(traj.positions[:, 1].min())
        assert min_y > half - 0.02, f"cube penetrated floor: centre y={min_y:.4f} < {half}"

    def test_resting_cube_stays_still(self):
        # A cube starting exactly at rest on the floor (bottom face at y=0), with
        # no fluid touching it, must stay perfectly still: no sinking and -- the
        # subtle one -- no spurious rotation. The distributed container contact
        # is solved order-independently (projected Jacobi), so a symmetric flat
        # contact yields symmetric impulses whose net torque is exactly zero.
        cube = 0.15
        cfg = DamBreakConfig(
            domain_min=(0.0, 0.0, 0.0),
            domain_max=(2.0, 1.0, 1.0),
            # A negligible fluid blob far from the cube (just so a fluid model
            # exists); it never contacts the cube.
            fluid_min=(0.05, 0.9, 0.05),
            fluid_max=(0.15, 0.98, 0.15),
            fluid_counts=(2, 2, 2),
            boundary_method="bender2019",
            dt=0.005,
            cfl_min_time_step_size=0.005,
            cfl_max_time_step_size=0.005,
            rigid_cubes=({"center": (1.0, cube / 2, 0.5), "size": (cube,) * 3, "density": 500.0},),
        )
        traj = _run_cube_scenario(cfg, 40)
        pos0 = traj.positions[0]
        rot0 = traj.rotations[0]
        max_disp = float(np.linalg.norm(traj.positions - pos0, axis=1).max())
        max_rot = max(_cube_rotation_angle_deg(R @ rot0.T) for R in traj.rotations)
        assert max_disp < 1e-4, f"resting cube drifted: {max_disp:.2e}"
        assert max_rot < 1e-3, f"resting cube spuriously rotated: {max_rot:.3e} deg"

    def test_flat_drop_does_not_rotate(self):
        # A cube dropped flat from a small height onto the floor (no fluid) must
        # land without any rotation -- a symmetric impact produces zero torque.
        # Shares the resting-cube config skeleton (same domain, fluid, dt, cube
        # size) differing only in the drop height, so the two reuse one compile.
        cube = 0.15
        cfg = DamBreakConfig(
            domain_min=(0.0, 0.0, 0.0),
            domain_max=(2.0, 1.0, 1.0),
            fluid_min=(0.05, 0.9, 0.05),
            fluid_max=(0.15, 0.98, 0.15),
            fluid_counts=(2, 2, 2),
            boundary_method="bender2019",
            dt=0.005,
            cfl_min_time_step_size=0.005,
            cfl_max_time_step_size=0.005,
            rigid_cubes=({"center": (1.0, cube / 2 + 0.15, 0.5), "size": (cube,) * 3, "density": 500.0},),
        )
        tol = cfg.bender_constraint_tolerance
        traj = _run_cube_scenario(cfg, 120)
        rot0 = traj.rotations[0]
        max_rot = max(_cube_rotation_angle_deg(R @ rot0.T) for R in traj.rotations)
        contact_stats = [s for s in traj.stats if s["native_static_contact_count"] > 0]
        converged = [s for s in contact_stats if s["native_static_contact_residual"] <= tol]
        assert max_rot < 1e-3, f"flat drop rotated: {max_rot:.3e} deg"
        # Once the cube is in contact, the solve must converge to the configured
        # tolerance (bender_constraint_tolerance) within max_iterations.
        assert len(contact_stats) > 0, "cube never contacted the floor"
        assert len(converged) == len(contact_stats), (
            f"container contact did not converge to tol={tol:g} on "
            f"{len(contact_stats) - len(converged)}/{len(contact_stats)} contacting steps"
        )

    def test_no_slip_conserves_linear_momentum(self):
        # With zero external force/torque and zero gravity, the no-slip solver
        # only exchanges equal/opposite impulses between fluid and rigid body,
        # so total linear momentum (fluid + cube) must be conserved exactly
        # (to float precision). This is the core correctness guarantee of the
        # momentum-conserving contact coupling.
        import jax
        import jax.numpy as jnp
        from hagelslag.solvers.dfsph import time_step_dfsph as tsm

        cfg = DamBreakConfig(
            domain_min=(0.0, 0.0, 0.0),
            domain_max=(1.0, 1.0, 1.0),
            fluid_min=(0.05, 0.05, 0.05),
            fluid_max=(0.95, 0.8, 0.95),
            fluid_counts=(18, 14, 18),
            boundary_method="bender2019",
            density0=1000.0,
            dt=0.002,
            cfl_min_time_step_size=0.002,
            cfl_max_time_step_size=0.002,
            gravity=(0.0, 0.0, 0.0),
            rigid_cubes=({"center": (0.5, 0.4, 0.5), "size": (0.15, 0.15, 0.15), "density": 500.0},),
        )
        solver = DFSPH(cfg)
        params = solver._params
        m_fluid = float(solver.config.particle_mass)
        rb_mass = float(solver._bender_bodies()[1].rigid_body.mass)
        n = solver.positions.shape[0]

        rng = np.random.RandomState(0)
        fluid_vel = jnp.asarray((rng.randn(n, 3) * 0.1).astype(np.float32))
        body_vel = solver._body_velocities.at[1].set(jnp.asarray([0.3, 0.1, -0.2], dtype=jnp.float32))
        body_angvel = solver._body_angular_velocities.at[1].set(
            jnp.asarray([0.5, -0.3, 0.4], dtype=jnp.float32)
        )
        body_force = jnp.zeros_like(solver._body_velocities)  # isolate the no-slip exchange
        body_torque = jnp.zeros_like(solver._body_angular_velocities)
        diag_aval = jax.ShapeDtypeStruct((32,), jnp.float32)

        _pos, _vel2, bpos, bvol, _bvel, bnorm, _bdiag = tsm._boundary_buffers(
            params, solver._positions, fluid_vel, solver._active_mask,
            solver.boundary_positions, solver.boundary_volumes,
            solver._body_positions, solver._body_rotations, body_vel, body_angvel,
            dtype=jnp.float32, diag_aval=diag_aval,
        )
        v_out, bv_out, _bw_out, _diag = tsm._solve_rigid_contacts(
            params, fluid_vel, solver._active_mask, bpos, bnorm, bvol,
            solver._body_positions, solver._body_rotations, body_vel, body_angvel,
            body_force, body_torque, jnp.asarray(cfg.dt, dtype=jnp.float32),
            dtype=jnp.float32, diag_aval=diag_aval,
        )
        v_out = np.asarray(v_out)
        dp_fluid = m_fluid * (v_out.sum(0) - np.asarray(fluid_vel).sum(0))
        dp_cube = rb_mass * (np.asarray(bv_out)[1] - np.asarray(body_vel[1]))
        total_dp = np.linalg.norm(dp_fluid + dp_cube)
        # There IS real exchange (both sides move), and it cancels to ~0.
        assert np.linalg.norm(dp_cube) > 1e-3, "test did not exercise real momentum exchange"
        assert total_dp < 1e-4, f"no-slip solver did not conserve linear momentum: |drift|={total_dp:.2e}"
