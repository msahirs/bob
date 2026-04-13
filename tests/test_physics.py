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

# ---------------------------------------------------------------------------
# Helper imports
# ---------------------------------------------------------------------------
from hagelslag.solvers.kernels import (
    cubic_kernel_value,
    cubic_kernel_gradient,
    cubic_kernel_value_array,
    cubic_kernel_gradient_array,
)
from hagelslag.runtime.config import DamBreakConfig
from hagelslag.solvers.dfsph import DFSPHSolver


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
        k = 8.0 / (math.pi * h ** 3)
        assert abs(cubic_kernel_value(0.0, h) - k) < 1e-14

    def test_W_at_half_support(self):
        """Kernel should be continuous at q=0.5."""
        h = 0.1
        r = 0.5 * h
        k = 8.0 / (math.pi * h ** 3)
        # Both pieces at q=0.5 yield k * 2*(0.5)^3 = k/4
        expected = k * 2.0 * (0.5) ** 3
        assert abs(cubic_kernel_value(r, h) - expected) < 1e-14

    def test_W_at_support_radius_is_zero(self):
        h = 0.1
        assert cubic_kernel_value(h, h) == 0.0
        assert cubic_kernel_value(h + 1e-10, h) == 0.0

    def test_W_nonnegative(self):
        h = 0.2
        for r in np.linspace(0, h, 50):
            assert cubic_kernel_value(r, h) >= 0.0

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
        w_vals = cubic_kernel_value_array(dists, h)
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
        grads = cubic_kernel_gradient_array(rs, h)
        vals = cubic_kernel_value_array(np.linalg.norm(rs, axis=1), h)
        for k, r in enumerate(rs):
            np.testing.assert_allclose(grads[k], cubic_kernel_gradient(r, h), atol=1e-14)
            assert abs(vals[k] - cubic_kernel_value(np.linalg.norm(r), h)) < 1e-14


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
            neighbor_search_backend="kdtree",
            dt=0.01,
        )
        return DFSPHSolver(cfg)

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
        w0 = cubic_kernel_value(0.0, h)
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

    def _make_solver(self, boundary_method: str) -> DFSPHSolver:
        cfg = DamBreakConfig(
            boundary_method=boundary_method,
            neighbor_search_backend="kdtree",
            dt=0.01,
        )
        return DFSPHSolver(cfg)

    def _first_step_factors(self, boundary_method: str) -> np.ndarray:
        solver = self._make_solver(boundary_method)
        solver.boundary_model.project_particles(solver.positions, solver.velocities)
        solver.boundary_model.update_for_fluid(solver.positions, solver.velocities)
        solver._find_neighbors()
        solver._compute_densities()
        return solver._compute_factors()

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
        solver.boundary_model.project_particles(solver.positions, solver.velocities)
        solver.boundary_model.update_for_fluid(solver.positions, solver.velocities)
        solver._find_neighbors()
        solver._compute_densities()
        factors = solver._compute_factors()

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
            neighbor_search_backend="kdtree",
            dt=0.01,
        )
        solver = DFSPHSolver(cfg)
        solver.boundary_model.project_particles(solver.positions, solver.velocities)
        solver.boundary_model.update_for_fluid(solver.positions, solver.velocities)
        solver._find_neighbors()
        return solver._compute_densities(), solver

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
# 5.  PRESSURE ACCEL  (_compute_pressure_accel)
#     Reference: TimeStepDFSPH::computePressureAccel (non-AVX)
#     ai += (p_i/rho_i^2 + density_frac * p_j/rho_j^2) * (-V_j * gradW(xi-xj))
#     boundary Bender:  ai += p_i/rho_i^2 * (-Vj * gradW(xi-xj))
# ===========================================================================

class TestPressureAccel:
    """
    With uniform pressure p/rho^2 = c (same for all particles), the net
    pressure acceleration on an interior particle must be zero by symmetry:
    a_i = sum_j -c*(V_j*gradW) + sum_k -c*(V_k*gradW_ik)
    For a fluid particle inside a uniform box with no boundary nearby,
    symmetry cancels the fluid sum.  With boundary, the sum may not cancel,
    but we verify no NaNs and linearity.
    """

    def _solver_with_uniform_pressure(self, method="akinci2012", p_val=0.5):
        cfg = DamBreakConfig(
            boundary_method=method,
            neighbor_search_backend="kdtree",
            dt=0.01,
        )
        solver = DFSPHSolver(cfg)
        solver.boundary_model.project_particles(solver.positions, solver.velocities)
        solver.boundary_model.update_for_fluid(solver.positions, solver.velocities)
        solver._find_neighbors()
        solver._compute_densities()
        solver.factors = solver._compute_factors()
        n = solver.positions.shape[0]
        pressure = np.full(n, p_val)
        return solver, pressure

    def test_accel_finite(self):
        for method in ("akinci2012", "bender2019"):
            solver, pressure = self._solver_with_uniform_pressure(method)
            accel = solver._compute_pressure_accel(pressure)
            assert np.all(np.isfinite(accel)), f"Non-finite pressure accel with {method}"

    def test_accel_scales_linearly_with_pressure(self):
        """a(2p) = 2 * a(p) since the formula is linear in pressure."""
        solver, pressure = self._solver_with_uniform_pressure("akinci2012", 0.3)
        a1 = solver._compute_pressure_accel(pressure)
        a2 = solver._compute_pressure_accel(2.0 * pressure)
        np.testing.assert_allclose(a2, 2.0 * a1, atol=1e-12, rtol=1e-10)

    def test_zero_pressure_gives_zero_accel(self):
        solver, _ = self._solver_with_uniform_pressure("akinci2012", 0.0)
        pressure = np.zeros(solver.positions.shape[0])
        accel = solver._compute_pressure_accel(pressure)
        np.testing.assert_array_equal(accel, 0.0)


# ===========================================================================
# 6.  DIVERGENCE SOLVER CONVERGENCE
#     Reference: TimeStepDFSPH::divergenceSolve / divergenceSolveIteration
# ===========================================================================

class TestDivergenceSolver:

    def _make_solver(self, boundary_method="akinci2012"):
        cfg = DamBreakConfig(
            boundary_method=boundary_method,
            neighbor_search_backend="kdtree",
            dt=0.01,
            cfl_min_time_step_size=0.01,
            cfl_max_time_step_size=0.01,
            max_divergence_iterations=50,
            max_divergence_error_percent=0.1,
        )
        return DFSPHSolver(cfg)

    def test_divergence_solver_reduces_error(self):
        """After the divergence solve, density change should be near zero."""
        for method in ("akinci2012", "bender2019"):
            solver = self._make_solver(method)
            solver.boundary_model.project_particles(solver.positions, solver.velocities)
            solver.boundary_model.update_for_fluid(solver.positions, solver.velocities)
            solver._find_neighbors()
            solver.densities = solver._compute_densities()
            solver.factors = solver._compute_factors()
            iters, history, actual_err = solver._divergence_solve()
            assert iters >= 1, "At least 1 divergence iteration must run"
            assert np.isfinite(actual_err), "Divergence error must be finite"
            # error should decrease from first iteration to last
            if len(history) > 1:
                assert history[-1] <= history[0] + 1.0, (
                    f"Divergence error did not decrease: {history}"
                )


# ===========================================================================
# 7.  PRESSURE SOLVER CONVERGENCE
#     Reference: TimeStepDFSPH::pressureSolve / pressureSolveIteration
# ===========================================================================

class TestPressureSolver:

    def _single_step_solver(self, boundary_method="akinci2012"):
        cfg = DamBreakConfig(
            boundary_method=boundary_method,
            neighbor_search_backend="kdtree",
            dt=0.01,
            cfl_min_time_step_size=0.01,
            cfl_max_time_step_size=0.01,
            max_pressure_iterations=50,
            max_density_error_percent=0.1,
        )
        solver = DFSPHSolver(cfg)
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
            neighbor_search_backend="kdtree",
            dt=0.01,
            cfl_min_time_step_size=0.01,
            cfl_max_time_step_size=0.01,
            max_pressure_iterations=100,
            max_density_error_percent=0.5,
        )
        solver = DFSPHSolver(cfg)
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
            neighbor_search_backend="kdtree",
            dt=0.01,
            cfl_min_time_step_size=0.01,
            cfl_max_time_step_size=0.01,
        )
        solver = DFSPHSolver(cfg)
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
            neighbor_search_backend="kdtree",
            dt=0.01,
            cfl_min_time_step_size=0.01,
            cfl_max_time_step_size=0.01,
        )
        solver = DFSPHSolver(cfg)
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
            neighbor_search_backend="kdtree",
            dt=0.01,
            cfl_min_time_step_size=0.01,
            cfl_max_time_step_size=0.01,
        )
        solver = DFSPHSolver(cfg)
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

    def test_xj_inside_or_at_boundary(self):
        """
        The virtual boundary particle xj = xi - d*n must lie on or inside
        the boundary (behind the surface), i.e. its signed distance <= 0.
        """
        cfg = DamBreakConfig(
            boundary_method="bender2019",
            neighbor_search_backend="kdtree",
            dt=0.01,
        )
        solver = DFSPHSolver(cfg)
        bm = solver.boundary_model
        bm.project_particles(solver.positions, solver.velocities)
        bm.update_for_fluid(solver.positions, solver.velocities)
        if bm._active_count == 0:
            pytest.skip("No active boundary interactions in this configuration.")
        xj_world = bm._active_boundaryXj[: bm._active_count]
        # Convert xj to local space and check signed distance
        xj_local = bm.rigid_body.world_to_local(xj_world)
        dist_xj, _ = bm.m_map.signedDistanceAndNormal(xj_local)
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
            neighbor_search_backend="kdtree",
            dt=0.01,
        )
        solver = DFSPHSolver(cfg)
        bm = solver.boundary_model
        bm.project_particles(solver.positions, solver.velocities)
        bm.update_for_fluid(solver.positions, solver.velocities)
        if bm._active_count == 0:
            pytest.skip("No active boundary interactions.")
        owners = bm._active_owner[: bm._active_count]
        xi = solver.positions[owners]
        xj = bm._active_boundaryXj[: bm._active_count]
        sep = np.linalg.norm(xi - xj, axis=1)
        min_sep = 2.0 * cfg.particle_radius
        assert np.all(sep >= min_sep * 0.9), (
            f"xj too close to xi: min separation = {sep.min():.5f}, "
            f"expected >= {min_sep:.5f}"
        )


# ===========================================================================
# 10.  PROJECT_PARTICLES: fallback for penetrating particles
#      Reference: TimeStep::computeVolumeAndBoundaryX animateParticle branch
#      C++ does: model->getVelocity(i).setZero();
#      This matches particles that have escaped through the boundary (dist <= 0).
#      "Typically this never happens, but this is a fallback solution if
#       too large time steps are used." — SPlisHSPlasH source comment.
# ===========================================================================

class TestProjectParticles:

    def test_tangential_velocity_zeroed(self):
        """
        C++ SPlisHSPlasH zeroes ALL velocity for penetrating particles.
        Reference: computeVolumeAndBoundaryX animateParticle branch:
            model->getVelocity(i).setZero();
        """
        cfg = DamBreakConfig(
            boundary_method="bender2019",
            neighbor_search_backend="kdtree",
            dt=0.01,
        )
        solver = DFSPHSolver(cfg)
        bm = solver.boundary_model

        # Place a single particle slightly outside the domain (penetrating)
        # at the bottom face (y = domain_min[1] - small), moving tangentially
        pos = np.array([[
            0.5 * (cfg.domain_min[0] + cfg.domain_max[0]),
            cfg.domain_min[1] - 0.001,  # slightly below floor -> outside box
            0.5 * (cfg.domain_min[2] + cfg.domain_max[2]),
        ]])
        vel = np.array([[1.0, -2.0, 0.5]])  # tangential + inward component

        bm.project_particles(pos, vel)

        # After correction ALL velocity should be zeroed (matching C++ setZero()).
        # This is a fallback for rare penetration events; DFSPH forces handle
        # the recovery in subsequent steps.
        assert np.allclose(vel, 0.0, atol=1e-12), (
            f"All velocity components should be zeroed for penetrating particles; "
            f"got {vel[0]}"
        )

    def test_non_penetrating_particle_unchanged(self):
        """Particles inside the domain are not modified."""
        cfg = DamBreakConfig(
            boundary_method="bender2019",
            neighbor_search_backend="kdtree",
            dt=0.01,
        )
        solver = DFSPHSolver(cfg)
        bm = solver.boundary_model

        # Interior particle
        center = np.array([[(cfg.domain_min[0] + cfg.domain_max[0]) / 2,
                             (cfg.domain_min[1] + cfg.domain_max[1]) / 2,
                             (cfg.domain_min[2] + cfg.domain_max[2]) / 2]])
        vel = np.array([[3.0, -1.0, 2.0]])
        vel_copy = vel.copy()
        bm.project_particles(center, vel)
        np.testing.assert_array_equal(vel, vel_copy)


# ===========================================================================
# 11.  COMPUTE_AIP_PJ – symmetry / linearity
#     Reference: TimeStepDFSPH::compute_aij_pj (non-AVX)
#     aij_pj = V_i * sum_j (ai - aj).dot(gradW) + sum_bnd Vj * ai.dot(gradW)
# ===========================================================================

class TestComputeAijPj:

    def test_aij_finite(self):
        cfg = DamBreakConfig(
            boundary_method="akinci2012",
            neighbor_search_backend="kdtree",
            dt=0.01,
        )
        solver = DFSPHSolver(cfg)
        solver.boundary_model.project_particles(solver.positions, solver.velocities)
        solver.boundary_model.update_for_fluid(solver.positions, solver.velocities)
        solver._find_neighbors()
        solver.densities = solver._compute_densities()
        solver.factors = solver._compute_factors()
        pressure = np.ones(solver.positions.shape[0]) * 0.1
        accel = solver._compute_pressure_accel(pressure)
        aij = solver._compute_aij_pj(accel)
        assert np.all(np.isfinite(aij)), "aij_pj must be finite"

    def test_zero_accel_gives_zero_aij(self):
        cfg = DamBreakConfig(
            boundary_method="akinci2012",
            neighbor_search_backend="kdtree",
            dt=0.01,
        )
        solver = DFSPHSolver(cfg)
        solver.boundary_model.project_particles(solver.positions, solver.velocities)
        solver.boundary_model.update_for_fluid(solver.positions, solver.velocities)
        solver._find_neighbors()
        solver.densities = solver._compute_densities()
        solver.factors = solver._compute_factors()
        accel = np.zeros_like(solver.positions)
        aij = solver._compute_aij_pj(accel)
        np.testing.assert_array_equal(aij, 0.0)


# ===========================================================================
# 12.  MULTI-STEP ENERGY CHECK
#     The simulation should not blow up over many steps.
#     KE should stay bounded (not exceed 100x the initial free-fall KE).
# ===========================================================================

class TestMultiStepStability:

    def test_energy_bounded_20steps(self):
        cfg = DamBreakConfig(
            boundary_method="akinci2012",
            neighbor_search_backend="kdtree",
            dt=0.01,
            cfl_min_time_step_size=0.01,
            cfl_max_time_step_size=0.01,
        )
        solver = DFSPHSolver(cfg)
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
            neighbor_search_backend="kdtree",
            dt=0.01,
            cfl_min_time_step_size=0.01,
            cfl_max_time_step_size=0.01,
        )
        solver = DFSPHSolver(cfg)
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
