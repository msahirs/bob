#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <vector>

#include <omp.h>

#include "hagelslag/search/_compact_ffi.h"
#include "hagelslag/search/_ffi_common.h"
#include "hagelslag/boundaries/_bender_boundary.h"
#include "hagelslag/solvers/dfsph/_time_step_dfsph.h"
#include "nanobind/nanobind.h"
#include "xla/ffi/api/c_api.h"
#include "xla/ffi/api/ffi.h"

namespace nb = nanobind;

#ifndef HAGELSLAG_FFI_MODULE_NAME
#define HAGELSLAG_FFI_MODULE_NAME _compact_ffi
#endif

namespace hagelslag {
namespace {

void ZeroDiagnostics(xffi::ResultBufferR1<XffiReal> diagnostics) {
  Real* diag = diagnostics->typed_data();
  std::fill(diag, diag + diagnostics->dimensions()[0], Real{0});
}

FluidModelView MakeFluid(
    xffi::BufferR2<XffiReal> positions,
    xffi::BufferR2<XffiReal> velocities,
    xffi::BufferR1<XffiReal> densities,
    xffi::BufferR1<XffiReal> volumes,
    xffi::BufferR1<xffi::PRED> active,
    xffi::BufferR2<XffiReal> boundary_positions,
    xffi::BufferR1<XffiReal> boundary_volumes,
    int64_t active_count,
    int64_t boundary_mode,
    int64_t boundary_body_count,
    double support_radius,
    double density0) {
  FluidModelView fluid;
  fluid.positions = positions.typed_data();
  fluid.velocities = velocities.typed_data();
  fluid.densities = densities.typed_data();
  fluid.volumes = volumes.typed_data();
  fluid.active = active.typed_data();
  fluid.boundary_positions = boundary_positions.typed_data();
  fluid.boundary_volumes = boundary_volumes.typed_data();
  fluid.boundary_velocities = nullptr;
  fluid.capacity = positions.dimensions()[0];
  fluid.active_count = std::min<int64_t>(active_count, fluid.capacity);
  // Boundary buffers are laid out [boundary_body_count, boundary_count, .].
  const int64_t total_boundary = boundary_positions.dimensions()[0];
  const int64_t body_count = std::max<int64_t>(boundary_body_count, 1);
  fluid.boundary_body_count = body_count;
  fluid.boundary_count = total_boundary / body_count;
  fluid.boundary_mode = boundary_mode;
  fluid.support_radius = support_radius;
  fluid.density0 = density0;
  return fluid;
}

xffi::Error SearchUpdateImpl(
    xffi::BufferR2<XffiReal> positions,
    xffi::BufferR1<xffi::PRED> active,
    xffi::BufferR2<XffiReal> boundary_positions,
    xffi::ResultBufferR1<XffiReal> diagnostics,
    int64_t cache_id,
    double support_radius,
    int64_t active_count,
    int64_t boundary_mode) {
  if (auto err = CheckVec3(positions, "positions"); err.failure()) return err;
  if (auto err = CheckVec3(boundary_positions, "boundary_positions"); err.failure()) return err;
  ZeroDiagnostics(diagnostics);
  const SearchStats stats = UpdateNeighborhoodSearch(
      cache_id,
      support_radius,
      positions.typed_data(),
      active.typed_data(),
      positions.dimensions()[0],
      active_count,
      boundary_positions.typed_data(),
      boundary_positions.dimensions()[0],
      boundary_mode == 0);
  Real* diag = diagnostics->typed_data();
  diag[0] = static_cast<Real>(stats.search_seconds);
  diag[1] = static_cast<Real>(stats.active_count);
  diag[2] = static_cast<Real>(stats.threads);
  diag[12] = static_cast<Real>(stats.boundary_count);
  return xffi::Error::Success();
}

xffi::Error BenderBoundaryUpdateImpl(
    xffi::BufferR2<XffiReal> positions,
    xffi::BufferR2<XffiReal> velocities,
    xffi::BufferR1<xffi::PRED> active,
    xffi::BufferR1<XffiReal> rigid_position,
    xffi::BufferR2<XffiReal> rigid_rotation,
    xffi::BufferR1<XffiReal> rigid_velocity,
    xffi::BufferR1<XffiReal> rigid_angular_velocity,
    xffi::BufferR1<XffiReal> box_min,
    xffi::BufferR1<XffiReal> box_max,
    xffi::BufferR1<XffiReal> map_domain_min,
    xffi::BufferR1<XffiReal> map_domain_max,
    xffi::BufferR1<xffi::S32> map_resolution,
    xffi::BufferR1<XffiReal> map_cell_size,
    xffi::BufferR1<XffiReal> map_inv_cell_size,
    xffi::BufferR2<xffi::S32> map_cells,
    xffi::BufferR1<XffiReal> signed_distance_nodes,
    xffi::BufferR1<XffiReal> volume_nodes,
    xffi::ResultBufferR2<XffiReal> positions_out,
    xffi::ResultBufferR2<XffiReal> velocities_out,
    xffi::ResultBufferR2<XffiReal> boundary_positions,
    xffi::ResultBufferR1<XffiReal> boundary_volumes,
    xffi::ResultBufferR2<XffiReal> boundary_velocities,
    xffi::ResultBufferR2<XffiReal> boundary_normals,
    xffi::ResultBufferR1<XffiReal> diagnostics,
    int64_t active_count,
    double support_radius,
    double particle_radius,
    double map_thickness,
    int64_t solid_inside,
    int64_t closed_face_0,
    int64_t closed_face_1,
    int64_t closed_face_2,
    int64_t closed_face_3,
    int64_t closed_face_4,
    int64_t closed_face_5) {
  if (auto err = CheckVec3(positions, "positions"); err.failure()) return err;
  if (boundary_positions->dimensions().size() != 2 || boundary_positions->dimensions()[1] != 3) {
    return xffi::Error::InvalidArgument("boundary_positions must have shape [N, 3]");
  }
  ZeroDiagnostics(diagnostics);
  BenderBoundaryView b;
  b.rigid_position = rigid_position.typed_data();
  b.rigid_rotation = rigid_rotation.typed_data();
  b.rigid_velocity = rigid_velocity.typed_data();
  b.rigid_angular_velocity = rigid_angular_velocity.typed_data();
  b.box_min = box_min.typed_data();
  b.box_max = box_max.typed_data();
  b.map_domain_min = map_domain_min.typed_data();
  b.map_domain_max = map_domain_max.typed_data();
  b.map_resolution = map_resolution.typed_data();
  b.map_cell_size = map_cell_size.typed_data();
  b.map_inv_cell_size = map_inv_cell_size.typed_data();
  b.map_cells = map_cells.typed_data();
  b.signed_distance_nodes = signed_distance_nodes.typed_data();
  b.volume_nodes = volume_nodes.typed_data();
  b.support_radius = static_cast<Real>(support_radius);
  b.particle_radius = static_cast<Real>(particle_radius);
  b.map_thickness = static_cast<Real>(map_thickness);
  b.solid_inside = solid_inside != 0;
  b.closed_faces[0] = closed_face_0 != 0;
  b.closed_faces[1] = closed_face_1 != 0;
  b.closed_faces[2] = closed_face_2 != 0;
  b.closed_faces[3] = closed_face_3 != 0;
  b.closed_faces[4] = closed_face_4 != 0;
  b.closed_faces[5] = closed_face_5 != 0;
  ComputeBenderBoundaryState(
      positions.typed_data(),
      velocities.typed_data(),
      active.typed_data(),
      positions.dimensions()[0],
      active_count,
      b,
      positions_out->typed_data(),
      velocities_out->typed_data(),
      boundary_positions->typed_data(),
      boundary_volumes->typed_data(),
      boundary_velocities->typed_data(),
      boundary_normals->typed_data(),
      diagnostics->typed_data());
  return xffi::Error::Success();
}

xffi::Error BenderBoundaryUpdateAllImpl(
    xffi::BufferR2<XffiReal> positions,
    xffi::BufferR2<XffiReal> velocities,
    xffi::BufferR1<xffi::PRED> active,
    xffi::BufferR2<XffiReal> rigid_position,        // [B,3]
    xffi::BufferR2<XffiReal> rigid_rotation,        // [B,9] row-major 3x3
    xffi::BufferR2<XffiReal> rigid_velocity,        // [B,3]
    xffi::BufferR2<XffiReal> rigid_angular_velocity,  // [B,3]
    xffi::BufferR2<XffiReal> box_min,               // [B,3]
    xffi::BufferR2<XffiReal> box_max,               // [B,3]
    xffi::BufferR2<XffiReal> map_domain_min,        // [B,3]
    xffi::BufferR2<XffiReal> map_domain_max,        // [B,3]
    xffi::BufferR2<xffi::S32> map_resolution,       // [B,3]
    xffi::BufferR2<XffiReal> map_cell_size,         // [B,3]
    xffi::BufferR2<XffiReal> map_inv_cell_size,     // [B,3]
    xffi::BufferR1<xffi::S32> map_cell_offsets,     // [B+1]
    xffi::BufferR2<xffi::S32> map_cells,            // [sum(cells),32]
    xffi::BufferR1<xffi::S32> node_offsets,         // [B+1]
    xffi::BufferR1<XffiReal> signed_distance_nodes,  // concatenated
    xffi::BufferR1<XffiReal> volume_nodes,          // concatenated
    xffi::BufferR1<XffiReal> support_radius,        // [B]
    xffi::BufferR1<XffiReal> particle_radius,       // [B]
    xffi::BufferR1<XffiReal> map_thickness,         // [B]
    xffi::BufferR1<xffi::S32> solid_inside,         // [B]
    xffi::BufferR2<xffi::S32> closed_faces,         // [B,6]
    xffi::ResultBufferR2<XffiReal> positions_out,
    xffi::ResultBufferR2<XffiReal> velocities_out,
    xffi::ResultBufferR2<XffiReal> boundary_positions,   // [B*N,3]
    xffi::ResultBufferR1<XffiReal> boundary_volumes,     // [B*N]
    xffi::ResultBufferR2<XffiReal> boundary_velocities,  // [B*N,3]
    xffi::ResultBufferR2<XffiReal> boundary_normals,     // [B*N,3]
    xffi::ResultBufferR1<XffiReal> diagnostics,
    int64_t active_count) {
  if (auto err = CheckVec3(positions, "positions"); err.failure()) return err;
  ZeroDiagnostics(diagnostics);
  BenderBoundaryBatchView batch;
  batch.body_count = rigid_position.dimensions()[0];
  batch.rigid_position = rigid_position.typed_data();
  batch.rigid_rotation = rigid_rotation.typed_data();
  batch.rigid_velocity = rigid_velocity.typed_data();
  batch.rigid_angular_velocity = rigid_angular_velocity.typed_data();
  batch.box_min = box_min.typed_data();
  batch.box_max = box_max.typed_data();
  batch.map_domain_min = map_domain_min.typed_data();
  batch.map_domain_max = map_domain_max.typed_data();
  batch.map_resolution = map_resolution.typed_data();
  batch.map_cell_size = map_cell_size.typed_data();
  batch.map_inv_cell_size = map_inv_cell_size.typed_data();
  batch.map_cell_offsets = map_cell_offsets.typed_data();
  batch.map_cells = map_cells.typed_data();
  batch.node_offsets = node_offsets.typed_data();
  batch.signed_distance_nodes = signed_distance_nodes.typed_data();
  batch.volume_nodes = volume_nodes.typed_data();
  batch.support_radius = support_radius.typed_data();
  batch.particle_radius = particle_radius.typed_data();
  batch.map_thickness = map_thickness.typed_data();
  batch.solid_inside = solid_inside.typed_data();
  batch.closed_faces = closed_faces.typed_data();
  ComputeBenderBoundaryStateBatched(
      positions.typed_data(),
      velocities.typed_data(),
      active.typed_data(),
      positions.dimensions()[0],
      active_count,
      batch,
      positions_out->typed_data(),
      velocities_out->typed_data(),
      boundary_positions->typed_data(),
      boundary_volumes->typed_data(),
      boundary_velocities->typed_data(),
      boundary_normals->typed_data(),
      diagnostics->typed_data());
  return xffi::Error::Success();
}

xffi::Error DensityFactorImpl(
    xffi::BufferR2<XffiReal> positions,
    xffi::BufferR1<XffiReal> volumes,
    xffi::BufferR1<xffi::PRED> active,
    xffi::BufferR2<XffiReal> boundary_positions,
    xffi::BufferR1<XffiReal> boundary_volumes,
    xffi::BufferR1<XffiReal> search_token,
    xffi::ResultBufferR1<XffiReal> densities,
    xffi::ResultBufferR1<XffiReal> factors,
    xffi::ResultBufferR1<XffiReal> neighbor_counts,
    xffi::ResultBufferR1<XffiReal> boundary_kernel_sums,
    xffi::ResultBufferR1<XffiReal> diagnostics,
    int64_t cache_id,
    double support_radius,
    double density0,
    int64_t active_count,
    int64_t boundary_mode,
    int64_t boundary_body_count) {
  if (auto err = CheckVec3(positions, "positions"); err.failure()) return err;
  if (auto err = CheckVec3(boundary_positions, "boundary_positions"); err.failure()) return err;
  if (search_token.dimensions()[0] == 0) {
    return xffi::Error::InvalidArgument("search token must be non-empty");
  }
  CompactNSearch::PointSet const* ps = FluidPointSet(cache_id);
  if (ps == nullptr) return xffi::Error::InvalidArgument("search_update must run before density_factor");
  ZeroDiagnostics(diagnostics);
  xffi::BufferR2<XffiReal> empty_vel = positions;
  xffi::BufferR1<XffiReal> empty_density = volumes;
  FluidModelView fluid = MakeFluid(
      positions,
      empty_vel,
      empty_density,
      volumes,
      active,
      boundary_positions,
      boundary_volumes,
      active_count,
      boundary_mode,
      boundary_body_count,
      support_radius,
      density0);
  // Allocate the per-step V_j*gradW storage; the density pass fills it in the
  // same neighbor sweep it uses for densities/factors, and the divergence and
  // pressure solves read it back (see AttachPrecomputedVGradW).
  const int64_t n_active = fluid.active_count;
  int64_t total_pairs = 0;
  #pragma omp parallel for reduction(+:total_pairs) schedule(static)
  for (int64_t i = 0; i < n_active; ++i) {
    total_pairs += static_cast<int64_t>(ps->neighbor_list(0, static_cast<unsigned int>(i)).size());
  }
  PrecomputedVGradWStorage store = PreparePrecomputedVGradW(cache_id, n_active, total_pairs);
  const double t0 = omp_get_wtime();
  ComputeDensitiesAndFactors(
      fluid,
      *ps,
      densities->typed_data(),
      factors->typed_data(),
      neighbor_counts->typed_data(),
      boundary_kernel_sums->typed_data(),
      store.v_gradW,
      store.pair_offsets);
  diagnostics->typed_data()[3] = static_cast<Real>(omp_get_wtime() - t0);
  return xffi::Error::Success();
}

// Attaches the per-step precomputed V_j*gradW (filled by the density pass) to
// the fluid view for the divergence/pressure solves. Returns false if it is not
// available for this cache/active_count, in which case the caller must error
// rather than run without it (there is no separate recompute path).
bool AttachPrecomputedVGradW(FluidModelView& fluid, int64_t cache_id) {
  PrecomputedVGradW pre = GetPrecomputedVGradW(cache_id);
  if (pre.v_gradW == nullptr || pre.active_count != fluid.active_count) return false;
  fluid.v_gradW = pre.v_gradW;
  fluid.pair_offsets = pre.pair_offsets;
  return true;
}

// Allocates a zeroed per-thread, per-body force/torque scratch buffer and wires
// it into the fluid view together with the per-body centres of mass, so the
// solve accumulates fluid->rigid reaction forces. Returns the thread stride.
int64_t SetupBodyForceAccumulators(
    FluidModelView& fluid,
    xffi::BufferR2<XffiReal> body_position,
    xffi::BufferR1<XffiReal> body_inv_mass,
    xffi::BufferR3<XffiReal> body_world_inertia_inverse,
    xffi::BufferR1<xffi::PRED> body_dynamic,
    int64_t body_count,
    std::vector<Real>& force_scratch,
    std::vector<Real>& torque_scratch) {
  const int max_threads = std::max(1, omp_get_max_threads());
  const int64_t stride = static_cast<int64_t>(max_threads);
  force_scratch.assign(static_cast<size_t>(body_count) * stride * 3, Real{0});
  torque_scratch.assign(static_cast<size_t>(body_count) * stride * 3, Real{0});
  fluid.body_force = force_scratch.data();
  fluid.body_torque = torque_scratch.data();
  fluid.body_position = body_position.typed_data();
  fluid.body_inv_mass = body_inv_mass.typed_data();
  fluid.body_world_inertia_inverse = body_world_inertia_inverse.typed_data();
  fluid.body_dynamic = body_dynamic.typed_data();
  fluid.force_thread_stride = stride;
  return stride;
}

// Reduces per-thread force/torque scratch into [body_count, 3] outputs.
void ReduceBodyForces(
    const std::vector<Real>& force_scratch,
    const std::vector<Real>& torque_scratch,
    int64_t body_count,
    int64_t stride,
    Real* force_out,
    Real* torque_out) {
  #pragma omp parallel for schedule(static)
  for (int64_t b = 0; b < body_count; ++b) {
    Real fx = 0, fy = 0, fz = 0, tx = 0, ty = 0, tz = 0;
    for (int64_t t = 0; t < stride; ++t) {
      const int64_t base = 3 * (b * stride + t);
      fx += force_scratch[base + 0];
      fy += force_scratch[base + 1];
      fz += force_scratch[base + 2];
      tx += torque_scratch[base + 0];
      ty += torque_scratch[base + 1];
      tz += torque_scratch[base + 2];
    }
    force_out[3 * b + 0] = fx;
    force_out[3 * b + 1] = fy;
    force_out[3 * b + 2] = fz;
    torque_out[3 * b + 0] = tx;
    torque_out[3 * b + 1] = ty;
    torque_out[3 * b + 2] = tz;
  }
}

xffi::Error DivergenceSolveImpl(
    xffi::BufferR2<XffiReal> positions,
    xffi::BufferR2<XffiReal> velocities,
    xffi::BufferR1<XffiReal> volumes,
    xffi::BufferR1<xffi::PRED> active,
    xffi::BufferR2<XffiReal> boundary_positions,
    xffi::BufferR1<XffiReal> boundary_volumes,
    xffi::BufferR2<XffiReal> boundary_velocities,
    xffi::BufferR2<XffiReal> body_position,
    xffi::BufferR1<XffiReal> body_inv_mass,
    xffi::BufferR3<XffiReal> body_world_inertia_inverse,
    xffi::BufferR1<xffi::PRED> body_dynamic,
    xffi::BufferR1<XffiReal> factors,
    xffi::BufferR1<XffiReal> pressure_prev,
    xffi::BufferR1<XffiReal> neighbor_counts,
    xffi::BufferR0<XffiReal> dt_buf,
    xffi::ResultBufferR2<XffiReal> velocities_out,
    xffi::ResultBufferR1<XffiReal> pressure_out,
    xffi::ResultBufferR2<XffiReal> body_force_out,
    xffi::ResultBufferR2<XffiReal> body_torque_out,
    xffi::ResultBufferR1<XffiReal> diagnostics,
    int64_t cache_id,
    double support_radius,
    double density0,
    int64_t active_count,
    int64_t boundary_mode,
    int64_t boundary_body_count,
    int64_t max_iterations,
    int64_t min_iterations,
    double max_error_percent,
    double jacobi_omega,
    int64_t warmstart) {
  CompactNSearch::PointSet const* ps = FluidPointSet(cache_id);
  if (ps == nullptr) return xffi::Error::InvalidArgument("search_update must run before divergence_solve");
  ZeroDiagnostics(diagnostics);
  xffi::BufferR1<XffiReal> densities_alias = volumes;
  FluidModelView fluid = MakeFluid(
      positions, velocities, densities_alias, volumes, active, boundary_positions, boundary_volumes,
      active_count, boundary_mode, boundary_body_count, support_radius, density0);
  fluid.boundary_velocities = boundary_velocities.typed_data();
  if (!AttachPrecomputedVGradW(fluid, cache_id)) {
    return xffi::Error::InvalidArgument("density_factor must run before divergence_solve (missing precomputed V*gradW)");
  }
  const int64_t body_count = std::max<int64_t>(boundary_body_count, 1);
  std::vector<Real> force_scratch, torque_scratch;
  const int64_t stride = SetupBodyForceAccumulators(
      fluid, body_position, body_inv_mass, body_world_inertia_inverse,
      body_dynamic, body_count, force_scratch, torque_scratch);
  SimulationDataDFSPHView data{factors.typed_data(), pressure_prev.typed_data(), pressure_prev.typed_data()};
  SolverConfig config;
  config.support_radius = support_radius;
  config.density0 = density0;
  config.active_count = active_count;
  config.max_iterations = max_iterations;
  config.min_iterations = min_iterations;
  config.max_error_percent = max_error_percent;
  config.jacobi_omega = jacobi_omega;
  config.warmstart = warmstart;
  const double t0 = omp_get_wtime();
  SolveDivergence(
      fluid, data, *ps, dt_buf.typed_data()[0], config, neighbor_counts.typed_data(),
      velocities_out->typed_data(), pressure_out->typed_data(), diagnostics->typed_data());
  ReduceBodyForces(force_scratch, torque_scratch, body_count, stride,
                   body_force_out->typed_data(), body_torque_out->typed_data());
  diagnostics->typed_data()[14] = static_cast<Real>(omp_get_wtime() - t0);
  return xffi::Error::Success();
}

xffi::Error NonpressureImpl(
    xffi::BufferR2<XffiReal> positions,
    xffi::BufferR2<XffiReal> velocities,
    xffi::BufferR1<XffiReal> densities,
    xffi::BufferR1<XffiReal> volumes,
    xffi::BufferR1<xffi::PRED> active,
    xffi::BufferR2<XffiReal> boundary_positions,
    xffi::BufferR1<XffiReal> boundary_volumes,
    xffi::BufferR2<XffiReal> boundary_velocities,
    xffi::BufferR2<XffiReal> body_position,
    xffi::BufferR2<XffiReal> body_angular_velocity,
    xffi::BufferR1<XffiReal> body_inv_mass,
    xffi::BufferR3<XffiReal> body_world_inertia_inverse,
    xffi::BufferR1<xffi::PRED> body_dynamic,
    xffi::ResultBufferR2<XffiReal> accelerations,
    xffi::ResultBufferR2<XffiReal> body_force_out,
    xffi::ResultBufferR2<XffiReal> body_torque_out,
    xffi::ResultBufferR1<XffiReal> diagnostics,
    int64_t cache_id,
    double support_radius,
    double density0,
    int64_t active_count,
    int64_t boundary_mode,
    int64_t boundary_body_count,
    double viscosity,
    double boundary_viscosity,
    int64_t viscosity_method,
    double gravity_x,
    double gravity_y,
    double gravity_z) {
  CompactNSearch::PointSet const* ps = FluidPointSet(cache_id);
  if (ps == nullptr) return xffi::Error::InvalidArgument("search_update must run before nonpressure_forces");
  ZeroDiagnostics(diagnostics);
  FluidModelView fluid = MakeFluid(
      positions, velocities, densities, volumes, active, boundary_positions, boundary_volumes,
      active_count, boundary_mode, boundary_body_count, support_radius, density0);
  fluid.boundary_velocities = boundary_velocities.typed_data();
  const int64_t body_count = std::max<int64_t>(boundary_body_count, 1);
  std::vector<Real> force_scratch, torque_scratch;
  const int64_t stride = SetupBodyForceAccumulators(
      fluid, body_position, body_inv_mass, body_world_inertia_inverse,
      body_dynamic, body_count, force_scratch, torque_scratch);
  fluid.body_angular_velocity = body_angular_velocity.typed_data();
  SolverConfig config;
  config.support_radius = support_radius;
  config.density0 = density0;
  config.viscosity = viscosity;
  config.boundary_viscosity = boundary_viscosity;
  config.viscosity_method = viscosity_method;
  config.gravity[0] = gravity_x;
  config.gravity[1] = gravity_y;
  config.gravity[2] = gravity_z;
  const double t0 = omp_get_wtime();
  ComputeNonPressureForces(fluid, *ps, config, accelerations->typed_data(), diagnostics->typed_data());
  ReduceBodyForces(force_scratch, torque_scratch, body_count, stride,
                   body_force_out->typed_data(), body_torque_out->typed_data());
  diagnostics->typed_data()[15] = static_cast<Real>(omp_get_wtime() - t0);
  return xffi::Error::Success();
}

xffi::Error CflImpl(
    xffi::BufferR2<XffiReal> velocities,
    xffi::BufferR2<XffiReal> accelerations,
    xffi::BufferR1<xffi::PRED> active,
    xffi::BufferR0<XffiReal> dt_buf,
    xffi::ResultBufferR0<XffiReal> dt_out,
    xffi::ResultBufferR1<XffiReal> diagnostics,
    int64_t active_count,
    double particle_diameter,
    double cfl_factor,
    double dt_min,
    double dt_max) {
  ZeroDiagnostics(diagnostics);
  SolverConfig config;
  config.particle_diameter = particle_diameter;
  config.cfl_factor = cfl_factor;
  config.dt_min = dt_min;
  config.dt_max = dt_max;
  const double t0 = omp_get_wtime();
  UpdateTimeStepCFL(
      velocities.typed_data(),
      accelerations.typed_data(),
      active.typed_data(),
      std::min<int64_t>(active_count, velocities.dimensions()[0]),
      dt_buf.typed_data()[0],
      config,
      dt_out->typed_data(),
      diagnostics->typed_data());
  diagnostics->typed_data()[16] = static_cast<Real>(omp_get_wtime() - t0);
  return xffi::Error::Success();
}

xffi::Error PressureSolveImpl(
    xffi::BufferR2<XffiReal> positions,
    xffi::BufferR2<XffiReal> velocities,
    xffi::BufferR1<XffiReal> densities,
    xffi::BufferR1<XffiReal> volumes,
    xffi::BufferR1<xffi::PRED> active,
    xffi::BufferR2<XffiReal> boundary_positions,
    xffi::BufferR1<XffiReal> boundary_volumes,
    xffi::BufferR2<XffiReal> boundary_velocities,
    xffi::BufferR2<XffiReal> body_position,
    xffi::BufferR1<XffiReal> body_inv_mass,
    xffi::BufferR3<XffiReal> body_world_inertia_inverse,
    xffi::BufferR1<xffi::PRED> body_dynamic,
    xffi::BufferR1<XffiReal> factors,
    xffi::BufferR1<XffiReal> pressure_prev,
    xffi::BufferR0<XffiReal> dt_buf,
    xffi::ResultBufferR2<XffiReal> velocities_out,
    xffi::ResultBufferR1<XffiReal> pressure_out,
    xffi::ResultBufferR2<XffiReal> body_force_out,
    xffi::ResultBufferR2<XffiReal> body_torque_out,
    xffi::ResultBufferR1<XffiReal> diagnostics,
    int64_t cache_id,
    double support_radius,
    double density0,
    int64_t active_count,
    int64_t boundary_mode,
    int64_t boundary_body_count,
    int64_t max_iterations,
    int64_t min_iterations,
    double max_error_percent,
    double jacobi_omega,
    int64_t warmstart) {
  CompactNSearch::PointSet const* ps = FluidPointSet(cache_id);
  if (ps == nullptr) return xffi::Error::InvalidArgument("search_update must run before pressure_solve");
  ZeroDiagnostics(diagnostics);
  FluidModelView fluid = MakeFluid(
      positions, velocities, densities, volumes, active, boundary_positions, boundary_volumes,
      active_count, boundary_mode, boundary_body_count, support_radius, density0);
  fluid.boundary_velocities = boundary_velocities.typed_data();
  if (!AttachPrecomputedVGradW(fluid, cache_id)) {
    return xffi::Error::InvalidArgument("density_factor must run before pressure_solve (missing precomputed V*gradW)");
  }
  const int64_t body_count = std::max<int64_t>(boundary_body_count, 1);
  std::vector<Real> force_scratch, torque_scratch;
  const int64_t stride = SetupBodyForceAccumulators(
      fluid, body_position, body_inv_mass, body_world_inertia_inverse,
      body_dynamic, body_count, force_scratch, torque_scratch);
  SimulationDataDFSPHView data{factors.typed_data(), pressure_prev.typed_data(), pressure_prev.typed_data()};
  SolverConfig config;
  config.support_radius = support_radius;
  config.density0 = density0;
  config.active_count = active_count;
  config.max_iterations = max_iterations;
  config.min_iterations = min_iterations;
  config.max_error_percent = max_error_percent;
  config.jacobi_omega = jacobi_omega;
  config.warmstart = warmstart;
  const double t0 = omp_get_wtime();
  SolvePressure(
      fluid, data, *ps, dt_buf.typed_data()[0], config,
      velocities_out->typed_data(), pressure_out->typed_data(), diagnostics->typed_data());
  ReduceBodyForces(force_scratch, torque_scratch, body_count, stride,
                   body_force_out->typed_data(), body_torque_out->typed_data());
  diagnostics->typed_data()[17] = static_cast<Real>(omp_get_wtime() - t0);
  return xffi::Error::Success();
}

xffi::Error IntegrateEmitSortImpl(
    xffi::BufferR2<XffiReal> positions,
    xffi::BufferR2<XffiReal> velocities,
    xffi::BufferR1<XffiReal> densities,
    xffi::BufferR1<XffiReal> masses,
    xffi::BufferR1<XffiReal> volumes,
    xffi::BufferR1<XffiReal> factors,
    xffi::BufferR1<XffiReal> pressure,
    xffi::BufferR1<XffiReal> pressure_v,
    xffi::BufferR1<xffi::PRED> active,
    xffi::BufferR0<XffiReal> dt_buf,
    xffi::BufferR0<xffi::S32> step_index_buf,
    xffi::ResultBufferR2<XffiReal> positions_out,
    xffi::ResultBufferR2<XffiReal> velocities_out,
    xffi::ResultBufferR1<XffiReal> densities_out,
    xffi::ResultBufferR1<XffiReal> masses_out,
    xffi::ResultBufferR1<XffiReal> volumes_out,
    xffi::ResultBufferR1<XffiReal> factors_out,
    xffi::ResultBufferR1<XffiReal> pressure_out,
    xffi::ResultBufferR1<XffiReal> pressure_v_out,
    xffi::ResultBufferR1<xffi::PRED> active_out,
    xffi::ResultBufferR1<XffiReal> diagnostics,
    int64_t cache_id,
    double support_radius,
    int64_t active_count,
    int64_t sort_interval) {
  ZeroDiagnostics(diagnostics);
  const int64_t capacity = positions.dimensions()[0];
  const int64_t n = std::min<int64_t>(active_count, capacity);
  const double integrate_t0 = omp_get_wtime();
  Integrate(
      positions.typed_data(),
      velocities.typed_data(),
      densities.typed_data(),
      masses.typed_data(),
      volumes.typed_data(),
      factors.typed_data(),
      pressure.typed_data(),
      pressure_v.typed_data(),
      active.typed_data(),
      capacity,
      n,
      dt_buf.typed_data()[0],
      positions_out->typed_data(),
      velocities_out->typed_data(),
      densities_out->typed_data(),
      masses_out->typed_data(),
      volumes_out->typed_data(),
      factors_out->typed_data(),
      pressure_out->typed_data(),
      pressure_v_out->typed_data(),
      active_out->typed_data(),
      diagnostics->typed_data());
  const double sort_t0 = omp_get_wtime();
  const bool sorted = SortParticleFields(
      cache_id,
      support_radius,
      n,
      static_cast<int64_t>(step_index_buf.typed_data()[0]),
      sort_interval,
      positions_out->typed_data(),
      velocities_out->typed_data(),
      densities_out->typed_data(),
      masses_out->typed_data(),
      volumes_out->typed_data(),
      factors_out->typed_data(),
      pressure_out->typed_data(),
      pressure_v_out->typed_data(),
      active_out->typed_data());
  diagnostics->typed_data()[11] = sorted ? Real{1} : Real{0};
  const double done = omp_get_wtime();
  diagnostics->typed_data()[18] = static_cast<Real>(done - integrate_t0);
  diagnostics->typed_data()[19] = static_cast<Real>(sort_t0 - integrate_t0);
  diagnostics->typed_data()[20] = static_cast<Real>(done - sort_t0);
  return xffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    HagelslagSearchUpdate, SearchUpdateImpl,
    xffi::Ffi::Bind()
        .Arg<xffi::BufferR2<XffiReal>>()
        .Arg<xffi::BufferR1<xffi::PRED>>()
        .Arg<xffi::BufferR2<XffiReal>>()
        .Ret<xffi::BufferR1<XffiReal>>()
        .Attr<int64_t>("cache_id")
        .Attr<double>("support_radius")
        .Attr<int64_t>("active_count")
        .Attr<int64_t>("boundary_mode"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    HagelslagBenderBoundaryUpdate, BenderBoundaryUpdateImpl,
    xffi::Ffi::Bind()
        .Arg<xffi::BufferR2<XffiReal>>()
        .Arg<xffi::BufferR2<XffiReal>>()
        .Arg<xffi::BufferR1<xffi::PRED>>()
        .Arg<xffi::BufferR1<XffiReal>>()
        .Arg<xffi::BufferR2<XffiReal>>()
        .Arg<xffi::BufferR1<XffiReal>>()
        .Arg<xffi::BufferR1<XffiReal>>()
        .Arg<xffi::BufferR1<XffiReal>>()
        .Arg<xffi::BufferR1<XffiReal>>()
        .Arg<xffi::BufferR1<XffiReal>>()
        .Arg<xffi::BufferR1<XffiReal>>()
        .Arg<xffi::BufferR1<xffi::S32>>()
        .Arg<xffi::BufferR1<XffiReal>>()
        .Arg<xffi::BufferR1<XffiReal>>()
        .Arg<xffi::BufferR2<xffi::S32>>()
        .Arg<xffi::BufferR1<XffiReal>>()
        .Arg<xffi::BufferR1<XffiReal>>()
        .Ret<xffi::BufferR2<XffiReal>>()  // positions_out
        .Ret<xffi::BufferR2<XffiReal>>()  // velocities_out
        .Ret<xffi::BufferR2<XffiReal>>()  // boundary_positions
        .Ret<xffi::BufferR1<XffiReal>>()  // boundary_volumes
        .Ret<xffi::BufferR2<XffiReal>>()  // boundary_velocities
        .Ret<xffi::BufferR2<XffiReal>>()  // boundary_normals
        .Ret<xffi::BufferR1<XffiReal>>()  // diagnostics
        .Attr<int64_t>("active_count")
        .Attr<double>("support_radius")
        .Attr<double>("particle_radius")
        .Attr<double>("map_thickness")
        .Attr<int64_t>("solid_inside")
        .Attr<int64_t>("closed_face_0")
        .Attr<int64_t>("closed_face_1")
        .Attr<int64_t>("closed_face_2")
        .Attr<int64_t>("closed_face_3")
        .Attr<int64_t>("closed_face_4")
        .Attr<int64_t>("closed_face_5"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    HagelslagBenderBoundaryUpdateAll, BenderBoundaryUpdateAllImpl,
    xffi::Ffi::Bind()
        .Arg<xffi::BufferR2<XffiReal>>()   // positions
        .Arg<xffi::BufferR2<XffiReal>>()   // velocities
        .Arg<xffi::BufferR1<xffi::PRED>>()  // active
        .Arg<xffi::BufferR2<XffiReal>>()   // rigid_position [B,3]
        .Arg<xffi::BufferR2<XffiReal>>()   // rigid_rotation [B,9]
        .Arg<xffi::BufferR2<XffiReal>>()   // rigid_velocity [B,3]
        .Arg<xffi::BufferR2<XffiReal>>()   // rigid_angular_velocity [B,3]
        .Arg<xffi::BufferR2<XffiReal>>()   // box_min [B,3]
        .Arg<xffi::BufferR2<XffiReal>>()   // box_max [B,3]
        .Arg<xffi::BufferR2<XffiReal>>()   // map_domain_min [B,3]
        .Arg<xffi::BufferR2<XffiReal>>()   // map_domain_max [B,3]
        .Arg<xffi::BufferR2<xffi::S32>>()  // map_resolution [B,3]
        .Arg<xffi::BufferR2<XffiReal>>()   // map_cell_size [B,3]
        .Arg<xffi::BufferR2<XffiReal>>()   // map_inv_cell_size [B,3]
        .Arg<xffi::BufferR1<xffi::S32>>()  // map_cell_offsets [B+1]
        .Arg<xffi::BufferR2<xffi::S32>>()  // map_cells [sum,32]
        .Arg<xffi::BufferR1<xffi::S32>>()  // node_offsets [B+1]
        .Arg<xffi::BufferR1<XffiReal>>()   // signed_distance_nodes
        .Arg<xffi::BufferR1<XffiReal>>()   // volume_nodes
        .Arg<xffi::BufferR1<XffiReal>>()   // support_radius [B]
        .Arg<xffi::BufferR1<XffiReal>>()   // particle_radius [B]
        .Arg<xffi::BufferR1<XffiReal>>()   // map_thickness [B]
        .Arg<xffi::BufferR1<xffi::S32>>()  // solid_inside [B]
        .Arg<xffi::BufferR2<xffi::S32>>()  // closed_faces [B,6]
        .Ret<xffi::BufferR2<XffiReal>>()   // positions_out
        .Ret<xffi::BufferR2<XffiReal>>()   // velocities_out
        .Ret<xffi::BufferR2<XffiReal>>()   // boundary_positions [B*N,3]
        .Ret<xffi::BufferR1<XffiReal>>()   // boundary_volumes [B*N]
        .Ret<xffi::BufferR2<XffiReal>>()   // boundary_velocities [B*N,3]
        .Ret<xffi::BufferR2<XffiReal>>()   // boundary_normals [B*N,3]
        .Ret<xffi::BufferR1<XffiReal>>()   // diagnostics
        .Attr<int64_t>("active_count"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    HagelslagDensityFactor, DensityFactorImpl,
    xffi::Ffi::Bind()
        .Arg<xffi::BufferR2<XffiReal>>()    // positions
        .Arg<xffi::BufferR1<XffiReal>>()    // volumes
        .Arg<xffi::BufferR1<xffi::PRED>>()  // active
        .Arg<xffi::BufferR2<XffiReal>>()    // boundary_positions
        .Arg<xffi::BufferR1<XffiReal>>()    // boundary_volumes
        .Arg<xffi::BufferR1<XffiReal>>()    // search_token
        .Ret<xffi::BufferR1<XffiReal>>()
        .Ret<xffi::BufferR1<XffiReal>>()
        .Ret<xffi::BufferR1<XffiReal>>()
        .Ret<xffi::BufferR1<XffiReal>>()
        .Ret<xffi::BufferR1<XffiReal>>()
        .Attr<int64_t>("cache_id")
        .Attr<double>("support_radius")
        .Attr<double>("density0")
        .Attr<int64_t>("active_count")
        .Attr<int64_t>("boundary_mode")
        .Attr<int64_t>("boundary_body_count"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    HagelslagDivergenceSolve, DivergenceSolveImpl,
    xffi::Ffi::Bind()
        .Arg<xffi::BufferR2<XffiReal>>()    // positions
        .Arg<xffi::BufferR2<XffiReal>>()    // velocities
        .Arg<xffi::BufferR1<XffiReal>>()    // volumes
        .Arg<xffi::BufferR1<xffi::PRED>>()  // active
        .Arg<xffi::BufferR2<XffiReal>>()    // boundary_positions
        .Arg<xffi::BufferR1<XffiReal>>()    // boundary_volumes
        .Arg<xffi::BufferR2<XffiReal>>()    // boundary_velocities
        .Arg<xffi::BufferR2<XffiReal>>()    // body_position
        .Arg<xffi::BufferR1<XffiReal>>()    // body_inv_mass
        .Arg<xffi::BufferR3<XffiReal>>()    // body_world_inertia_inverse
        .Arg<xffi::BufferR1<xffi::PRED>>()  // body_dynamic
        .Arg<xffi::BufferR1<XffiReal>>()    // factors
        .Arg<xffi::BufferR1<XffiReal>>()    // pressure_prev
        .Arg<xffi::BufferR1<XffiReal>>()    // neighbor_counts
        .Arg<xffi::BufferR0<XffiReal>>()    // dt
        .Ret<xffi::BufferR2<XffiReal>>()
        .Ret<xffi::BufferR1<XffiReal>>()
        .Ret<xffi::BufferR2<XffiReal>>()
        .Ret<xffi::BufferR2<XffiReal>>()
        .Ret<xffi::BufferR1<XffiReal>>()
        .Attr<int64_t>("cache_id")
        .Attr<double>("support_radius")
        .Attr<double>("density0")
        .Attr<int64_t>("active_count")
        .Attr<int64_t>("boundary_mode")
        .Attr<int64_t>("boundary_body_count")
        .Attr<int64_t>("max_iterations")
        .Attr<int64_t>("min_iterations")
        .Attr<double>("max_error_percent")
        .Attr<double>("jacobi_omega")
        .Attr<int64_t>("warmstart"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    HagelslagNonpressure, NonpressureImpl,
    xffi::Ffi::Bind()
        .Arg<xffi::BufferR2<XffiReal>>()    // positions
        .Arg<xffi::BufferR2<XffiReal>>()    // velocities
        .Arg<xffi::BufferR1<XffiReal>>()    // densities
        .Arg<xffi::BufferR1<XffiReal>>()    // volumes
        .Arg<xffi::BufferR1<xffi::PRED>>()  // active
        .Arg<xffi::BufferR2<XffiReal>>()    // boundary_positions
        .Arg<xffi::BufferR1<XffiReal>>()    // boundary_volumes
        .Arg<xffi::BufferR2<XffiReal>>()    // boundary_velocities
        .Arg<xffi::BufferR2<XffiReal>>()    // body_position
        .Arg<xffi::BufferR2<XffiReal>>()    // body_angular_velocity
        .Arg<xffi::BufferR1<XffiReal>>()    // body_inv_mass
        .Arg<xffi::BufferR3<XffiReal>>()    // body_world_inertia_inverse
        .Arg<xffi::BufferR1<xffi::PRED>>()  // body_dynamic
        .Ret<xffi::BufferR2<XffiReal>>()    // accelerations
        .Ret<xffi::BufferR2<XffiReal>>()    // body_force
        .Ret<xffi::BufferR2<XffiReal>>()    // body_torque
        .Ret<xffi::BufferR1<XffiReal>>()    // diagnostics
        .Attr<int64_t>("cache_id")
        .Attr<double>("support_radius")
        .Attr<double>("density0")
        .Attr<int64_t>("active_count")
        .Attr<int64_t>("boundary_mode")
        .Attr<int64_t>("boundary_body_count")
        .Attr<double>("viscosity")
        .Attr<double>("boundary_viscosity")
        .Attr<int64_t>("viscosity_method")
        .Attr<double>("gravity_x")
        .Attr<double>("gravity_y")
        .Attr<double>("gravity_z"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    HagelslagCflUpdate, CflImpl,
    xffi::Ffi::Bind()
        .Arg<xffi::BufferR2<XffiReal>>()
        .Arg<xffi::BufferR2<XffiReal>>()
        .Arg<xffi::BufferR1<xffi::PRED>>()
        .Arg<xffi::BufferR0<XffiReal>>()
        .Ret<xffi::BufferR0<XffiReal>>()
        .Ret<xffi::BufferR1<XffiReal>>()
        .Attr<int64_t>("active_count")
        .Attr<double>("particle_diameter")
        .Attr<double>("cfl_factor")
        .Attr<double>("dt_min")
        .Attr<double>("dt_max"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    HagelslagPressureSolve, PressureSolveImpl,
    xffi::Ffi::Bind()
        .Arg<xffi::BufferR2<XffiReal>>()    // positions
        .Arg<xffi::BufferR2<XffiReal>>()    // velocities
        .Arg<xffi::BufferR1<XffiReal>>()    // densities
        .Arg<xffi::BufferR1<XffiReal>>()    // volumes
        .Arg<xffi::BufferR1<xffi::PRED>>()  // active
        .Arg<xffi::BufferR2<XffiReal>>()    // boundary_positions
        .Arg<xffi::BufferR1<XffiReal>>()    // boundary_volumes
        .Arg<xffi::BufferR2<XffiReal>>()    // boundary_velocities
        .Arg<xffi::BufferR2<XffiReal>>()    // body_position
        .Arg<xffi::BufferR1<XffiReal>>()    // body_inv_mass
        .Arg<xffi::BufferR3<XffiReal>>()    // body_world_inertia_inverse
        .Arg<xffi::BufferR1<xffi::PRED>>()  // body_dynamic
        .Arg<xffi::BufferR1<XffiReal>>()    // factors
        .Arg<xffi::BufferR1<XffiReal>>()    // pressure_prev
        .Arg<xffi::BufferR0<XffiReal>>()    // dt
        .Ret<xffi::BufferR2<XffiReal>>()
        .Ret<xffi::BufferR1<XffiReal>>()
        .Ret<xffi::BufferR2<XffiReal>>()
        .Ret<xffi::BufferR2<XffiReal>>()
        .Ret<xffi::BufferR1<XffiReal>>()
        .Attr<int64_t>("cache_id")
        .Attr<double>("support_radius")
        .Attr<double>("density0")
        .Attr<int64_t>("active_count")
        .Attr<int64_t>("boundary_mode")
        .Attr<int64_t>("boundary_body_count")
        .Attr<int64_t>("max_iterations")
        .Attr<int64_t>("min_iterations")
        .Attr<double>("max_error_percent")
        .Attr<double>("jacobi_omega")
        .Attr<int64_t>("warmstart"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    HagelslagIntegrateEmitSort, IntegrateEmitSortImpl,
    xffi::Ffi::Bind()
        .Arg<xffi::BufferR2<XffiReal>>()
        .Arg<xffi::BufferR2<XffiReal>>()
        .Arg<xffi::BufferR1<XffiReal>>()
        .Arg<xffi::BufferR1<XffiReal>>()
        .Arg<xffi::BufferR1<XffiReal>>()
        .Arg<xffi::BufferR1<XffiReal>>()
        .Arg<xffi::BufferR1<XffiReal>>()
        .Arg<xffi::BufferR1<XffiReal>>()
        .Arg<xffi::BufferR1<xffi::PRED>>()
        .Arg<xffi::BufferR0<XffiReal>>()
        .Arg<xffi::BufferR0<xffi::S32>>()
        .Ret<xffi::BufferR2<XffiReal>>()
        .Ret<xffi::BufferR2<XffiReal>>()
        .Ret<xffi::BufferR1<XffiReal>>()
        .Ret<xffi::BufferR1<XffiReal>>()
        .Ret<xffi::BufferR1<XffiReal>>()
        .Ret<xffi::BufferR1<XffiReal>>()
        .Ret<xffi::BufferR1<XffiReal>>()
        .Ret<xffi::BufferR1<XffiReal>>()
        .Ret<xffi::BufferR1<xffi::PRED>>()
        .Ret<xffi::BufferR1<XffiReal>>()
        .Attr<int64_t>("cache_id")
        .Attr<double>("support_radius")
        .Attr<int64_t>("active_count")
        .Attr<int64_t>("sort_interval"));

template <typename T>
nb::capsule Capsule(T* fn) {
  static_assert(std::is_invocable_r_v<XLA_FFI_Error*, T, XLA_FFI_CallFrame*>);
  return nb::capsule(reinterpret_cast<void*>(fn));
}

}  // namespace

NB_MODULE(HAGELSLAG_FFI_MODULE_NAME, m) {
  m.def("hagelslag_search_update", []() { return Capsule(HagelslagSearchUpdate); });
  m.def("hagelslag_bender_boundary_update", []() { return Capsule(HagelslagBenderBoundaryUpdate); });
  m.def("hagelslag_bender_boundary_update_all", []() { return Capsule(HagelslagBenderBoundaryUpdateAll); });
  m.def("hagelslag_dfsph_density_factor", []() { return Capsule(HagelslagDensityFactor); });
  m.def("hagelslag_dfsph_divergence_solve", []() { return Capsule(HagelslagDivergenceSolve); });
  m.def("hagelslag_nonpressure_forces", []() { return Capsule(HagelslagNonpressure); });
  m.def("hagelslag_cfl_update", []() { return Capsule(HagelslagCflUpdate); });
  m.def("hagelslag_dfsph_pressure_solve", []() { return Capsule(HagelslagPressureSolve); });
  m.def("hagelslag_integrate_emit_sort", []() { return Capsule(HagelslagIntegrateEmitSort); });
}

}  // namespace hagelslag
