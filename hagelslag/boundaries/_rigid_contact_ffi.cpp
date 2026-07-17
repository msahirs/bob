#include <algorithm>
#include <cstdint>
#include <type_traits>

#include <omp.h>

#include "nanobind/nanobind.h"

#include "hagelslag/boundaries/_rigid_contact_generator.h"
#include "hagelslag/search/_ffi_common.h"

namespace hagelslag {
namespace nb = nanobind;

#ifndef HAGELSLAG_RIGID_FFI_MODULE_NAME
#define HAGELSLAG_RIGID_FFI_MODULE_NAME _rigid_contact_ffi
#endif

namespace {

xffi::Error RigidContactSolveImpl(
    xffi::BufferR1<xffi::S32> geometry_kind,
    xffi::BufferR2<XffiReal> local_bounds_min,
    xffi::BufferR2<XffiReal> local_bounds_max,
    xffi::BufferR2<xffi::S32> closed_faces,
    xffi::BufferR2<XffiReal> contact_points,
    xffi::BufferR1<XffiReal> contact_weights,
    xffi::BufferR1<xffi::S32> contact_point_offsets,
    xffi::BufferR2<XffiReal> pair_contact_points,
    xffi::BufferR1<XffiReal> pair_contact_weights,
    xffi::BufferR1<xffi::S32> pair_contact_point_offsets,
    xffi::BufferR2<XffiReal> map_domain_min,
    xffi::BufferR2<XffiReal> map_domain_max,
    xffi::BufferR2<xffi::S32> map_resolution,
    xffi::BufferR2<XffiReal> map_cell_size,
    xffi::BufferR2<XffiReal> map_inv_cell_size,
    xffi::BufferR1<xffi::S32> map_cell_offsets,
    xffi::BufferR2<xffi::S32> map_cells,
    xffi::BufferR1<xffi::S32> signed_distance_node_offsets,
    xffi::BufferR1<XffiReal> signed_distance_nodes,
    xffi::BufferR2<XffiReal> positions,
    xffi::BufferR3<XffiReal> rotations,
    xffi::BufferR1<XffiReal> inverse_mass,
    xffi::BufferR3<XffiReal> world_inertia_inverse,
    xffi::BufferR2<XffiReal> velocities,
    xffi::BufferR2<XffiReal> angular_velocities,
    xffi::BufferR0<XffiReal> dt,
    xffi::ResultBufferR2<XffiReal> velocities_out,
    xffi::ResultBufferR2<XffiReal> angular_velocities_out,
    xffi::ResultBufferR1<XffiReal> diagnostics,
    double tolerance,
    int64_t max_iterations) {
  const int64_t body_count = positions.dimensions()[0];
  const int64_t diagnostic_count = diagnostics->dimensions()[0];
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < diagnostic_count; ++i) diagnostics->typed_data()[i] = Real{0};
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < 3 * body_count; ++i) {
    velocities_out->typed_data()[i] = velocities.typed_data()[i];
    angular_velocities_out->typed_data()[i] = angular_velocities.typed_data()[i];
  }
  const double start = omp_get_wtime();
  SolveNativeRigidContacts(
      geometry_kind.typed_data(), local_bounds_min.typed_data(),
      local_bounds_max.typed_data(), closed_faces.typed_data(),
      contact_points.typed_data(), contact_weights.typed_data(),
      contact_point_offsets.typed_data(), pair_contact_points.typed_data(),
      pair_contact_weights.typed_data(), pair_contact_point_offsets.typed_data(),
      map_domain_min.typed_data(),
      map_domain_max.typed_data(), map_resolution.typed_data(),
      map_cell_size.typed_data(), map_inv_cell_size.typed_data(),
      map_cell_offsets.typed_data(), map_cells.typed_data(),
      signed_distance_node_offsets.typed_data(), signed_distance_nodes.typed_data(),
      body_count, positions.typed_data(), rotations.typed_data(),
      inverse_mass.typed_data(), world_inertia_inverse.typed_data(), velocities_out->typed_data(),
      angular_velocities_out->typed_data(), dt.typed_data()[0], static_cast<Real>(tolerance),
      static_cast<int>(max_iterations), diagnostics->typed_data());
  diagnostics->typed_data()[29] = static_cast<Real>(omp_get_wtime() - start);
  diagnostics->typed_data()[31] = static_cast<Real>(omp_get_max_threads());
  return xffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    HagelslagRigidOnlyContactSolve, RigidContactSolveImpl,
    xffi::Ffi::Bind()
        .Arg<xffi::BufferR1<xffi::S32>>()
        .Arg<xffi::BufferR2<XffiReal>>()
        .Arg<xffi::BufferR2<XffiReal>>()
        .Arg<xffi::BufferR2<xffi::S32>>()
        .Arg<xffi::BufferR2<XffiReal>>()
        .Arg<xffi::BufferR1<XffiReal>>()
        .Arg<xffi::BufferR1<xffi::S32>>()
        .Arg<xffi::BufferR2<XffiReal>>()
        .Arg<xffi::BufferR1<XffiReal>>()
        .Arg<xffi::BufferR1<xffi::S32>>()
        .Arg<xffi::BufferR2<XffiReal>>()
        .Arg<xffi::BufferR2<XffiReal>>()
        .Arg<xffi::BufferR2<xffi::S32>>()
        .Arg<xffi::BufferR2<XffiReal>>()
        .Arg<xffi::BufferR2<XffiReal>>()
        .Arg<xffi::BufferR1<xffi::S32>>()
        .Arg<xffi::BufferR2<xffi::S32>>()
        .Arg<xffi::BufferR1<xffi::S32>>()
        .Arg<xffi::BufferR1<XffiReal>>()
        .Arg<xffi::BufferR2<XffiReal>>()
        .Arg<xffi::BufferR3<XffiReal>>()
        .Arg<xffi::BufferR1<XffiReal>>()
        .Arg<xffi::BufferR3<XffiReal>>()
        .Arg<xffi::BufferR2<XffiReal>>()
        .Arg<xffi::BufferR2<XffiReal>>()
        .Arg<xffi::BufferR0<XffiReal>>()
        .Ret<xffi::BufferR2<XffiReal>>()
        .Ret<xffi::BufferR2<XffiReal>>()
        .Ret<xffi::BufferR1<XffiReal>>()
        .Attr<double>("tolerance")
        .Attr<int64_t>("max_iterations"));

template <typename T>
nb::capsule Capsule(T* function) {
  static_assert(std::is_invocable_r_v<XLA_FFI_Error*, T, XLA_FFI_CallFrame*>);
  return nb::capsule(reinterpret_cast<void*>(function));
}

}  // namespace

NB_MODULE(HAGELSLAG_RIGID_FFI_MODULE_NAME, module) {
  module.def("hagelslag_rigid_only_contact_solve", []() {
    return Capsule(HagelslagRigidOnlyContactSolve);
  });
}

}  // namespace hagelslag
