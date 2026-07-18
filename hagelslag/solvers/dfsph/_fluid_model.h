#pragma once

#include <cstdint>

namespace hagelslag {

struct FluidModelView {
  const Real* positions = nullptr;
  const Real* velocities = nullptr;
  const Real* densities = nullptr;
  const Real* volumes = nullptr;
  const bool* active = nullptr;
  // Aligned (Bender2019) boundary buffers are laid out per body:
  //   boundary_positions  : [boundary_body_count, boundary_count, 3]
  //   boundary_velocities : [boundary_body_count, boundary_count, 3]
  //   boundary_volumes    : [boundary_body_count, boundary_count]
  // For the static-particle (Akinci) path, boundary_body_count == 1 and these
  // degrade to the previous single-set layout.
  const Real* boundary_positions = nullptr;
  const Real* boundary_velocities = nullptr;
  const Real* boundary_volumes = nullptr;
  // World-space outward unit normal per mapped boundary point, with the same
  // [boundary_body_count, boundary_count, 3] layout as boundary_positions.
  const Real* boundary_normals = nullptr;
  int64_t capacity = 0;
  int64_t active_count = 0;
  int64_t boundary_count = 0;
  int64_t boundary_body_count = 1;
  int64_t boundary_mode = 0;
  Real density0 = 1000.0f;
  Real support_radius = 0.0f;

  // Per-step precomputed V_j * gradW_ij for fluid-fluid neighbor pairs, laid out
  // CSR-style aligned to PointSet::neighbor_list(0, i). When v_gradW is non-null
  // the divergence/pressure kernels read it instead of recomputing the kernel
  // gradient (computed once in the density pass, reused across solves). See
  // _compact_ffi.h PrecomputedVGradW.
  const Real* v_gradW = nullptr;          // 3 * total_pairs
  const int64_t* pair_offsets = nullptr;  // active_count + 1
  // Flat neighbor ids aligned with the v_gradW rows: particle i's fluid
  // neighbors are neighbor_ids[pair_offsets[i] .. pair_offsets[i+1]). Reading
  // this stream avoids the per-particle vector indirection of
  // PointSet::neighbor_list in every downstream gather.
  const unsigned int* neighbor_ids = nullptr;  // total_pairs

  // Fluid -> rigid reaction force accumulation (dynamic Bender bodies only).
  // When body_force/body_torque are non-null, ComputePressureAccel adds the
  // reaction -m_i*a at the boundary contact point into per-thread, per-body
  // slots: index = (body * thread_stride + tid) * 3. body_position holds each
  // body's centre of mass [boundary_body_count, 3] for the torque arm.
  Real* body_force = nullptr;
  Real* body_torque = nullptr;
  const Real* body_position = nullptr;
  const Real* body_inv_mass = nullptr;
  const Real* body_world_inertia_inverse = nullptr;
  const bool* body_dynamic = nullptr;
  const Real* body_angular_velocity = nullptr;
  int64_t force_thread_stride = 0;

  // Offset (in elements) of body b's boundary volume for fluid particle i.
  inline int64_t BoundaryVolumeIndex(int64_t b, int64_t i) const {
    return b * boundary_count + i;
  }
  // Offset (in elements) of body b's boundary position/velocity component 0
  // for fluid particle i (add 0/1/2 for x/y/z).
  inline int64_t BoundaryVec3Index(int64_t b, int64_t i) const {
    return (b * boundary_count + i) * 3;
  }
};

}  // namespace hagelslag
