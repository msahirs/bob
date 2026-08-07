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
  //   boundary_volumes    : [boundary_body_count, boundary_count]
  // For the static-particle (Akinci) path, boundary_body_count == 1 and these
  // degrade to the previous single-set layout.
  const Real* boundary_positions = nullptr;
  const Real* boundary_velocities = nullptr;
  const Real* boundary_volumes = nullptr;
  int64_t capacity = 0;
  int64_t active_count = 0;
  int64_t boundary_count = 0;
  int64_t boundary_body_count = 1;
  int64_t boundary_mode = 0;
  Real density0 = 1000.0f;
  Real support_radius = 0.0f;
  bool sim2d = false;

  // V_j*gradW generated from the scalar g(q) table once per step. Offsets and
  // flat ids form contiguous rows for the hot solver sweeps.
  const Real* v_gradW = nullptr;
  const int64_t* v_gradW_offsets = nullptr;
  const unsigned int* neighbor_ids = nullptr;

  // Fluid -> rigid reaction force accumulation (dynamic Bender bodies only).
  // When body_force/body_torque are non-null, ComputePressureAccel adds the
  // reaction -m_i*a at the boundary contact point into per-thread, per-body
  // slots. body_position holds each body's centre of mass
  // [boundary_body_count, 3] for the torque arm.
  //
  // Each (body, thread) slot is padded out to force_slot_reals rather than
  // packed at 3, so that two threads never share a cache line. Packed at 3 a
  // float slot is 12 bytes, putting 5 threads on one 64-byte line, all doing
  // read-modify-write inside the boundary loop -- the line then ping-pongs
  // between cores on every contact.  Only the first 3 entries of a slot are used.
  Real* body_force = nullptr;
  Real* body_torque = nullptr;
  const Real* body_position = nullptr;
  const Real* body_inv_mass = nullptr;
  const Real* body_world_inertia_inverse = nullptr;
  const bool* body_dynamic = nullptr;
  const Real* body_angular_velocity = nullptr;
  int64_t force_thread_stride = 0;
  int64_t force_slot_reals = 3;

  // Element offset of the (body, thread) force/torque accumulator slot.
  inline int64_t BodyForceBase(int64_t body, int64_t thread) const {
    return (body * force_thread_stride + thread) * force_slot_reals;
  }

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
