#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "hagelslag/solvers/sph/_neighborhood_data.h"
#include "hagelslag/solvers/sph/_types.h"

namespace hagelslag {

enum class BoundaryRepresentation : std::int32_t {
  ParticleSamples = 0,
  VolumeMap = 1,
};

struct WallFace;

struct FluidModelView {
  const Real *positions = nullptr;
  const Real *velocities = nullptr;
  const Real *densities = nullptr;
  const Real *volumes = nullptr;
  const bool *active = nullptr;
  // Volume-map boundary buffers are laid out per body:
  //   boundary_positions  : [boundary_body_count, boundary_count, 3]
  //   boundary_volumes    : [boundary_body_count, boundary_count]
  // Particle-sample boundaries use one flattened sample set with a separate
  // sample-to-body index.
  const Real *boundary_positions = nullptr;
  const Real *boundary_velocities = nullptr;
  // Adami et al. (2012) mirrored wall velocities, used by the viscous stencil
  // only so that no-slip is held exactly; see boundaries/_boundary_no_slip.h.
  // Null when the boundary model does not provide them, in which case a
  // viscous term falls back to boundary_velocities.
  const Real *boundary_noslip_velocities = nullptr;
  // Whether the boundary model enforces no-slip in the viscous stencil.
  // A particle-sample wall does it through boundary_noslip_velocities above;
  // a volume map has no fixed sample set to mirror onto, so its viscous
  // branch mirrors each contact against the fluid particle that generated it.
  bool boundary_no_slip = false;
  // Distance from each fluid particle to the boundary surface, for a
  // volume map. boundary_positions holds the contact point, which sits
  // deeper than the surface on purpose; the viscous samples need the
  // surface itself. Null for a particle-sample boundary.
  const Real *boundary_surface_distance = nullptr;
  const Real *boundary_volumes = nullptr;
  // Weight of the wall terms in the projection operators (pressure gradient,
  // velocity divergence and factor; never the density sum). 2 is the mirrored
  // ghost state p_b = p_i, v_b = 2 v_wall - v_i; 1 is Akinci/DFSPH.
  Real boundary_pressure_weight = Real{1};
  int64_t capacity = 0;
  int64_t active_count = 0;
  int64_t boundary_count = 0;
  int64_t boundary_body_count = 1;
  BoundaryRepresentation boundary_representation =
      BoundaryRepresentation::ParticleSamples;
  Real density0 = 1000.0f;
  Real support_radius = 0.0f;
  bool sim2d = false;
  KernelMethod kernel_method = KernelMethod::PrecomputedCubic;

  NeighborhoodData neighborhood;

  // Faces of particle i: wall_faces[wall_face_offsets[i] ... [i + 1]). Set only
  // for methods that use them (see TimeStepDFSPH::usesWallFaces).
  const std::int64_t *wall_face_offsets = nullptr;
  const WallFace *wall_faces = nullptr;
  // Whether computeNonPressureForces adds the hydrostatic part of the mirrored
  // wall pressure (Adami et al. 2012, Eq. 27).
  bool wall_hydrostatic_term = true;

  // Linearized RKPM gradient correction (see _gradient_correction.h), opt-in.
  // When enabled, gradient_correction_matrices holds one row-major 3x3 J_i
  // per particle [capacity, 9], refreshed every step alongside the kernel
  // gradients. Null/false when the correction is off, which every consumer
  // checks before touching the pointer.
  bool gradient_correction_enabled = false;
  const Real *gradient_correction_matrices = nullptr;

  // Fluid -> rigid reaction force accumulation for dynamic boundary bodies.
  // When body_force/body_torque are non-null, pressure acceleration adds the
  // reaction -m_i*a at the boundary contact point into per-thread, per-body
  // slots. body_position holds each body's centre of mass
  // [boundary_body_count, 3] for the torque arm.
  //
  // Each (body, thread) slot is padded out to force_slot_reals rather than
  // packed at 3, so that two threads never share a cache line. Packed at 3 a
  // float slot is 12 bytes, putting 5 threads on one 64-byte line, all doing
  // read-modify-write inside the boundary loop -- the line then ping-pongs
  // between cores on every contact.  Only the first 3 entries of a slot are
  // used.
  Real *body_force = nullptr;
  Real *body_torque = nullptr;
  const Real *body_position = nullptr;
  const Real *body_inv_mass = nullptr;
  const Real *body_world_inertia_inverse = nullptr;
  const bool *body_dynamic = nullptr;
  // Whether contact forces acted on the body in the last step.
  const bool *body_held = nullptr;
  const Real *body_angular_velocity = nullptr;
  const std::int32_t *boundary_body_indices = nullptr;
  int64_t force_thread_stride = 0;
  int64_t force_slot_reals = 3;

  // Element offset of the (body, thread) force/torque accumulator slot.
  inline int64_t bodyForceBase(int64_t body, int64_t thread) const {
    return (body * force_thread_stride + thread) * force_slot_reals;
  }

  // Offset (in elements) of body b's boundary volume for fluid particle i.
  inline int64_t boundaryVolumeIndex(int64_t body, int64_t particle) const {
    return body * boundary_count + particle;
  }
  // Offset (in elements) of body b's boundary position/velocity component 0
  // for fluid particle i (add 0/1/2 for x/y/z).
  inline int64_t boundaryVectorIndex(int64_t body, int64_t particle) const {
    return (body * boundary_count + particle) * 3;
  }
};

class FluidModel final {
public:
  FluidModel(const Real *positions, const Real *velocities, const Real *volumes,
             std::int64_t particle_count, Real rest_density)
      : positions_(positions, positions + 3 * particle_count),
        velocities_(velocities, velocities + 3 * particle_count),
        accelerations_(3 * particle_count, Real{0}),
        densities_(static_cast<std::size_t>(particle_count), rest_density),
        volumes_(volumes, volumes + particle_count),
        active_(std::make_unique<bool[]>(particle_count)),
        particle_count_(particle_count), active_particle_count_(particle_count),
        rest_density_(rest_density) {
    std::fill(active_.get(), active_.get() + particle_count_, true);
  }

  FluidModel(std::vector<Real> positions, std::vector<Real> velocities,
             std::vector<Real> volumes, Real rest_density)
      : positions_(std::move(positions)), velocities_(std::move(velocities)),
        accelerations_(3 * volumes.size(), Real{0}),
        densities_(volumes.size(), rest_density), volumes_(std::move(volumes)),
        active_(std::make_unique<bool[]>(volumes_.size())),
        particle_count_(static_cast<std::int64_t>(volumes_.size())),
        active_particle_count_(particle_count_), rest_density_(rest_density) {
    if (positions_.size() != 3 * volumes_.size() ||
        velocities_.size() != positions_.size()) {
      throw std::invalid_argument(
          "fluid position, velocity, and volume sizes must agree");
    }
    std::fill(active_.get(), active_.get() + particle_count_, true);
  }

  std::int64_t particleCount() const { return particle_count_; }
  std::int64_t activeParticleCount() const { return active_particle_count_; }
  void setActiveParticleCount(std::int64_t active_particle_count) {
    active_particle_count_ = active_particle_count;
    std::fill(active_.get(), active_.get() + active_particle_count_, true);
    std::fill(active_.get() + active_particle_count_,
              active_.get() + particle_count_, false);
  }
  Real restDensity() const { return rest_density_; }

  Real *positions() { return positions_.data(); }
  const Real *positions() const { return positions_.data(); }
  Real *velocities() { return velocities_.data(); }
  const Real *velocities() const { return velocities_.data(); }
  Real *accelerations() { return accelerations_.data(); }
  const Real *accelerations() const { return accelerations_.data(); }
  Real *densities() { return densities_.data(); }
  const Real *densities() const { return densities_.data(); }
  Real *volumes() { return volumes_.data(); }
  const Real *volumes() const { return volumes_.data(); }
  bool *active() { return active_.get(); }
  const bool *active() const { return active_.get(); }

private:
  std::vector<Real> positions_;
  std::vector<Real> velocities_;
  std::vector<Real> accelerations_;
  std::vector<Real> densities_;
  std::vector<Real> volumes_;
  std::unique_ptr<bool[]> active_;
  std::int64_t particle_count_;
  std::int64_t active_particle_count_;
  Real rest_density_;
};

} // namespace hagelslag
