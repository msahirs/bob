#include "hagelslag/boundaries/_rigid_boundary_model.h"

#include <algorithm>
#include <array>

#include <omp.h>

#include "hagelslag/boundaries/_rigid_body.h"
#include "hagelslag/boundaries/_rigid_contact_generator.h"

namespace hagelslag {
namespace {

// Below this many bodies the loops over them cost less than starting threads.
constexpr std::int64_t kParallelBodyCount = 64;

template <typename Source, typename Value>
void append(std::vector<Value> &destination, const Source &source) {
  destination.insert(destination.end(), source.begin(), source.end());
}

} // namespace

RigidBoundaryModel::RigidBoundaryModel(
    const std::vector<RigidBoundaryBody> &bodies, bool simulation_2d)
    : body_count_(static_cast<std::int64_t>(bodies.size())),
      simulation_2d_(simulation_2d),
      body_dynamic_(std::make_unique<bool[]>(bodies.size())),
      body_animated_(std::make_unique<bool[]>(bodies.size())),
      body_travels_(std::make_unique<bool[]>(bodies.size())),
      body_held_(std::make_unique<bool[]>(bodies.size())),
      body_world_inverse_inertia_(9 * bodies.size()),
      force_thread_count_(std::max(1, omp_get_max_threads())),
      // One cache line per thread and body, so threads do not share lines.
      force_slot_size_(std::max<std::int64_t>(
          3, (64 + static_cast<std::int64_t>(sizeof(Real)) - 1) /
                 static_cast<std::int64_t>(sizeof(Real)))) {
  for (std::size_t body = 0; body < bodies.size(); ++body) {
    const RigidBoundaryBody &source = bodies[body];
    append(body_positions_, source.position);
    append(body_rotations_, source.rotation);
    append(body_velocities_, source.velocity);
    append(body_angular_velocities_, source.angular_velocity);
    if (simulation_2d_) {
      constrainRigidStateToPlane(body_rotations_.data() + 9 * body,
                                 body_velocities_.data() + 3 * body,
                                 body_angular_velocities_.data() + 3 * body);
    }
    body_dynamic_[body] = source.dynamic;
    body_animated_[body] = source.animated;
    body_travels_[body] = source.animated && source.travels;
    has_travelling_body_ = has_travelling_body_ || body_travels_[body];
    has_dynamic_body_ = has_dynamic_body_ || source.dynamic;
    body_inverse_masses_.push_back(source.dynamic ? source.inverse_mass
                                                  : Real{0});
    append(body_local_inverse_inertia_, source.local_inverse_inertia);
    body_maximum_distances_.push_back(source.maximum_distance);

    const BenderBoundaryMap &map = source.bender_boundary_map;
    append(box_min_, map.box_min);
    append(box_max_, map.box_max);
    append(domain_min_, map.domain_min);
    append(domain_max_, map.domain_max);
    append(resolution_, map.resolution);
    append(cell_size_, map.cell_size);
    append(inverse_cell_size_, map.inverse_cell_size);
    append(cells_, map.cells);
    append(signed_distance_, map.signed_distance);
    cell_offsets_.push_back(cell_offsets_.back() +
                            static_cast<std::int32_t>(map.cells.size() / 32));
    node_offsets_.push_back(
        node_offsets_.back() +
        static_cast<std::int32_t>(map.signed_distance.size()));
    append(closed_faces_, map.closed_faces);
    contact_geometry_kinds_.push_back(map.contact_geometry_kind);
    append(contact_local_points_, map.contact_local_points);
    append(contact_weights_, map.contact_weights);
    contact_point_offsets_.push_back(
        contact_point_offsets_.back() +
        static_cast<std::int32_t>(map.contact_local_points.size() / 3));
    append(pair_contact_local_points_, map.pair_contact_local_points);
    append(pair_contact_weights_, map.pair_contact_weights);
    pair_contact_point_offsets_.push_back(
        pair_contact_point_offsets_.back() +
        static_cast<std::int32_t>(map.pair_contact_local_points.size() / 3));
  }
  if (has_dynamic_body_) {
    allocateReactionBuffers();
    accumulated_forces_.assign(3 * bodies.size(), Real{0});
    accumulated_torques_.assign(3 * bodies.size(), Real{0});
  }
  updateWorldInverseInertia();
}

void RigidBoundaryModel::addBodiesToFluidModelView(FluidModelView &view) {
  view.boundary_body_count = body_count_;
  view.body_position = body_positions_.data();
  view.body_inv_mass = body_inverse_masses_.data();
  view.body_world_inertia_inverse = body_world_inverse_inertia_.data();
  view.body_dynamic = body_dynamic_.get();
  view.body_held = body_held_.get();
  view.body_angular_velocity = body_angular_velocities_.data();
  view.body_force = has_dynamic_body_ ? reaction_forces_.data() : nullptr;
  view.body_torque = has_dynamic_body_ ? reaction_torques_.data() : nullptr;
  view.force_thread_stride = force_thread_count_;
  view.force_slot_reals = force_slot_size_;
}

void RigidBoundaryModel::addBodiesToReplayView(BoundaryReplayView &view) const {
  view.body_count = body_count_;
  view.body_positions = body_positions_.data();
  view.body_rotations = body_rotations_.data();
  view.body_velocities = body_velocities_.data();
  view.body_angular_velocities = body_angular_velocities_.data();
}

void RigidBoundaryModel::allocateReactionBuffers() {
  const std::size_t size = static_cast<std::size_t>(body_count_) *
                           force_thread_count_ * force_slot_size_;
  reaction_forces_.assign(size, Real{0});
  reaction_torques_.assign(size, Real{0});
}

void RigidBoundaryModel::clearReactionForces() {
  std::fill(reaction_forces_.begin(), reaction_forces_.end(), Real{0});
  std::fill(reaction_torques_.begin(), reaction_torques_.end(), Real{0});
}

void RigidBoundaryModel::beginFluidStep() {
  const std::int64_t required_threads = std::max(1, omp_get_max_threads());
  if (has_dynamic_body_ && required_threads != force_thread_count_) {
    force_thread_count_ = required_threads;
    allocateReactionBuffers();
  }
  clearReactionForces();
  std::fill(accumulated_forces_.begin(), accumulated_forces_.end(), Real{0});
  std::fill(accumulated_torques_.begin(), accumulated_torques_.end(), Real{0});
}

void RigidBoundaryModel::addBodyVelocities(const Real *change,
                                                Real factor) {
  for (std::int64_t body = 0; body < body_count_; ++body)
    for (int c = 0; c < 3; ++c) {
      body_velocities_[3 * body + c] += factor * change[6 * body + c];
      body_angular_velocities_[3 * body + c] +=
          factor * change[6 * body + 3 + c];
    }
}

void RigidBoundaryModel::accumulateFluidReaction() {
  if (!has_dynamic_body_)
    return;
  for (std::int64_t body = 0; body < body_count_; ++body) {
    for (std::int64_t thread = 0; thread < force_thread_count_; ++thread) {
      const std::int64_t offset =
          (body * force_thread_count_ + thread) * force_slot_size_;
      for (int component = 0; component < 3; ++component) {
        accumulated_forces_[3 * body + component] +=
            reaction_forces_[offset + component];
        accumulated_torques_[3 * body + component] +=
            reaction_torques_[offset + component];
      }
    }
  }
  clearReactionForces();
}

void RigidBoundaryModel::applyAccumulatedReactionForces(
    Real time_step_size, const Real *gravity) {
  if (!has_dynamic_body_)
    return;
#pragma omp parallel for schedule(static) if (body_count_ >= kParallelBodyCount)
  for (std::int64_t body = 0; body < body_count_; ++body) {
    if (!body_dynamic_[body])
      continue;
    const Real *force = accumulated_forces_.data() + 3 * body;
    const Real *torque = accumulated_torques_.data() + 3 * body;
    const Real inverse_mass = body_inverse_masses_[body];
    const int translation_components = simulation_2d_ ? 2 : 3;
    for (int component = 0; component < translation_components; ++component) {
      body_velocities_[3 * body + component] +=
          time_step_size *
          (inverse_mass * force[component] +
           (gravity == nullptr ? Real{0} : gravity[component]));
    }
    const Real *inverse_inertia = body_world_inverse_inertia_.data() + 9 * body;
    const int first_angular_component = simulation_2d_ ? 2 : 0;
    for (int row = first_angular_component; row < 3; ++row) {
      const std::ptrdiff_t matrix_row = 3 * static_cast<std::ptrdiff_t>(row);
      body_angular_velocities_[3 * body + row] +=
          time_step_size * (inverse_inertia[matrix_row] * torque[0] +
                            inverse_inertia[matrix_row + 1] * torque[1] +
                            inverse_inertia[matrix_row + 2] * torque[2]);
    }
  }
}

void RigidBoundaryModel::updateWorldInverseInertia() {
#pragma omp parallel for schedule(static) if (body_count_ >= kParallelBodyCount)
  for (std::int64_t body = 0; body < body_count_; ++body) {
    computeWorldInverseInertia(body_rotations_.data() + 9 * body,
                               body_local_inverse_inertia_.data() + 9 * body,
                               body_world_inverse_inertia_.data() + 9 * body);
    if (simulation_2d_) {
      Real *inverse = body_world_inverse_inertia_.data() + 9 * body;
      const Real inverse_about_z = inverse[8];
      std::fill_n(inverse, 9, Real{0});
      inverse[8] = inverse_about_z;
    }
  }
}

void RigidBoundaryModel::integrateRigidBodies(
    Real time_step_size, const Real *gravity, Real contact_tolerance,
    int maximum_contact_iterations, Real *diagnostics) {
  if (!has_dynamic_body_ && !has_travelling_body_)
    return;
  applyAccumulatedReactionForces(time_step_size, gravity);
  updateWorldInverseInertia();
  if (has_dynamic_body_) {
    const std::vector<Real> velocities = body_velocities_;
    const std::vector<Real> angular_velocities = body_angular_velocities_;
    solveNativeRigidContacts(
      contact_geometry_kinds_.data(), box_min_.data(), box_max_.data(),
      closed_faces_.data(), contact_local_points_.data(),
      contact_weights_.data(), contact_point_offsets_.data(),
      pair_contact_local_points_.data(), pair_contact_weights_.data(),
      pair_contact_point_offsets_.data(), domain_min_.data(),
      domain_max_.data(), resolution_.data(), cell_size_.data(),
      inverse_cell_size_.data(), cell_offsets_.data(), cells_.data(),
      node_offsets_.data(), signed_distance_.data(), body_count_,
      body_positions_.data(), body_rotations_.data(),
      body_inverse_masses_.data(), body_world_inverse_inertia_.data(),
      body_velocities_.data(), body_angular_velocities_.data(), time_step_size,
      contact_tolerance, maximum_contact_iterations, diagnostics);
    for (std::int64_t body = 0; body < body_count_; ++body)
      body_held_[body] =
          !std::equal(velocities.begin() + 3 * body,
                      velocities.begin() + 3 * body + 3,
                      body_velocities_.begin() + 3 * body) ||
          !std::equal(angular_velocities.begin() + 3 * body,
                      angular_velocities.begin() + 3 * body + 3,
                      body_angular_velocities_.begin() + 3 * body);
  }

  if (simulation_2d_) {
    for (std::int64_t body = 0; body < body_count_; ++body) {
      if (!body_dynamic_[body])
        continue;
      constrainRigidStateToPlane(body_rotations_.data() + 9 * body,
                                 body_velocities_.data() + 3 * body,
                                 body_angular_velocities_.data() + 3 * body);
    }
  }

#pragma omp parallel for schedule(static) if (body_count_ >= kParallelBodyCount)
  for (std::int64_t body = 0; body < body_count_; ++body) {
    if (!body_dynamic_[body] && !body_travels_[body])
      continue;
    Real next_position[3];
    Real next_rotation[9];
    predictRigidPose(body_positions_.data() + 3 * body,
                     body_rotations_.data() + 9 * body,
                     body_velocities_.data() + 3 * body,
                     body_angular_velocities_.data() + 3 * body, time_step_size,
                     next_position, next_rotation);
    std::copy(next_position, next_position + 3,
              body_positions_.begin() + static_cast<std::ptrdiff_t>(3 * body));
    std::copy(next_rotation, next_rotation + 9,
              body_rotations_.begin() + static_cast<std::ptrdiff_t>(9 * body));
  }
  updateWorldInverseInertia();
}

} // namespace hagelslag
