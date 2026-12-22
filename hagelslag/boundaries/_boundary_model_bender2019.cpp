#include "hagelslag/boundaries/_boundary_model_bender2019.h"
#include "hagelslag/boundaries/_box_wall_integral.h"

#include <algorithm>

#include <omp.h>

#include "hagelslag/boundaries/_rigid_body.h"
#include "hagelslag/boundaries/_rigid_contact_generator.h"
#include "hagelslag/solvers/sph/_parallel.h"

namespace hagelslag {

BoundaryReplayView BoundaryModelBender2019::replayView() const {
  const BenderBoundaryBatchView batch = boundaryBatchView();
  BoundaryReplayView view;
  view.representation = BoundaryRepresentation::VolumeMap;
  view.body_count = batch.body_count;
  view.body_positions = batch.rigid_position;
  view.body_rotations = batch.rigid_rotation;
  view.body_velocities = batch.rigid_velocity;
  view.body_angular_velocities = batch.rigid_angular_velocity;
  view.box_min = batch.box_min;
  view.box_max = batch.box_max;
  view.map_domain_min = batch.map_domain_min;
  view.map_domain_max = batch.map_domain_max;
  view.map_resolution = batch.map_resolution;
  view.map_cell_size = batch.map_cell_size;
  view.map_inverse_cell_size = batch.map_inv_cell_size;
  view.map_cell_offsets = batch.map_cell_offsets;
  view.map_cells = batch.map_cells;
  view.map_node_offsets = batch.node_offsets;
  view.signed_distance_nodes = batch.signed_distance_nodes;
  view.volume_nodes = batch.volume_nodes;
  view.map_support_radius = batch.support_radius;
  view.map_particle_radius = batch.particle_radius;
  view.map_thickness = batch.map_thickness;
  view.map_solid_inside = batch.solid_inside;
  view.map_closed_faces = batch.closed_faces;
  view.map_contact_geometry_kinds = batch.contact_geometry_kinds;
  return view;
}
namespace {

template <typename Value, std::size_t Size>
void appendArray(std::vector<Value> &destination,
                 const std::array<Value, Size> &source) {
  destination.insert(destination.end(), source.begin(), source.end());
}

} // namespace

BoundaryModelBender2019::BoundaryModelBender2019(
    std::vector<RigidBoundaryBody> bodies, std::int64_t fluid_particle_count,
    bool simulation_2d)
    : body_count_(static_cast<std::int64_t>(bodies.size())),
      fluid_particle_count_(fluid_particle_count),
      simulation_2d_(simulation_2d),
      body_positions_(3 * bodies.size(), Real{0}),
      body_rotations_(9 * bodies.size(), Real{0}),
      body_velocities_(3 * bodies.size(), Real{0}),
      body_angular_velocities_(3 * bodies.size(), Real{0}),
      body_dynamic_(std::make_unique<bool[]>(bodies.size())),
      body_animated_(std::make_unique<bool[]>(bodies.size())),
      body_travels_(std::make_unique<bool[]>(bodies.size())),
      body_held_(std::make_unique<bool[]>(bodies.size())),
      body_inverse_masses_(bodies.size(), Real{0}),
      body_local_inverse_inertia_(9 * bodies.size(), Real{0}),
      body_world_inverse_inertia_(9 * bodies.size(), Real{0}),
      body_maximum_distances_(bodies.size(), Real{0}),
      force_thread_count_(std::max(1, omp_get_max_threads())),
      force_slot_size_(std::max<std::int64_t>(
          3, (64 + static_cast<std::int64_t>(sizeof(Real)) - 1) /
                 static_cast<std::int64_t>(sizeof(Real)))),
      cell_offsets_(1, 0), node_offsets_(1, 0), contact_point_offsets_(1, 0),
      pair_contact_point_offsets_(1, 0),
      boundary_positions_(3 * bodies.size() * fluid_particle_count, Real{0}),
      boundary_volumes_(bodies.size() * fluid_particle_count, Real{0}),
      boundary_velocities_(3 * bodies.size() * fluid_particle_count, Real{0}),
      boundary_surface_distances_(bodies.size() * fluid_particle_count,
                                  Real{0}),
      updated_fluid_positions_(3 * fluid_particle_count, Real{0}),
      updated_fluid_velocities_(3 * fluid_particle_count, Real{0}) {
  buildBoxWallTables();
  for (std::size_t body = 0; body < bodies.size(); ++body) {
    RigidBoundaryBody &descriptor = bodies[body];
    std::copy(descriptor.position.begin(), descriptor.position.end(),
              body_positions_.begin() + static_cast<std::ptrdiff_t>(3 * body));
    std::copy(descriptor.rotation.begin(), descriptor.rotation.end(),
              body_rotations_.begin() + static_cast<std::ptrdiff_t>(9 * body));
    std::copy(descriptor.velocity.begin(), descriptor.velocity.end(),
              body_velocities_.begin() + static_cast<std::ptrdiff_t>(3 * body));
    std::copy(descriptor.angular_velocity.begin(),
              descriptor.angular_velocity.end(),
              body_angular_velocities_.begin() +
                  static_cast<std::ptrdiff_t>(3 * body));
    if (simulation_2d_) {
      constrainRigidStateToPlane(body_rotations_.data() + 9 * body,
                                 body_velocities_.data() + 3 * body,
                                 body_angular_velocities_.data() + 3 * body);
    }
    body_dynamic_[body] = descriptor.dynamic;
    body_animated_[body] = descriptor.animated;
    body_travels_[body] = descriptor.animated && descriptor.travels;
    has_travelling_body_ = has_travelling_body_ || body_travels_[body];
    has_dynamic_body_ = has_dynamic_body_ || descriptor.dynamic;
    body_inverse_masses_[body] =
        descriptor.dynamic ? descriptor.inverse_mass : Real{0};
    std::copy(descriptor.local_inverse_inertia.begin(),
              descriptor.local_inverse_inertia.end(),
              body_local_inverse_inertia_.begin() +
                  static_cast<std::ptrdiff_t>(9 * body));
    body_maximum_distances_[body] = descriptor.maximum_distance;

    BenderBoundaryMap &map = descriptor.bender_boundary_map;
    appendArray(box_min_, map.box_min);
    appendArray(box_max_, map.box_max);
    appendArray(domain_min_, map.domain_min);
    appendArray(domain_max_, map.domain_max);
    appendArray(resolution_, map.resolution);
    appendArray(cell_size_, map.cell_size);
    appendArray(inverse_cell_size_, map.inverse_cell_size);
    cells_.insert(cells_.end(), map.cells.begin(), map.cells.end());
    signed_distance_.insert(signed_distance_.end(), map.signed_distance.begin(),
                            map.signed_distance.end());
    boundary_volume_map_.insert(boundary_volume_map_.end(),
                                map.boundary_volume.begin(),
                                map.boundary_volume.end());
    cell_offsets_.push_back(cell_offsets_.back() +
                            static_cast<std::int32_t>(map.cells.size() / 32));
    node_offsets_.push_back(
        node_offsets_.back() +
        static_cast<std::int32_t>(map.signed_distance.size()));
    support_radii_.push_back(map.support_radius);
    particle_radii_.push_back(map.particle_radius);
    thicknesses_.push_back(map.thickness);
    solid_inside_.push_back(map.solid_inside ? 1 : 0);
    appendArray(closed_faces_, map.closed_faces);
    contact_geometry_kinds_.push_back(map.contact_geometry_kind);
    contact_local_points_.insert(contact_local_points_.end(),
                                 map.contact_local_points.begin(),
                                 map.contact_local_points.end());
    contact_weights_.insert(contact_weights_.end(), map.contact_weights.begin(),
                            map.contact_weights.end());
    contact_point_offsets_.push_back(
        contact_point_offsets_.back() +
        static_cast<std::int32_t>(map.contact_local_points.size() / 3));
    pair_contact_local_points_.insert(pair_contact_local_points_.end(),
                                      map.pair_contact_local_points.begin(),
                                      map.pair_contact_local_points.end());
    pair_contact_weights_.insert(pair_contact_weights_.end(),
                                 map.pair_contact_weights.begin(),
                                 map.pair_contact_weights.end());
    pair_contact_point_offsets_.push_back(
        pair_contact_point_offsets_.back() +
        static_cast<std::int32_t>(map.pair_contact_local_points.size() / 3));
  }
  if (has_dynamic_body_) {
    const std::size_t reaction_buffer_size =
        bodies.size() * static_cast<std::size_t>(force_thread_count_) *
        static_cast<std::size_t>(force_slot_size_);
    reaction_forces_.assign(reaction_buffer_size, Real{0});
    reaction_torques_.assign(reaction_buffer_size, Real{0});
    accumulated_forces_.assign(3 * bodies.size(), Real{0});
    accumulated_torques_.assign(3 * bodies.size(), Real{0});
  }
  updateWorldInverseInertia();
}

BenderBoundaryBatchView BoundaryModelBender2019::boundaryBatchView() const {
  return {body_count_,
          body_positions_.data(),
          body_rotations_.data(),
          body_velocities_.data(),
          body_angular_velocities_.data(),
          box_min_.data(),
          box_max_.data(),
          domain_min_.data(),
          domain_max_.data(),
          resolution_.data(),
          cell_size_.data(),
          inverse_cell_size_.data(),
          cell_offsets_.data(),
          cells_.data(),
          node_offsets_.data(),
          signed_distance_.data(),
          boundary_volume_map_.data(),
          support_radii_.data(),
          particle_radii_.data(),
          thicknesses_.data(),
          solid_inside_.data(),
          closed_faces_.data(),
          contact_geometry_kinds_.data(),
          simulation_2d_};
}

void BoundaryModelBender2019::update(FluidModel &fluid_model,
                                     Real *diagnostics) {
  computeBenderBoundaryStateBatched(
      fluid_model.positions(), fluid_model.velocities(), fluid_model.active(),
      fluid_particle_count_, fluid_model.activeParticleCount(),
      boundaryBatchView(), updated_fluid_positions_.data(),
      updated_fluid_velocities_.data(), boundary_positions_.data(),
      boundary_volumes_.data(), boundary_velocities_.data(),
      boundary_surface_distances_.data(), diagnostics);
  copyVectorField(updated_fluid_positions_.data(), fluid_model.positions(),
                  fluid_particle_count_);
  copyVectorField(updated_fluid_velocities_.data(), fluid_model.velocities(),
                  fluid_particle_count_);
}

void BoundaryModelBender2019::addToFluidModelView(FluidModelView &view) {
  view.boundary_positions = boundary_positions_.data();
  view.boundary_velocities = boundary_velocities_.data();
  view.boundary_surface_distance = boundary_surface_distances_.data();
  // A volume map has no persistent sample set, so its no-slip wall is
  // built per contact in the viscous term: the four tangential surface
  // points of Bender et al. 2020 Sec. 4.4, each carrying the Adami et al.
  // (2012) mirrored velocity rather than Eq. 17's raw body velocity.
  view.boundary_no_slip = true;
  // Exactly integrated walls carry the mirrored fluid state: p_wall = p_i and
  // v_wall = 2 v_body - v_i, which doubles the wall term of the pressure force
  // and of the divergence. With a single count a uniform pressure pushes fluid
  // into the wall and a submerged body feels half its buoyancy. Sampled shapes
  // keep their single-count contact heuristic.
  view.boundary_pressure_weight =
      std::none_of(contact_geometry_kinds_.begin(),
                   contact_geometry_kinds_.end(),
                   [](std::int32_t kind) { return kind == 1; })
          ? Real{2}
          : Real{1};
  view.boundary_volumes = boundary_volumes_.data();
  view.boundary_count = fluid_particle_count_;
  view.boundary_body_count = body_count_;
  view.boundary_representation = BoundaryRepresentation::VolumeMap;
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

void BoundaryModelBender2019::limitWallApproach(const FluidModelView &fluid,
                                                Real time_step_size,
                                                Real *velocities) {
  hagelslag::limitWallApproach(boundaryBatchView(), fluid, time_step_size,
                               velocities, true);
}

int BoundaryModelBender2019::wallFaces(std::int64_t body, const Real *x,
                                       const Real *gradient,
                                       WallFace *faces) const {
  return containerWallFaces(boundaryBatchView(), body, x, gradient, faces);
}

void BoundaryModelBender2019::clearReactionForces() {
  if (!has_dynamic_body_)
    return;
  std::fill(reaction_forces_.begin(), reaction_forces_.end(), Real{0});
  std::fill(reaction_torques_.begin(), reaction_torques_.end(), Real{0});
}

void BoundaryModelBender2019::beginFluidStep() {
  const std::int64_t required_threads = std::max(1, omp_get_max_threads());
  if (has_dynamic_body_ && required_threads != force_thread_count_) {
    force_thread_count_ = required_threads;
    const std::size_t size = static_cast<std::size_t>(body_count_) *
                             force_thread_count_ * force_slot_size_;
    reaction_forces_.assign(size, Real{0});
    reaction_torques_.assign(size, Real{0});
  }
  clearReactionForces();
  std::fill(accumulated_forces_.begin(), accumulated_forces_.end(), Real{0});
  std::fill(accumulated_torques_.begin(), accumulated_torques_.end(), Real{0});
}

void BoundaryModelBender2019::addBodyVelocities(const Real *change,
                                                Real factor) {
  for (std::int64_t body = 0; body < body_count_; ++body)
    for (int c = 0; c < 3; ++c) {
      body_velocities_[3 * body + c] += factor * change[6 * body + c];
      body_angular_velocities_[3 * body + c] +=
          factor * change[6 * body + 3 + c];
    }
}

void BoundaryModelBender2019::accumulateFluidReaction() {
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

void BoundaryModelBender2019::applyAccumulatedReactionForces(
    Real time_step_size, const Real *gravity) {
  if (!has_dynamic_body_)
    return;
#pragma omp parallel for schedule(static) if (body_count_ >= 64)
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

Real BoundaryModelBender2019::maximumPointVelocitySquared() const {
  Real maximum = Real{0};
  for (std::int64_t body = 0; body < body_count_; ++body) {
    // SPlisHSPlasH Simulation::updateTimeStepSizeCFL scans every body that
    // isDynamic() OR isAnimated(). Filtering on `dynamic` alone drops a
    // prescribed-velocity wall, so a moving lid never bounds the step and dt
    // stays pinned at cflMaxTimeStepSize while the wall outruns the search.
    if (!body_dynamic_[body] && !body_animated_[body])
      continue;
    const Real radius = body_maximum_distances_[body];
    const Real vx = body_velocities_[3 * body];
    const Real vy = body_velocities_[3 * body + 1] +
                    body_angular_velocities_[3 * body + 2] * radius;
    const Real vz = body_velocities_[3 * body + 2] -
                    body_angular_velocities_[3 * body + 1] * radius;
    maximum = std::max(maximum, vx * vx + vy * vy + vz * vz);
  }
  return maximum;
}

void BoundaryModelBender2019::updateWorldInverseInertia() {
#pragma omp parallel for schedule(static) if (body_count_ >= 64)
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

void BoundaryModelBender2019::integrateRigidBodies(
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

#pragma omp parallel for schedule(static) if (body_count_ >= 64)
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
