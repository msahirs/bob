#include "hagelslag/boundaries/_boundary_model_akinci2012.h"
#include "hagelslag/boundaries/_bender_boundary.h"

#include <algorithm>
#include <array>
#include <cmath>

#include <omp.h>

#include "CompactNSearch.h"
#include "hagelslag/boundaries/_rigid_body.h"
#include "hagelslag/boundaries/_rigid_contact_generator.h"
#include "hagelslag/solvers/sph/_kernels.h"

namespace hagelslag {

BoundaryReplayView BoundaryModelAkinci2012::replayView() const {
  BoundaryReplayView view;
  view.representation = BoundaryRepresentation::ParticleSamples;
  view.body_count = body_count_;
  view.sample_count = particle_count_;
  view.local_sample_positions = local_positions_.data();
  view.body_positions = body_positions_.data();
  view.body_rotations = body_rotations_.data();
  view.body_velocities = body_velocities_.data();
  view.body_angular_velocities = body_angular_velocities_.data();
  return view;
}
namespace {

template <class T, std::size_t N>
void append(std::vector<T> &target, const std::array<T, N> &source) {
  target.insert(target.end(), source.begin(), source.end());
}

} // namespace

void computeAkinciBoundaryVolumes(const Real *positions,
                                  std::int64_t particle_count,
                                  Real support_radius, bool simulation_2d,
                                  KernelMethod kernel_method, Real *volumes) {
  CompactNSearch::NeighborhoodSearch search(support_radius);
  search.add_point_set(positions, static_cast<std::size_t>(particle_count),
                       false, true, true);
  search.find_neighbors();
  const auto &particles = search.point_set(0);
  const Real origin = SimulationKernel::W(Real{0}, support_radius,
                                          simulation_2d, kernel_method);
#pragma omp parallel for schedule(static)
  for (std::int64_t i = 0; i < particle_count; ++i) {
    Real sum = origin;
    for (const unsigned int neighbor :
         particles.neighbor_list(0, static_cast<unsigned int>(i))) {
      const Real dx = positions[3 * i] - positions[3 * neighbor];
      const Real dy = positions[3 * i + 1] - positions[3 * neighbor + 1];
      const Real dz = positions[3 * i + 2] - positions[3 * neighbor + 2];
      sum += SimulationKernel::W(std::sqrt(dx * dx + dy * dy + dz * dz),
                                 support_radius, simulation_2d, kernel_method);
    }
    volumes[i] = Real{1} / sum;
  }
}

void computeGroupedAkinciBoundaryVolumes(
    const Real *positions, const std::int32_t *sample_body_indices,
    std::int64_t sample_count, const bool *body_dynamic,
    const bool *body_animated, std::int64_t body_count, Real support_radius,
    bool simulation_2d, KernelMethod kernel_method, Real *volumes) {
  std::vector<Real> group_positions;
  std::vector<std::int64_t> group_samples;
  std::vector<Real> group_volumes;

  // Runs one kernel sum over the samples selected by `belongs`, then scatters
  // the result back to the owning samples.
  const auto solveGroup = [&](auto &&belongs) {
    group_positions.clear();
    group_samples.clear();
    for (std::int64_t sample = 0; sample < sample_count; ++sample) {
      if (!belongs(static_cast<std::int64_t>(sample_body_indices[sample])))
        continue;
      group_samples.push_back(sample);
      group_positions.insert(group_positions.end(), positions + 3 * sample,
                             positions + 3 * sample + 3);
    }
    if (group_samples.empty())
      return;
    group_volumes.assign(group_samples.size(), Real{0});
    computeAkinciBoundaryVolumes(
        group_positions.data(), static_cast<std::int64_t>(group_samples.size()),
        support_radius, simulation_2d, kernel_method, group_volumes.data());
    for (std::size_t entry = 0; entry < group_samples.size(); ++entry)
      volumes[group_samples[entry]] = group_volumes[entry];
  };

  const auto moving = [&](std::int64_t body) {
    return body_dynamic[body] || body_animated[body];
  };
  solveGroup([&](std::int64_t body) { return !moving(body); });
  for (std::int64_t body = 0; body < body_count; ++body) {
    if (moving(body))
      solveGroup([&](std::int64_t other) { return other == body; });
  }
}

BoundaryModelAkinci2012::BoundaryModelAkinci2012(
    std::vector<RigidBoundaryBody> bodies, Real support_radius,
    bool simulation_2d, KernelMethod kernel_method)
    : body_count_(static_cast<std::int64_t>(bodies.size())),
      simulation_2d_(simulation_2d), body_positions_(3 * bodies.size()),
      body_rotations_(9 * bodies.size()), body_velocities_(3 * bodies.size()),
      body_angular_velocities_(3 * bodies.size()),
      body_dynamic_(std::make_unique<bool[]>(bodies.size())),
      body_animated_(std::make_unique<bool[]>(bodies.size())),
      body_travels_(std::make_unique<bool[]>(bodies.size())),
      body_held_(std::make_unique<bool[]>(bodies.size())),
      body_inverse_masses_(bodies.size()),
      body_local_inverse_inertia_(9 * bodies.size()),
      body_world_inverse_inertia_(9 * bodies.size()),
      body_maximum_distances_(bodies.size()),
      force_thread_count_(std::max(1, omp_get_max_threads())),
      force_slot_size_(std::max<std::int64_t>(
          3, (64 + static_cast<std::int64_t>(sizeof(Real)) - 1) /
                 static_cast<std::int64_t>(sizeof(Real)))) {
  for (std::size_t body = 0; body < bodies.size(); ++body) {
    RigidBoundaryBody &source = bodies[body];
    std::copy_n(source.position.data(), 3, body_positions_.data() + 3 * body);
    std::copy_n(source.rotation.data(), 9, body_rotations_.data() + 9 * body);
    std::copy_n(source.velocity.data(), 3, body_velocities_.data() + 3 * body);
    std::copy_n(source.angular_velocity.data(), 3,
                body_angular_velocities_.data() + 3 * body);
    if (simulation_2d_) {
      constrainRigidStateToPlane(body_rotations_.data() + 9 * body,
                                 body_velocities_.data() + 3 * body,
                                 body_angular_velocities_.data() + 3 * body);
    }
    body_dynamic_[body] = source.dynamic;
    body_animated_[body] = source.animated;
    body_travels_[body] = source.animated && source.travels;
    has_travelling_body_ |= body_travels_[body];
    has_dynamic_body_ |= source.dynamic;
    body_inverse_masses_[body] = source.dynamic ? source.inverse_mass : Real{0};
    std::copy_n(source.local_inverse_inertia.data(), 9,
                body_local_inverse_inertia_.data() + 9 * body);
    body_maximum_distances_[body] = source.maximum_distance;
    const std::size_t samples = source.akinci_boundary_particles.size() / 3;
    local_positions_.insert(local_positions_.end(),
                            source.akinci_boundary_particles.begin(),
                            source.akinci_boundary_particles.end());
    particle_body_indices_.insert(particle_body_indices_.end(), samples,
                                  static_cast<std::int32_t>(body));

    BenderBoundaryMap &map = source.bender_boundary_map;
    append(box_min_, map.box_min);
    append(box_max_, map.box_max);
    append(domain_min_, map.domain_min);
    append(domain_max_, map.domain_max);
    append(resolution_, map.resolution);
    append(cell_size_, map.cell_size);
    append(inverse_cell_size_, map.inverse_cell_size);
    cells_.insert(cells_.end(), map.cells.begin(), map.cells.end());
    signed_distance_.insert(signed_distance_.end(), map.signed_distance.begin(),
                            map.signed_distance.end());
    cell_offsets_.push_back(cell_offsets_.back() + map.cells.size() / 32);
    node_offsets_.push_back(node_offsets_.back() + map.signed_distance.size());
    append(closed_faces_, map.closed_faces);
    contact_geometry_kinds_.push_back(map.contact_geometry_kind);
    contact_local_points_.insert(contact_local_points_.end(),
                                 map.contact_local_points.begin(),
                                 map.contact_local_points.end());
    contact_weights_.insert(contact_weights_.end(), map.contact_weights.begin(),
                            map.contact_weights.end());
    contact_point_offsets_.push_back(contact_point_offsets_.back() +
                                     map.contact_local_points.size() / 3);
    pair_contact_local_points_.insert(pair_contact_local_points_.end(),
                                      map.pair_contact_local_points.begin(),
                                      map.pair_contact_local_points.end());
    pair_contact_weights_.insert(pair_contact_weights_.end(),
                                 map.pair_contact_weights.begin(),
                                 map.pair_contact_weights.end());
    pair_contact_point_offsets_.push_back(pair_contact_point_offsets_.back() +
                                          map.pair_contact_local_points.size() /
                                              3);
  }
  particle_count_ = static_cast<std::int64_t>(particle_body_indices_.size());
  positions_.resize(3 * particle_count_);
  velocities_.resize(3 * particle_count_);
  volumes_.resize(particle_count_);
  if (has_dynamic_body_) {
    const std::size_t size =
        bodies.size() * force_thread_count_ * force_slot_size_;
    reaction_forces_.assign(size, Real{0});
    reaction_torques_.assign(size, Real{0});
    accumulated_forces_.assign(3 * bodies.size(), Real{0});
    accumulated_torques_.assign(3 * bodies.size(), Real{0});
  }
  support_radius_ = support_radius;
  updateWorldInverseInertia();
  updateBoundaryParticles();
  computeGroupedAkinciBoundaryVolumes(
      positions_.data(), particle_body_indices_.data(), particle_count_,
      body_dynamic_.get(), body_animated_.get(), body_count_, support_radius,
      simulation_2d, kernel_method, volumes_.data());
  for (std::int64_t sample = 0; sample < particle_count_; ++sample) {
    const Real volume =
        bodies[particle_body_indices_[sample]].akinci_sample_volume;
    if (volume > Real{0})
      volumes_[sample] = volume;
  }
  // Lattice walls stand for a filled solid, so the projection can mirror the
  // fluid state into them (p_b = p_i, v_b = 2 v_wall - v_i) as it does for
  // analytic walls. Surface-sampled bodies keep the Akinci weight of 1; the
  // weight is one value for the whole view.
  if (std::all_of(bodies.begin(), bodies.end(),
                  [](const RigidBoundaryBody &body) {
                    return body.akinci_sample_volume > Real{0};
                  }))
    pressure_weight_ = Real{2};
}

int BoundaryModelAkinci2012::wallFaces(std::int64_t body, const Real *x,
                                       const Real *gradient,
                                       WallFace *faces) const {
  if (contact_geometry_kinds_[body] != 2)
    return 0;
  // A sampled container is still a box, so its walls are known planes.
  BenderBoundaryView box;
  box.rigid_position = body_positions_.data() + 3 * body;
  box.rigid_rotation = body_rotations_.data() + 9 * body;
  box.box_min = box_min_.data() + 3 * body;
  box.box_max = box_max_.data() + 3 * body;
  std::copy_n(closed_faces_.data() + 6 * body, 6, box.closed_faces);
  box.support_radius = support_radius_;
  box.analytic_box = true;
  return containerWallFaces(box, body, x, gradient, faces);
}

void BoundaryModelAkinci2012::updateBoundaryParticles() {
#pragma omp parallel for schedule(static)
  for (std::int64_t sample = 0; sample < particle_count_; ++sample) {
    const std::int64_t body = particle_body_indices_[sample];
    const Real *local = local_positions_.data() + 3 * sample;
    const Real *rotation = body_rotations_.data() + 9 * body;
    Real *world = positions_.data() + 3 * sample;
    for (int row = 0; row < 3; ++row)
      world[row] =
          body_positions_[3 * body + row] + rotation[3 * row] * local[0] +
          rotation[3 * row + 1] * local[1] + rotation[3 * row + 2] * local[2];
    const Real arm[3] = {world[0] - body_positions_[3 * body],
                         world[1] - body_positions_[3 * body + 1],
                         world[2] - body_positions_[3 * body + 2]};
    const Real *omega = body_angular_velocities_.data() + 3 * body;
    velocities_[3 * sample] =
        body_velocities_[3 * body] + omega[1] * arm[2] - omega[2] * arm[1];
    velocities_[3 * sample + 1] =
        body_velocities_[3 * body + 1] + omega[2] * arm[0] - omega[0] * arm[2];
    velocities_[3 * sample + 2] =
        body_velocities_[3 * body + 2] + omega[0] * arm[1] - omega[1] * arm[0];
  }
}

void BoundaryModelAkinci2012::update(FluidModel &, Real *) {
  updateBoundaryParticles();
}

void BoundaryModelAkinci2012::updateNoSlipVelocities(
    const FluidModelView &fluid) {
  no_slip_velocities_.update(fluid, velocities_.data(), particle_count_);
}

void BoundaryModelAkinci2012::addToFluidModelView(FluidModelView &view) {
  view.boundary_positions = positions_.data();
  view.boundary_velocities = velocities_.data();
  view.boundary_noslip_velocities = no_slip_velocities_.velocities();
  view.boundary_no_slip = view.boundary_noslip_velocities != nullptr;
  view.boundary_volumes = volumes_.data();
  view.boundary_pressure_weight = pressure_weight_;
  view.boundary_count = particle_count_;
  view.boundary_body_count = body_count_;
  view.boundary_representation = BoundaryRepresentation::ParticleSamples;
  view.boundary_body_indices = particle_body_indices_.data();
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

void BoundaryModelAkinci2012::clearReactionForces() {
  std::fill(reaction_forces_.begin(), reaction_forces_.end(), Real{0});
  std::fill(reaction_torques_.begin(), reaction_torques_.end(), Real{0});
}

void BoundaryModelAkinci2012::beginFluidStep() {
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

void BoundaryModelAkinci2012::addBodyVelocities(const Real *change,
                                                Real factor) {
  for (std::int64_t body = 0; body < body_count_; ++body)
    for (int c = 0; c < 3; ++c) {
      body_velocities_[3 * body + c] += factor * change[6 * body + c];
      body_angular_velocities_[3 * body + c] +=
          factor * change[6 * body + 3 + c];
    }
}

void BoundaryModelAkinci2012::accumulateFluidReaction() {
  if (!has_dynamic_body_)
    return;
  for (std::int64_t body = 0; body < body_count_; ++body) {
    for (std::int64_t thread = 0; thread < force_thread_count_; ++thread) {
      const std::int64_t base =
          (body * force_thread_count_ + thread) * force_slot_size_;
      for (int component = 0; component < 3; ++component) {
        accumulated_forces_[3 * body + component] +=
            reaction_forces_[base + component];
        accumulated_torques_[3 * body + component] +=
            reaction_torques_[base + component];
      }
    }
  }
  clearReactionForces();
}

void BoundaryModelAkinci2012::applyAccumulatedReactionForces(
    Real dt, const Real *gravity) {
  if (!has_dynamic_body_)
    return;
#pragma omp parallel for schedule(static)
  for (std::int64_t body = 0; body < body_count_; ++body) {
    if (!body_dynamic_[body])
      continue;
    const Real *force = accumulated_forces_.data() + 3 * body;
    const Real *torque = accumulated_torques_.data() + 3 * body;
    const int translation_components = simulation_2d_ ? 2 : 3;
    for (int component = 0; component < translation_components; ++component)
      body_velocities_[3 * body + component] +=
          dt * (body_inverse_masses_[body] * force[component] +
                (gravity == nullptr ? Real{0} : gravity[component]));
    const Real *inverse = body_world_inverse_inertia_.data() + 9 * body;
    const int first_angular_component = simulation_2d_ ? 2 : 0;
    for (int row = first_angular_component; row < 3; ++row)
      body_angular_velocities_[3 * body + row] +=
          dt *
          (inverse[3 * row] * torque[0] + inverse[3 * row + 1] * torque[1] +
           inverse[3 * row + 2] * torque[2]);
  }
}

Real BoundaryModelAkinci2012::maximumPointVelocitySquared() const {
  Real maximum = Real{0};
  // SPlisHSPlasH Simulation::updateTimeStepSizeCFL scans boundary samples of
  // every body that isDynamic() OR isAnimated(). Filtering on `dynamic` alone
  // drops kinematic walls -- a prescribed-velocity lid then never bounds dt,
  // so the step stays pinned at cflMaxTimeStepSize while the wall outruns the
  // neighbourhood search.
#pragma omp parallel for reduction(max : maximum) schedule(static)
  for (std::int64_t sample = 0; sample < particle_count_; ++sample) {
    const std::int64_t body = particle_body_indices_[sample];
    if (!body_dynamic_[body] && !body_animated_[body])
      continue;
    const Real *velocity = velocities_.data() + 3 * sample;
    maximum = std::max(maximum, velocity[0] * velocity[0] +
                                    velocity[1] * velocity[1] +
                                    velocity[2] * velocity[2]);
  }
  return maximum;
}

void BoundaryModelAkinci2012::updateWorldInverseInertia() {
#pragma omp parallel for schedule(static)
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

void BoundaryModelAkinci2012::integrateRigidBodies(Real dt, const Real *gravity,
                                                   Real tolerance,
                                                   int maximum_iterations,
                                                   Real *diagnostics) {
  if (!has_dynamic_body_ && !has_travelling_body_)
    return;
  applyAccumulatedReactionForces(dt, gravity);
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
      body_velocities_.data(), body_angular_velocities_.data(), dt, tolerance,
      maximum_iterations, diagnostics);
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
#pragma omp parallel for schedule(static)
  for (std::int64_t body = 0; body < body_count_; ++body) {
    if (!body_dynamic_[body] && !body_travels_[body])
      continue;
    Real position[3], rotation[9];
    predictRigidPose(
        body_positions_.data() + 3 * body, body_rotations_.data() + 9 * body,
        body_velocities_.data() + 3 * body,
        body_angular_velocities_.data() + 3 * body, dt, position, rotation);
    std::copy_n(position, 3, body_positions_.data() + 3 * body);
    std::copy_n(rotation, 9, body_rotations_.data() + 9 * body);
  }
  updateWorldInverseInertia();
  updateBoundaryParticles();
}

} // namespace hagelslag
