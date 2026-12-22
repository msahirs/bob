#include "hagelslag/boundaries/_boundary_model_akinci2012.h"

#include <algorithm>
#include <cmath>

#include "CompactNSearch.h"
#include "hagelslag/boundaries/_bender_boundary.h"
#include "hagelslag/solvers/sph/_kernels.h"

namespace hagelslag {

BoundaryReplayView BoundaryModelAkinci2012::replayView() const {
  BoundaryReplayView view;
  view.representation = BoundaryRepresentation::ParticleSamples;
  view.sample_count = particle_count_;
  view.local_sample_positions = local_positions_.data();
  addBodiesToReplayView(view);
  return view;
}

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
    : RigidBoundaryModel(bodies, simulation_2d),
      support_radius_(support_radius) {
  for (std::size_t body = 0; body < bodies.size(); ++body) {
    const std::vector<Real> &samples = bodies[body].akinci_boundary_particles;
    local_positions_.insert(local_positions_.end(), samples.begin(),
                            samples.end());
    particle_body_indices_.insert(particle_body_indices_.end(),
                                  samples.size() / 3,
                                  static_cast<std::int32_t>(body));
  }
  particle_count_ = static_cast<std::int64_t>(particle_body_indices_.size());
  positions_.resize(3 * particle_count_);
  velocities_.resize(3 * particle_count_);
  volumes_.resize(particle_count_);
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
  const std::int32_t kind = contact_geometry_kinds_[body];
  if (kind != kContainerBox && kind != kSolidBox)
    return 0;
  // A sampled box is still a box, so its walls are known planes.
  BenderBoundaryView box;
  box.rigid_position = body_positions_.data() + 3 * body;
  box.rigid_rotation = body_rotations_.data() + 9 * body;
  box.box_min = box_min_.data() + 3 * body;
  box.box_max = box_max_.data() + 3 * body;
  std::copy_n(closed_faces_.data() + 6 * body, 6, box.closed_faces);
  box.support_radius = support_radius_;
  box.analytic_box = true;
  box.solid_inside = kind == kSolidBox;
  return boxWallFaces(box, body, x, gradient, faces);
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
  view.boundary_representation = BoundaryRepresentation::ParticleSamples;
  view.boundary_body_indices = particle_body_indices_.data();
  addBodiesToFluidModelView(view);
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

void BoundaryModelAkinci2012::integrateRigidBodies(
    Real time_step_size, const Real *gravity, Real contact_tolerance,
    int maximum_contact_iterations, Real *diagnostics) {
  if (!has_dynamic_body_ && !has_travelling_body_)
    return;
  RigidBoundaryModel::integrateRigidBodies(time_step_size, gravity,
                                           contact_tolerance,
                                           maximum_contact_iterations,
                                           diagnostics);
  updateBoundaryParticles();
}

} // namespace hagelslag
