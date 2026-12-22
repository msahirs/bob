#include "hagelslag/boundaries/_boundary_model_bender2019.h"

#include <algorithm>

#include "hagelslag/boundaries/_box_wall_integral.h"
#include "hagelslag/solvers/sph/_parallel.h"

namespace hagelslag {

BoundaryReplayView BoundaryModelBender2019::replayView() const {
  const BenderBoundaryBatchView batch = boundaryBatchView();
  BoundaryReplayView view;
  view.representation = BoundaryRepresentation::VolumeMap;
  addBodiesToReplayView(view);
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

BoundaryModelBender2019::BoundaryModelBender2019(
    std::vector<RigidBoundaryBody> bodies, std::int64_t fluid_particle_count,
    bool simulation_2d)
    : RigidBoundaryModel(bodies, simulation_2d),
      fluid_particle_count_(fluid_particle_count),
      boundary_positions_(3 * bodies.size() * fluid_particle_count, Real{0}),
      boundary_volumes_(bodies.size() * fluid_particle_count, Real{0}),
      boundary_velocities_(3 * bodies.size() * fluid_particle_count, Real{0}),
      boundary_surface_distances_(bodies.size() * fluid_particle_count,
                                  Real{0}),
      updated_fluid_positions_(3 * fluid_particle_count, Real{0}),
      updated_fluid_velocities_(3 * fluid_particle_count, Real{0}) {
  buildBoxWallTables();
  for (const RigidBoundaryBody &body : bodies) {
    const BenderBoundaryMap &map = body.bender_boundary_map;
    boundary_volume_map_.insert(boundary_volume_map_.end(),
                                map.boundary_volume.begin(),
                                map.boundary_volume.end());
    support_radii_.push_back(map.support_radius);
    particle_radii_.push_back(map.particle_radius);
    thicknesses_.push_back(map.thickness);
    solid_inside_.push_back(map.solid_inside ? 1 : 0);
  }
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
  copyParticleField(updated_fluid_positions_.data(), fluid_model.positions(),
                    3 * fluid_particle_count_);
  copyParticleField(updated_fluid_velocities_.data(), fluid_model.velocities(),
                    3 * fluid_particle_count_);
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
                   [](std::int32_t kind) { return kind == kSampledShape; })
          ? Real{2}
          : Real{1};
  view.boundary_volumes = boundary_volumes_.data();
  view.boundary_count = fluid_particle_count_;
  view.boundary_representation = BoundaryRepresentation::VolumeMap;
  addBodiesToFluidModelView(view);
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

} // namespace hagelslag
