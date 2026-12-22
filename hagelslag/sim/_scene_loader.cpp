#include "hagelslag/sim/_scene_loader.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "hagelslag/boundaries/_boundary_model_akinci2012.h"
#include "hagelslag/boundaries/_boundary_model_bender2019.h"

namespace hagelslag {
namespace {

std::vector<Real> boundaryAxisPoints(Real minimum, Real maximum, Real spacing) {
  const std::int64_t count =
      static_cast<std::int64_t>(std::floor((maximum - minimum) / spacing)) + 1;
  std::vector<Real> result(
      static_cast<std::size_t>(std::max<std::int64_t>(1, count)));
  for (std::size_t index = 0; index < result.size(); ++index) {
    result[index] = minimum + static_cast<Real>(index) * spacing;
  }
  if (maximum - result.back() > Real{1.0e-6} * spacing)
    result.push_back(maximum);
  return result;
}

void appendBoundaryPoint(std::vector<Real> &positions, Real x, Real y, Real z) {
  positions.push_back(x);
  positions.push_back(y);
  positions.push_back(z);
}

// `layers` stacks additional sample sheets outward from each closed face, one
// spacing apart. A single sheet is what SPlisHSPlasH gets from surface-sampling
// a container mesh, and Akinci's V = 1/sum_b W then has to stand in for the
// whole solid: with a support radius of two diameters that inflates the
// fluid-facing sheet's volume by ~47%, which shows up as a standing
// over-density in the first fluid layer. A second sheet enters that sum and
// brings the inflation down to ~19%.
std::vector<Real>
sampleBoxBoundary(const std::array<Real, 3> &minimum,
                  const std::array<Real, 3> &maximum, Real spacing,
                  bool simulation_2d,
                  const std::array<std::int32_t, 6> &faces = {1, 1, 1, 1, 1, 1},
                  std::int32_t layers = 1) {
  const std::vector<Real> x =
      boundaryAxisPoints(minimum[0], maximum[0], spacing);
  const std::vector<Real> y =
      boundaryAxisPoints(minimum[1], maximum[1], spacing);
  std::vector<Real> positions;
  const std::int32_t sheet_count = std::max<std::int32_t>(1, layers);
  for (std::int32_t sheet = 0; sheet < sheet_count; ++sheet) {
    const Real outward = static_cast<Real>(sheet) * spacing;
    const std::array<Real, 3> low = {minimum[0] - outward, minimum[1] - outward,
                                     minimum[2] - outward};
    const std::array<Real, 3> high = {maximum[0] + outward, maximum[1] + outward,
                                      maximum[2] + outward};
    if (simulation_2d) {
      positions.reserve(positions.size() + 6 * (x.size() + y.size()));
      for (Real x_position : x) {
        if (faces[2])
          appendBoundaryPoint(positions, x_position, low[1], Real{0});
        if (faces[3])
          appendBoundaryPoint(positions, x_position, high[1], Real{0});
      }
      for (Real y_position : y) {
        if (faces[0])
          appendBoundaryPoint(positions, low[0], y_position, Real{0});
        if (faces[1])
          appendBoundaryPoint(positions, high[0], y_position, Real{0});
      }
      continue;
    }
    const std::vector<Real> z =
        boundaryAxisPoints(minimum[2], maximum[2], spacing);
    positions.reserve(positions.size() +
                      6 * (x.size() * y.size() + x.size() * z.size() +
                           y.size() * z.size()));
    for (Real y_position : y) {
      for (Real z_position : z) {
        if (faces[0])
          appendBoundaryPoint(positions, low[0], y_position, z_position);
        if (faces[1])
          appendBoundaryPoint(positions, high[0], y_position, z_position);
      }
    }
    for (Real x_position : x) {
      for (Real z_position : z) {
        if (faces[2])
          appendBoundaryPoint(positions, x_position, low[1], z_position);
        if (faces[3])
          appendBoundaryPoint(positions, x_position, high[1], z_position);
      }
    }
    for (Real x_position : x) {
      for (Real y_position : y) {
        if (faces[4])
          appendBoundaryPoint(positions, x_position, y_position, low[2]);
        if (faces[5])
          appendBoundaryPoint(positions, x_position, y_position, high[2]);
      }
    }
  }

  const auto less = [](const std::array<Real, 3> &first,
                       const std::array<Real, 3> &second) {
    if (first[0] != second[0])
      return first[0] < second[0];
    if (first[1] != second[1])
      return first[1] < second[1];
    return first[2] < second[2];
  };
  std::vector<std::array<Real, 3>> points(positions.size() / 3);
  for (std::size_t point = 0; point < points.size(); ++point) {
    std::copy_n(positions.data() + 3 * point, 3, points[point].data());
  }
  std::sort(points.begin(), points.end(), less);
  points.erase(std::unique(points.begin(), points.end()), points.end());
  positions.resize(3 * points.size());
  for (std::size_t point = 0; point < points.size(); ++point) {
    std::copy_n(points[point].data(), 3, positions.data() + 3 * point);
  }
  return positions;
}

std::array<Real, 9> inverseMatrix(const std::array<Real, 9> &matrix) {
  const Real determinant =
      matrix[0] * (matrix[4] * matrix[8] - matrix[5] * matrix[7]) -
      matrix[1] * (matrix[3] * matrix[8] - matrix[5] * matrix[6]) +
      matrix[2] * (matrix[3] * matrix[7] - matrix[4] * matrix[6]);
  if (!(std::abs(determinant) > Real{0})) {
    throw std::invalid_argument("rigid-body inertia must be invertible");
  }
  const Real inverse_determinant = Real{1} / determinant;
  return {(matrix[4] * matrix[8] - matrix[5] * matrix[7]) * inverse_determinant,
          (matrix[2] * matrix[7] - matrix[1] * matrix[8]) * inverse_determinant,
          (matrix[1] * matrix[5] - matrix[2] * matrix[4]) * inverse_determinant,
          (matrix[5] * matrix[6] - matrix[3] * matrix[8]) * inverse_determinant,
          (matrix[0] * matrix[8] - matrix[2] * matrix[6]) * inverse_determinant,
          (matrix[2] * matrix[3] - matrix[0] * matrix[5]) * inverse_determinant,
          (matrix[3] * matrix[7] - matrix[4] * matrix[6]) * inverse_determinant,
          (matrix[1] * matrix[6] - matrix[0] * matrix[7]) * inverse_determinant,
          (matrix[0] * matrix[4] - matrix[1] * matrix[3]) *
              inverse_determinant};
}

Real maximumDistance(const std::array<Real, 3> &size) {
  return Real{0.5} *
         std::sqrt(size[0] * size[0] + size[1] * size[1] + size[2] * size[2]);
}

void requireBodyInsideDomain(const RigidBoundaryBody &body,
                             const std::array<Real, 3> &domain_minimum,
                             const std::array<Real, 3> &domain_maximum,
                             bool simulation_2d) {
  for (int x = 0; x < 2; ++x) {
    for (int y = 0; y < 2; ++y) {
      for (int z = 0; z < 2; ++z) {
        const Real local[3] = {x == 0 ? body.bender_boundary_map.box_min[0]
                                      : body.bender_boundary_map.box_max[0],
                               y == 0 ? body.bender_boundary_map.box_min[1]
                                      : body.bender_boundary_map.box_max[1],
                               z == 0 ? body.bender_boundary_map.box_min[2]
                                      : body.bender_boundary_map.box_max[2]};
        Real world[3];
        for (int row = 0; row < 3; ++row) {
          world[row] = body.position[row] + body.rotation[3 * row] * local[0] +
                       body.rotation[3 * row + 1] * local[1] +
                       body.rotation[3 * row + 2] * local[2];
        }
        const int dimension = simulation_2d ? 2 : 3;
        for (int axis = 0; axis < dimension; ++axis) {
          if (world[axis] < domain_minimum[axis] ||
              world[axis] > domain_maximum[axis]) {
            throw std::invalid_argument(
                "rigid body must start inside the simulation domain");
          }
        }
      }
    }
  }
}

// The sampled walls of a container are known planes; the solver uses them for
// wall normals and distances.
void describeContainer(const std::array<Real, 3> &domain_minimum,
                       const std::array<Real, 3> &domain_maximum,
                       const std::array<std::int32_t, 6> &closed_faces,
                       bool simulation_2d, RigidBoundaryBody &body) {
  BenderBoundaryMap &map = body.bender_boundary_map;
  for (int axis = 0; axis < 3; ++axis) {
    map.box_min[axis] = domain_minimum[axis] - body.position[axis];
    map.box_max[axis] = domain_maximum[axis] - body.position[axis];
  }
  map.closed_faces = closed_faces;
  if (simulation_2d)
    map.closed_faces[4] = map.closed_faces[5] = 0;
  map.solid_inside = false;
  map.contact_geometry_kind = 2;
}

} // namespace

FluidInitialState SceneLoader::sampleFluidBlock(const FluidBlock &fluid_block) {
  return VolumeSampling::sample(fluid_block);
}

ResolvedDamBreakScene
SceneLoader::resolveDamBreakScene(const DamBreakSceneParameters &parameters) {
  for (int axis = 0; axis < 3; ++axis) {
    if (!(parameters.domain_minimum[axis] < parameters.domain_maximum[axis])) {
      throw std::invalid_argument(
          "simulation domain bounds must have positive extent");
    }
  }
  if (!(parameters.simulation_parameters.particle_diameter > Real{0})) {
    throw std::invalid_argument("particle diameter must be positive");
  }
  if (parameters.has_fluid_particle_counts) {
    for (std::int32_t count : parameters.fluid_particle_counts) {
      if (count <= 0) {
        throw std::invalid_argument("fluid particle counts must be positive");
      }
    }
    if (parameters.simulation_2d && parameters.fluid_particle_counts[2] != 1) {
      throw std::invalid_argument(
          "two-dimensional fluid sampling requires one z particle");
    }
  }
  ResolvedDamBreakScene result;
  result.domain_minimum = parameters.domain_minimum;
  result.domain_maximum = parameters.domain_maximum;
  result.simulation_2d = parameters.simulation_2d;
  result.initial_time_step_size = parameters.initial_time_step_size;
  result.boundary_handling_method = parameters.boundary_handling_method;
  result.closed_boundary_faces = parameters.closed_boundary_faces;
  if (parameters.simulation_2d) {
    result.closed_boundary_faces[4] = 0;
    result.closed_boundary_faces[5] = 0;
  }

  const std::array<Real, 3> domain_extent = {
      parameters.domain_maximum[0] - parameters.domain_minimum[0],
      parameters.domain_maximum[1] - parameters.domain_minimum[1],
      parameters.domain_maximum[2] - parameters.domain_minimum[2]};
  std::array<Real, 3> fluid_minimum = parameters.fluid_minimum;
  if (!parameters.has_fluid_minimum) {
    fluid_minimum = parameters.domain_minimum;
    fluid_minimum[0] += parameters.simulation_parameters.particle_diameter;
    fluid_minimum[1] += parameters.simulation_parameters.particle_diameter;
    fluid_minimum[2] += domain_extent[2] / Real{6};
  }
  std::array<Real, 3> fluid_maximum = parameters.fluid_maximum;
  if (!parameters.has_fluid_maximum) {
    fluid_maximum = {fluid_minimum[0] + Real{0.25} * domain_extent[0],
                     fluid_minimum[1] + domain_extent[1] / Real{3},
                     fluid_minimum[2] + Real{2} * domain_extent[2] / Real{3}};
  }

  FluidBlock &fluid_block = result.fluid_block;
  fluid_block.geometry =
      parameters.fluid_geometry != nullptr
          ? parameters.fluid_geometry
          : std::make_shared<BoxGeometry>(fluid_minimum, fluid_maximum);
  fluid_block.particle_counts = parameters.has_fluid_particle_counts
                                    ? parameters.fluid_particle_counts
                                    : std::array<std::int32_t, 3>{0, 0, 0};
  fluid_block.initial_velocity = parameters.initial_fluid_velocity;
  fluid_block.initial_angular_velocity =
      parameters.initial_fluid_angular_velocity;
  fluid_block.sampling_mode = parameters.volume_sampling_mode;
  fluid_block.simulation_2d = parameters.simulation_2d;

  Real particle_diameter = parameters.simulation_parameters.particle_diameter;
  if (parameters.has_fluid_particle_counts) {
    const AxisAlignedBoundingBox fluid_bounds = fluid_block.geometry->bounds();
    for (int axis = 0; axis < 3; ++axis) {
      fluid_block.spacing[axis] =
          (fluid_bounds.maximum[axis] - fluid_bounds.minimum[axis]) /
          static_cast<Real>(parameters.fluid_particle_counts[axis] + 1);
    }
    if (parameters.simulation_2d) {
      fluid_block.spacing[2] =
          std::min(fluid_block.spacing[0], fluid_block.spacing[1]);
    }
    particle_diameter =
        std::min(fluid_block.spacing[0],
                 std::min(fluid_block.spacing[1], fluid_block.spacing[2]));
  } else if (parameters.has_particle_spacing) {
    fluid_block.spacing = parameters.particle_spacing;
  } else {
    const Real spacing = parameters.has_sampling_spacing
                             ? parameters.sampling_spacing
                             : particle_diameter;
    fluid_block.spacing = {spacing, spacing, spacing};
  }
  fluid_block.particle_diameter = particle_diameter;

  result.simulation_parameters = parameters.simulation_parameters;
  result.simulation_parameters.particle_diameter = particle_diameter;
  if (!(result.simulation_parameters.support_radius > Real{0})) {
    result.simulation_parameters.support_radius = Real{2} * particle_diameter;
  } else {
    const Real expected_support_radius = Real{2} * particle_diameter;
    const Real tolerance = Real{1.0e-6} * expected_support_radius;
    if (std::abs(result.simulation_parameters.support_radius -
                 expected_support_radius) > tolerance) {
      throw std::invalid_argument(
          "support radius must equal twice the resolved particle diameter");
    }
  }
  result.boundary_particle_spacing = parameters.has_boundary_particle_spacing
                                         ? parameters.boundary_particle_spacing
                                         : particle_diameter;
  // SPlisHSPlasH does not tie the boundary sampling to the fluid spacing: the
  // 2-D path samples the surface at 1.75*particleRadius (= 0.875*diameter) and
  // the 3-D regular-triangle path at 1.5*particleRadius, i.e. the wall is
  // deliberately sampled denser than the fluid. Requiring equality here gave a
  // sparser wall than the reference and a correspondingly wrong Akinci volume.
  if (!(result.boundary_particle_spacing > Real{0})) {
    throw std::invalid_argument("boundary particle spacing must be > 0");
  }
  result.boundary_map_parameters.support_radius =
      result.simulation_parameters.support_radius;
  result.boundary_map_parameters.particle_radius =
      Real{0.5} * particle_diameter;
  result.boundary_map_parameters.resolution =
      parameters.boundary_map_resolution;
  result.boundary_map_parameters.thickness = parameters.boundary_map_thickness;
  result.boundary_map_parameters.simulation_2d = parameters.simulation_2d;
  result.boundary_map_parameters.kernel_method =
      result.simulation_parameters.kernel_method;
  return result;
}

std::unique_ptr<Simulation>
SceneLoader::loadDamBreakScene(const DamBreakSceneParameters &parameters,
                               std::vector<RigidBoundaryBody> dynamic_bodies) {
  ResolvedDamBreakScene scene = resolveDamBreakScene(parameters);
  FluidInitialState fluid = sampleFluidBlock(scene.fluid_block);
  const std::int64_t fluid_particle_count = fluid.particleCount();
  std::unique_ptr<BoundaryModel> boundary_model;
  for (const RigidBoundaryBody &body : dynamic_bodies) {
    requireBodyInsideDomain(body, scene.domain_minimum, scene.domain_maximum,
                            scene.simulation_2d);
  }
  if (scene.boundary_handling_method == BoundaryHandlingMethod::Akinci2012) {
    dynamic_bodies.insert(dynamic_bodies.begin(),
                          createAkinciBoxLatticeWalls(
                              scene.domain_minimum, scene.domain_maximum,
                              scene.boundary_particle_spacing,
                              scene.boundary_map_parameters,
                              scene.closed_boundary_faces));
  } else {
    dynamic_bodies.insert(
        dynamic_bodies.begin(),
        createBenderBoxBoundarySurface(
            scene.domain_minimum, scene.domain_maximum,
            scene.boundary_map_parameters, scene.closed_boundary_faces));
  }
  boundary_model = createBoundaryModel(
      scene.boundary_handling_method, std::move(dynamic_bodies),
      fluid_particle_count, scene.boundary_map_parameters);
  return createSimulation(std::move(fluid), std::move(boundary_model),
                          scene.simulation_parameters,
                          scene.initial_time_step_size, scene.simulation_2d);
}

std::unique_ptr<BoundaryModel> SceneLoader::createAkinciBoxBoundary(
    const std::array<Real, 3> &domain_minimum,
    const std::array<Real, 3> &domain_maximum, Real particle_spacing,
    const BoundaryMapParameters &map_parameters,
    const std::array<std::int32_t, 6> &closed_faces, KernelMethod kernel_method,
    std::vector<RigidBoundaryBody> bodies) {
  bodies.insert(bodies.begin(), createAkinciBoxBoundarySurface(
                                  domain_minimum, domain_maximum,
                                  particle_spacing, map_parameters,
                                  closed_faces));
  return createAkinciBoundary(std::move(bodies), map_parameters.support_radius,
                              map_parameters.simulation_2d, kernel_method);
}

RigidBoundaryBody SceneLoader::createAkinciBoxLatticeWalls(
    const std::array<Real, 3> &domain_minimum,
    const std::array<Real, 3> &domain_maximum, Real particle_spacing,
    const BoundaryMapParameters &map_parameters,
    const std::array<std::int32_t, 6> &closed_faces) {
  constexpr int kLayers = 2;
  const int dimension = map_parameters.simulation_2d ? 2 : 3;
  RigidBoundaryBody result;
  for (int axis = 0; axis < 3; ++axis) {
    result.position[axis] =
        Real{0.5} * (domain_minimum[axis] + domain_maximum[axis]);
  }

  // Per axis: lattice coordinates and, for those outside the domain, the face
  // they lie behind (-1 inside).
  std::array<std::vector<std::pair<Real, int>>, 3> axes;
  for (int axis = 0; axis < 3; ++axis) {
    if (axis >= dimension) {
      axes[axis] = {{Real{0}, -1}};
      continue;
    }
    for (int layer = 0; layer < kLayers; ++layer) {
      const Real offset =
          (static_cast<Real>(layer) + Real{0.5}) * particle_spacing;
      axes[axis].push_back({domain_minimum[axis] - offset, 2 * axis});
      axes[axis].push_back({domain_maximum[axis] + offset, 2 * axis + 1});
    }
    for (Real coordinate = domain_minimum[axis] + Real{0.5} * particle_spacing;
         coordinate < domain_maximum[axis] - Real{0.25} * particle_spacing;
         coordinate += particle_spacing)
      axes[axis].push_back({coordinate, -1});
  }

  for (const auto &[x, x_face] : axes[0]) {
    for (const auto &[y, y_face] : axes[1]) {
      for (const auto &[z, z_face] : axes[2]) {
        bool outside = false, open = false;
        for (const int face : {x_face, y_face, z_face}) {
          if (face < 0)
            continue;
          outside = true;
          open = open || closed_faces[face] == 0;
        }
        if (!outside || open)
          continue;
        const std::array<Real, 3> point = {x, y, z};
        for (int axis = 0; axis < 3; ++axis)
          result.akinci_boundary_particles.push_back(point[axis] -
                                                     result.position[axis]);
      }
    }
  }
  // The 2-D plane stays at z = 0 whatever the domain's z extent.
  if (map_parameters.simulation_2d) {
    for (std::size_t entry = 2; entry < result.akinci_boundary_particles.size();
         entry += 3)
      result.akinci_boundary_particles[entry] = -result.position[2];
  }
  result.akinci_sample_volume = std::pow(particle_spacing, dimension);
  describeContainer(domain_minimum, domain_maximum, closed_faces,
                    map_parameters.simulation_2d, result);
  return result;
}

RigidBoundaryBody SceneLoader::createAkinciBoxBoundarySurface(
    const std::array<Real, 3> &domain_minimum,
    const std::array<Real, 3> &domain_maximum, Real particle_spacing,
    const BoundaryMapParameters &map_parameters,
    const std::array<std::int32_t, 6> &closed_faces, std::int32_t layers) {
  RigidBoundaryBody result;
  for (int axis = 0; axis < 3; ++axis) {
    result.position[axis] =
        Real{0.5} * (domain_minimum[axis] + domain_maximum[axis]);
  }
  const std::vector<Real> world_positions = sampleBoxBoundary(
      domain_minimum, domain_maximum, particle_spacing,
      map_parameters.simulation_2d, closed_faces, layers);
  result.akinci_boundary_particles.resize(world_positions.size());
  for (std::size_t entry = 0; entry < world_positions.size(); ++entry) {
    result.akinci_boundary_particles[entry] = world_positions[entry] -
                                               result.position[entry % 3];
  }
  describeContainer(domain_minimum, domain_maximum, closed_faces,
                    map_parameters.simulation_2d, result);
  return result;
}

std::unique_ptr<BoundaryModel> SceneLoader::createAkinciBoundary(
    std::vector<RigidBoundaryBody> bodies, Real support_radius,
    bool simulation_2d, KernelMethod kernel_method) {
  return std::make_unique<BoundaryModelAkinci2012>(
      std::move(bodies), support_radius, simulation_2d, kernel_method);
}

std::unique_ptr<BoundaryModel> SceneLoader::createBoundaryModel(
    BoundaryHandlingMethod method, std::vector<RigidBoundaryBody> bodies,
    std::int64_t fluid_particle_count,
    const BoundaryMapParameters &map_parameters) {
  if (method == BoundaryHandlingMethod::Akinci2012) {
    return createAkinciBoundary(std::move(bodies), map_parameters.support_radius,
                                map_parameters.simulation_2d,
                                map_parameters.kernel_method);
  }
  return createBenderBoundary(std::move(bodies), fluid_particle_count,
                              map_parameters.simulation_2d);
}

RigidBoundaryBody SceneLoader::createBenderBoxBoundarySurface(
    const std::array<Real, 3> &domain_minimum,
    const std::array<Real, 3> &domain_maximum,
    const BoundaryMapParameters &map_parameters,
    const std::array<std::int32_t, 6> &closed_faces) {
  RigidBoundaryBody result;
  std::array<Real, 3> local_minimum;
  std::array<Real, 3> local_maximum;
  for (int axis = 0; axis < 3; ++axis) {
    result.position[axis] =
        Real{0.5} * (domain_minimum[axis] + domain_maximum[axis]);
    local_minimum[axis] = domain_minimum[axis] - result.position[axis];
    local_maximum[axis] = domain_maximum[axis] - result.position[axis];
  }
  result.bender_boundary_map = createBoxBoundaryMap(
      local_minimum, local_maximum, map_parameters.support_radius,
      map_parameters.particle_radius, map_parameters.resolution,
      map_parameters.simulation_2d, map_parameters.thickness, false,
      closed_faces, map_parameters.kernel_method);
  const std::array<Real, 3> size = {domain_maximum[0] - domain_minimum[0],
                                    domain_maximum[1] - domain_minimum[1],
                                    domain_maximum[2] - domain_minimum[2]};
  result.maximum_distance = maximumDistance(size);
  return result;
}

RigidBoundaryBody SceneLoader::createBoxRigidBoundaryBody(
    const std::array<Real, 3> &size, Real density,
    const RigidBodyParameters &rigid_body,
    const BoundaryMapParameters &map_parameters) {
  RigidBoundaryBody result;
  result.position = rigid_body.position;
  result.rotation = rigid_body.rotation;
  result.velocity = rigid_body.velocity;
  result.angular_velocity = rigid_body.angular_velocity;
  result.dynamic = true;
  const Real mass = density * size[0] * size[1] * size[2];
  result.inverse_mass = Real{1} / mass;
  result.local_inverse_inertia[0] =
      Real{12} / (mass * (size[1] * size[1] + size[2] * size[2]));
  result.local_inverse_inertia[4] =
      Real{12} / (mass * (size[0] * size[0] + size[2] * size[2]));
  result.local_inverse_inertia[8] =
      Real{12} / (mass * (size[0] * size[0] + size[1] * size[1]));
  result.maximum_distance = maximumDistance(size);
  const std::array<Real, 3> local_minimum = {
      Real{-0.5} * size[0], Real{-0.5} * size[1], Real{-0.5} * size[2]};
  const std::array<Real, 3> local_maximum = {
      Real{0.5} * size[0], Real{0.5} * size[1], Real{0.5} * size[2]};
  result.bender_boundary_map = createBoxBoundaryMap(
      local_minimum, local_maximum, map_parameters.support_radius,
      map_parameters.particle_radius, map_parameters.resolution,
      map_parameters.simulation_2d, map_parameters.thickness, true,
      {1, 1, 1, 1, 1, 1}, map_parameters.kernel_method);
  result.akinci_boundary_particles = sampleBoxBoundary(
      local_minimum, local_maximum, Real{2} * map_parameters.particle_radius,
      map_parameters.simulation_2d);
  return result;
}

RigidBoundaryBody SceneLoader::createSampledRigidBoundaryBody(
    SampledRigidBodyGeometry geometry, Real density,
    const RigidBodyParameters &rigid_body) {
  RigidBoundaryBody result;
  result.bender_boundary_map = std::move(geometry.boundary_map);
  result.position = rigid_body.position;
  result.rotation = rigid_body.rotation;
  result.velocity = rigid_body.velocity;
  result.angular_velocity = rigid_body.angular_velocity;
  result.dynamic = true;
  result.inverse_mass = Real{1} / (density * geometry.volume);
  std::array<Real, 9> inertia;
  for (std::size_t entry = 0; entry < inertia.size(); ++entry) {
    inertia[entry] = density * geometry.inertia_per_unit_density[entry];
  }
  result.local_inverse_inertia = inverseMatrix(inertia);
  Real maximum_squared_distance = Real{0};
  for (int x = 0; x < 2; ++x) {
    for (int y = 0; y < 2; ++y) {
      for (int z = 0; z < 2; ++z) {
        const Real point[3] = {x == 0 ? result.bender_boundary_map.box_min[0]
                                      : result.bender_boundary_map.box_max[0],
                               y == 0 ? result.bender_boundary_map.box_min[1]
                                      : result.bender_boundary_map.box_max[1],
                               z == 0 ? result.bender_boundary_map.box_min[2]
                                      : result.bender_boundary_map.box_max[2]};
        maximum_squared_distance = std::max(
            maximum_squared_distance,
            point[0] * point[0] + point[1] * point[1] + point[2] * point[2]);
      }
    }
  }
  result.maximum_distance = std::sqrt(maximum_squared_distance);
  result.bender_boundary_map.contact_geometry_kind = 1;
  result.akinci_boundary_particles =
      result.bender_boundary_map.contact_local_points;
  return result;
}

std::unique_ptr<BoundaryModel>
SceneLoader::createBenderBoundary(std::vector<RigidBoundaryBody> bodies,
                                  std::int64_t fluid_particle_count,
                                  bool simulation_2d) {
  return std::make_unique<BoundaryModelBender2019>(std::move(bodies),
                                                   fluid_particle_count,
                                                   simulation_2d);
}

std::unique_ptr<Simulation>
SceneLoader::createSimulation(FluidInitialState fluid,
                              std::unique_ptr<BoundaryModel> boundary_model,
                              const SimulationParameters &simulation_parameters,
                              Real initial_time_step_size, bool simulation_2d) {
  return std::make_unique<Simulation>(
      std::move(fluid.positions), std::move(fluid.velocities),
      std::move(fluid.volumes), std::move(boundary_model),
      simulation_parameters, initial_time_step_size, simulation_2d);
}

} // namespace hagelslag
