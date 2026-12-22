#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <omp.h>

#include "hagelslag/boundaries/_bender_boundary.h"
#include "hagelslag/boundaries/_bender_boundary_map.h"
#include "hagelslag/boundaries/_boundary_model_akinci2012.h"
#include "hagelslag/boundaries/_boundary_no_slip.h"
#include "hagelslag/boundaries/_rigid_contact_solver.h"
#include "hagelslag/boundaries/_wall_face.h"
#include "hagelslag/forces/viscosity/_viscosity_bender2017.h"
#include "hagelslag/forces/viscosity/_viscosity_takahashi2015.h"
#include "hagelslag/forces/viscosity/_viscosity_standard.h"
#include "hagelslag/forces/viscosity/_viscosity_state.h"
#include "hagelslag/forces/vorticity/_vorticity_state.h"
#include "hagelslag/geometry/_signed_distance_geometry.h"
#include "hagelslag/sim/_scene_loader.h"
#include "hagelslag/solvers/dfsph/_dfsph_simulation_factory.h"
#include "hagelslag/solvers/dfsph/_time_step_dfsph.h"
#include "hagelslag/solvers/sph/_gradient_correction.h"
#include "hagelslag/solvers/sph/_kernels.h"
#include "hagelslag/solvers/sph/_neighbor_iteration.h"
#include "hagelslag/solvers/sph/_parallel.h"
#include "hagelslag/solvers/sph/_time_step.h"

namespace {

using hagelslag::DamBreakSceneParameters;
using hagelslag::DFSPHParameters;
using hagelslag::Real;
using hagelslag::Simulation;

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

void requireNear(Real actual, Real expected, Real tolerance,
                 const std::string &message) {
  require(std::abs(actual - expected) <= tolerance, message);
}

DamBreakSceneParameters uniformScene(bool simulation_2d, bool bender_boundary) {
  DamBreakSceneParameters scene;
  scene.domain_maximum = {Real{1}, Real{1},
                          simulation_2d ? Real{0.2} : Real{1}};
  scene.fluid_minimum = {Real{0.15}, Real{0.15},
                         simulation_2d ? Real{0.01} : Real{0.15}};
  scene.fluid_maximum = {Real{0.85}, Real{0.85},
                         simulation_2d ? Real{0.19} : Real{0.85}};
  scene.has_fluid_minimum = true;
  scene.has_fluid_maximum = true;
  scene.simulation_parameters.particle_diameter = Real{0.1};
  scene.simulation_parameters.rest_density = Real{1000};
  scene.simulation_parameters.gravity[0] = Real{0};
  scene.simulation_parameters.gravity[1] = Real{0};
  scene.simulation_parameters.gravity[2] = Real{0};
  scene.initial_time_step_size = Real{0.001};
  scene.simulation_2d = simulation_2d;
  scene.boundary_map_resolution = simulation_2d
                                      ? std::array<std::int32_t, 3>{10, 10, 1}
                                      : std::array<std::int32_t, 3>{10, 10, 10};
  scene.boundary_handling_method =
      bender_boundary ? hagelslag::BoundaryHandlingMethod::Bender2019
                      : hagelslag::BoundaryHandlingMethod::Akinci2012;
  return scene;
}

std::unique_ptr<Simulation> createDFSPH(DamBreakSceneParameters scene) {
  DFSPHParameters parameters;
  parameters.maximum_pressure_iterations = 30;
  parameters.maximum_divergence_iterations = 30;
  return hagelslag::DFSPHSimulationFactory::create(scene, {}, parameters);
}

void testCubicKernel() {
  const Real h = Real{0.1};
  const Real pi = Real{3.14159265358979323846};
  requireNear(hagelslag::CubicKernel::W(Real{0}, h), Real{8} / (pi * h * h * h),
              Real{2.0e-3}, "cubic kernel value at the origin");
  requireNear(hagelslag::CubicKernel::W(Real{0.5} * h, h),
              Real{2} / (pi * h * h * h), Real{2.0e-3},
              "cubic kernel value at half support");
  requireNear(hagelslag::CubicKernel::W(h, h), Real{0}, Real{1.0e-6},
              "cubic kernel support cutoff");
  Real positive_gradient[3];
  Real negative_gradient[3];
  const Real positive[3] = {Real{0.025}, Real{0}, Real{0}};
  const Real negative[3] = {-positive[0], Real{0}, Real{0}};
  hagelslag::CubicKernel::gradW(positive, h, positive_gradient);
  hagelslag::CubicKernel::gradW(negative, h, negative_gradient);
  require(positive_gradient[0] < Real{0},
          "kernel gradient must point toward decreasing distance");
  for (int component = 0; component < 3; ++component) {
    requireNear(positive_gradient[component], -negative_gradient[component],
                Real{2.0e-4}, "kernel gradient antisymmetry");
  }
}

void testSignedDistanceGeometry() {
  const hagelslag::SphereGeometry sphere({Real{0}, Real{0}, Real{2}}, Real{1});
  const Real center[3] = {Real{0}, Real{0}, Real{2}};
  const Real edge[3] = {Real{1}, Real{0}, Real{2}};
  const Real planar_center[3] = {Real{0}, Real{0}, Real{50}};
  requireNear(sphere.signedDistance(center), Real{-1}, Real{1.0e-6},
              "sphere center signed distance");
  requireNear(sphere.signedDistance(edge), Real{0}, Real{1.0e-6},
              "sphere surface signed distance");
  requireNear(sphere.signedDistance2D(planar_center), Real{-1}, Real{1.0e-6},
              "2D sphere distance must ignore z");

  const auto first = std::make_shared<hagelslag::SphereGeometry>(
      std::array<Real, 3>{Real{-0.5}, Real{0}, Real{0}}, Real{1});
  const auto second = std::make_shared<hagelslag::SphereGeometry>(
      std::array<Real, 3>{Real{0.5}, Real{0}, Real{0}}, Real{1});
  const hagelslag::BooleanGeometry union_geometry(
      first, second, hagelslag::BooleanOperation::Union);
  const Real origin[3] = {Real{0}, Real{0}, Real{0}};
  require(union_geometry.signedDistance(origin) < Real{0},
          "boolean union must contain the shared interior");
}

void testAkinciVolumes() {
  const Real positions[] = {Real{0}, Real{0},   Real{0}, Real{0.1}, Real{0},
                            Real{0}, Real{0.2}, Real{0}, Real{0}};
  Real volumes[3] = {};
  hagelslag::computeAkinciBoundaryVolumes(
      positions, 3, Real{0.2}, true, hagelslag::KernelMethod::Cubic, volumes);
  for (Real volume : volumes) {
    require(std::isfinite(volume) && volume > Real{0},
            "Akinci boundary volumes must be positive and finite");
    require(volume <= Real{3.14159265358979323846} * Real{0.04},
            "Akinci boundary volume must not exceed the support disk");
  }
  const Real self_kernel = hagelslag::SimulationKernel::W(
      Real{0}, Real{0.2}, true, hagelslag::KernelMethod::Cubic);
  const Real neighbor_kernel = hagelslag::SimulationKernel::W(
      Real{0.1}, Real{0.2}, true, hagelslag::KernelMethod::Cubic);
  requireNear(volumes[0], Real{1} / (self_kernel + neighbor_kernel),
              Real{1.0e-5} * volumes[0],
              "Akinci endpoint volume must include its boundary neighbor");
  requireNear(volumes[1], Real{1} / (self_kernel + Real{2} * neighbor_kernel),
              Real{1.0e-5} * volumes[1],
              "Akinci interior volume must include both boundary neighbors");
}

void testStandardViscosityFluidTerm(bool simulation_2d) {
  const Real support_radius = Real{0.1};
  const Real positions[6] = {Real{0},    Real{0}, Real{0},
                             Real{0.05}, Real{0}, Real{0}};
  const Real velocities[6] = {Real{1}, Real{0}, Real{0},
                              Real{0}, Real{0}, Real{0}};
  const Real densities[2] = {Real{900}, Real{800}};
  const Real volumes[2] = {Real{0.001}, Real{0.0012}};
  const bool active[2] = {true, true};
  const std::int64_t offsets[3] = {0, 1, 2};
  const unsigned int indices[2] = {1, 0};
  const std::int64_t boundary_offsets[3] = {0, 0, 0};
  Real gradients[6] = {};
  for (std::int64_t particle = 0; particle < 2; ++particle) {
    const std::int64_t neighbor = 1 - particle;
    const Real displacement[3] = {
        positions[3 * particle] - positions[3 * neighbor], Real{0}, Real{0}};
    Real gradient[3];
    hagelslag::SimulationKernel::gradW(displacement, support_radius, gradient,
                                       simulation_2d,
                                       hagelslag::KernelMethod::Cubic);
    for (int component = 0; component < 3; ++component)
      gradients[3 * particle + component] =
          volumes[neighbor] * gradient[component];
  }

  hagelslag::FluidModelView fluid;
  fluid.positions = positions;
  fluid.velocities = velocities;
  fluid.densities = densities;
  fluid.volumes = volumes;
  fluid.active = active;
  fluid.capacity = 2;
  fluid.active_count = 2;
  fluid.density0 = Real{1000};
  fluid.support_radius = support_radius;
  fluid.sim2d = simulation_2d;
  fluid.neighborhood = {.fluid_neighbor_offsets = offsets,
                        .fluid_neighbor_indices = indices,
                        .fluid_volume_gradient = gradients,
                        .boundary_neighbor_offsets = boundary_offsets,
                        .particle_count = 2};
  hagelslag::SimulationParameters parameters;
  parameters.viscosity = Real{0.01};
  parameters.boundary_viscosity = Real{0};
  Real acceleration[6] = {};
  hagelslag::applyViscosityStandardReplay(fluid, parameters, acceleration);

  const Real displacement = positions[0] - positions[3];
  const Real projected_velocity =
      (velocities[0] - velocities[3]) * displacement;
  const Real dimension_factor = simulation_2d ? Real{8} : Real{10};
  // Volume weighted, with no density ratio, so the pair forces are equal and
  // opposite whatever the two density estimates are.
  const Real expected = dimension_factor * parameters.viscosity *
                        projected_velocity /
                        (displacement * displacement +
                         Real{0.01} * support_radius * support_radius) *
                        gradients[0];
  requireNear(acceleration[0], expected,
              std::max(Real{1.0e-5}, std::abs(expected) * Real{2.0e-5}),
              simulation_2d ? "2D standard viscosity coefficient"
                            : "3D standard viscosity coefficient");
}

void testStandardViscosityAkinciBoundaryTerm() {
  const Real support_radius = Real{0.1};
  const Real positions[3] = {Real{0.05}, Real{0}, Real{0}};
  const Real velocities[3] = {Real{1}, Real{0}, Real{0}};
  const Real densities[1] = {Real{900}};
  const Real volumes[1] = {Real{0.001}};
  const bool active[1] = {true};
  const Real boundary_positions[3] = {Real{0}, Real{0}, Real{0}};
  const Real boundary_velocities[3] = {Real{0}, Real{0}, Real{0}};
  const Real boundary_volumes[1] = {Real{0.0015}};
  const std::int64_t fluid_offsets[2] = {0, 0};
  const std::int64_t boundary_offsets[2] = {0, 1};
  const unsigned int boundary_indices[1] = {0};

  hagelslag::FluidModelView fluid;
  fluid.positions = positions;
  fluid.velocities = velocities;
  fluid.densities = densities;
  fluid.volumes = volumes;
  fluid.active = active;
  fluid.boundary_positions = boundary_positions;
  fluid.boundary_velocities = boundary_velocities;
  fluid.boundary_volumes = boundary_volumes;
  fluid.capacity = 1;
  fluid.active_count = 1;
  fluid.boundary_count = 1;
  fluid.boundary_body_count = 1;
  fluid.boundary_representation =
      hagelslag::BoundaryRepresentation::ParticleSamples;
  fluid.density0 = Real{1000};
  fluid.support_radius = support_radius;
  fluid.neighborhood = {.fluid_neighbor_offsets = fluid_offsets,
                        .boundary_neighbor_offsets = boundary_offsets,
                        .boundary_neighbor_indices = boundary_indices,
                        .particle_count = 1};
  hagelslag::SimulationParameters parameters;
  parameters.viscosity = Real{0};
  parameters.boundary_viscosity = Real{0.02};
  Real acceleration[3] = {};
  hagelslag::applyViscosityStandardReplay(fluid, parameters, acceleration);

  Real gradient[3];
  hagelslag::SimulationKernel::gradW(positions, support_radius, gradient, false,
                                     hagelslag::KernelMethod::Cubic);
  const Real distance_squared = positions[0] * positions[0];
  const Real expected =
      Real{10} * parameters.boundary_viscosity *
      boundary_volumes[0] * positions[0] /
      (distance_squared + Real{0.01} * support_radius * support_radius) *
      gradient[0];
  requireNear(acceleration[0], expected,
              std::max(Real{1.0e-5}, std::abs(expected) * Real{2.0e-5}),
              "Akinci standard boundary viscosity coefficient");
}

// Adami, Hu & Adams (2012): a wall sample carries v_b = 2 v_wall - vtilde_b
// for the viscous stencil, with vtilde_b the Shepard average of the fluid
// velocities around it.  Two fluid particles at equal distance from one wall
// sample must therefore mirror to exactly twice the wall velocity minus their
// mean, and a sample no fluid can see must keep the wall's own velocity.
void testAdamiNoSlipWallVelocities() {
  const Real support_radius = Real{0.1};
  // Two fluid particles straddling sample 0 at equal range; sample 1 sits far
  // enough away that no fluid reaches it.
  const Real positions[6] = {Real{-0.03}, Real{0.02}, Real{0},
                             Real{0.03},  Real{0.02}, Real{0}};
  const Real velocities[6] = {Real{0.4}, Real{0}, Real{0},
                              Real{1.0}, Real{0}, Real{0}};
  const Real densities[2] = {Real{1000}, Real{1000}};
  const Real volumes[2] = {Real{0.001}, Real{0.001}};
  const bool active[2] = {true, true};
  const Real boundary_positions[6] = {Real{0}, Real{0},   Real{0},
                                      Real{0}, Real{5.0}, Real{0}};
  const Real wall_velocities[6] = {Real{2}, Real{0}, Real{0},
                                   Real{7}, Real{0}, Real{0}};
  const Real boundary_volumes[2] = {Real{0.0015}, Real{0.0015}};
  const std::int64_t fluid_offsets[3] = {0, 0, 0};
  // Both fluid particles neighbour sample 0 only.
  const std::int64_t boundary_offsets[3] = {0, 1, 2};
  const unsigned int boundary_indices[2] = {0, 0};

  hagelslag::FluidModelView fluid;
  fluid.positions = positions;
  fluid.velocities = velocities;
  fluid.densities = densities;
  fluid.volumes = volumes;
  fluid.active = active;
  fluid.boundary_positions = boundary_positions;
  fluid.boundary_velocities = wall_velocities;
  fluid.boundary_volumes = boundary_volumes;
  fluid.capacity = 2;
  fluid.active_count = 2;
  fluid.boundary_count = 2;
  fluid.boundary_body_count = 1;
  fluid.boundary_representation =
      hagelslag::BoundaryRepresentation::ParticleSamples;
  fluid.density0 = Real{1000};
  fluid.support_radius = support_radius;
  fluid.kernel_method = hagelslag::KernelMethod::Cubic;
  fluid.neighborhood = {.fluid_neighbor_offsets = fluid_offsets,
                        .boundary_neighbor_offsets = boundary_offsets,
                        .boundary_neighbor_indices = boundary_indices,
                        .particle_count = 2};

  hagelslag::BoundaryNoSlipVelocities no_slip;
  no_slip.update(fluid, wall_velocities, 2);
  const Real *mirrored = no_slip.velocities();
  require(mirrored != nullptr, "Adami mirror produced no velocities");

  // Equal kernel weights, so vtilde = (0.4 + 1.0)/2 = 0.7 and v_b = 4 - 0.7.
  requireNear(mirrored[0], Real{2} * Real{2} - Real{0.7}, Real{1.0e-5},
              "Adami mirrored wall velocity");
  requireNear(mirrored[1], Real{0}, Real{1.0e-6},
              "Adami mirror leaves the tangent-free component alone");
  // Unreached sample keeps the wall velocity rather than mirroring noise.
  requireNear(mirrored[3], Real{7}, Real{1.0e-6},
              "unreached wall sample keeps its own velocity");

  // And the viscous term must consume the mirror, at the fluid viscosity
  // rather than the boundary coefficient, once it is available.
  fluid.boundary_noslip_velocities = mirrored;
  // Set by the boundary model in a real scene; this view is built by hand.
  fluid.boundary_no_slip = true;
  hagelslag::SimulationParameters parameters;
  parameters.viscosity = Real{0.02};
  parameters.boundary_viscosity = Real{0};
  Real acceleration[6] = {};
  hagelslag::applyViscosityStandardReplay(fluid, parameters, acceleration);
  require(std::abs(acceleration[0]) > Real{1.0e-9},
          "no-slip wall must act even with boundary_viscosity = 0");
}

std::array<Real, 4> queryBoxBoundary(bool solid_inside, Real x) {
  const auto boundary_map = hagelslag::createBoxBoundaryMap(
      {Real{-0.5}, Real{-0.5}, Real{-0.5}}, {Real{0.5}, Real{0.5}, Real{0.5}},
      Real{0.2}, Real{0.05}, {8, 8, 8}, false, Real{0}, solid_inside,
      {1, 1, 1, 1, 1, 1}, hagelslag::KernelMethod::Cubic);
  const Real body_position[3] = {};
  const Real body_rotation[9] = {Real{1}, Real{0}, Real{0}, Real{0}, Real{1},
                                 Real{0}, Real{0}, Real{0}, Real{1}};
  const Real body_velocity[3] = {};
  const Real body_angular_velocity[3] = {};
  const std::int32_t cell_offsets[2] = {
      0, static_cast<std::int32_t>(boundary_map.cells.size() / 32)};
  const std::int32_t node_offsets[2] = {
      0, static_cast<std::int32_t>(boundary_map.signed_distance.size())};
  const std::int32_t solid[1] = {solid_inside ? 1 : 0};
  const hagelslag::BenderBoundaryBatchView batch{
      1,
      body_position,
      body_rotation,
      body_velocity,
      body_angular_velocity,
      boundary_map.box_min.data(),
      boundary_map.box_max.data(),
      boundary_map.domain_min.data(),
      boundary_map.domain_max.data(),
      boundary_map.resolution.data(),
      boundary_map.cell_size.data(),
      boundary_map.inverse_cell_size.data(),
      cell_offsets,
      boundary_map.cells.data(),
      node_offsets,
      boundary_map.signed_distance.data(),
      boundary_map.boundary_volume.data(),
      &boundary_map.support_radius,
      &boundary_map.particle_radius,
      &boundary_map.thickness,
      solid,
      boundary_map.closed_faces.data()};
  Real position[3] = {x, Real{0}, Real{0}};
  Real velocity[3] = {};
  const bool active[1] = {true};
  Real boundary_position[3] = {};
  Real boundary_volume[1] = {};
  Real boundary_velocity[3] = {};
  Real diagnostics[32] = {};
  Real boundary_surface_distance[1] = {};
  hagelslag::computeBenderBoundaryStateBatchedReplay(
      position, velocity, active, 1, 1, batch, boundary_position,
      boundary_volume, boundary_velocity, boundary_surface_distance,
      diagnostics);
  return {boundary_position[0], boundary_position[1], boundary_position[2],
          boundary_volume[0]};
}

void testBenderBoundaryOrientation() {
  const auto container_contact = queryBoxBoundary(false, Real{0.45});
  require(container_contact[3] > Real{0},
          "container must couple a particle near its interior wall");
  require(container_contact[0] > Real{0.45},
          "container contact point must lie toward the enclosing wall");

  const auto solid_contact = queryBoxBoundary(true, Real{0.55});
  require(solid_contact[3] > Real{0},
          "solid body must couple a particle near its exterior wall");
  require(solid_contact[0] < Real{0.55},
          "solid contact point must lie toward the body surface");
}

void testInitializationAndFactors(bool simulation_2d) {
  std::unique_ptr<Simulation> simulation =
      createDFSPH(uniformScene(simulation_2d, true));
  const auto &fluid = simulation->fluidModel();
  const std::int64_t particle_count = fluid.particleCount();
  const int dimension = simulation_2d ? 2 : 3;
  const Real diameter = simulation->parameters().particle_diameter;
  const Real expected_volume =
      simulation_2d ? diameter * diameter : diameter * diameter * diameter;
  Real interior_density_sum = Real{0};
  std::int64_t interior_count = 0;
  for (std::int64_t particle = 0; particle < particle_count; ++particle) {
    requireNear(fluid.volumes()[particle], expected_volume, Real{2.0e-6},
                "effective particle volume");
    if (simulation_2d) {
      requireNear(fluid.positions()[3 * particle + 2], Real{0}, Real{1.0e-7},
                  "2D particle must remain on the simulation plane");
    }
    bool interior = true;
    for (int axis = 0; axis < dimension; ++axis) {
      const Real coordinate = fluid.positions()[3 * particle + axis];
      interior = interior && coordinate > Real{0.4} && coordinate < Real{0.6};
    }
    if (interior) {
      interior_density_sum += fluid.densities()[particle];
      ++interior_count;
    }
  }
  require(interior_count > 0, "uniform scene must contain interior particles");
  const Real density_percent =
      Real{0.1} * interior_density_sum / static_cast<Real>(interior_count);
  requireNear(density_percent, Real{100}, Real{0.2},
              "a lattice with full-cell particle mass starts at rest density");

  const auto &data =
      static_cast<const hagelslag::TimeStepDFSPH &>(simulation->timeStep())
          .simulationData();
  for (Real factor : data.factors()) {
    require(std::isfinite(factor) && factor >= Real{0},
            "DFSPH factors must be finite and nonnegative");
  }
  for (int step = 0; step < 4; ++step)
    simulation->step();
  Real compression_sum = Real{0};
  for (std::int64_t particle = 0; particle < particle_count; ++particle) {
    require(std::isfinite(fluid.densities()[particle]),
            "density must remain finite");
    compression_sum +=
        std::max(fluid.densities()[particle] - Real{1000}, Real{0});
  }
  const Real compression_percent =
      Real{100} * compression_sum /
      (Real{1000} * static_cast<Real>(particle_count));
  require(compression_percent <= Real{0.01},
          "average positive density error must satisfy the percent tolerance");
}

void testCFLIncludesRigidBodyVelocity() {
  const Real fluid_velocity[3] = {Real{0}, Real{0}, Real{0}};
  const Real acceleration[3] = {Real{0}, Real{0}, Real{0}};
  const bool active[1] = {true};
  hagelslag::SimulationParameters parameters;
  parameters.particle_diameter = Real{0.1};
  parameters.cfl_factor = Real{0.5};
  parameters.minimum_time_step_size = Real{1.0e-5};
  parameters.maximum_time_step_size = Real{0.1};
  Real time_step_size = Real{0.1};
  Real diagnostics[32] = {};
  hagelslag::updateTimeStepSizeCFL(fluid_velocity, acceleration, active, 1,
                                   Real{400}, Real{0.1}, parameters,
                                   &time_step_size, diagnostics);
  require(time_step_size <= Real{0.0025} + Real{1.0e-7},
          "CFL must include moving rigid-body velocity");
}

void testAkinciCFLUsesSampleVelocitiesAndPlanarKinematics() {
  const int previous_thread_count = omp_get_max_threads();
  omp_set_num_threads(1);
  hagelslag::RigidBoundaryBody body;
  body.dynamic = true;
  body.velocity = {Real{3}, Real{0}, Real{9}};
  body.angular_velocity = {Real{8}, Real{7}, Real{2}};
  body.akinci_boundary_particles = {Real{1},  Real{0}, Real{0},
                                    Real{-1}, Real{0}, Real{0}};
  std::vector<hagelslag::RigidBoundaryBody> bodies;
  bodies.push_back(std::move(body));
  hagelslag::BoundaryModelAkinci2012 boundary(
      std::move(bodies), Real{2.1}, true, hagelslag::KernelMethod::Cubic);
  requireNear(boundary.maximumPointVelocitySquared(), Real{13}, Real{1.0e-6},
              "Akinci CFL must use actual boundary sample velocities");
  requireNear(boundary.bodyVelocities()[2], Real{0}, Real{0},
              "2D rigid-body translation must remain in the XY plane");
  requireNear(boundary.bodyAngularVelocities()[0], Real{0}, Real{0},
              "2D rigid-body rotation must be about the Z axis");
  requireNear(boundary.bodyAngularVelocities()[1], Real{0}, Real{0},
              "2D rigid-body rotation must be about the Z axis");
  omp_set_num_threads(std::min(4, std::max(2, previous_thread_count)));
  boundary.beginFluidStep();
  hagelslag::FluidModelView view{};
  boundary.addToFluidModelView(view);
  require(view.force_thread_stride == omp_get_max_threads(),
          "reaction buffers must follow runtime OpenMP team-size changes");
  omp_set_num_threads(previous_thread_count);
}

void testBenderContactsDoNotSatisfyDFSPHDeficiencyCount() {
  const Real position[3] = {};
  const Real volume[1] = {Real{1}};
  const Real boundary_position[3] = {Real{0.1}, Real{0}, Real{0}};
  const Real boundary_volume[1] = {Real{1}};
  const bool active[1] = {true};
  const std::int64_t fluid_offsets[2] = {0, 0};
  const std::int64_t boundary_offsets[2] = {0, 1};
  const unsigned int boundary_indices[1] = {0};
  Real density[1] = {};
  Real neighbor_count[1] = {};
  Real gradient_storage[3] = {};
  Real boundary_gradient_storage[3] = {};
  hagelslag::FluidModelView fluid{};
  fluid.positions = position;
  fluid.volumes = volume;
  fluid.active = active;
  fluid.boundary_positions = boundary_position;
  fluid.boundary_volumes = boundary_volume;
  fluid.capacity = fluid.active_count = fluid.boundary_count =
      fluid.boundary_body_count = 1;
  fluid.support_radius = Real{1};
  fluid.neighborhood.fluid_neighbor_offsets = fluid_offsets;
  fluid.neighborhood.boundary_neighbor_offsets = boundary_offsets;
  fluid.neighborhood.boundary_neighbor_indices = boundary_indices;

  fluid.boundary_representation = hagelslag::BoundaryRepresentation::VolumeMap;
  hagelslag::computeDensitiesAndNeighborhoodDataReplay(
      fluid, density, neighbor_count, gradient_storage, nullptr,
      boundary_gradient_storage);
  requireNear(neighbor_count[0], Real{0}, Real{0},
              "Bender volume contacts are not point-set neighbors");

  fluid.boundary_representation =
      hagelslag::BoundaryRepresentation::ParticleSamples;
  hagelslag::computeDensitiesAndNeighborhoodDataReplay(
      fluid, density, neighbor_count, gradient_storage, nullptr,
      boundary_gradient_storage);
  requireNear(neighbor_count[0], Real{1}, Real{0},
              "Akinci samples must count as point-set neighbors");
}

void testSelectedViscosityWorkspaceOwnership() {
  constexpr std::int64_t particle_count = 17;
  hagelslag::ViscosityState disabled(hagelslag::ViscosityMethod::Disabled,
                                     particle_count);
  require(disabled.allocatedRealCount() == 0,
          "disabled viscosity must not allocate implicit solver workspace");

  hagelslag::ViscosityState standard(hagelslag::ViscosityMethod::Standard,
                                     particle_count);
  require(standard.allocatedRealCount() == 0,
          "standard viscosity must not allocate implicit solver workspace");

  hagelslag::ViscosityState bender(hagelslag::ViscosityMethod::Bender2017,
                                   particle_count);
  require(bender.allocatedRealCount() == 51 * particle_count,
          "Bender 2017 must own only its 51-real particle workspace");
  require(bender.view().method() == hagelslag::ViscosityMethod::Bender2017 &&
              bender.historyRealCount() == 0,
          "Bender 2017 selection must expose only Bender state");

  hagelslag::ViscosityState weiler(hagelslag::ViscosityMethod::Weiler2018,
                                   particle_count);
  require(weiler.allocatedRealCount() == 30 * particle_count,
          "Weiler 2018 must own only its 30-real particle workspace");
  require(weiler.view().method() == hagelslag::ViscosityMethod::Weiler2018 &&
              weiler.historyRealCount() == 3 * particle_count,
          "Weiler 2018 selection must expose its persistent history");
}

// Reproduces the "Rotating Cubes" experiment (Westhofen, Jeske & Bender,
// SCA 2023, Sec. 6, Fig. 6): a particle-sampled cube placed in a rigid
// rotational velocity field v(x) = omega x (x - center), with only the
// Bender2017/Takahashi viscous force evaluated. A rigid rotation has zero
// strain rate everywhere, so the physically correct viscous acceleration is
// exactly zero. The paper reports that the plain (uncorrected) SPH gradient
// fails to reconstruct this at the cube's free surface -- where the
// neighbourhood is truncated -- introducing a spurious "ghost" viscous
// acceleration that disintegrates the cube; every correction method (KGC,
// MLS, RKPM) eliminates it, and the corrected cube "spins indefinitely while
// conserving angular momentum".
//
// This test checks the RKPM (gradient_correction) path two ways: the ghost
// acceleration at a corner particle (worst-case truncated neighbourhood) must
// nearly vanish, and -- the property the paper actually claims -- the total
// angular momentum the viscous impulse imparts must be zero to round-off,
// which only holds if the impulse's two constraint gradients use their own
// particles' correction matrices (Eq. 16's symmetric form; using J_i for both
// silently breaks the equal-and-opposite pairing and leaks momentum).
void testRotatingCubeTakahashi2015GradientCorrection() {
  // Large enough that a corner particle still has a well-posed local 6x6
  // strain-rate system. At 5 per axis a corner has so few neighbours that the
  // system is degenerate for *both* variants, which measures the fixture's
  // sampling rather than the correction.
  constexpr int kParticlesPerAxis = 9;
  constexpr std::int64_t particle_count =
      kParticlesPerAxis * kParticlesPerAxis * kParticlesPerAxis;
  const Real spacing = Real{0.1};
  // Same discretisation the scene uses (SceneLoader: h = 2d, precomputed
  // cubic); an ad-hoc h here changes the corner neighbourhood and with it
  // whether the local 6x6 system is well posed at all.
  const Real support_radius = Real{2} * spacing;
  const Real half_extent = Real{0.5} * spacing * (kParticlesPerAxis - 1);

  std::vector<Real> positions(3 * particle_count);
  std::vector<Real> velocities(3 * particle_count);
  std::vector<Real> densities(particle_count, Real{1000});
  std::vector<Real> volumes(particle_count, spacing * spacing * spacing);
  auto active_storage = std::make_unique<bool[]>(particle_count);
  std::fill_n(active_storage.get(), particle_count, true);

  // omega = (0, 0, omega_z): rotation about the cube's centre axis.
  const Real omega_z = Real{2.0};
  std::int64_t corner_particle = -1;
  for (int ix = 0; ix < kParticlesPerAxis; ++ix) {
    for (int iy = 0; iy < kParticlesPerAxis; ++iy) {
      for (int iz = 0; iz < kParticlesPerAxis; ++iz) {
        const std::int64_t p =
            (static_cast<std::int64_t>(ix) * kParticlesPerAxis + iy) *
                kParticlesPerAxis +
            iz;
        const Real x = ix * spacing - half_extent;
        const Real y = iy * spacing - half_extent;
        const Real z = iz * spacing - half_extent;
        positions[3 * p + 0] = x;
        positions[3 * p + 1] = y;
        positions[3 * p + 2] = z;
        // v = omega x r for omega = (0,0,omega_z): v = (-omega_z*y, omega_z*x, 0).
        velocities[3 * p + 0] = -omega_z * y;
        velocities[3 * p + 1] = omega_z * x;
        velocities[3 * p + 2] = Real{0};
        if (ix == 0 && iy == 0 && iz == 0)
          corner_particle = p;
      }
    }
  }
  require(corner_particle >= 0, "corner particle must be found");

  // Brute-force neighbourhood: fine at this particle count, and keeps the
  // test independent of the production neighbourhood search.
  std::vector<std::int64_t> offsets(particle_count + 1, 0);
  std::vector<unsigned int> indices;
  std::vector<Real> volume_gradients;
  for (std::int64_t i = 0; i < particle_count; ++i) {
    offsets[i] = static_cast<std::int64_t>(indices.size());
    for (std::int64_t j = 0; j < particle_count; ++j) {
      if (j == i)
        continue;
      Real disp[3];
      hagelslag::displacement(positions.data(), i, j, disp);
      const Real distance = std::sqrt(disp[0] * disp[0] + disp[1] * disp[1] +
                                      disp[2] * disp[2]);
      if (distance >= support_radius)
        continue;
      Real gradient[3];
      hagelslag::SimulationKernel::gradW(
          disp, support_radius, gradient, false,
          hagelslag::KernelMethod::PrecomputedCubic);
      indices.push_back(static_cast<unsigned int>(j));
      volume_gradients.push_back(volumes[j] * gradient[0]);
      volume_gradients.push_back(volumes[j] * gradient[1]);
      volume_gradients.push_back(volumes[j] * gradient[2]);
    }
  }
  offsets[particle_count] = static_cast<std::int64_t>(indices.size());

  hagelslag::FluidModelView fluid;
  fluid.positions = positions.data();
  fluid.velocities = velocities.data();
  fluid.densities = densities.data();
  fluid.volumes = volumes.data();
  fluid.active = active_storage.get();
  fluid.capacity = particle_count;
  fluid.active_count = particle_count;
  fluid.density0 = Real{1000};
  fluid.support_radius = support_radius;
  fluid.sim2d = false;
  fluid.kernel_method = hagelslag::KernelMethod::PrecomputedCubic;
  fluid.neighborhood = {.fluid_neighbor_offsets = offsets.data(),
                        .fluid_neighbor_indices = indices.data(),
                        .fluid_volume_gradient = volume_gradients.data(),
                        .particle_count = particle_count};

  // Densities must come from the same kernel sum the solver assumes, not a
  // uniform rho0 placeholder: Bender2017 divides by rho_i throughout, so a
  // fabricated density that disagrees with this sampling makes the local 6x6
  // systems inconsistent (degenerate at the corners) and would test the
  // fixture rather than the correction.
  std::vector<Real> neighbor_counts(particle_count, Real{0});
  hagelslag::computeDensitiesAndNeighborhoodDataReplay(
      fluid, densities.data(), neighbor_counts.data(),
      volume_gradients.data(), nullptr, nullptr);

  hagelslag::SimulationParameters parameters;
  parameters.viscosity = Real{0.1};
  // The solver's shipped tolerance. A much tighter one makes the *uncorrected*
  // fixed-point iteration run its full budget and diverge, which is a
  // different failure from the ghost force this test is about.
  // The viscous CG must converge: its residual is not a conservative force,
  // so a loose tolerance leaves a spurious impulse that is larger than the
  // effect under test (measured: |sum m a| = 3e2 at 1e-2, 7e-7 at 1e-10).
  parameters.maximum_viscosity_iterations = 200;
  parameters.maximum_viscosity_error = Real{1.0e-12};

  struct GhostForce {
    Real corner_magnitude;
    Real angular_momentum_rate; // |sum_i m_i * r_i x a_i|, zero if conserving
  };

  const auto measureGhostForce = [&](bool correction_enabled) -> GhostForce {
    std::vector<Real> correction_matrices;
    if (correction_enabled) {
      correction_matrices.resize(
          hagelslag::kCorrectionMatrixStride * particle_count);
      hagelslag::computeGradientCorrectionMatricesReplay(
          fluid, correction_matrices.data());
      fluid.gradient_correction_enabled = true;
      fluid.gradient_correction_matrices = correction_matrices.data();
    } else {
      fluid.gradient_correction_enabled = false;
      fluid.gradient_correction_matrices = nullptr;
    }
    std::vector<Real> accelerations(3 * particle_count, Real{0});
    hagelslag::ViscosityTakahashi2015State state;
    state.resize(particle_count);
    hagelslag::applyViscosityTakahashi2015Replay(
        fluid, parameters, Real{0.001}, accelerations.data(),
        state.workspace());

    const Real ax = accelerations[3 * corner_particle + 0];
    const Real ay = accelerations[3 * corner_particle + 1];
    const Real az = accelerations[3 * corner_particle + 2];

    // The cube is centred on the origin, so r_i is just the position.
    Real torque[3] = {Real{0}, Real{0}, Real{0}};
    for (std::int64_t i = 0; i < particle_count; ++i) {
      const Real mass = fluid.density0 * volumes[i];
      const Real *r = positions.data() + 3 * i;
      const Real *a = accelerations.data() + 3 * i;
      torque[0] += mass * (r[1] * a[2] - r[2] * a[1]);
      torque[1] += mass * (r[2] * a[0] - r[0] * a[2]);
      torque[2] += mass * (r[0] * a[1] - r[1] * a[0]);
    }
    return {std::sqrt(ax * ax + ay * ay + az * az),
            std::sqrt(torque[0] * torque[0] + torque[1] * torque[1] +
                      torque[2] * torque[2])};
  };

  const GhostForce uncorrected = measureGhostForce(false);
  const GhostForce corrected = measureGhostForce(true);

  // The velocity field's own scale (omega*half_extent) makes "small" and
  // "not small" concrete for this test's geometry and viscosity coefficient.
  const Real velocity_scale = omega_z * half_extent;
  require(std::isfinite(uncorrected.corner_magnitude) &&
              uncorrected.corner_magnitude > Real{0.05} * velocity_scale,
          "uncorrected viscosity must show a ghost acceleration on a rigid "
          "rotation at a truncated (corner) neighbourhood, as Fig. 6 reports");
  // Eq. 39 makes this exact, not merely small: grad v_i = Omega * M * J_i^T,
  // and J_i = M^-1 with Eq. 30's matching m_j/rho_j weights collapses it to
  // the rotation generator Omega identically, so the strain rate -- and hence
  // the force -- is zero to round-off.
  require(std::isfinite(corrected.corner_magnitude) &&
              corrected.corner_magnitude <
                  Real{1.0e-7} * uncorrected.corner_magnitude,
          "RKPM-corrected viscosity must eliminate the ghost acceleration "
          "for an exactly reconstructable rigid rotation");

  // Angular momentum: the uncorrected model applies a net torque (this is the
  // drift that disintegrates the cube), the corrected one must not, to
  // round-off. The tolerance is relative to the uncorrected torque so it
  // scales with the test's geometry rather than being an absolute magic
  // number.
  require(uncorrected.angular_momentum_rate > Real{0},
          "uncorrected viscosity must impart a net torque on a rigid rotation");
  require(corrected.angular_momentum_rate <
              Real{1.0e-6} * uncorrected.angular_momentum_rate,
          "RKPM-corrected viscosity must conserve angular momentum: its two "
          "constraint gradients must use their own particles' correction "
          "matrices so the pairwise impulses stay equal and opposite");
}


// The curl of a rigid rotation v = omega x r is exactly 2*omega everywhere,
// including at a free surface. The uncorrected SPH curl cannot reproduce that
// where the neighbourhood is truncated (Westhofen, Jeske & Bender, SCA 2023,
// Fig. 4); the linear-consistent gradient must, since the field is linear.
// This covers the vorticity path of the correction, which the rotating-cube
// test does not touch.

// Sec. 5.1 / Fig. 3: the normal of an irregularly sampled flat boundary,
// n_i = sum_k Psi_k gradW_ik (Eq. 33), is wrong wherever the sampling is not
// perfectly regular, which is what tilts the boundary pressure force and makes
// a grid dropped on an inclined plane drift (Fig. 5). Replacing the kernel
// gradient with the corrected shape function (Eq. 32 -> Eq. 34) fits a plane
// through the boundary sampling exactly, so the normal comes back exact.
//
// This drives the shipped path -- computeGradientCorrectionMatricesReplay
// followed by correctBoundaryVolumeGradients, which rewrites the same cache
// the pressure solve reads.
void testCorrectedBoundaryNormalIsExact() {
  const Real spacing = Real{0.1};
  const Real support_radius = Real{2} * spacing;
  const Real volume = spacing * spacing * spacing;

  // Wall in the y = 0 plane, jittered in x/z so the sampling is irregular.
  std::vector<Real> wall;
  std::mt19937 rng(4);
  std::uniform_real_distribution<Real> jitter(Real{-0.35}, Real{0.35});
  for (int a = -5; a <= 5; ++a) {
    for (int b = -5; b <= 5; ++b) {
      wall.push_back(a * spacing + jitter(rng) * spacing);
      wall.push_back(Real{0});
      wall.push_back(b * spacing + jitter(rng) * spacing);
    }
  }
  const std::int64_t wall_count = static_cast<std::int64_t>(wall.size() / 3);
  std::vector<Real> wall_volumes(wall_count, volume);

  // A single fluid particle sitting one spacing above the wall: apart from
  // itself its neighbourhood is only boundary particles, as in the paper's
  // Grid Model.
  const Real position[3] = {Real{0}, spacing, Real{0}};
  const Real velocity[3] = {Real{0}, Real{0}, Real{0}};
  Real density = Real{1000};
  Real fluid_volume = volume;
  bool active = true;
  const std::int64_t fluid_offsets[2] = {0, 0};   // no fluid neighbours

  std::vector<std::int64_t> boundary_offsets = {0, wall_count};
  std::vector<unsigned int> boundary_indices(wall_count);
  for (std::int64_t k = 0; k < wall_count; ++k)
    boundary_indices[k] = static_cast<unsigned int>(k);
  std::vector<Real> boundary_gradient(3 * wall_count, Real{0});

  hagelslag::FluidModelView fluid;
  fluid.positions = position;
  fluid.velocities = velocity;
  fluid.densities = &density;
  fluid.volumes = &fluid_volume;
  fluid.active = &active;
  fluid.capacity = 1;
  fluid.active_count = 1;
  fluid.density0 = Real{1000};
  fluid.support_radius = support_radius;
  fluid.kernel_method = hagelslag::KernelMethod::PrecomputedCubic;
  fluid.boundary_positions = wall.data();
  fluid.boundary_volumes = wall_volumes.data();
  fluid.boundary_count = wall_count;
  fluid.boundary_representation =
      hagelslag::BoundaryRepresentation::ParticleSamples;
  fluid.neighborhood = {.fluid_neighbor_offsets = fluid_offsets,
                        .boundary_neighbor_offsets = boundary_offsets.data(),
                        .boundary_neighbor_indices = boundary_indices.data(),
                        .boundary_volume_gradient = boundary_gradient.data(),
                        .particle_count = 1};

  const auto normalAngleDegrees = [&](bool corrected) {
    // Uncorrected cache: V_k gradW_ik, exactly what the density pass stores.
    for (std::int64_t k = 0; k < wall_count; ++k) {
      Real dx[3], gradient[3];
      hagelslag::boundaryDisplacement(fluid, 0, k, dx);
      hagelslag::SimulationKernel::gradW(dx, support_radius, gradient, false,
                                         fluid.kernel_method);
      for (int c = 0; c < 3; ++c)
        boundary_gradient[3 * k + c] = wall_volumes[k] * gradient[c];
    }
    // The correction writes to its own buffer and must leave the plain cache
    // alone: the DFSPH factor and the density-change predictor read that one,
    // and Sec. 5.1 corrects only the pressure force.
    std::vector<Real> plain_before = boundary_gradient;
    std::vector<Real> corrected_gradient(3 * wall_count, Real{0});
    std::vector<Real> matrices(hagelslag::kCorrectionMatrixStride, Real{0});
    if (corrected) {
      hagelslag::computeGradientCorrectionMatricesReplay(fluid,
                                                         matrices.data());
      hagelslag::correctBoundaryVolumeGradients(fluid, matrices.data(),
                                                corrected_gradient.data());
      for (std::size_t entry = 0; entry < plain_before.size(); ++entry)
        require(plain_before[entry] == boundary_gradient[entry],
                "the boundary correction must not touch the plain gradient "
                "cache the density path reads");
    } else {
      corrected_gradient = boundary_gradient;
    }
    Real normal[3] = {Real{0}, Real{0}, Real{0}};
    for (std::int64_t k = 0; k < wall_count; ++k)
      for (int c = 0; c < 3; ++c)
        normal[c] += fluid.density0 * corrected_gradient[3 * k + c];
    const Real length = std::sqrt(normal[0] * normal[0] +
                                  normal[1] * normal[1] +
                                  normal[2] * normal[2]);
    require(length > Real{0}, "boundary normal must be non-degenerate");
    if (corrected) {
      // The wall samples all lie in one plane, so writing x_k - x_i as
      // t_k - h e_y with t_k in-plane and taking the y column of the
      // reproducing condition sum_k gradPhi_k (x) (x_k - x_i) = I leaves
      // sum_k gradPhi_k = -(1/h) e_y. So the corrected normal is pinned in
      // magnitude as well as direction: |n| = rho0 / h, with h the height
      // above the plane, independent of the sampling. That is the whole of
      // Sec. 5.1's "completely eliminates any non-physical drift or jumping"
      // -- every particle at a given height feels the identical force, so a
      // grid resting on the plane translates rigidly.
      const Real expected = fluid.density0 / position[1];
      require(std::abs(length - expected) <= Real{1.0e-5} * expected,
              "the corrected boundary normal must have magnitude rho0/height");
    }
    // The wall is the y = 0 plane, so the exact normal is +/- y.
    const Real cosine = std::abs(normal[1] / length);
    return std::acos(std::min(Real{1}, cosine)) * Real{180} /
           Real{3.14159265358979323846};
  };

  const Real uncorrected = normalAngleDegrees(false);
  const Real corrected = normalAngleDegrees(true);
  require(uncorrected > Real{1},
          "an irregularly sampled wall must tilt the uncorrected SPH normal");
  require(corrected < Real{1.0e-6},
          "the corrected boundary shape function fits the wall plane exactly, "
          "so the normal must be exact (Sec. 5.1, Fig. 3)");
}

void testVorticityCurlOfRigidRotationIsExact() {
  constexpr int kParticlesPerAxis = 9;
  constexpr std::int64_t particle_count =
      kParticlesPerAxis * kParticlesPerAxis * kParticlesPerAxis;
  const Real spacing = Real{0.1};
  const Real support_radius = Real{2} * spacing;
  const Real half_extent = Real{0.5} * spacing * (kParticlesPerAxis - 1);
  const Real omega_z = Real{2};

  std::vector<Real> positions(3 * particle_count);
  std::vector<Real> velocities(3 * particle_count);
  std::vector<Real> densities(particle_count, Real{1000});
  std::vector<Real> volumes(particle_count, spacing * spacing * spacing);
  auto active = std::make_unique<bool[]>(particle_count);
  std::fill_n(active.get(), particle_count, true);
  std::int64_t corner = -1;
  for (int ix = 0; ix < kParticlesPerAxis; ++ix)
    for (int iy = 0; iy < kParticlesPerAxis; ++iy)
      for (int iz = 0; iz < kParticlesPerAxis; ++iz) {
        const std::int64_t p =
            (static_cast<std::int64_t>(ix) * kParticlesPerAxis + iy) *
                kParticlesPerAxis + iz;
        const Real x = ix * spacing - half_extent;
        const Real y = iy * spacing - half_extent;
        positions[3 * p + 0] = x;
        positions[3 * p + 1] = y;
        positions[3 * p + 2] = iz * spacing - half_extent;
        velocities[3 * p + 0] = -omega_z * y;
        velocities[3 * p + 1] = omega_z * x;
        velocities[3 * p + 2] = Real{0};
        if (ix == 0 && iy == 0 && iz == 0)
          corner = p;
      }

  std::vector<std::int64_t> offsets(particle_count + 1, 0);
  std::vector<unsigned int> indices;
  std::vector<Real> volume_gradients;
  for (std::int64_t i = 0; i < particle_count; ++i) {
    offsets[i] = static_cast<std::int64_t>(indices.size());
    for (std::int64_t j = 0; j < particle_count; ++j) {
      if (j == i)
        continue;
      Real disp[3];
      hagelslag::displacement(positions.data(), i, j, disp);
      const Real distance = std::sqrt(disp[0] * disp[0] + disp[1] * disp[1] +
                                      disp[2] * disp[2]);
      if (distance >= support_radius)
        continue;
      Real gradient[3];
      hagelslag::SimulationKernel::gradW(disp, support_radius, gradient, false,
                                         hagelslag::KernelMethod::PrecomputedCubic);
      indices.push_back(static_cast<unsigned int>(j));
      for (int c = 0; c < 3; ++c)
        volume_gradients.push_back(volumes[j] * gradient[c]);
    }
  }
  offsets[particle_count] = static_cast<std::int64_t>(indices.size());

  hagelslag::FluidModelView fluid;
  fluid.positions = positions.data();
  fluid.velocities = velocities.data();
  fluid.densities = densities.data();
  fluid.volumes = volumes.data();
  fluid.active = active.get();
  fluid.capacity = particle_count;
  fluid.active_count = particle_count;
  fluid.density0 = Real{1000};
  fluid.support_radius = support_radius;
  fluid.kernel_method = hagelslag::KernelMethod::PrecomputedCubic;
  fluid.neighborhood = {.fluid_neighbor_offsets = offsets.data(),
                        .fluid_neighbor_indices = indices.data(),
                        .fluid_volume_gradient = volume_gradients.data(),
                        .particle_count = particle_count};
  std::vector<Real> neighbor_counts(particle_count, Real{0});
  hagelslag::computeDensitiesAndNeighborhoodDataReplay(
      fluid, densities.data(), neighbor_counts.data(), volume_gradients.data(),
      nullptr, nullptr);

  hagelslag::VorticityParameters parameters;
  parameters.method = hagelslag::VorticityMethod::Liu2021;
  // Leave the velocities untouched so the recorded vorticity is the curl of
  // the exact rigid field rather than of a refined one.
  parameters.refinement_coefficient = Real{0};

  const auto cornerCurlError = [&](bool correction_enabled) -> Real {
    std::vector<Real> correction_matrices;
    if (correction_enabled) {
      correction_matrices.resize(hagelslag::kCorrectionMatrixStride *
                                 particle_count);
      hagelslag::computeGradientCorrectionMatricesReplay(
          fluid, correction_matrices.data());
      fluid.gradient_correction_enabled = true;
      fluid.gradient_correction_matrices = correction_matrices.data();
    } else {
      fluid.gradient_correction_enabled = false;
      fluid.gradient_correction_matrices = nullptr;
    }
    std::vector<Real> working(velocities);
    hagelslag::VorticityState state(parameters.method, particle_count);
    hagelslag::applySelectedVorticityReplay(fluid, parameters, Real{0.001},
                                            working.data(), state.view());
    const Real *curl = state.historyValues();
    // Exact curl of omega x r is 2*omega, here (0, 0, 2*omega_z).
    const Real dx = curl[3 * corner + 0];
    const Real dy = curl[3 * corner + 1];
    const Real dz = curl[3 * corner + 2] - Real{2} * omega_z;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
  };

  const Real uncorrected = cornerCurlError(false);
  const Real corrected = cornerCurlError(true);
  require(uncorrected > Real{0.05} * Real{2} * omega_z,
          "uncorrected SPH curl must be wrong at a truncated neighbourhood");
  require(corrected < Real{1.0e-6} * Real{2} * omega_z,
          "linear-consistent curl must reproduce 2*omega exactly for a rigid "
          "rotation, at the free surface as well as inside");
}

void testVorticityRefinementLiu2021() {
  constexpr std::int64_t particle_count = 3;
  Real positions[9] = {Real{-0.1}, Real{0}, Real{0},   Real{0.1}, Real{0},
                       Real{0},    Real{0}, Real{0.1}, Real{0}};
  Real parallel_velocities[9] = {Real{0}, Real{-1}, Real{0}, Real{0}, Real{1},
                                 Real{0}, Real{-1}, Real{0}, Real{0}};
  Real replay_velocities[9];
  std::copy_n(parallel_velocities, 9, replay_velocities);
  const Real densities[3] = {Real{1000}, Real{1000}, Real{1000}};
  const Real volumes[3] = {Real{0.001}, Real{0.001}, Real{0.001}};
  const bool active[3] = {true, true, true};
  const std::int64_t offsets[4] = {0, 2, 4, 6};
  const unsigned int indices[6] = {1, 2, 0, 2, 0, 1};
  Real volume_gradients[18];
  for (std::int64_t particle = 0; particle < particle_count; ++particle) {
    for (std::int64_t edge = offsets[particle]; edge < offsets[particle + 1];
         ++edge) {
      const std::int64_t neighbor = indices[edge];
      const Real displacement[3] = {
          positions[3 * particle] - positions[3 * neighbor],
          positions[3 * particle + 1] - positions[3 * neighbor + 1], Real{0}};
      Real gradient[3];
      hagelslag::CubicKernel::gradW(displacement, Real{0.3}, gradient, true);
      for (int component = 0; component < 3; ++component)
        volume_gradients[3 * edge + component] =
            volumes[neighbor] * gradient[component];
    }
  }
  hagelslag::FluidModelView fluid;
  fluid.positions = positions;
  fluid.velocities = parallel_velocities;
  fluid.densities = densities;
  fluid.volumes = volumes;
  fluid.active = active;
  fluid.capacity = particle_count;
  fluid.active_count = particle_count;
  fluid.density0 = Real{1000};
  fluid.support_radius = Real{0.3};
  fluid.sim2d = true;
  fluid.neighborhood = {.fluid_neighbor_offsets = offsets,
                        .fluid_neighbor_indices = indices,
                        .fluid_volume_gradient = volume_gradients,
                        .particle_count = particle_count};
  hagelslag::VorticityParameters parameters;
  parameters.method = hagelslag::VorticityMethod::Liu2021;
  hagelslag::VorticityState parallel_state(parameters.method, particle_count);
  hagelslag::VorticityState replay_state(parameters.method, particle_count);
  hagelslag::applySelectedVorticity(fluid, parameters, Real{0.001},
                                    parallel_velocities, parallel_state);
  fluid.velocities = replay_velocities;
  hagelslag::applySelectedVorticityReplay(
      fluid, parameters, Real{0.001}, replay_velocities, replay_state.view());
  require(parallel_state.allocatedRealCount() == 9 * particle_count &&
              parallel_state.historyRealCount() == 3 * particle_count,
          "Liu 2021 must own exactly its three vector fields");
  Real total_change = Real{0};
  for (int index = 0; index < 9; ++index) {
    requireNear(parallel_velocities[index], replay_velocities[index],
                Real{2.0e-6},
                "threaded and differentiable Liu 2021 paths must agree");
    total_change +=
        std::fabs(parallel_velocities[index] - (index == 1   ? Real{-1}
                                                : index == 4 ? Real{1}
                                                : index == 6 ? Real{-1}
                                                             : Real{0}));
  }
  require(total_change > Real{1.0e-7},
          "Liu 2021 refinement must change a rotational velocity field");
  requireNear(parallel_velocities[2], Real{0}, Real{0},
              "2-D refinement must preserve planar velocity");
  requireNear(parallel_velocities[5], Real{0}, Real{0},
              "2-D refinement must preserve planar velocity");
  requireNear(parallel_velocities[8], Real{0}, Real{0},
              "2-D refinement must preserve planar velocity");
}

void testVorticityRefinementLiu2021TwoDimensionalScaling() {
  constexpr std::int64_t particle_count = 3;
  const Real base_positions[9] = {Real{-0.1}, Real{0},   Real{0},
                                  Real{0.1},  Real{0},   Real{0},
                                  Real{0},    Real{0.1}, Real{0}};
  const Real initial_velocities[9] = {Real{0},  Real{-1}, Real{0},
                                      Real{0},  Real{1},  Real{0},
                                      Real{-1}, Real{0},  Real{0}};
  const Real densities[3] = {Real{1000}, Real{1000}, Real{1000}};
  const bool active[3] = {true, true, true};
  const std::int64_t offsets[4] = {0, 2, 4, 6};
  const unsigned int indices[6] = {1, 2, 0, 2, 0, 1};
  Real refined_velocities[2][9];
  constexpr Real scales[2] = {Real{1}, Real{0.5}};

  for (int case_index = 0; case_index < 2; ++case_index) {
    const Real scale = scales[case_index];
    Real positions[9];
    Real volumes[3];
    Real volume_gradients[18];
    std::copy_n(initial_velocities, 9, refined_velocities[case_index]);
    for (int entry = 0; entry < 9; ++entry)
      positions[entry] = scale * base_positions[entry];
    std::fill_n(volumes, 3, Real{0.001} * scale * scale);
    for (std::int64_t particle = 0; particle < particle_count; ++particle) {
      for (std::int64_t edge = offsets[particle]; edge < offsets[particle + 1];
           ++edge) {
        const std::int64_t neighbor = indices[edge];
        const Real displacement[3] = {
            positions[3 * particle] - positions[3 * neighbor],
            positions[3 * particle + 1] - positions[3 * neighbor + 1], Real{0}};
        Real gradient[3];
        hagelslag::CubicKernel::gradW(displacement, Real{0.3} * scale, gradient,
                                      true);
        for (int component = 0; component < 3; ++component)
          volume_gradients[3 * edge + component] =
              volumes[neighbor] * gradient[component];
      }
    }
    hagelslag::FluidModelView fluid;
    fluid.positions = positions;
    fluid.velocities = refined_velocities[case_index];
    fluid.densities = densities;
    fluid.volumes = volumes;
    fluid.active = active;
    fluid.capacity = particle_count;
    fluid.active_count = particle_count;
    fluid.density0 = Real{1000};
    fluid.support_radius = Real{0.3} * scale;
    fluid.sim2d = true;
    fluid.neighborhood = {.fluid_neighbor_offsets = offsets,
                          .fluid_neighbor_indices = indices,
                          .fluid_volume_gradient = volume_gradients,
                          .particle_count = particle_count};
    hagelslag::VorticityParameters parameters;
    parameters.method = hagelslag::VorticityMethod::Liu2021;
    hagelslag::VorticityState state(parameters.method, particle_count);
    hagelslag::applySelectedVorticity(fluid, parameters, Real{0.001},
                                      refined_velocities[case_index], state);
  }
  for (int entry = 0; entry < 9; ++entry)
    requireNear(refined_velocities[0][entry], refined_velocities[1][entry],
                Real{3.0e-6},
                "2-D Liu refinement must be invariant to spatial units");
}

void testFluidModelActivePrefix() {
  const Real positions[12] = {};
  const Real velocities[12] = {};
  const Real volumes[4] = {Real{1}, Real{1}, Real{1}, Real{1}};
  hagelslag::FluidModel fluid(positions, velocities, volumes, 4, Real{1000});
  fluid.setActiveParticleCount(2);
  require(fluid.activeParticleCount() == 2,
          "fluid model must retain its explicit active prefix length");
  require(fluid.active()[0] && fluid.active()[1] && !fluid.active()[2] &&
              !fluid.active()[3],
          "fluid active flags must agree with the active prefix");
}

void testInPlaceParallelExclusiveScan() {
  std::array<std::int64_t, 6> counts_and_offsets = {3, 0, 4, 1, 2, 0};
  std::vector<std::int64_t> block_offsets(
      static_cast<std::size_t>(std::max(1, omp_get_max_threads())));
  hagelslag::parallelExclusiveScan(counts_and_offsets.data(), 5,
                                   counts_and_offsets.data(),
                                   block_offsets.data());
  const std::array<std::int64_t, 6> expected = {0, 3, 3, 7, 8, 10};
  require(counts_and_offsets == expected,
          "in-place parallel exclusive scan must preserve each input count");
}

void testRigidContactAtCenterDoesNotRotate() {
  const Real contact_point[3] = {Real{0}, Real{0}, Real{0}};
  const Real contact_normal[3] = {Real{0}, Real{1}, Real{0}};
  const Real gap[1] = {Real{-0.01}};
  const Real weight[1] = {Real{1}};
  const std::int32_t body_a[1] = {0};
  const std::int32_t body_b[1] = {-1};
  const Real position[3] = {Real{0}, Real{0}, Real{0}};
  const Real inverse_mass[1] = {Real{1}};
  const Real inverse_inertia[9] = {Real{1}, Real{0}, Real{0}, Real{0}, Real{1},
                                   Real{0}, Real{0}, Real{0}, Real{1}};
  Real velocity[3] = {};
  Real angular_velocity[3] = {};
  Real diagnostics[32] = {};
  const int iterations = hagelslag::solveRigidContactsBatched(
      contact_point, contact_normal, gap, weight, nullptr, nullptr, body_a,
      body_b, 1, 1, position, inverse_mass, inverse_inertia, velocity,
      angular_velocity, Real{0.01}, Real{1.0e-6}, 100, diagnostics);
  require(iterations > 0 && velocity[1] > Real{0},
          "penetrating contact must produce a separating velocity");
  for (Real component : angular_velocity) {
    requireNear(component, Real{0}, Real{1.0e-7},
                "centered contact must not create rotation");
  }
}

} // namespace

// A plate sliding along its face must not push the water beside it, also near
// its edge, where the gradient of the kernel integral tilts.
void testSolidBoxWallNormalIsFromTheClosestPoint() {
  const Real position[3] = {}, rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  const Real box_min[3] = {Real{0}, Real{0}, Real{-1}};
  const Real box_max[3] = {Real{1}, Real{4}, Real{1}};
  hagelslag::BenderBoundaryView plate;
  plate.rigid_position = position;
  plate.rigid_rotation = rotation;
  plate.box_min = box_min;
  plate.box_max = box_max;
  plate.support_radius = Real{0.2};
  plate.solid_inside = true;
  plate.analytic_box = true;
  const Real tilted[3] = {Real{3}, Real{1}, Real{0}}; // into the solid

  hagelslag::WallFace faces[3];
  const Real beside[3] = {Real{-0.05}, Real{0.02}, Real{0}};
  require(hagelslag::boxWallFaces(plate, 0, beside, tilted, faces) == 1,
          "a particle beside a plate touches one face");
  requireNear(faces[0].normal[0], Real{-1}, Real{1.0e-6}, "face normal x");
  requireNear(faces[0].normal[1], Real{0}, Real{1.0e-6}, "face normal y");
  requireNear(faces[0].flux, Real{3}, Real{1.0e-6}, "flux along the normal");
  requireNear(faces[0].distance, Real{0.05}, Real{1.0e-6}, "face distance");

  // Past the edge the closest point is the edge itself.
  const Real below[3] = {Real{-0.03}, Real{-0.04}, Real{0}};
  require(hagelslag::boxWallFaces(plate, 0, below, tilted, faces) == 1,
          "a particle past an edge touches it");
  requireNear(faces[0].normal[0], Real{-0.6}, Real{1.0e-6}, "edge normal x");
  requireNear(faces[0].normal[1], Real{-0.8}, Real{1.0e-6}, "edge normal y");
  requireNear(faces[0].distance, Real{0.05}, Real{1.0e-6}, "edge distance");
}

int main() {
  try {
    testSolidBoxWallNormalIsFromTheClosestPoint();
    testCubicKernel();
    testSignedDistanceGeometry();
    testAkinciVolumes();
    testStandardViscosityFluidTerm(false);
    testStandardViscosityFluidTerm(true);
    testStandardViscosityAkinciBoundaryTerm();
    testAdamiNoSlipWallVelocities();
    testBenderBoundaryOrientation();
    testInitializationAndFactors(false);
    testInitializationAndFactors(true);
    testCFLIncludesRigidBodyVelocity();
    testAkinciCFLUsesSampleVelocitiesAndPlanarKinematics();
    testBenderContactsDoNotSatisfyDFSPHDeficiencyCount();
    testSelectedViscosityWorkspaceOwnership();
    testRotatingCubeTakahashi2015GradientCorrection();
    testCorrectedBoundaryNormalIsExact();
    testVorticityCurlOfRigidRotationIsExact();
    testVorticityRefinementLiu2021();
    testVorticityRefinementLiu2021TwoDimensionalScaling();
    testFluidModelActivePrefix();
    testInPlaceParallelExclusiveScan();
    testRigidContactAtCenterDoesNotRotate();
  } catch (const std::exception &error) {
    std::cerr << "native solver unit test failed: " << error.what() << '\n';
    return 1;
  }
  std::cout << "native solver unit tests passed\n";
  return 0;
}
