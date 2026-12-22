#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "hagelslag/boundaries/_bender_boundary_map.h"
#include "hagelslag/boundaries/_boundary_model.h"
#include "hagelslag/boundaries/_rigid_boundary_body.h"
#include "hagelslag/geometry/_particle_sampling.h"
#include "hagelslag/sim/_simulation.h"

namespace hagelslag {

struct RigidBodyParameters {
  std::array<Real, 3> position{};
  std::array<Real, 9> rotation{Real{1}, Real{0}, Real{0}, Real{0}, Real{1},
                               Real{0}, Real{0}, Real{0}, Real{1}};
  std::array<Real, 3> velocity{};
  std::array<Real, 3> angular_velocity{};
};

struct BoundaryMapParameters {
  Real support_radius = Real{0};
  Real particle_radius = Real{0};
  std::array<std::int32_t, 3> resolution{};
  Real thickness = Real{0};
  bool simulation_2d = false;
  KernelMethod kernel_method = KernelMethod::PrecomputedCubic;
};

struct SampledRigidBodyGeometry {
  BenderBoundaryMap boundary_map;
  Real volume = Real{0};
  std::array<Real, 9> inertia_per_unit_density{};
};

enum class BoundaryHandlingMethod : std::int32_t {
  Akinci2012 = 0,
  Bender2019 = 1,
};

// Raw scene values map one-to-one to the public configuration. Optional
// values use explicit presence flags so default resolution remains native and
// Python performs no geometric or physical derivation.
struct DamBreakSceneParameters {
  std::array<Real, 3> domain_minimum{Real{0}, Real{0}, Real{0}};
  std::array<Real, 3> domain_maximum{Real{1.2}, Real{0.6}, Real{0.6}};
  std::array<Real, 3> fluid_minimum{};
  std::array<Real, 3> fluid_maximum{};
  bool has_fluid_minimum = false;
  bool has_fluid_maximum = false;
  std::shared_ptr<const SignedDistanceGeometry> fluid_geometry;
  std::array<std::int32_t, 3> fluid_particle_counts{};
  bool has_fluid_particle_counts = false;
  std::array<Real, 3> particle_spacing{};
  bool has_particle_spacing = false;
  Real sampling_spacing = Real{0};
  bool has_sampling_spacing = false;
  VolumeSamplingMode volume_sampling_mode = VolumeSamplingMode::Cubic;
  std::array<Real, 3> initial_fluid_velocity{};
  std::array<Real, 3> initial_fluid_angular_velocity{};
  BoundaryHandlingMethod boundary_handling_method =
      BoundaryHandlingMethod::Bender2019;
  Real boundary_particle_spacing = Real{0};
  bool has_boundary_particle_spacing = false;
  std::array<std::int32_t, 3> boundary_map_resolution{20, 20, 20};
  Real boundary_map_thickness = Real{0};
  std::array<std::int32_t, 6> closed_boundary_faces{1, 1, 1, 1, 1, 1};
  SimulationParameters simulation_parameters;
  Real initial_time_step_size = Real{0.0015};
  bool simulation_2d = false;
};

struct ResolvedDamBreakScene {
  FluidBlock fluid_block;
  BoundaryHandlingMethod boundary_handling_method;
  Real boundary_particle_spacing;
  BoundaryMapParameters boundary_map_parameters;
  std::array<Real, 3> domain_minimum;
  std::array<Real, 3> domain_maximum;
  std::array<std::int32_t, 6> closed_boundary_faces;
  SimulationParameters simulation_parameters;
  Real initial_time_step_size;
  bool simulation_2d;
};

class SceneLoader final {
public:
  static FluidInitialState sampleFluidBlock(const FluidBlock &fluid_block);

  static ResolvedDamBreakScene
  resolveDamBreakScene(const DamBreakSceneParameters &parameters);

  static std::unique_ptr<Simulation>
  loadDamBreakScene(const DamBreakSceneParameters &parameters,
                    std::vector<RigidBoundaryBody> dynamic_bodies = {});

  static std::unique_ptr<BoundaryModel>
  createAkinciBoxBoundary(const std::array<Real, 3> &domain_minimum,
                          const std::array<Real, 3> &domain_maximum,
                          Real particle_spacing,
                          const BoundaryMapParameters &map_parameters,
                          const std::array<std::int32_t, 6> &closed_faces,
                          KernelMethod kernel_method,
                          std::vector<RigidBoundaryBody> dynamic_bodies = {});

  // Creates sampled Akinci boundary particles for selected faces of an
  // axis-aligned box. Scene code assigns prescribed or dynamic motion to the
  // returned body; no boundary condition belongs to a fluid timestep.
  // `layers` stacks extra sample sheets outward from each closed face; see
  // sampleBoxBoundary for why a closed domain wants more than one.
  static RigidBoundaryBody createAkinciBoxBoundarySurface(
      const std::array<Real, 3> &domain_minimum,
      const std::array<Real, 3> &domain_maximum, Real particle_spacing,
      const BoundaryMapParameters &map_parameters,
      const std::array<std::int32_t, 6> &closed_faces,
      std::int32_t layers = 1);

  // Container walls as two layers of lattice samples outside the domain,
  // half a spacing and a spacing and a half beyond each closed face. A fluid
  // filling the domain continues into them as one lattice, so its density is
  // rho0 at walls, edges and corners as it is inside.
  static RigidBoundaryBody createAkinciBoxLatticeWalls(
      const std::array<Real, 3> &domain_minimum,
      const std::array<Real, 3> &domain_maximum, Real particle_spacing,
      const BoundaryMapParameters &map_parameters,
      const std::array<std::int32_t, 6> &closed_faces);

  static std::unique_ptr<BoundaryModel>
  createAkinciBoundary(std::vector<RigidBoundaryBody> bodies,
                       Real support_radius, bool simulation_2d,
                       KernelMethod kernel_method);

  // Composes an already-defined boundary-body collection into the selected
  // representation.  Geometry and prescribed motion remain with each body.
  static std::unique_ptr<BoundaryModel>
  createBoundaryModel(BoundaryHandlingMethod method,
                      std::vector<RigidBoundaryBody> bodies,
                      std::int64_t fluid_particle_count,
                      const BoundaryMapParameters &map_parameters);

  static RigidBoundaryBody
  createBenderBoxBoundarySurface(
      const std::array<Real, 3> &domain_minimum,
      const std::array<Real, 3> &domain_maximum,
      const BoundaryMapParameters &map_parameters,
      const std::array<std::int32_t, 6> &closed_faces);

  static RigidBoundaryBody
  createBoxRigidBoundaryBody(const std::array<Real, 3> &size, Real density,
                             const RigidBodyParameters &rigid_body,
                             const BoundaryMapParameters &map_parameters);

  static RigidBoundaryBody
  createSampledRigidBoundaryBody(SampledRigidBodyGeometry geometry,
                                 Real density,
                                 const RigidBodyParameters &rigid_body);

  static std::unique_ptr<Simulation>
  createSimulation(FluidInitialState fluid,
                   std::unique_ptr<BoundaryModel> boundary_model,
                   const SimulationParameters &simulation_parameters,
                   Real initial_time_step_size, bool simulation_2d);

  static std::unique_ptr<BoundaryModel>
  createBenderBoundary(std::vector<RigidBoundaryBody> bodies,
                       std::int64_t fluid_particle_count, bool simulation_2d);
};

} // namespace hagelslag
