#include <cstdint>
#include <memory>

#include "nanobind/nanobind.h"
#include "nanobind/ndarray.h"
#include "nanobind/stl/array.h"
#include "nanobind/stl/shared_ptr.h"
#include "nanobind/stl/vector.h"

#include "hagelslag/boundaries/_bender_boundary_map.h"
#include "hagelslag/boundaries/_boundary_model_akinci2012.h"
#include "hagelslag/boundaries/_boundary_model_bender2019.h"
#include "hagelslag/geometry/_particle_sampling.h"
#include "hagelslag/geometry/_signed_distance_geometry.h"
#include "hagelslag/sim/_scene_loader.h"
#include "hagelslag/sim/_simulation.h"
#include "hagelslag/sim/_step_record_bindings.h"
#include "hagelslag/solvers/dfsph/_dfsph_simulation_factory.h"
#include "hagelslag/solvers/dfsph/_time_step_dfsph.h"

namespace nb = nanobind;

#ifndef HAGELSLAG_NATIVE_MODULE_NAME
#define HAGELSLAG_NATIVE_MODULE_NAME _native
#endif

namespace hagelslag {
namespace {

using ScalarArray =
    nb::ndarray<const Real, nb::numpy, nb::c_contig, nb::device::cpu>;
using MutableArray =
    nb::ndarray<Real, nb::numpy, nb::c_contig, nb::device::cpu>;

nb::object vectorFieldView(Simulation &simulation, Real *values) {
  const std::size_t particle_count =
      static_cast<std::size_t>(simulation.fluidModel().particleCount());
  nb::object owner = nb::cast(&simulation, nb::rv_policy::reference);
  return nb::cast(
      MutableArray(values, {particle_count, std::size_t{3}}, owner));
}

nb::object scalarFieldView(Simulation &simulation, Real *values) {
  const std::size_t particle_count =
      static_cast<std::size_t>(simulation.fluidModel().particleCount());
  nb::object owner = nb::cast(&simulation, nb::rv_policy::reference);
  return nb::cast(MutableArray(values, {particle_count}, owner));
}

nb::object arrayView(Simulation &simulation, Real *values, std::size_t size) {
  nb::object owner = nb::cast(&simulation, nb::rv_policy::reference);
  return nb::cast(MutableArray(values, {size}, owner));
}

nb::object rigidMutableVectorFieldView(Simulation &simulation, Real *values) {
  const std::size_t body_count =
      static_cast<std::size_t>(simulation.boundaryModel().bodyCount());
  nb::object owner = nb::cast(&simulation, nb::rv_policy::reference);
  return nb::cast(MutableArray(values, {body_count, std::size_t{3}}, owner));
}

nb::object rigidVectorFieldView(Simulation &simulation, const Real *values) {
  const std::size_t body_count =
      static_cast<std::size_t>(simulation.boundaryModel().bodyCount());
  nb::object owner = nb::cast(&simulation, nb::rv_policy::reference);
  return nb::cast(ScalarArray(values, {body_count, std::size_t{3}}, owner));
}

nb::object rigidMatrixFieldView(Simulation &simulation, const Real *values) {
  const std::size_t body_count =
      static_cast<std::size_t>(simulation.boundaryModel().bodyCount());
  nb::object owner = nb::cast(&simulation, nb::rv_policy::reference);
  return nb::cast(
      ScalarArray(values, {body_count, std::size_t{3}, std::size_t{3}}, owner));
}

nb::object boundaryVectorFieldView(Simulation &simulation) {
  BoundaryModel &boundary = simulation.boundaryModel();
  const std::size_t count = static_cast<std::size_t>(boundary.sampleCount());
  nb::object owner = nb::cast(&simulation, nb::rv_policy::reference);
  return nb::cast(
      ScalarArray(boundary.samplePositions(), {count, std::size_t{3}}, owner));
}

nb::object boundaryScalarFieldView(Simulation &simulation) {
  BoundaryModel &boundary = simulation.boundaryModel();
  const std::size_t count = static_cast<std::size_t>(boundary.sampleCount());
  nb::object owner = nb::cast(&simulation, nb::rv_policy::reference);
  return nb::cast(ScalarArray(boundary.sampleVolumes(), {count}, owner));
}

TimeStepDFSPH &dfsphTimeStep(Simulation &simulation) {
  return static_cast<TimeStepDFSPH &>(simulation.timeStep());
}

} // namespace

NB_MODULE(HAGELSLAG_NATIVE_MODULE_NAME, module) {
  registerStepRecordBindings(module);

  nb::enum_<VolumeSamplingMode>(module, "VolumeSamplingMode")
      .value("Cubic", VolumeSamplingMode::Cubic)
      .value("Staggered", VolumeSamplingMode::Staggered)
      .value("HexagonalClosePacked", VolumeSamplingMode::HexagonalClosePacked);

  nb::enum_<BoundaryHandlingMethod>(module, "BoundaryHandlingMethod")
      .value("Akinci2012", BoundaryHandlingMethod::Akinci2012)
      .value("Bender2019", BoundaryHandlingMethod::Bender2019);

  nb::enum_<ViscosityMethod>(module, "ViscosityMethod")
      .value("Disabled", ViscosityMethod::Disabled)
      .value("Standard", ViscosityMethod::Standard)
      .value("Bender2017", ViscosityMethod::Bender2017)
      .value("Weiler2018", ViscosityMethod::Weiler2018)
      .value("Takahashi2015", ViscosityMethod::Takahashi2015);
  nb::enum_<VorticityMethod>(module, "VorticityMethod")
      .value("Disabled", VorticityMethod::Disabled)
      .value("Liu2021", VorticityMethod::Liu2021);

  nb::enum_<KernelMethod>(module, "KernelMethod")
      .value("Cubic", KernelMethod::Cubic)
      .value("PrecomputedCubic", KernelMethod::PrecomputedCubic);

  nb::enum_<BooleanOperation>(module, "BooleanOperation")
      .value("Union", BooleanOperation::Union)
      .value("Intersection", BooleanOperation::Intersection)
      .value("Difference", BooleanOperation::Difference);

  nb::class_<SignedDistanceGeometry>(module, "SignedDistanceGeometry");
  nb::class_<BoxGeometry, SignedDistanceGeometry>(module, "BoxGeometry")
      .def(nb::init<const std::array<Real, 3> &, const std::array<Real, 3> &>(),
           nb::arg("minimum"), nb::arg("maximum"));
  nb::class_<SphereGeometry, SignedDistanceGeometry>(module, "SphereGeometry")
      .def(nb::init<const std::array<Real, 3> &, Real>(), nb::arg("center"),
           nb::arg("radius"));
  nb::class_<CylinderGeometry, SignedDistanceGeometry>(module,
                                                       "CylinderGeometry")
      .def(nb::init<const std::array<Real, 3> &, const std::array<Real, 3> &,
                    Real, Real>(),
           nb::arg("center"), nb::arg("axis"), nb::arg("radius"),
           nb::arg("half_height"));
  nb::class_<BooleanGeometry, SignedDistanceGeometry>(module, "BooleanGeometry")
      .def(nb::init<std::shared_ptr<const SignedDistanceGeometry>,
                    std::shared_ptr<const SignedDistanceGeometry>,
                    BooleanOperation>(),
           nb::arg("first"), nb::arg("second"), nb::arg("operation"));

  nb::class_<BenderBoundaryMap>(module, "BenderBoundaryMap")
      .def(nb::init<>())
      .def_rw("box_min", &BenderBoundaryMap::box_min)
      .def_rw("box_max", &BenderBoundaryMap::box_max)
      .def_rw("domain_min", &BenderBoundaryMap::domain_min)
      .def_rw("domain_max", &BenderBoundaryMap::domain_max)
      .def_rw("resolution", &BenderBoundaryMap::resolution)
      .def_rw("cell_size", &BenderBoundaryMap::cell_size)
      .def_rw("inverse_cell_size", &BenderBoundaryMap::inverse_cell_size)
      .def_rw("cells", &BenderBoundaryMap::cells)
      .def_rw("signed_distance", &BenderBoundaryMap::signed_distance)
      .def_rw("boundary_volume", &BenderBoundaryMap::boundary_volume)
      .def_rw("support_radius", &BenderBoundaryMap::support_radius)
      .def_rw("particle_radius", &BenderBoundaryMap::particle_radius)
      .def_rw("thickness", &BenderBoundaryMap::thickness)
      .def_rw("solid_inside", &BenderBoundaryMap::solid_inside)
      .def_rw("closed_faces", &BenderBoundaryMap::closed_faces)
      .def_rw("contact_geometry_kind",
              &BenderBoundaryMap::contact_geometry_kind)
      .def_rw("contact_local_points", &BenderBoundaryMap::contact_local_points)
      .def_rw("contact_weights", &BenderBoundaryMap::contact_weights)
      .def_rw("pair_contact_local_points",
              &BenderBoundaryMap::pair_contact_local_points)
      .def_rw("pair_contact_weights", &BenderBoundaryMap::pair_contact_weights);

  nb::class_<RigidBoundaryBody>(module, "RigidBoundaryBody")
      .def(nb::init<>())
      .def_rw("bender_boundary_map", &RigidBoundaryBody::bender_boundary_map)
      .def_rw("akinci_boundary_particles",
              &RigidBoundaryBody::akinci_boundary_particles)
      .def_rw("position", &RigidBoundaryBody::position)
      .def_rw("rotation", &RigidBoundaryBody::rotation)
      .def_rw("velocity", &RigidBoundaryBody::velocity)
      .def_rw("angular_velocity", &RigidBoundaryBody::angular_velocity)
      .def_rw("dynamic", &RigidBoundaryBody::dynamic)
      .def_rw("animated", &RigidBoundaryBody::animated)
      .def_rw("inverse_mass", &RigidBoundaryBody::inverse_mass)
      .def_rw("local_inverse_inertia",
              &RigidBoundaryBody::local_inverse_inertia)
      .def_rw("maximum_distance", &RigidBoundaryBody::maximum_distance);

  nb::class_<VorticityParameters>(module, "VorticityParameters")
      .def(nb::init<>())
      .def_rw("method", &VorticityParameters::method)
      .def_rw("refinement_coefficient",
              &VorticityParameters::refinement_coefficient)
      .def_rw("kinematic_viscosity", &VorticityParameters::kinematic_viscosity);

  nb::class_<SimulationParameters>(module, "SimulationParameters")
      .def(nb::init<>())
      .def_rw("support_radius", &SimulationParameters::support_radius)
      .def_rw("rest_density", &SimulationParameters::rest_density)
      .def_rw("viscosity", &SimulationParameters::viscosity)
      .def_rw("boundary_viscosity", &SimulationParameters::boundary_viscosity)
      .def_rw("boundary_contact_tolerance",
              &SimulationParameters::boundary_contact_tolerance)
      .def_rw("particle_diameter", &SimulationParameters::particle_diameter)
      .def_rw("cfl_factor", &SimulationParameters::cfl_factor)
      .def_rw("minimum_time_step_size",
              &SimulationParameters::minimum_time_step_size)
      .def_rw("maximum_time_step_size",
              &SimulationParameters::maximum_time_step_size)
      .def_rw("sort_interval", &SimulationParameters::sort_interval)
      .def_rw("viscosity_method", &SimulationParameters::viscosity_method)
      .def_rw("kernel_method", &SimulationParameters::kernel_method)
      .def_rw("vorticity", &SimulationParameters::vorticity)
      .def_rw("maximum_viscosity_iterations",
              &SimulationParameters::maximum_viscosity_iterations)
      .def_rw("maximum_viscosity_error",
              &SimulationParameters::maximum_viscosity_error)
      .def_rw("weiler_tangential_distance_factor",
              &SimulationParameters::weiler_tangential_distance_factor)
      .def_rw("maximum_boundary_contact_iterations",
              &SimulationParameters::maximum_boundary_contact_iterations)
      .def_rw("gradient_correction_enabled",
              &SimulationParameters::gradient_correction_enabled)
      .def_prop_rw(
          "gravity",
          [](const SimulationParameters &parameters) {
            return nb::make_tuple(parameters.gravity[0], parameters.gravity[1],
                                  parameters.gravity[2]);
          },
          [](SimulationParameters &parameters, nb::tuple gravity) {
            if (gravity.size() != 3) {
              throw nb::value_error("gravity must contain three values");
            }
            for (int component = 0; component < 3; ++component) {
              parameters.gravity[component] =
                  nb::cast<Real>(gravity[component]);
            }
          });

  nb::class_<DFSPHParameters>(module, "DFSPHParameters")
      .def(nb::init<>())
      .def_rw("maximum_pressure_iterations",
              &DFSPHParameters::maximum_pressure_iterations)
      .def_rw("minimum_pressure_iterations",
              &DFSPHParameters::minimum_pressure_iterations)
      .def_rw("maximum_density_error_percent",
              &DFSPHParameters::maximum_density_error_percent)
      .def_rw("maximum_divergence_iterations",
              &DFSPHParameters::maximum_divergence_iterations)
      .def_rw("minimum_divergence_iterations",
              &DFSPHParameters::minimum_divergence_iterations)
      .def_rw("maximum_divergence_error_percent",
              &DFSPHParameters::maximum_divergence_error_percent)
      .def_rw("relaxation", &DFSPHParameters::relaxation)
      .def_rw("pressure_warmstart", &DFSPHParameters::pressure_warmstart)
      .def_rw("divergence_warmstart", &DFSPHParameters::divergence_warmstart)
      .def_rw("free_surface", &DFSPHParameters::free_surface);

  nb::class_<RigidBodyParameters>(module, "RigidBodyParameters")
      .def(nb::init<>())
      .def_rw("position", &RigidBodyParameters::position)
      .def_rw("rotation", &RigidBodyParameters::rotation)
      .def_rw("velocity", &RigidBodyParameters::velocity)
      .def_rw("angular_velocity", &RigidBodyParameters::angular_velocity);

  nb::class_<BoundaryMapParameters>(module, "BoundaryMapParameters")
      .def(nb::init<>())
      .def_rw("support_radius", &BoundaryMapParameters::support_radius)
      .def_rw("particle_radius", &BoundaryMapParameters::particle_radius)
      .def_rw("resolution", &BoundaryMapParameters::resolution)
      .def_rw("thickness", &BoundaryMapParameters::thickness)
      .def_rw("simulation_2d", &BoundaryMapParameters::simulation_2d)
      .def_rw("kernel_method", &BoundaryMapParameters::kernel_method);

  nb::class_<SampledRigidBodyGeometry>(module, "SampledRigidBodyGeometry")
      .def(nb::init<>())
      .def_rw("boundary_map", &SampledRigidBodyGeometry::boundary_map)
      .def_rw("volume", &SampledRigidBodyGeometry::volume)
      .def_rw("inertia_per_unit_density",
              &SampledRigidBodyGeometry::inertia_per_unit_density);

  nb::class_<DamBreakSceneParameters>(module, "DamBreakSceneParameters")
      .def(nb::init<>())
      .def_rw("domain_minimum", &DamBreakSceneParameters::domain_minimum)
      .def_rw("domain_maximum", &DamBreakSceneParameters::domain_maximum)
      .def_rw("fluid_minimum", &DamBreakSceneParameters::fluid_minimum)
      .def_rw("fluid_maximum", &DamBreakSceneParameters::fluid_maximum)
      .def_rw("has_fluid_minimum", &DamBreakSceneParameters::has_fluid_minimum)
      .def_rw("has_fluid_maximum", &DamBreakSceneParameters::has_fluid_maximum)
      .def_rw("fluid_geometry", &DamBreakSceneParameters::fluid_geometry)
      .def_rw("fluid_particle_counts",
              &DamBreakSceneParameters::fluid_particle_counts)
      .def_rw("has_fluid_particle_counts",
              &DamBreakSceneParameters::has_fluid_particle_counts)
      .def_rw("particle_spacing", &DamBreakSceneParameters::particle_spacing)
      .def_rw("has_particle_spacing",
              &DamBreakSceneParameters::has_particle_spacing)
      .def_rw("sampling_spacing", &DamBreakSceneParameters::sampling_spacing)
      .def_rw("has_sampling_spacing",
              &DamBreakSceneParameters::has_sampling_spacing)
      .def_rw("volume_sampling_mode",
              &DamBreakSceneParameters::volume_sampling_mode)
      .def_rw("fluid_volume_factor",
              &DamBreakSceneParameters::fluid_volume_factor)
      .def_rw("boundary_handling_method",
              &DamBreakSceneParameters::boundary_handling_method)
      .def_rw("boundary_particle_spacing",
              &DamBreakSceneParameters::boundary_particle_spacing)
      .def_rw("has_boundary_particle_spacing",
              &DamBreakSceneParameters::has_boundary_particle_spacing)
      .def_rw("boundary_map_resolution",
              &DamBreakSceneParameters::boundary_map_resolution)
      .def_rw("boundary_map_thickness",
              &DamBreakSceneParameters::boundary_map_thickness)
      .def_rw("closed_boundary_faces",
              &DamBreakSceneParameters::closed_boundary_faces)
      .def_rw("simulation_parameters",
              &DamBreakSceneParameters::simulation_parameters)
      .def_rw("initial_time_step_size",
              &DamBreakSceneParameters::initial_time_step_size)
      .def_rw("simulation_2d", &DamBreakSceneParameters::simulation_2d);

  nb::class_<ResolvedDamBreakScene>(module, "ResolvedDamBreakScene")
      .def_ro("fluid_block", &ResolvedDamBreakScene::fluid_block)
      .def_ro("boundary_handling_method",
              &ResolvedDamBreakScene::boundary_handling_method)
      .def_ro("boundary_particle_spacing",
              &ResolvedDamBreakScene::boundary_particle_spacing)
      .def_ro("boundary_map_parameters",
              &ResolvedDamBreakScene::boundary_map_parameters)
      .def_ro("domain_minimum", &ResolvedDamBreakScene::domain_minimum)
      .def_ro("domain_maximum", &ResolvedDamBreakScene::domain_maximum)
      .def_ro("closed_boundary_faces",
              &ResolvedDamBreakScene::closed_boundary_faces)
      .def_ro("simulation_parameters",
              &ResolvedDamBreakScene::simulation_parameters)
      .def_ro("initial_time_step_size",
              &ResolvedDamBreakScene::initial_time_step_size)
      .def_ro("simulation_2d", &ResolvedDamBreakScene::simulation_2d);

  nb::class_<FluidBlock>(module, "FluidBlock")
      .def_ro("spacing", &FluidBlock::spacing)
      .def_ro("particle_counts", &FluidBlock::particle_counts)
      .def_ro("particle_diameter", &FluidBlock::particle_diameter)
      .def_ro("volume_factor", &FluidBlock::volume_factor)
      .def_ro("simulation_2d", &FluidBlock::simulation_2d);

  module.def("resolve_dam_break_scene", &SceneLoader::resolveDamBreakScene,
             nb::arg("parameters"));
  module.def("create_box_rigid_boundary_body",
             &SceneLoader::createBoxRigidBoundaryBody, nb::arg("size"),
             nb::arg("density"), nb::arg("rigid_body"),
             nb::arg("map_parameters"),
             nb::call_guard<nb::gil_scoped_release>());
  module.def("create_sampled_rigid_boundary_body",
             &SceneLoader::createSampledRigidBoundaryBody, nb::arg("geometry"),
             nb::arg("density"), nb::arg("rigid_body"));
  module.def("create_akinci_box_boundary_surface",
             &SceneLoader::createAkinciBoxBoundarySurface,
             nb::arg("domain_minimum"), nb::arg("domain_maximum"),
             nb::arg("particle_spacing"), nb::arg("map_parameters"),
             nb::arg("closed_faces"), nb::arg("layers") = 1,
             nb::call_guard<nb::gil_scoped_release>());
  module.def("create_bender_box_boundary_surface",
             &SceneLoader::createBenderBoxBoundarySurface,
             nb::arg("domain_minimum"), nb::arg("domain_maximum"),
             nb::arg("map_parameters"), nb::arg("closed_faces"),
             nb::call_guard<nb::gil_scoped_release>());
  module.def("create_dfsph_simulation", &DFSPHSimulationFactory::create,
             nb::arg("scene_parameters"), nb::arg("dynamic_bodies"),
             nb::arg("solver_parameters"),
             nb::call_guard<nb::gil_scoped_release>());
  module.def("create_dfsph_simulation_with_boundaries",
             &DFSPHSimulationFactory::createWithBoundaryBodies,
             nb::arg("scene_parameters"), nb::arg("boundary_bodies"),
             nb::arg("solver_parameters"),
             nb::call_guard<nb::gil_scoped_release>());

  nb::class_<Simulation>(module, "Simulation")
      .def("step", &Simulation::step, nb::call_guard<nb::gil_scoped_release>())
      .def("refresh_densities", &Simulation::refreshDensities,
           nb::call_guard<nb::gil_scoped_release>())
      .def("record_step", &Simulation::recordStep,
           nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro("positions",
                   [](Simulation &simulation) {
                     return vectorFieldView(
                         simulation, simulation.fluidModel().positions());
                   })
      .def_prop_ro("velocities",
                   [](Simulation &simulation) {
                     return vectorFieldView(
                         simulation, simulation.fluidModel().velocities());
                   })
      .def_prop_ro("densities",
                   [](Simulation &simulation) {
                     return scalarFieldView(
                         simulation, simulation.fluidModel().densities());
                   })
      .def_prop_ro("volumes",
                   [](Simulation &simulation) {
                     return scalarFieldView(simulation,
                                            simulation.fluidModel().volumes());
                   })
      .def_prop_ro("boundary_positions", &boundaryVectorFieldView)
      .def_prop_ro("boundary_volumes", &boundaryScalarFieldView)
      .def_prop_ro("pressure_rho2",
                   [](Simulation &simulation) {
                     auto &values = dfsphTimeStep(simulation)
                                        .simulationData()
                                        .pressureMultipliers();
                     return arrayView(simulation, values.data(), values.size());
                   })
      .def_prop_ro("pressure",
                   [](Simulation &simulation) {
                     TimeStepDFSPH &time_step = dfsphTimeStep(simulation);
                     const std::int64_t count =
                         simulation.fluidModel().particleCount();
                     Real *values = time_step.simulationData().physicalPressure(
                         simulation.fluidModel().densities(), count);
                     return arrayView(simulation, values,
                                      static_cast<std::size_t>(count));
                   })
      .def_prop_ro("factors",
                   [](Simulation &simulation) {
                     auto &values =
                         dfsphTimeStep(simulation).simulationData().factors();
                     return arrayView(simulation, values.data(), values.size());
                   })
      // Neighbour count per fluid particle. DFSPH uses it to spot free-surface
      // particles, whose truncated kernel support makes their density estimate
      // meaningless; anything calibrating against that estimate has to make
      // the same distinction.
      .def_prop_ro("neighbor_counts",
                   [](Simulation &simulation) {
                     auto &values = dfsphTimeStep(simulation)
                                        .simulationData()
                                        .neighborCounts();
                     return arrayView(simulation, values.data(), values.size());
                   })
      .def_prop_ro(
          "diagnostics",
          [](Simulation &simulation) {
            auto &values =
                dfsphTimeStep(simulation).simulationData().diagnostics();
            return arrayView(simulation, values.data(), values.size());
          })
      .def_prop_ro("body_positions",
                   [](Simulation &simulation) {
                     return rigidVectorFieldView(
                         simulation,
                         simulation.boundaryModel().bodyPositions());
                   })
      .def_prop_ro("body_rotations",
                   [](Simulation &simulation) {
                     return rigidMatrixFieldView(
                         simulation,
                         simulation.boundaryModel().bodyRotations());
                   })
      .def_prop_ro("body_velocities",
                   [](Simulation &simulation) {
                     return rigidMutableVectorFieldView(
                         simulation,
                         simulation.boundaryModel().mutableBodyVelocities());
                   })
      .def_prop_ro("body_angular_velocities",
                   [](Simulation &simulation) {
                     return rigidVectorFieldView(
                         simulation,
                         simulation.boundaryModel().bodyAngularVelocities());
                   })
      .def_prop_rw("time_step_size", &Simulation::timeStepSize,
                   &Simulation::setTimeStepSize)
      .def_prop_ro("support_radius",
                   [](const Simulation &simulation) {
                     return simulation.parameters().support_radius;
                   })
      .def_prop_ro("particle_diameter",
                   [](const Simulation &simulation) {
                     return simulation.parameters().particle_diameter;
                   })
      .def_prop_ro("step_index", &Simulation::stepIndex);
}

} // namespace hagelslag
