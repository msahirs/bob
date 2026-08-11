#include "hagelslag/sim/_step_record_bindings.h"

#include <cstddef>
#include <memory>

#include "nanobind/ndarray.h"
#include "nanobind/stl/unique_ptr.h"

#include "hagelslag/sim/_step_record.h"

namespace nb = nanobind;

namespace hagelslag {
namespace {

using CotangentArray =
    nb::ndarray<const Real, nb::numpy, nb::c_contig, nb::device::cpu>;
using GradientArray =
    nb::ndarray<Real, nb::numpy, nb::c_contig, nb::device::cpu>;

nb::object vectorGradientView(SimulationGradients &gradients,
                              std::vector<Real> &values) {
  nb::object owner = nb::cast(&gradients, nb::rv_policy::reference);
  return nb::cast(
      GradientArray(values.data(), {values.size() / 3, std::size_t{3}}, owner));
}

nb::object scalarGradientView(SimulationGradients &gradients,
                              std::vector<Real> &values) {
  nb::object owner = nb::cast(&gradients, nb::rv_policy::reference);
  return nb::cast(GradientArray(values.data(), {values.size()}, owner));
}

nb::object matrixGradientView(SimulationGradients &gradients,
                              std::vector<Real> &values) {
  nb::object owner = nb::cast(&gradients, nb::rv_policy::reference);
  return nb::cast(GradientArray(values.data(),
                                {values.size() / 9, std::size_t{3},
                                 std::size_t{3}},
                                owner));
}

} // namespace

void registerStepRecordBindings(nb::module_ &module) {
  nb::class_<SimulationGradients>(module, "SimulationGradients")
      .def_prop_ro("positions",
                   [](SimulationGradients &gradients) {
                     return vectorGradientView(gradients, gradients.positions);
                   })
      .def_prop_ro("velocities",
                   [](SimulationGradients &gradients) {
                     return vectorGradientView(gradients, gradients.velocities);
                   })
      .def_prop_ro("volumes",
                   [](SimulationGradients &gradients) {
                     return scalarGradientView(gradients, gradients.volumes);
                   })
      .def_prop_ro("pressure_multipliers", [](SimulationGradients &gradients) {
        return scalarGradientView(gradients, gradients.pressure_multipliers);
      })
      .def_prop_ro("divergence_multipliers",
                   [](SimulationGradients &gradients) {
                     return scalarGradientView(
                         gradients, gradients.divergence_multipliers);
                   })
      .def_prop_ro("weiler_velocity_difference",
                   [](SimulationGradients &gradients) {
                     return vectorGradientView(
                         gradients, gradients.weiler_velocity_difference);
                   })
      .def_prop_ro("boundary_positions", [](SimulationGradients &gradients) {
        return vectorGradientView(gradients, gradients.boundary_positions);
      })
      .def_prop_ro("boundary_velocities", [](SimulationGradients &gradients) {
        return vectorGradientView(gradients, gradients.boundary_velocities);
      })
      .def_prop_ro("boundary_volumes", [](SimulationGradients &gradients) {
        return scalarGradientView(gradients, gradients.boundary_volumes);
      })
      .def_prop_ro("akinci_local_sample_positions",
                   [](SimulationGradients &gradients) {
                     return vectorGradientView(
                         gradients, gradients.akinci_local_sample_positions);
                   })
      .def_prop_ro("signed_distance_nodes",
                   [](SimulationGradients &gradients) {
                     return scalarGradientView(gradients,
                                               gradients.signed_distance_nodes);
                   })
      .def_prop_ro("boundary_volume_nodes",
                   [](SimulationGradients &gradients) {
                     return scalarGradientView(
                         gradients, gradients.boundary_volume_nodes);
                   })
      .def_prop_ro("body_positions", [](SimulationGradients &gradients) {
        return vectorGradientView(gradients, gradients.body_positions);
      })
      .def_prop_ro("body_velocities", [](SimulationGradients &gradients) {
        return vectorGradientView(gradients, gradients.body_velocities);
      })
      .def_prop_ro("body_angular_velocities",
                   [](SimulationGradients &gradients) {
                     return vectorGradientView(
                         gradients, gradients.body_angular_velocities);
                   })
      .def_prop_ro("body_inverse_masses",
                   [](SimulationGradients &gradients) {
                     return scalarGradientView(gradients,
                                               gradients.body_inverse_masses);
                   })
      .def_prop_ro("body_world_inverse_inertia",
                   [](SimulationGradients &gradients) {
                     return matrixGradientView(
                         gradients, gradients.body_world_inverse_inertia);
                   })
      .def_prop_ro("body_rotations", [](SimulationGradients &gradients) {
        return matrixGradientView(gradients, gradients.body_rotations);
      })
      .def_prop_ro("boundary_map_support_radii",
                   [](SimulationGradients &gradients) {
                     return scalarGradientView(
                         gradients, gradients.boundary_map_support_radii);
                   })
      .def_ro("viscosity", &SimulationGradients::viscosity)
      .def_ro("boundary_viscosity", &SimulationGradients::boundary_viscosity)
      .def_ro("rest_density", &SimulationGradients::rest_density)
      .def_ro("support_radius", &SimulationGradients::support_radius)
      .def_ro("time_step_size", &SimulationGradients::time_step_size)
      .def_ro("weiler_tangential_distance_factor",
              &SimulationGradients::weiler_tangential_distance_factor)
      .def_prop_ro("gravity", [](const SimulationGradients &gradients) {
        return nb::make_tuple(gradients.gravity[0], gradients.gravity[1],
                              gradients.gravity[2]);
      });

  nb::class_<StepRecord>(module, "StepRecord")
      .def_prop_ro("particle_count", &StepRecord::particleCount)
      .def_prop_ro("divergence_iterations", &StepRecord::divergenceIterations)
      .def_prop_ro("pressure_iterations", &StepRecord::pressureIterations)
      .def("pullback", [](const StepRecord &record,
                          const CotangentArray &position_cotangent,
                          const CotangentArray &velocity_cotangent) {
        const std::size_t particle_count =
            static_cast<std::size_t>(record.particleCount());
        if (position_cotangent.ndim() != 2 ||
            position_cotangent.shape(0) != particle_count ||
            position_cotangent.shape(1) != 3) {
          throw nb::value_error(
              "position_cotangent must have shape [particle_count, 3]");
        }
        if (velocity_cotangent.ndim() != 2 ||
            velocity_cotangent.shape(0) != particle_count ||
            velocity_cotangent.shape(1) != 3) {
          throw nb::value_error(
              "velocity_cotangent must have shape [particle_count, 3]");
        }
        nb::gil_scoped_release release;
        return std::make_unique<SimulationGradients>(record.pullback(
            position_cotangent.data(), velocity_cotangent.data()));
      });
}

} // namespace hagelslag
