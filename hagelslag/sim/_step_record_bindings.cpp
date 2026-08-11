#include "hagelslag/sim/_step_record_bindings.h"

#include <cstddef>
#include <memory>

#include "nanobind/ndarray.h"
#include "nanobind/stl/unique_ptr.h"

#include "hagelslag/sim/_step_record.h"
#include "hagelslag/solvers/dfsph/_step_record_dfsph.h"

namespace nb = nanobind;

namespace hagelslag {
namespace {

using CotangentArray =
    nb::ndarray<const Real, nb::numpy, nb::c_contig, nb::device::cpu>;
using GradientArray =
    nb::ndarray<Real, nb::numpy, nb::c_contig, nb::device::cpu>;

nb::object vectorGradientView(DFSPHGradients &gradients,
                              std::vector<Real> &values) {
  nb::object owner = nb::cast(&gradients, nb::rv_policy::reference);
  return nb::cast(
      GradientArray(values.data(), {values.size() / 3, std::size_t{3}}, owner));
}

nb::object scalarGradientView(DFSPHGradients &gradients,
                              std::vector<Real> &values) {
  nb::object owner = nb::cast(&gradients, nb::rv_policy::reference);
  return nb::cast(GradientArray(values.data(), {values.size()}, owner));
}

nb::object matrixGradientView(DFSPHGradients &gradients,
                              std::vector<Real> &values) {
  nb::object owner = nb::cast(&gradients, nb::rv_policy::reference);
  return nb::cast(GradientArray(
      values.data(), {values.size() / 9, std::size_t{3}, std::size_t{3}},
      owner));
}

} // namespace

void registerStepRecordBindings(nb::module_ &module) {
  nb::class_<DFSPHGradients>(module, "DFSPHGradients")
      .def_prop_ro("positions",
                   [](DFSPHGradients &gradients) {
                     return vectorGradientView(gradients, gradients.positions);
                   })
      .def_prop_ro("velocities",
                   [](DFSPHGradients &gradients) {
                     return vectorGradientView(gradients, gradients.velocities);
                   })
      .def_prop_ro("volumes",
                   [](DFSPHGradients &gradients) {
                     return scalarGradientView(gradients, gradients.volumes);
                   })
      .def_prop_ro("pressure_multipliers",
                   [](DFSPHGradients &gradients) {
                     return scalarGradientView(gradients,
                                               gradients.pressure_multipliers);
                   })
      .def_prop_ro("divergence_multipliers",
                   [](DFSPHGradients &gradients) {
                     return scalarGradientView(
                         gradients, gradients.divergence_multipliers);
                   })
      .def_prop_ro("viscosity_history",
                   [](DFSPHGradients &gradients) {
                     return vectorGradientView(gradients,
                                               gradients.viscosity_history);
                   })
      .def_prop_ro("vorticity_history",
                   [](DFSPHGradients &gradients) {
                     return vectorGradientView(gradients,
                                               gradients.vorticity_history);
                   })
      .def_prop_ro("boundary_positions",
                   [](DFSPHGradients &gradients) {
                     return vectorGradientView(gradients,
                                               gradients.boundary_positions);
                   })
      .def_prop_ro("boundary_velocities",
                   [](DFSPHGradients &gradients) {
                     return vectorGradientView(gradients,
                                               gradients.boundary_velocities);
                   })
      .def_prop_ro("boundary_volumes",
                   [](DFSPHGradients &gradients) {
                     return scalarGradientView(gradients,
                                               gradients.boundary_volumes);
                   })
      .def_prop_ro("akinci_local_sample_positions",
                   [](DFSPHGradients &gradients) {
                     return vectorGradientView(
                         gradients, gradients.akinci_local_sample_positions);
                   })
      .def_prop_ro("signed_distance_nodes",
                   [](DFSPHGradients &gradients) {
                     return scalarGradientView(gradients,
                                               gradients.signed_distance_nodes);
                   })
      .def_prop_ro("boundary_volume_nodes",
                   [](DFSPHGradients &gradients) {
                     return scalarGradientView(gradients,
                                               gradients.boundary_volume_nodes);
                   })
      .def_prop_ro("body_positions",
                   [](DFSPHGradients &gradients) {
                     return vectorGradientView(gradients,
                                               gradients.body_positions);
                   })
      .def_prop_ro("body_velocities",
                   [](DFSPHGradients &gradients) {
                     return vectorGradientView(gradients,
                                               gradients.body_velocities);
                   })
      .def_prop_ro("body_angular_velocities",
                   [](DFSPHGradients &gradients) {
                     return vectorGradientView(
                         gradients, gradients.body_angular_velocities);
                   })
      .def_prop_ro("body_inverse_masses",
                   [](DFSPHGradients &gradients) {
                     return scalarGradientView(gradients,
                                               gradients.body_inverse_masses);
                   })
      .def_prop_ro("body_world_inverse_inertia",
                   [](DFSPHGradients &gradients) {
                     return matrixGradientView(
                         gradients, gradients.body_world_inverse_inertia);
                   })
      .def_prop_ro("body_rotations",
                   [](DFSPHGradients &gradients) {
                     return matrixGradientView(gradients,
                                               gradients.body_rotations);
                   })
      .def_prop_ro("boundary_map_support_radii",
                   [](DFSPHGradients &gradients) {
                     return scalarGradientView(
                         gradients, gradients.boundary_map_support_radii);
                   })
      .def_ro("viscosity", &DFSPHGradients::viscosity)
      .def_ro("boundary_viscosity", &DFSPHGradients::boundary_viscosity)
      .def_ro("rest_density", &DFSPHGradients::rest_density)
      .def_ro("support_radius", &DFSPHGradients::support_radius)
      .def_ro("time_step_size", &DFSPHGradients::time_step_size)
      .def_ro("weiler_tangential_distance_factor",
              &DFSPHGradients::weiler_tangential_distance_factor)
      .def_ro("vorticity_refinement_coefficient",
              &DFSPHGradients::vorticity_refinement_coefficient)
      .def_ro("vorticity_kinematic_viscosity",
              &DFSPHGradients::vorticity_kinematic_viscosity)
      .def_prop_ro("gravity", [](const DFSPHGradients &gradients) {
        return nb::make_tuple(gradients.gravity[0], gradients.gravity[1],
                              gradients.gravity[2]);
      });

  nb::class_<StepRecord>(module, "StepRecord");

  nb::class_<DFSPHStepRecord, StepRecord>(module, "DFSPHStepRecord")
      .def_prop_ro("particle_count", &DFSPHStepRecord::particleCount)
      .def_prop_ro("divergence_iterations",
                   &DFSPHStepRecord::divergenceIterations)
      .def_prop_ro("pressure_iterations", &DFSPHStepRecord::pressureIterations)
      .def("pullback", [](const DFSPHStepRecord &record,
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
        return std::make_unique<DFSPHGradients>(record.pullback(
            position_cotangent.data(), velocity_cotangent.data()));
      });
}

} // namespace hagelslag
