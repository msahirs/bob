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
      .def_ro("viscosity", &SimulationGradients::viscosity)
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
