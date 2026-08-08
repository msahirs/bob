#include "hagelslag/boundaries/_boundary_model_akinci2012.h"

#include <cmath>

#include "CompactNSearch.h"
#include "hagelslag/solvers/sph/_kernels.h"

namespace hagelslag {

void computeAkinciBoundaryVolumes(const Real *positions,
                                  std::int64_t particle_count,
                                  Real support_radius, bool simulation_2d,
                                  Real *volumes) {
  CompactNSearch::NeighborhoodSearch neighborhood_search(support_radius);
  neighborhood_search.add_point_set(
      positions, static_cast<std::size_t>(particle_count), false, false, true);
  neighborhood_search.find_neighbors();
  const auto &particles = neighborhood_search.point_set(0);
  const Real kernel_at_origin =
      SimulationKernel::W(Real{0}, support_radius, simulation_2d);
#pragma omp parallel for schedule(static)
  for (std::int64_t i = 0; i < particle_count; ++i) {
    Real kernel_sum = kernel_at_origin;
    const auto &neighbors =
        particles.neighbor_list(0, static_cast<unsigned int>(i));
    for (const unsigned int neighbor : neighbors) {
      const Real displacement[3] = {
          positions[3 * i] - positions[3 * neighbor],
          positions[3 * i + 1] - positions[3 * neighbor + 1],
          positions[3 * i + 2] - positions[3 * neighbor + 2],
      };
      const Real distance = std::sqrt(displacement[0] * displacement[0] +
                                      displacement[1] * displacement[1] +
                                      displacement[2] * displacement[2]);
      kernel_sum +=
          SimulationKernel::W(distance, support_radius, simulation_2d);
    }
    volumes[i] = Real{1} / kernel_sum;
  }
}

BoundaryModelAkinci2012::BoundaryModelAkinci2012(const Real *positions,
                                                 const Real *volumes,
                                                 std::int64_t particle_count)
    : positions_(positions, positions + 3 * particle_count),
      velocities_(static_cast<std::size_t>(3 * particle_count), Real{0}),
      volumes_(volumes, volumes + particle_count),
      particle_count_(particle_count),
      body_dynamic_(std::make_unique<bool[]>(1)) {
  body_dynamic_[0] = false;
}

void BoundaryModelAkinci2012::update(FluidModel & /*fluid_model*/,
                                     Real * /*diagnostics*/) {}

void BoundaryModelAkinci2012::addToFluidModelView(FluidModelView &view) {
  view.boundary_positions = positions_.data();
  view.boundary_velocities = velocities_.data();
  view.boundary_volumes = volumes_.data();
  view.boundary_count = particle_count_;
  view.boundary_body_count = 1;
  view.boundary_mode = 0;
  view.body_dynamic = body_dynamic_.get();
  view.body_angular_velocity = body_angular_velocity_;
}

} // namespace hagelslag
