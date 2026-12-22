#include "hagelslag/boundaries/_wall_face.h"

#include <algorithm>
#include <cmath>

#include <omp.h>

#include "hagelslag/boundaries/_boundary_model.h"
#include "hagelslag/solvers/sph/_kernels.h"
#include "hagelslag/solvers/sph/_neighbor_iteration.h"

namespace hagelslag {
namespace {

// The faces of all bodies near particle i.
void collectFaces(const FluidModelView &fluid, const BoundaryModel &model,
                  std::int64_t i, std::vector<WallFace> &faces) {
  if (!fluid.active[i])
    return;
  const auto gradientOf = [&](std::int64_t slot, Real *dx, Real *gradient) {
    boundaryDisplacement(fluid, i, slot, dx);
    SimulationKernel::gradW(dx, fluid.support_radius, gradient, fluid.sim2d,
                            fluid.kernel_method);
    for (int c = 0; c < 3; ++c)
      gradient[c] *= fluid.boundary_volumes[slot];
  };
  if (hasVolumeMapBoundary(fluid)) {
    for (std::int64_t body = 0; body < fluid.boundary_body_count; ++body) {
      const std::int64_t slot = body * fluid.boundary_count + i;
      if (!(fluid.boundary_volumes[slot] > Real{0}))
        continue;
      Real dx[3], gradient[3];
      gradientOf(slot, dx, gradient);
      WallFace found[3];
      const int count =
          model.wallFaces(body, fluid.positions + 3 * i, gradient, found);
      if (count > 0) {
        for (int k = 0; k < count; ++k) {
          for (int c = 0; c < 3; ++c)
            found[k].velocity[c] = fluid.boundary_velocities[3 * slot + c];
          faces.push_back(found[k]);
        }
        continue;
      }
      const Real flux =
          std::sqrt(gradient[0] * gradient[0] + gradient[1] * gradient[1] +
                    gradient[2] * gradient[2]);
      if (!(flux > Real{0}))
        continue;
      WallFace face;
      face.flux = flux;
      face.body = body;
      face.distance = fluid.boundary_surface_distance != nullptr
                          ? std::max(fluid.boundary_surface_distance[slot],
                                     Real{0})
                          : Real{0};
      for (int c = 0; c < 3; ++c) {
        face.normal[c] = -gradient[c] / flux;
        face.velocity[c] = fluid.boundary_velocities[3 * slot + c];
      }
      faces.push_back(face);
    }
    return;
  }
  if (!hasParticleSampleBoundary(fluid))
    return;
  // Particle samples: all samples of one body act as one face.
  const std::int64_t count = boundaryNeighborCount(fluid, i);
  for (std::int64_t target = 0; target < fluid.boundary_body_count; ++target) {
    Real total[3] = {}, velocity[3] = {}, weight = Real{0};
    for (std::int64_t ordinal = 0; ordinal < count; ++ordinal) {
      std::int64_t slot, body;
      if (!boundaryNeighbor(fluid, i, ordinal, slot, body) || body != target)
        continue;
      Real dx[3], gradient[3];
      gradientOf(slot, dx, gradient);
      const Real size =
          std::sqrt(gradient[0] * gradient[0] + gradient[1] * gradient[1] +
                    gradient[2] * gradient[2]);
      weight += size;
      for (int c = 0; c < 3; ++c) {
        total[c] += gradient[c];
        velocity[c] += size * fluid.boundary_velocities[3 * slot + c];
      }
    }
    const Real flux = std::sqrt(total[0] * total[0] + total[1] * total[1] +
                                total[2] * total[2]);
    if (!(flux > Real{0}) || !(weight > Real{0}))
      continue;
    for (int c = 0; c < 3; ++c)
      velocity[c] /= weight;
    WallFace found[3];
    const int split =
        model.wallFaces(target, fluid.positions + 3 * i, total, found);
    if (split > 0) {
      for (int k = 0; k < split; ++k) {
        std::copy_n(velocity, 3, found[k].velocity);
        faces.push_back(found[k]);
      }
      continue;
    }
    WallFace face;
    face.flux = flux;
    face.body = target;
    for (int c = 0; c < 3; ++c) {
      face.normal[c] = -total[c] / flux;
      face.velocity[c] = velocity[c];
    }
    Real moment = Real{0};
    for (std::int64_t ordinal = 0; ordinal < count; ++ordinal) {
      std::int64_t slot, body;
      if (!boundaryNeighbor(fluid, i, ordinal, slot, body) || body != target)
        continue;
      Real dx[3], gradient[3];
      gradientOf(slot, dx, gradient);
      Real depth = Real{0}, share = Real{0};
      for (int c = 0; c < 3; ++c) {
        depth += dx[c] * face.normal[c];
        share -= gradient[c] * face.normal[c];
      }
      moment += depth * share;
    }
    // The wall plane lies midway between the particle and its mirror image.
    face.distance = std::max(moment / (Real{2} * flux), Real{0});
    faces.push_back(face);
  }
}

} // namespace

void WallFaceList::update(const FluidModelView &fluid,
                          const BoundaryModel &boundary_model) {
  const std::int64_t count = fluid.active_count;
  offsets_.assign(static_cast<std::size_t>(count) + 1, 0);
  faces_.clear();
  if (!hasBoundaryData(fluid))
    return;
  std::vector<std::vector<WallFace>> thread_faces(omp_get_max_threads());
#pragma omp parallel
  {
    std::vector<WallFace> &mine = thread_faces[omp_get_thread_num()];
#pragma omp for schedule(static)
    for (std::int64_t i = 0; i < count; ++i) {
      const std::size_t before = mine.size();
      collectFaces(fluid, boundary_model, i, mine);
      offsets_[i + 1] = static_cast<std::int64_t>(mine.size() - before);
    }
  }
  for (std::int64_t i = 0; i < count; ++i)
    offsets_[i + 1] += offsets_[i];
  // Static scheduling hands out contiguous ranges in thread order.
  for (const std::vector<WallFace> &part : thread_faces)
    faces_.insert(faces_.end(), part.begin(), part.end());
}

} // namespace hagelslag
