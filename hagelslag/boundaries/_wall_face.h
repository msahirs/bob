#pragma once

#include <cstdint>
#include <vector>

#include "hagelslag/solvers/sph/_types.h"

namespace hagelslag {

class BoundaryModel;
struct FluidModelView;

// One flat piece of wall as a fluid particle sees it. `flux` is the magnitude
// of its share of grad(lambda), lambda being the wall's part of the particle's
// density sum over rho0.
struct WallFace {
  Real normal[3];   // into the fluid
  Real flux;        // |grad lambda|
  Real distance;    // particle centre to wall
  Real velocity[3]; // of the wall
  std::int64_t body;
};

// The wall faces near every particle, in particle order. A corner contributes
// one face per wall, so that each carries its own normal and distance.
class WallFaceList final {
public:
  // Call after the neighbour search and the boundary update.
  void update(const FluidModelView &fluid, const BoundaryModel &boundary_model);
  const std::int64_t *offsets() const { return offsets_.data(); }
  const WallFace *faces() const { return faces_.data(); }

private:
  std::vector<std::int64_t> offsets_;
  std::vector<WallFace> faces_;
};

} // namespace hagelslag
