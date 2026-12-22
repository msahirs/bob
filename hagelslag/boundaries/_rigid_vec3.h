#pragma once

// 3-vector and rigid-frame primitives. Rotations are local-to-world and stored
// row-major: world = R * local + position.

#include "hagelslag/solvers/sph/_types.h"

namespace hagelslag {

inline Real Dot3(const Real *a, const Real *b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline void Cross3(const Real *a, const Real *b, Real *out) {
  out[0] = a[1] * b[2] - a[2] * b[1];
  out[1] = a[2] * b[0] - a[0] * b[2];
  out[2] = a[0] * b[1] - a[1] * b[0];
}

// world = R * local, for directions.
inline void RotateToWorld(const Real *local, const Real *rotation,
                          Real *world) {
  for (int row = 0; row < 3; ++row) {
    world[row] = rotation[3 * row] * local[0] +
                 rotation[3 * row + 1] * local[1] +
                 rotation[3 * row + 2] * local[2];
  }
}

// world = R * local + position.
inline void LocalToWorld(const Real *local, const Real *position,
                         const Real *rotation, Real *world) {
  for (int row = 0; row < 3; ++row) {
    world[row] = position[row] + rotation[3 * row] * local[0] +
                 rotation[3 * row + 1] * local[1] +
                 rotation[3 * row + 2] * local[2];
  }
}

// local = R^T * (world - position); the exact inverse of LocalToWorld.
inline void WorldToLocal(const Real *world, const Real *position,
                         const Real *rotation, Real *local) {
  const Real relative[3] = {world[0] - position[0], world[1] - position[1],
                            world[2] - position[2]};
  for (int axis = 0; axis < 3; ++axis) {
    local[axis] = rotation[axis] * relative[0] +
                  rotation[3 + axis] * relative[1] +
                  rotation[6 + axis] * relative[2];
  }
}

} // namespace hagelslag
