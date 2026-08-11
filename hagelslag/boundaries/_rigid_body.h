#pragma once

#include <algorithm>
#include <cmath>

#include "hagelslag/boundaries/_rigid_vec3.h"

namespace hagelslag {

inline void constrainRigidStateToPlane(Real *rotation, Real *velocity,
                                       Real *angular_velocity) {
  const Real yaw = std::atan2(rotation[3], rotation[0]);
  const Real cosine = std::cos(yaw);
  const Real sine = std::sin(yaw);
  const Real planar_rotation[9] = {
      cosine, -sine, Real{0}, sine, cosine, Real{0}, Real{0}, Real{0}, Real{1}};
  std::copy(planar_rotation, planar_rotation + 9, rotation);
  velocity[2] = Real{0};
  angular_velocity[0] = Real{0};
  angular_velocity[1] = Real{0};
}

// Computes R I_body^-1 R^T for a row-major local-to-world rotation.
inline void computeWorldInverseInertia(const Real *rotation,
                                       const Real *local_inverse_inertia,
                                       Real *world_inverse_inertia) {
  Real rotation_times_inertia[9];
  for (int row = 0; row < 3; ++row) {
    for (int column = 0; column < 3; ++column) {
      rotation_times_inertia[3 * row + column] =
          rotation[3 * row] * local_inverse_inertia[column] +
          rotation[3 * row + 1] * local_inverse_inertia[3 + column] +
          rotation[3 * row + 2] * local_inverse_inertia[6 + column];
    }
  }
  for (int row = 0; row < 3; ++row) {
    for (int column = 0; column < 3; ++column) {
      world_inverse_inertia[3 * row + column] =
          rotation_times_inertia[3 * row] * rotation[3 * column] +
          rotation_times_inertia[3 * row + 1] * rotation[3 * column + 1] +
          rotation_times_inertia[3 * row + 2] * rotation[3 * column + 2];
    }
  }
}

// Exact constant-angular-velocity pose update on SO(3). This same primitive is
// used by contact prediction and committed rigid-body integration.
inline void predictRigidPose(const Real *position, const Real *rotation,
                             const Real *velocity, const Real *angular_velocity,
                             Real time_step_size, Real *predicted_position,
                             Real *predicted_rotation) {
  for (int axis = 0; axis < 3; ++axis) {
    predicted_position[axis] = position[axis] + time_step_size * velocity[axis];
  }
  const Real speed = std::sqrt(Dot3(angular_velocity, angular_velocity));
  if (!(speed > Real{0})) {
    std::copy(rotation, rotation + 9, predicted_rotation);
    return;
  }
  const Real angle = time_step_size * speed;
  const Real axis[3] = {angular_velocity[0] / speed,
                        angular_velocity[1] / speed,
                        angular_velocity[2] / speed};
  const Real sine = std::sin(angle);
  const Real cosine = std::cos(angle);
  const Real one_minus_cosine = Real{1} - cosine;
  const Real delta[9] = {cosine + axis[0] * axis[0] * one_minus_cosine,
                         axis[0] * axis[1] * one_minus_cosine - axis[2] * sine,
                         axis[0] * axis[2] * one_minus_cosine + axis[1] * sine,
                         axis[1] * axis[0] * one_minus_cosine + axis[2] * sine,
                         cosine + axis[1] * axis[1] * one_minus_cosine,
                         axis[1] * axis[2] * one_minus_cosine - axis[0] * sine,
                         axis[2] * axis[0] * one_minus_cosine - axis[1] * sine,
                         axis[2] * axis[1] * one_minus_cosine + axis[0] * sine,
                         cosine + axis[2] * axis[2] * one_minus_cosine};
  for (int row = 0; row < 3; ++row) {
    for (int column = 0; column < 3; ++column) {
      predicted_rotation[3 * row + column] =
          delta[3 * row] * rotation[column] +
          delta[3 * row + 1] * rotation[3 + column] +
          delta[3 * row + 2] * rotation[6 + column];
    }
  }
}

} // namespace hagelslag
