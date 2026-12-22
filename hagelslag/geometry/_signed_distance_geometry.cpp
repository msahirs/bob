#include "hagelslag/geometry/_signed_distance_geometry.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "hagelslag/geometry/_cubic_lagrange.h"

namespace hagelslag {
namespace {

// Distance to an axis-aligned box over the first `dimension` axes.
Real boxSignedDistance(const AxisAlignedBoundingBox &box, const Real *point,
                       int dimension) {
  Real outside_squared = Real{0};
  Real maximum_inside_distance = -std::numeric_limits<Real>::infinity();
  for (int axis = 0; axis < dimension; ++axis) {
    const Real center = Real{0.5} * (box.minimum[axis] + box.maximum[axis]);
    const Real half_extent =
        Real{0.5} * (box.maximum[axis] - box.minimum[axis]);
    const Real distance = std::abs(point[axis] - center) - half_extent;
    outside_squared +=
        std::max(distance, Real{0}) * std::max(distance, Real{0});
    maximum_inside_distance = std::max(maximum_inside_distance, distance);
  }
  return std::sqrt(outside_squared) +
         std::min(maximum_inside_distance, Real{0});
}

Real combine(BooleanOperation operation, Real first_distance,
             Real second_distance) {
  switch (operation) {
  case BooleanOperation::Union:
    return std::min(first_distance, second_distance);
  case BooleanOperation::Intersection:
    return std::max(first_distance, second_distance);
  case BooleanOperation::Difference:
    return std::max(first_distance, -second_distance);
  }
  __builtin_unreachable();
}

} // namespace

BoxGeometry::BoxGeometry(const std::array<Real, 3> &minimum,
                         const std::array<Real, 3> &maximum)
    : bounds_{minimum, maximum} {
  for (int axis = 0; axis < 3; ++axis) {
    if (!(minimum[axis] < maximum[axis])) {
      throw std::invalid_argument("box bounds must have positive extent");
    }
  }
}

Real BoxGeometry::signedDistance(const Real *point) const {
  return boxSignedDistance(bounds_, point, 3);
}

Real BoxGeometry::signedDistance2D(const Real *point) const {
  return boxSignedDistance(bounds_, point, 2);
}

SphereGeometry::SphereGeometry(const std::array<Real, 3> &center, Real radius)
    : center_(center), radius_(radius) {
  if (!(radius > Real{0})) {
    throw std::invalid_argument("sphere radius must be positive");
  }
}

Real SphereGeometry::signedDistance(const Real *point) const {
  const Real dx = point[0] - center_[0];
  const Real dy = point[1] - center_[1];
  const Real dz = point[2] - center_[2];
  return std::sqrt(dx * dx + dy * dy + dz * dz) - radius_;
}

Real SphereGeometry::signedDistance2D(const Real *point) const {
  const Real dx = point[0] - center_[0];
  const Real dy = point[1] - center_[1];
  return std::sqrt(dx * dx + dy * dy) - radius_;
}

AxisAlignedBoundingBox SphereGeometry::bounds() const {
  AxisAlignedBoundingBox result;
  for (int axis = 0; axis < 3; ++axis) {
    result.minimum[axis] = center_[axis] - radius_;
    result.maximum[axis] = center_[axis] + radius_;
  }
  return result;
}

CylinderGeometry::CylinderGeometry(const std::array<Real, 3> &center,
                                   const std::array<Real, 3> &axis, Real radius,
                                   Real half_height)
    : center_(center), axis_(axis), radius_(radius), half_height_(half_height) {
  const Real length = std::sqrt(axis_[0] * axis_[0] + axis_[1] * axis_[1] +
                                axis_[2] * axis_[2]);
  if (!(length > Real{0}) || !(radius > Real{0}) || !(half_height > Real{0})) {
    throw std::invalid_argument(
        "cylinder axis, radius, and half-height must be nonzero");
  }
  for (Real &component : axis_)
    component /= length;
}

Real CylinderGeometry::signedDistance(const Real *point) const {
  const Real relative[3] = {point[0] - center_[0], point[1] - center_[1],
                            point[2] - center_[2]};
  const Real axial =
      relative[0] * axis_[0] + relative[1] * axis_[1] + relative[2] * axis_[2];
  const Real radial_squared =
      std::max(relative[0] * relative[0] + relative[1] * relative[1] +
                   relative[2] * relative[2] - axial * axial,
               Real{0});
  const Real radial_distance = std::sqrt(radial_squared) - radius_;
  const Real cap_distance = std::abs(axial) - half_height_;
  const Real outside_radial = std::max(radial_distance, Real{0});
  const Real outside_cap = std::max(cap_distance, Real{0});
  return std::sqrt(outside_radial * outside_radial +
                   outside_cap * outside_cap) +
         std::min(std::max(radial_distance, cap_distance), Real{0});
}

Real CylinderGeometry::signedDistance2D(const Real *point) const {
  const Real dx = point[0] - center_[0];
  const Real dy = point[1] - center_[1];
  return std::sqrt(dx * dx + dy * dy) - radius_;
}

AxisAlignedBoundingBox CylinderGeometry::bounds() const {
  AxisAlignedBoundingBox result;
  for (int component = 0; component < 3; ++component) {
    const Real radial_extent =
        radius_ * std::sqrt(std::max(
                      Real{1} - axis_[component] * axis_[component], Real{0}));
    const Real extent =
        half_height_ * std::abs(axis_[component]) + radial_extent;
    result.minimum[component] = center_[component] - extent;
    result.maximum[component] = center_[component] + extent;
  }
  return result;
}

bool CubicLagrangeGridView::interpolate(const Real *point, Real *value,
                                        Real *gradient) const {
  std::int32_t cell_index[3];
  Real local_coordinates[3];
  for (int axis = 0; axis < 3; ++axis) {
    if (point[axis] < domain_minimum[axis] ||
        point[axis] > domain_maximum[axis]) {
      return false;
    }
    cell_index[axis] =
        std::min(std::max(static_cast<std::int32_t>(
                              std::floor((point[axis] - domain_minimum[axis]) *
                                         inverse_cell_size[axis])),
                          std::int32_t{0}),
                 resolution[axis] - 1);
    const Real cell_minimum =
        domain_minimum[axis] +
        static_cast<Real>(cell_index[axis]) * cell_size[axis];
    local_coordinates[axis] =
        Real{2} * (point[axis] - cell_minimum) / cell_size[axis] - Real{1};
  }
  const std::int64_t cell_id =
      cell_index[0] +
      static_cast<std::int64_t>(resolution[0]) *
          (cell_index[1] +
           static_cast<std::int64_t>(resolution[1]) * cell_index[2]);
  const std::int32_t *cell = cells + 32 * cell_id;
  const ShapeCoordinate x = ShapeCoordinate::Seed(local_coordinates[0], 0);
  const ShapeCoordinate y = ShapeCoordinate::Seed(local_coordinates[1], 1);
  const ShapeCoordinate z = ShapeCoordinate::Seed(local_coordinates[2], 2);
  ShapeCoordinate field;
  for (int node = 0; node < 32; ++node) {
    field = field + nodes[cell[node]] * ShapeValue(node, x, y, z);
  }
  *value = field.value;
  if (gradient != nullptr) {
    for (int axis = 0; axis < 3; ++axis) {
      gradient[axis] = field.derivative[axis] * Real{2} / cell_size[axis];
    }
  }
  return true;
}

CubicLagrangeGridView CubicLagrangeGrid::view() const {
  return {domain_minimum.data(), domain_maximum.data(),    resolution.data(),
          cell_size.data(),      inverse_cell_size.data(), cells.data(),
          nodes.data()};
}

SampledSignedDistanceGeometry::SampledSignedDistanceGeometry(
    const AxisAlignedBoundingBox &bounds, CubicLagrangeGrid grid, bool inverted)
    : bounds_(bounds), grid_(std::move(grid)), inverted_(inverted) {}

Real SampledSignedDistanceGeometry::signedDistance(const Real *point) const {
  Real value;
  if (!grid_.view().interpolate(point, &value, nullptr)) {
    return std::numeric_limits<Real>::infinity();
  }
  return inverted_ ? -value : value;
}

Real SampledSignedDistanceGeometry::signedDistance2D(const Real *point) const {
  const Real projected[3] = {point[0], point[1],
                             Real{0.5} *
                                 (bounds_.minimum[2] + bounds_.maximum[2])};
  return signedDistance(projected);
}

BooleanGeometry::BooleanGeometry(
    std::shared_ptr<const SignedDistanceGeometry> first,
    std::shared_ptr<const SignedDistanceGeometry> second,
    BooleanOperation operation)
    : first_(std::move(first)), second_(std::move(second)),
      operation_(operation) {
  if (first_ == nullptr || second_ == nullptr) {
    throw std::invalid_argument("boolean geometry operands are required");
  }
}

Real BooleanGeometry::signedDistance(const Real *point) const {
  return combine(operation_, first_->signedDistance(point),
                 second_->signedDistance(point));
}

Real BooleanGeometry::signedDistance2D(const Real *point) const {
  return combine(operation_, first_->signedDistance2D(point),
                 second_->signedDistance2D(point));
}

AxisAlignedBoundingBox BooleanGeometry::bounds() const {
  const AxisAlignedBoundingBox first_bounds = first_->bounds();
  const AxisAlignedBoundingBox second_bounds = second_->bounds();
  AxisAlignedBoundingBox result = first_bounds;
  if (operation_ == BooleanOperation::Union) {
    for (int axis = 0; axis < 3; ++axis) {
      result.minimum[axis] =
          std::min(first_bounds.minimum[axis], second_bounds.minimum[axis]);
      result.maximum[axis] =
          std::max(first_bounds.maximum[axis], second_bounds.maximum[axis]);
    }
  } else if (operation_ == BooleanOperation::Intersection) {
    for (int axis = 0; axis < 3; ++axis) {
      result.minimum[axis] =
          std::max(first_bounds.minimum[axis], second_bounds.minimum[axis]);
      result.maximum[axis] =
          std::min(first_bounds.maximum[axis], second_bounds.maximum[axis]);
    }
  }
  return result;
}

} // namespace hagelslag
