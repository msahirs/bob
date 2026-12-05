#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "hagelslag/solvers/sph/_types.h"

namespace hagelslag {

struct AxisAlignedBoundingBox {
  std::array<Real, 3> minimum{};
  std::array<Real, 3> maximum{};
};

class SignedDistanceGeometry {
public:
  virtual ~SignedDistanceGeometry() = default;
  virtual Real signedDistance(const Real *point) const = 0;
  virtual Real signedDistance2D(const Real *point) const {
    return signedDistance(point);
  }
  virtual AxisAlignedBoundingBox bounds() const = 0;
};

class BoxGeometry final : public SignedDistanceGeometry {
public:
  BoxGeometry(const std::array<Real, 3> &minimum,
              const std::array<Real, 3> &maximum);

  Real signedDistance(const Real *point) const override;
  Real signedDistance2D(const Real *point) const override;
  AxisAlignedBoundingBox bounds() const override { return bounds_; }

private:
  AxisAlignedBoundingBox bounds_;
};

class SphereGeometry final : public SignedDistanceGeometry {
public:
  SphereGeometry(const std::array<Real, 3> &center, Real radius);

  Real signedDistance(const Real *point) const override;
  Real signedDistance2D(const Real *point) const override;
  AxisAlignedBoundingBox bounds() const override;

private:
  std::array<Real, 3> center_;
  Real radius_;
};

class CylinderGeometry final : public SignedDistanceGeometry {
public:
  CylinderGeometry(const std::array<Real, 3> &center,
                   const std::array<Real, 3> &axis, Real radius,
                   Real half_height);

  Real signedDistance(const Real *point) const override;
  Real signedDistance2D(const Real *point) const override;
  AxisAlignedBoundingBox bounds() const override;

private:
  std::array<Real, 3> center_;
  std::array<Real, 3> axis_;
  Real radius_;
  Real half_height_;
};

struct CubicLagrangeGridView {
  const Real *domain_minimum = nullptr;
  const Real *domain_maximum = nullptr;
  const std::int32_t *resolution = nullptr;
  const Real *cell_size = nullptr;
  const Real *inverse_cell_size = nullptr;
  const std::int32_t *cells = nullptr;
  const Real *nodes = nullptr;

  bool interpolate(const Real *point, Real *value, Real *gradient) const;
};

struct CubicLagrangeGrid {
  std::array<Real, 3> domain_minimum{};
  std::array<Real, 3> domain_maximum{};
  std::array<std::int32_t, 3> resolution{};
  std::array<Real, 3> cell_size{};
  std::array<Real, 3> inverse_cell_size{};
  std::vector<std::int32_t> cells;
  std::vector<Real> nodes;

  CubicLagrangeGridView view() const;
};

class SampledSignedDistanceGeometry final : public SignedDistanceGeometry {
public:
  SampledSignedDistanceGeometry(const AxisAlignedBoundingBox &bounds,
                                CubicLagrangeGrid grid, bool inverted = false);

  Real signedDistance(const Real *point) const override;
  Real signedDistance2D(const Real *point) const override;
  AxisAlignedBoundingBox bounds() const override { return bounds_; }
  const CubicLagrangeGrid &grid() const { return grid_; }

private:
  AxisAlignedBoundingBox bounds_;
  CubicLagrangeGrid grid_;
  bool inverted_;
};

enum class BooleanOperation : std::int32_t {
  Union = 0,
  Intersection = 1,
  Difference = 2,
};

class BooleanGeometry final : public SignedDistanceGeometry {
public:
  BooleanGeometry(std::shared_ptr<const SignedDistanceGeometry> first,
                  std::shared_ptr<const SignedDistanceGeometry> second,
                  BooleanOperation operation);

  Real signedDistance(const Real *point) const override;
  Real signedDistance2D(const Real *point) const override;
  AxisAlignedBoundingBox bounds() const override;

private:
  std::shared_ptr<const SignedDistanceGeometry> first_;
  std::shared_ptr<const SignedDistanceGeometry> second_;
  BooleanOperation operation_;
};

} // namespace hagelslag
