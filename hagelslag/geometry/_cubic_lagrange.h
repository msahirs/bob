#pragma once

#include "hagelslag/solvers/sph/_types.h"

namespace hagelslag {

// The 32-node cubic Lagrange basis of Discregrid. ShapeValue is written once
// for a plain Real and for a ShapeCoordinate, which carries the three
// derivatives through the expression, so a field gradient is exact.
struct ShapeCoordinate {
  Real value;
  Real derivative[3];

  ShapeCoordinate(Real v = Real{0})
      : value(v), derivative{Real{0}, Real{0}, Real{0}} {}
  static ShapeCoordinate Seed(Real value, int axis) {
    ShapeCoordinate result(value);
    result.derivative[axis] = Real{1};
    return result;
  }
};

inline ShapeCoordinate operator+(const ShapeCoordinate &a,
                                 const ShapeCoordinate &b) {
  ShapeCoordinate result(a.value + b.value);
  for (int axis = 0; axis < 3; ++axis)
    result.derivative[axis] = a.derivative[axis] + b.derivative[axis];
  return result;
}
inline ShapeCoordinate operator-(const ShapeCoordinate &a,
                                 const ShapeCoordinate &b) {
  ShapeCoordinate result(a.value - b.value);
  for (int axis = 0; axis < 3; ++axis)
    result.derivative[axis] = a.derivative[axis] - b.derivative[axis];
  return result;
}
inline ShapeCoordinate operator-(Real a, const ShapeCoordinate &b) {
  return ShapeCoordinate(a) - b;
}
inline ShapeCoordinate operator+(Real a, const ShapeCoordinate &b) {
  return ShapeCoordinate(a) + b;
}
inline ShapeCoordinate operator*(const ShapeCoordinate &a,
                                 const ShapeCoordinate &b) {
  ShapeCoordinate result(a.value * b.value);
  for (int axis = 0; axis < 3; ++axis)
    result.derivative[axis] =
        a.derivative[axis] * b.value + a.value * b.derivative[axis];
  return result;
}
inline ShapeCoordinate operator*(Real a, const ShapeCoordinate &b) {
  ShapeCoordinate result(a * b.value);
  for (int axis = 0; axis < 3; ++axis)
    result.derivative[axis] = a * b.derivative[axis];
  return result;
}
inline ShapeCoordinate operator/(const ShapeCoordinate &a, Real b) {
  return (Real{1} / b) * a;
}

template <typename Scalar>
inline Scalar ShapeValue(int k, Scalar x, Scalar y, Scalar z) {
  const Scalar x2 = x * x, y2 = y * y, z2 = z * z;
  const Scalar omx = Real{1} - x, opx = Real{1} + x;
  const Scalar omy = Real{1} - y, opy = Real{1} + y;
  const Scalar omz = Real{1} - z, opz = Real{1} + z;
  const Scalar om3x = Real{1} - Real{3} * x, op3x = Real{1} + Real{3} * x;
  const Scalar om3y = Real{1} - Real{3} * y, op3y = Real{1} + Real{3} * y;
  const Scalar om3z = Real{1} - Real{3} * z, op3z = Real{1} + Real{3} * z;
  const Scalar omx2 = Real{1} - x2, omy2 = Real{1} - y2, omz2 = Real{1} - z2;
  const Scalar fac = (Real{9} * (x2 + y2 + z2) - Real{19}) / Real{64};
  switch (k) {
  case 0:
    return fac * omx * omy * omz;
  case 1:
    return fac * opx * omy * omz;
  case 2:
    return fac * omx * opy * omz;
  case 3:
    return fac * opx * opy * omz;
  case 4:
    return fac * omx * omy * opz;
  case 5:
    return fac * opx * omy * opz;
  case 6:
    return fac * omx * opy * opz;
  case 7:
    return fac * opx * opy * opz;
  case 8:
    return Real{9} * omx2 * om3x * omy * omz / Real{64};
  case 9:
    return Real{9} * omx2 * op3x * omy * omz / Real{64};
  case 10:
    return Real{9} * omx2 * om3x * omy * opz / Real{64};
  case 11:
    return Real{9} * omx2 * op3x * omy * opz / Real{64};
  case 12:
    return Real{9} * omx2 * om3x * opy * omz / Real{64};
  case 13:
    return Real{9} * omx2 * op3x * opy * omz / Real{64};
  case 14:
    return Real{9} * omx2 * om3x * opy * opz / Real{64};
  case 15:
    return Real{9} * omx2 * op3x * opy * opz / Real{64};
  case 16:
    return Real{9} * omy2 * om3y * omx * omz / Real{64};
  case 17:
    return Real{9} * omy2 * op3y * omx * omz / Real{64};
  case 18:
    return Real{9} * omy2 * om3y * opx * omz / Real{64};
  case 19:
    return Real{9} * omy2 * op3y * opx * omz / Real{64};
  case 20:
    return Real{9} * omy2 * om3y * omx * opz / Real{64};
  case 21:
    return Real{9} * omy2 * op3y * omx * opz / Real{64};
  case 22:
    return Real{9} * omy2 * om3y * opx * opz / Real{64};
  case 23:
    return Real{9} * omy2 * op3y * opx * opz / Real{64};
  case 24:
    return Real{9} * omz2 * om3z * omx * omy / Real{64};
  case 25:
    return Real{9} * omz2 * op3z * omx * omy / Real{64};
  case 26:
    return Real{9} * omz2 * om3z * omx * opy / Real{64};
  case 27:
    return Real{9} * omz2 * op3z * omx * opy / Real{64};
  case 28:
    return Real{9} * omz2 * om3z * opx * omy / Real{64};
  case 29:
    return Real{9} * omz2 * op3z * opx * omy / Real{64};
  case 30:
    return Real{9} * omz2 * om3z * opx * opy / Real{64};
  default:
    return Real{9} * omz2 * op3z * opx * opy / Real{64};
  }
}

} // namespace hagelslag
