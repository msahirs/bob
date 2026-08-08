#pragma once

#include <cstdint>
#include <vector>

#include "hagelslag/solvers/sph/_types.h"

namespace hagelslag {

struct SimulationGradients {
  std::vector<Real> positions;
  std::vector<Real> velocities;
  std::vector<Real> volumes;
  Real viscosity = Real{0};
  Real gravity[3] = {Real{0}, Real{0}, Real{0}};
};

class StepRecord {
public:
  virtual ~StepRecord() = default;
  StepRecord(const StepRecord &) = delete;
  StepRecord &operator=(const StepRecord &) = delete;

  virtual std::int64_t particleCount() const = 0;
  virtual std::int64_t divergenceIterations() const = 0;
  virtual std::int64_t pressureIterations() const = 0;
  virtual SimulationGradients
  pullback(const Real *position_cotangent,
           const Real *velocity_cotangent) const = 0;

protected:
  StepRecord() = default;
};

} // namespace hagelslag
