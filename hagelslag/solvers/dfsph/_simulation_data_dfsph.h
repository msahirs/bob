#pragma once

namespace hagelslag {

struct SimulationDataDFSPHView {
  const Real* factors = nullptr;
  const Real* pressure_rho2 = nullptr;
  const Real* pressure_rho2_v = nullptr;
};

}  // namespace hagelslag
