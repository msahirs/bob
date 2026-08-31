#include "hagelslag/forces/vorticity/_vorticity_state.h"

#include <cmath>
#include <utility>
#include <vector>

#include "hagelslag/solvers/sph/_gradient_correction.h"

namespace hagelslag {
namespace {

// The curl stencils below all contract a per-pair difference with
//   weighted_gradient = (rho0/rho_j) * V_j * gradW_ij = (m_j/rho_j) * gradW_ij,
// which is gradPhi_j(x_i) in the paper's notation (Eq. 14): the shape function
// of neighbour j evaluated at x_i. Correcting a discretisation means replacing
// that same object by its linear-consistent counterpart (Eq. 31), so the
// matrix is J_i -- the one belonging to the evaluation point -- the
// displacement is x_ij, and the weight stays m_j/rho_j.
//
// Eq. 47 as printed writes the mirrored gradPhi_i(x_j). Taking that literally
// here pairs the neighbour's matrix with this particle's volume while still
// carrying the (rho0/rho_j) factor of the object being replaced, and passes
// x_ji, which flips the gradient's direction: gradW_ij points along -x_ij,
// while -J*x_ji points along +x_ij. That reverses the sign of the computed
// curl (measured: -2*omega instead of +2*omega for a rigid rotation).
inline void weightedGradient(const FluidModelView &fluid, std::int64_t i,
                             std::int64_t j, std::int64_t edge,
                             Real *out) {
  const Real density_volume = fluid.density0 / fluid.densities[j];
  if (!fluid.gradient_correction_enabled ||
      fluid.gradient_correction_matrices == nullptr) {
    const Real *volume_gradient =
        fluid.neighborhood.fluid_volume_gradient + 3 * edge;
    out[0] = density_volume * volume_gradient[0];
    out[1] = density_volume * volume_gradient[1];
    out[2] = density_volume * volume_gradient[2];
    return;
  }
  Real disp_ij[3];
  displacement(fluid.positions, i, j, disp_ij);
  const Real kernel_value = SimulationKernel::W(
      std::sqrt(disp_ij[0] * disp_ij[0] + disp_ij[1] * disp_ij[1] +
                disp_ij[2] * disp_ij[2]),
      fluid.support_radius, fluid.sim2d, fluid.kernel_method);
  Real corrected[3];
  correctedVolumeGradientAtI(
      correctionMatrix(fluid.gradient_correction_matrices, i, kCorrectionSph),
      disp_ij, kernel_value, fluid.volumes[j], corrected);
  out[0] = density_volume * corrected[0];
  out[1] = density_volume * corrected[1];
  out[2] = density_volume * corrected[2];
}

class VorticityRefinementLiu2021State final {
public:
  void resize(std::int64_t particle_count) {
    vorticity.resize(3 * particle_count);
    dissipated_vorticity.resize(3 * particle_count);
    stream_function.resize(3 * particle_count);
  }
  std::vector<Real> vorticity;
  std::vector<Real> dissipated_vorticity;
  std::vector<Real> stream_function;
};

inline void cross(const Real *left, const Real *right, Real *result) {
  result[0] = left[1] * right[2] - left[2] * right[1];
  result[1] = left[2] * right[0] - left[0] * right[2];
  result[2] = left[0] * right[1] - left[1] * right[0];
}

inline bool activeNeighbor(const FluidModelView &fluid, std::int64_t neighbor) {
  return neighbor < fluid.active_count && fluid.active[neighbor];
}

void computeDissipatedVorticity(const FluidModelView &fluid,
                                const VorticityParameters &parameters, Real dt,
                                const Real *velocities, const Real *vorticity,
                                std::int64_t particle, Real *dissipated) {
  Real *output = dissipated + 3 * particle;
  if (!fluid.active[particle]) {
    output[0] = output[1] = output[2] = Real{0};
    return;
  }
  const Real *xi = fluid.positions + 3 * particle;
  const Real *vi = velocities + 3 * particle;
  const Real *omega_i = vorticity + 3 * particle;
  Real linear_vorticity[3] = {};
  Real velocity_gradient[9] = {};
  Real vorticity_laplacian[3] = {};
  const Real dimension_factor = fluid.sim2d ? Real{8} : Real{10};
  const Real h2 = fluid.support_radius * fluid.support_radius;
  const std::int64_t begin =
      fluid.neighborhood.fluid_neighbor_offsets[particle];
  const std::int64_t end =
      fluid.neighborhood.fluid_neighbor_offsets[particle + 1];
  for (std::int64_t edge = begin; edge < end; ++edge) {
    const std::int64_t neighbor =
        fluid.neighborhood.fluid_neighbor_indices[edge];
    if (!activeNeighbor(fluid, neighbor))
      continue;
    const Real *xj = fluid.positions + 3 * neighbor;
    const Real *vj = velocities + 3 * neighbor;
    const Real *omega_j = vorticity + 3 * neighbor;
    const Real xij[3] = {xi[0] - xj[0], xi[1] - xj[1], xi[2] - xj[2]};
    const Real vij[3] = {vi[0] - vj[0], vi[1] - vj[1], vi[2] - vj[2]};
    Real weighted_gradient[3];
    weightedGradient(fluid, particle, neighbor, edge, weighted_gradient);
    Real curl[3];
    cross(vij, weighted_gradient, curl);
    for (int component = 0; component < 3; ++component)
      linear_vorticity[component] += curl[component];
    for (int row = 0; row < 3; ++row)
      for (int column = 0; column < 3; ++column)
        velocity_gradient[3 * row + column] -=
            vij[row] * weighted_gradient[column];
    const Real distance_squared =
        xij[0] * xij[0] + xij[1] * xij[1] + xij[2] * xij[2];
    const Real omega_difference[3] = {omega_i[0] - omega_j[0],
                                      omega_i[1] - omega_j[1],
                                      omega_i[2] - omega_j[2]};
    const Real projection = omega_difference[0] * xij[0] +
                            omega_difference[1] * xij[1] +
                            omega_difference[2] * xij[2];
    const Real scale =
        dimension_factor * projection / (distance_squared + Real{0.01} * h2);
    for (int component = 0; component < 3; ++component)
      vorticity_laplacian[component] += scale * weighted_gradient[component];
  }
  for (int row = 0; row < 3; ++row) {
    const Real stretching = velocity_gradient[3 * row] * omega_i[0] +
                            velocity_gradient[3 * row + 1] * omega_i[1] +
                            velocity_gradient[3 * row + 2] * omega_i[2];
    const Real prediction =
        omega_i[row] + dt * (stretching + parameters.kinematic_viscosity *
                                              vorticity_laplacian[row]);
    output[row] = prediction - linear_vorticity[row];
  }
}

void computeStreamFunction(const FluidModelView &fluid, const Real *dissipated,
                           std::int64_t particle, Real *stream_function) {
  Real *output = stream_function + 3 * particle;
  output[0] = output[1] = output[2] = Real{0};
  if (!fluid.active[particle])
    return;
  const Real *xi = fluid.positions + 3 * particle;
  const Real epsilon = Real{0.1} * fluid.support_radius;
  const std::int64_t begin =
      fluid.neighborhood.fluid_neighbor_offsets[particle];
  const std::int64_t end =
      fluid.neighborhood.fluid_neighbor_offsets[particle + 1];
  for (std::int64_t edge = begin; edge < end; ++edge) {
    const std::int64_t neighbor =
        fluid.neighborhood.fluid_neighbor_indices[edge];
    if (!activeNeighbor(fluid, neighbor))
      continue;
    const Real *xj = fluid.positions + 3 * neighbor;
    const Real dx = xi[0] - xj[0];
    const Real dy = xi[1] - xj[1];
    const Real dz = xi[2] - xj[2];
    const Real neighbor_volume =
        fluid.density0 * fluid.volumes[neighbor] / fluid.densities[neighbor];
    const Real distance = std::sqrt(dx * dx + dy * dy + dz * dz);
    // Liu et al. recover velocity through the Green function of -Laplacian.
    // SPlisHSPlasH implements the 3-D fundamental solution 1/(4*pi*r), but
    // applying that expression to an actual 2-D particle volume has the wrong
    // dimensions and makes refinement grow as the particle spacing shrinks.
    // The 2-D fundamental solution is -log(r)/(2*pi).  Expressing the
    // logarithm relative to h removes its arbitrary dimensional constant.
    const Real scale =
        fluid.sim2d ? neighbor_volume *
                          std::log(fluid.support_radius / (distance + epsilon))
                    : neighbor_volume / (distance + epsilon);
    for (int component = 0; component < 3; ++component)
      output[component] += scale * dissipated[3 * neighbor + component];
  }
  constexpr Real inverse_four_pi = Real{0.079577471545947667884441881686257181};
  constexpr Real inverse_two_pi = Real{0.159154943091895335768883763372514362};
  const Real green_function_scale =
      fluid.sim2d ? inverse_two_pi : inverse_four_pi;
  for (int component = 0; component < 3; ++component)
    output[component] *= green_function_scale;
}

void computeVelocityRefinement(const FluidModelView &fluid,
                               const Real *stream_function,
                               std::int64_t particle, Real *velocity_change) {
  Real *output = velocity_change + 3 * particle;
  output[0] = output[1] = output[2] = Real{0};
  if (!fluid.active[particle])
    return;
  const Real *psi_i = stream_function + 3 * particle;
  Real delta_velocity[3] = {};
  const std::int64_t begin =
      fluid.neighborhood.fluid_neighbor_offsets[particle];
  const std::int64_t end =
      fluid.neighborhood.fluid_neighbor_offsets[particle + 1];
  for (std::int64_t edge = begin; edge < end; ++edge) {
    const std::int64_t neighbor =
        fluid.neighborhood.fluid_neighbor_indices[edge];
    if (!activeNeighbor(fluid, neighbor))
      continue;
    const Real psi_difference[3] = {
        psi_i[0] - stream_function[3 * neighbor],
        psi_i[1] - stream_function[3 * neighbor + 1],
        psi_i[2] - stream_function[3 * neighbor + 2]};
    Real weighted_gradient[3];
    weightedGradient(fluid, particle, neighbor, edge, weighted_gradient);
    Real curl[3];
    cross(psi_difference, weighted_gradient, curl);
    for (int component = 0; component < 3; ++component)
      delta_velocity[component] += curl[component];
  }
  for (int component = 0; component < 3; ++component)
    output[component] = delta_velocity[component];
}

void applyVelocityRefinement(const FluidModelView &fluid,
                             const VorticityParameters &parameters,
                             const Real *velocity_change, std::int64_t particle,
                             Real *velocities) {
  if (!fluid.active[particle])
    return;
  for (int component = 0; component < 3; ++component)
    velocities[3 * particle + component] +=
        parameters.refinement_coefficient *
        velocity_change[3 * particle + component];
  if (fluid.sim2d)
    velocities[3 * particle + 2] = Real{0};
}

void updateVorticity(const FluidModelView &fluid, const Real *velocities,
                     std::int64_t particle, Real *vorticity) {
  Real *output = vorticity + 3 * particle;
  output[0] = output[1] = output[2] = Real{0};
  if (!fluid.active[particle])
    return;
  const Real *vi = velocities + 3 * particle;
  const std::int64_t begin =
      fluid.neighborhood.fluid_neighbor_offsets[particle];
  const std::int64_t end =
      fluid.neighborhood.fluid_neighbor_offsets[particle + 1];
  for (std::int64_t edge = begin; edge < end; ++edge) {
    const std::int64_t neighbor =
        fluid.neighborhood.fluid_neighbor_indices[edge];
    if (!activeNeighbor(fluid, neighbor))
      continue;
    const Real *vj = velocities + 3 * neighbor;
    const Real difference[3] = {vi[0] - vj[0], vi[1] - vj[1], vi[2] - vj[2]};
    Real weighted_gradient[3];
    weightedGradient(fluid, particle, neighbor, edge, weighted_gradient);
    Real curl[3];
    cross(difference, weighted_gradient, curl);
    for (int component = 0; component < 3; ++component)
      output[component] += curl[component];
  }
}

template <bool Parallel>
void applyLiu2021(const FluidModelView &fluid,
                  const VorticityParameters &parameters, Real dt,
                  Real *velocities, const VorticityStateView &state) {
  const std::int64_t count = fluid.active_count;
  Real *vorticity = state.buffer(0);
  Real *dissipated = state.buffer(1);
  Real *stream_function = state.buffer(2);
  if constexpr (Parallel) {
#pragma omp parallel
    {
#pragma omp for schedule(static)
      for (std::int64_t particle = 0; particle < count; ++particle)
        computeDissipatedVorticity(fluid, parameters, dt, velocities, vorticity,
                                   particle, dissipated);
#pragma omp for schedule(static)
      for (std::int64_t particle = 0; particle < count; ++particle)
        computeStreamFunction(fluid, dissipated, particle, stream_function);
#pragma omp for schedule(static)
      for (std::int64_t particle = 0; particle < count; ++particle)
        computeVelocityRefinement(fluid, stream_function, particle, dissipated);
#pragma omp for schedule(static)
      for (std::int64_t particle = 0; particle < count; ++particle)
        applyVelocityRefinement(fluid, parameters, dissipated, particle,
                                velocities);
#pragma omp for schedule(static)
      for (std::int64_t particle = 0; particle < count; ++particle)
        updateVorticity(fluid, velocities, particle, vorticity);
    }
  } else {
    for (std::int64_t particle = 0; particle < count; ++particle)
      computeDissipatedVorticity(fluid, parameters, dt, velocities, vorticity,
                                 particle, dissipated);
    for (std::int64_t particle = 0; particle < count; ++particle)
      computeStreamFunction(fluid, dissipated, particle, stream_function);
    for (std::int64_t particle = 0; particle < count; ++particle)
      computeVelocityRefinement(fluid, stream_function, particle, dissipated);
    for (std::int64_t particle = 0; particle < count; ++particle)
      applyVelocityRefinement(fluid, parameters, dissipated, particle,
                              velocities);
    for (std::int64_t particle = 0; particle < count; ++particle)
      updateVorticity(fluid, velocities, particle, vorticity);
  }
}

} // namespace

class VorticityState::Implementation final {
public:
  VorticityMethod method = VorticityMethod::Disabled;
  std::int64_t particle_count = -1;
  std::unique_ptr<VorticityRefinementLiu2021State> liu2021;
};

VorticityState::VorticityState(VorticityMethod method,
                               std::int64_t particle_count)
    : implementation_(std::make_unique<Implementation>()) {
  select(method, particle_count);
}
VorticityState::~VorticityState() = default;
VorticityState::VorticityState(VorticityState &&) noexcept = default;
VorticityState &VorticityState::operator=(VorticityState &&) noexcept = default;

void VorticityState::select(VorticityMethod method,
                            std::int64_t particle_count) {
  if (implementation_->method == method &&
      implementation_->particle_count == particle_count)
    return;
  implementation_->method = method;
  implementation_->particle_count = particle_count;
  if (method == VorticityMethod::Liu2021) {
    implementation_->liu2021 =
        std::make_unique<VorticityRefinementLiu2021State>();
    implementation_->liu2021->resize(particle_count);
  } else {
    implementation_->liu2021.reset();
  }
}

std::int64_t VorticityState::allocatedRealCount() const {
  return implementation_->liu2021 == nullptr
             ? 0
             : 9 * implementation_->particle_count;
}

VorticityStateView VorticityState::view() {
  VorticityStateView result;
  result.method_ = implementation_->method;
  if (implementation_->liu2021 != nullptr) {
    result.buffers_ = {implementation_->liu2021->vorticity.data(),
                       implementation_->liu2021->dissipated_vorticity.data(),
                       implementation_->liu2021->stream_function.data()};
  }
  return result;
}

std::int64_t VorticityState::historyRealCount() const {
  return implementation_->liu2021 == nullptr
             ? 0
             : 3 * implementation_->particle_count;
}
Real *VorticityState::historyValues() {
  return implementation_->liu2021 == nullptr
             ? nullptr
             : implementation_->liu2021->vorticity.data();
}
const Real *VorticityState::historyValues() const {
  return implementation_->liu2021 == nullptr
             ? nullptr
             : implementation_->liu2021->vorticity.data();
}

void applySelectedVorticity(const FluidModelView &fluid,
                            const VorticityParameters &parameters, Real dt,
                            Real *velocities, VorticityState &state) {
  state.select(parameters.method, fluid.capacity);
  if (parameters.method == VorticityMethod::Liu2021)
    applyLiu2021<true>(fluid, parameters, dt, velocities, state.view());
}

void applySelectedVorticityReplay(const FluidModelView &fluid,
                                  const VorticityParameters &parameters,
                                  Real dt, Real *velocities,
                                  const VorticityStateView &state) {
  if (state.method_ == VorticityMethod::Liu2021)
    applyLiu2021<false>(fluid, parameters, dt, velocities, state);
}

} // namespace hagelslag
