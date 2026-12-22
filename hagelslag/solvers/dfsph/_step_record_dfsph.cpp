#include "hagelslag/solvers/dfsph/_step_record_dfsph.h"

#include "hagelslag/boundaries/_boundary_no_slip.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <vector>

#include <omp.h>

#include "hagelslag/boundaries/_bender_boundary.h"
#include "hagelslag/boundaries/_boundary_model.h"
#include "hagelslag/forces/viscosity/_viscosity_state.h"
#include "hagelslag/forces/vorticity/_vorticity_state.h"
#include "hagelslag/solvers/sph/_time_step.h"

extern int enzyme_dup;
extern "C" void __enzyme_autodiff(void *, ...);

namespace hagelslag {
namespace {

struct DFSPHTransitionContext {
  std::int64_t particle_count = 0;
  std::int64_t fluid_neighbor_count = 0;
  std::int64_t boundary_count = 0;
  std::int64_t boundary_body_count = 0;
  BoundaryRepresentation boundary_representation =
      BoundaryRepresentation::ParticleSamples;
  std::int64_t force_thread_stride = 0;
  std::int64_t force_slot_reals = 3;
  std::int64_t divergence_iterations = 0;
  std::int64_t pressure_iterations = 0;
  bool simulation_2d = false;
  Real boundary_pressure_weight = Real{1};
  SimulationParameters simulation_parameters;
  DFSPHProjectionParameters divergence_parameters;
  DFSPHProjectionParameters pressure_parameters;
  Real time_step_size = Real{0};
  std::vector<Real> positions;
  std::vector<Real> velocities;
  std::vector<Real> volumes;
  std::unique_ptr<bool[]> active;
  std::vector<Real> previous_pressure_multipliers;
  std::vector<Real> previous_divergence_multipliers;
  std::vector<Real> previous_viscosity_history;
  std::vector<Real> previous_vorticity_history;
  std::vector<std::int64_t> fluid_neighbor_offsets;
  std::vector<unsigned int> fluid_neighbor_indices;
  std::vector<std::int64_t> boundary_neighbor_offsets;
  std::vector<unsigned int> boundary_neighbor_indices;
  std::vector<std::int32_t> boundary_body_indices;
  std::vector<Real> boundary_positions;
  std::vector<Real> boundary_velocities;
  std::vector<Real> boundary_volumes;
  std::vector<Real> body_positions;
  std::vector<Real> body_velocities;
  std::vector<Real> body_inverse_masses;
  std::vector<Real> body_world_inverse_inertia;
  std::vector<Real> body_angular_velocities;
  std::vector<Real> akinci_local_sample_positions;
  std::unique_ptr<bool[]> dynamic_bodies;
  bool recompute_akinci_boundary = false;
  bool recompute_bender_boundary = false;
  std::vector<Real> body_rotations;
  std::vector<Real> box_min;
  std::vector<Real> box_max;
  std::vector<Real> map_domain_min;
  std::vector<Real> map_domain_max;
  std::vector<std::int32_t> map_resolution;
  std::vector<Real> map_cell_size;
  std::vector<Real> map_inverse_cell_size;
  std::vector<std::int32_t> map_cell_offsets;
  std::vector<std::int32_t> map_cells;
  std::vector<std::int32_t> map_node_offsets;
  std::vector<Real> signed_distance_nodes;
  std::vector<Real> volume_nodes;
  std::vector<Real> map_support_radius;
  std::vector<Real> map_particle_radius;
  std::vector<Real> map_thickness;
  std::vector<std::int32_t> map_solid_inside;
  std::vector<std::int32_t> map_closed_faces;
  std::vector<std::int32_t> map_contact_geometry_kinds;
};

struct DFSPHTransitionContextView {
  std::int64_t particle_count;
  std::int64_t fluid_neighbor_count;
  std::int64_t boundary_count;
  std::int64_t boundary_body_count;
  BoundaryRepresentation boundary_representation;
  std::int64_t force_thread_stride;
  std::int64_t force_slot_reals;
  std::int64_t divergence_iterations;
  std::int64_t pressure_iterations;
  bool simulation_2d;
  Real boundary_pressure_weight;
  bool recompute_akinci_boundary;
  bool recompute_bender_boundary;
  SimulationParameters simulation_parameters;
  DFSPHProjectionParameters divergence_parameters;
  DFSPHProjectionParameters pressure_parameters;
  Real time_step_size;
  const bool *active;
  const Real *previous_pressure_multipliers;
  const Real *previous_divergence_multipliers;
  const std::int64_t *fluid_neighbor_offsets;
  const unsigned int *fluid_neighbor_indices;
  const std::int64_t *boundary_neighbor_offsets;
  const unsigned int *boundary_neighbor_indices;
  const std::int32_t *boundary_body_indices;
  const Real *boundary_positions;
  const Real *boundary_velocities;
  const Real *boundary_volumes;
  const Real *body_positions;
  const Real *body_velocities;
  const Real *body_inverse_masses;
  const Real *body_world_inverse_inertia;
  const Real *body_angular_velocities;
  const Real *akinci_local_sample_positions;
  const bool *dynamic_bodies;
  const Real *body_rotations;
  const Real *box_min;
  const Real *box_max;
  const Real *map_domain_min;
  const Real *map_domain_max;
  const std::int32_t *map_resolution;
  const Real *map_cell_size;
  const Real *map_inverse_cell_size;
  const std::int32_t *map_cell_offsets;
  const std::int32_t *map_cells;
  const std::int32_t *map_node_offsets;
  const Real *signed_distance_nodes;
  const Real *volume_nodes;
  const Real *map_support_radius;
  const Real *map_particle_radius;
  const Real *map_thickness;
  const std::int32_t *map_solid_inside;
  const std::int32_t *map_closed_faces;
  const std::int32_t *map_contact_geometry_kinds;
};

struct DFSPHTransitionState {
  Real *positions = nullptr;
  Real *velocities = nullptr;
  Real *volumes = nullptr;
  Real viscosity = Real{0};
  Real gravity[3] = {Real{0}, Real{0}, Real{0}};
  Real *output_positions = nullptr;
  Real *output_velocities = nullptr;
  Real *densities = nullptr;
  Real *factors = nullptr;
  Real *neighbor_counts = nullptr;
  Real *fluid_volume_gradients = nullptr;
  Real *accelerations = nullptr;
  ViscosityStateView viscosity_state;
  VorticityStateView vorticity_state;
  Real *divergence_velocities = nullptr;
  Real *non_pressure_velocities = nullptr;
  Real *predicted_density = nullptr;
  Real *pressure_acceleration = nullptr;
  Real *pressure_multipliers = nullptr;
  Real *divergence_multipliers = nullptr;
  Real *body_forces = nullptr;
  Real *body_torques = nullptr;
  Real *integrated_densities = nullptr;
  Real *integrated_volumes = nullptr;
  Real *integrated_pressure_multipliers = nullptr;
  Real *integrated_divergence_multipliers = nullptr;
  bool *integrated_active = nullptr;
  Real *diagnostics = nullptr;
  Real *boundary_positions = nullptr;
  Real *boundary_volumes = nullptr;
  Real *boundary_velocities = nullptr;
  Real *boundary_noslip_velocities = nullptr;
  Real *boundary_volume_gradients = nullptr;
  Real *boundary_surface_distances = nullptr;
  std::int64_t *boundary_noslip_rows = nullptr;
  std::int64_t *boundary_noslip_cursors = nullptr;
  std::int32_t *boundary_noslip_fluid_indices = nullptr;
};

std::size_t reactionBufferSize(const DFSPHTransitionContext &context) {
  for (std::int64_t body = 0; body < context.boundary_body_count; ++body) {
    if (context.dynamic_bodies[body]) {
      return static_cast<std::size_t>(context.boundary_body_count) *
             static_cast<std::size_t>(context.force_thread_stride) *
             static_cast<std::size_t>(context.force_slot_reals);
    }
  }
  return 0;
}

std::size_t boundarySlotCount(const DFSPHTransitionContext &context) {
  const std::size_t multiplier =
      context.boundary_representation == BoundaryRepresentation::VolumeMap
          ? static_cast<std::size_t>(context.boundary_body_count)
          : std::size_t{1};
  return multiplier * static_cast<std::size_t>(context.boundary_count);
}

class DFSPHTransitionWorkspace {
public:
  explicit DFSPHTransitionWorkspace(const DFSPHTransitionContext &context)
      : positions(3 * context.particle_count, Real{0}),
        velocities(3 * context.particle_count, Real{0}),
        volumes(context.particle_count, Real{0}),
        output_positions(3 * context.particle_count, Real{0}),
        output_velocities(3 * context.particle_count, Real{0}),
        densities(context.particle_count, Real{0}),
        factors(context.particle_count, Real{0}),
        neighbor_counts(context.particle_count, Real{0}),
        fluid_volume_gradients(3 * context.fluid_neighbor_count, Real{0}),
        accelerations(3 * context.particle_count, Real{0}),
        viscosity_state(context.simulation_parameters.viscosity_method,
                        context.particle_count),
        vorticity_state(context.simulation_parameters.vorticity.method,
                        context.particle_count),
        divergence_velocities(3 * context.particle_count, Real{0}),
        non_pressure_velocities(3 * context.particle_count, Real{0}),
        predicted_density(context.particle_count, Real{0}),
        pressure_acceleration(3 * context.particle_count, Real{0}),
        pressure_multipliers(context.particle_count, Real{0}),
        divergence_multipliers(context.particle_count, Real{0}),
        body_forces(reactionBufferSize(context), Real{0}),
        body_torques(body_forces.size(), Real{0}),
        integrated_densities(context.particle_count, Real{0}),
        integrated_volumes(context.particle_count, Real{0}),
        integrated_pressure_multipliers(context.particle_count, Real{0}),
        integrated_divergence_multipliers(context.particle_count, Real{0}),
        integrated_active(std::make_unique<bool[]>(context.particle_count)),
        diagnostics(32, Real{0}),
        boundary_positions(3 * boundarySlotCount(context), Real{0}),
        boundary_volumes(boundarySlotCount(context), Real{0}),
        boundary_velocities(boundary_positions.size(), Real{0}),
        boundary_noslip_velocities(boundary_positions.size(), Real{0}),
        boundary_surface_distances(boundarySlotCount(context), Real{0}),
        // One slot per boundary contact: an edge for a neighbour list,
        // a (body, particle) pair for a volume map.
        boundary_volume_gradients(
            3 * (context.boundary_representation ==
                         BoundaryRepresentation::VolumeMap
                     ? static_cast<std::size_t>(context.boundary_body_count) *
                           static_cast<std::size_t>(context.particle_count)
                     : context.boundary_neighbor_indices.size()),
            Real{0}),
        boundary_noslip_rows(boundarySlotCount(context) + 1, 0),
        boundary_noslip_cursors(boundarySlotCount(context) + 1, 0),
        boundary_noslip_fluid_indices(
            context.boundary_neighbor_indices.size(), 0) {
    std::fill(integrated_active.get(),
              integrated_active.get() + context.particle_count, false);
  }

  DFSPHTransitionState view() {
    return {positions.data(),
            velocities.data(),
            volumes.data(),
            viscosity,
            {gravity[0], gravity[1], gravity[2]},
            output_positions.data(),
            output_velocities.data(),
            densities.data(),
            factors.data(),
            neighbor_counts.data(),
            fluid_volume_gradients.data(),
            accelerations.data(),
            viscosity_state.view(),
            vorticity_state.view(),
            divergence_velocities.data(),
            non_pressure_velocities.data(),
            predicted_density.data(),
            pressure_acceleration.data(),
            pressure_multipliers.data(),
            divergence_multipliers.data(),
            body_forces.data(),
            body_torques.data(),
            integrated_densities.data(),
            integrated_volumes.data(),
            integrated_pressure_multipliers.data(),
            integrated_divergence_multipliers.data(),
            integrated_active.get(),
            diagnostics.data(),
            boundary_positions.data(),
            boundary_volumes.data(),
            boundary_velocities.data(),
            boundary_noslip_velocities.data(),
            boundary_volume_gradients.data(),
            boundary_surface_distances.data(),
            boundary_noslip_rows.data(),
            boundary_noslip_cursors.data(),
            boundary_noslip_fluid_indices.data()};
  }

  std::vector<Real> positions;
  std::vector<Real> velocities;
  std::vector<Real> volumes;
  Real viscosity = Real{0};
  Real gravity[3] = {Real{0}, Real{0}, Real{0}};
  std::vector<Real> output_positions;
  std::vector<Real> output_velocities;
  std::vector<Real> densities;
  std::vector<Real> factors;
  std::vector<Real> neighbor_counts;
  std::vector<Real> fluid_volume_gradients;
  std::vector<Real> accelerations;
  ViscosityState viscosity_state;
  VorticityState vorticity_state;
  std::vector<Real> divergence_velocities;
  std::vector<Real> non_pressure_velocities;
  std::vector<Real> predicted_density;
  std::vector<Real> pressure_acceleration;
  std::vector<Real> pressure_multipliers;
  std::vector<Real> divergence_multipliers;
  std::vector<Real> body_forces;
  std::vector<Real> body_torques;
  std::vector<Real> integrated_densities;
  std::vector<Real> integrated_volumes;
  std::vector<Real> integrated_pressure_multipliers;
  std::vector<Real> integrated_divergence_multipliers;
  std::unique_ptr<bool[]> integrated_active;
  std::vector<Real> diagnostics;
  std::vector<Real> boundary_positions;
  std::vector<Real> boundary_volumes;
  std::vector<Real> boundary_velocities;
  std::vector<Real> boundary_noslip_velocities;
  std::vector<Real> boundary_surface_distances;
  std::vector<Real> boundary_volume_gradients;
  std::vector<std::int64_t> boundary_noslip_rows;
  std::vector<std::int64_t> boundary_noslip_cursors;
  std::vector<std::int32_t> boundary_noslip_fluid_indices;
};

DFSPHTransitionContextView contextView(const DFSPHTransitionContext &context) {
  return {context.particle_count,
          context.fluid_neighbor_count,
          context.boundary_count,
          context.boundary_body_count,
          context.boundary_representation,
          context.force_thread_stride,
          context.force_slot_reals,
          context.divergence_iterations,
          context.pressure_iterations,
          context.simulation_2d,
          context.boundary_pressure_weight,
          context.recompute_akinci_boundary,
          context.recompute_bender_boundary,
          context.simulation_parameters,
          context.divergence_parameters,
          context.pressure_parameters,
          context.time_step_size,
          context.active.get(),
          context.previous_pressure_multipliers.data(),
          context.previous_divergence_multipliers.data(),
          context.fluid_neighbor_offsets.data(),
          context.fluid_neighbor_indices.data(),
          context.boundary_neighbor_offsets.data(),
          context.boundary_neighbor_indices.data(),
          context.boundary_body_indices.data(),
          context.boundary_positions.data(),
          context.boundary_velocities.data(),
          context.boundary_volumes.data(),
          context.body_positions.data(),
          context.body_velocities.data(),
          context.body_inverse_masses.data(),
          context.body_world_inverse_inertia.data(),
          context.body_angular_velocities.data(),
          context.akinci_local_sample_positions.data(),
          context.dynamic_bodies.get(),
          context.body_rotations.data(),
          context.box_min.data(),
          context.box_max.data(),
          context.map_domain_min.data(),
          context.map_domain_max.data(),
          context.map_resolution.data(),
          context.map_cell_size.data(),
          context.map_inverse_cell_size.data(),
          context.map_cell_offsets.data(),
          context.map_cells.data(),
          context.map_node_offsets.data(),
          context.signed_distance_nodes.data(),
          context.volume_nodes.data(),
          context.map_support_radius.data(),
          context.map_particle_radius.data(),
          context.map_thickness.data(),
          context.map_solid_inside.data(),
          context.map_closed_faces.data(),
          context.map_contact_geometry_kinds.data()};
}

inline BenderBoundaryBatchView
benderBatchView(const DFSPHTransitionContextView &context) {
  return {
      context.boundary_body_count,
      context.body_positions,
      context.body_rotations,
      context.body_velocities,
      context.body_angular_velocities,
      context.box_min,
      context.box_max,
      context.map_domain_min,
      context.map_domain_max,
      context.map_resolution,
      context.map_cell_size,
      context.map_inverse_cell_size,
      context.map_cell_offsets,
      context.map_cells,
      context.map_node_offsets,
      context.signed_distance_nodes,
      context.volume_nodes,
      context.map_support_radius,
      context.map_particle_radius,
      context.map_thickness,
      context.map_solid_inside,
      context.map_closed_faces,
      context.map_contact_geometry_kinds,
      context.simulation_2d};
}

__attribute__((noinline)) void
evaluateDFSPHStateTransition(const DFSPHTransitionContextView *context,
                             DFSPHTransitionState *state) {
  const std::int64_t particle_count = context->particle_count;
  for (std::int64_t particle = 0; particle < particle_count; ++particle) {
    state->pressure_multipliers[particle] =
        context->previous_pressure_multipliers[particle];
    state->divergence_multipliers[particle] =
        context->previous_divergence_multipliers[particle];
  }

  SimulationParameters simulation_parameters = context->simulation_parameters;
  simulation_parameters.viscosity = state->viscosity;
  for (int component = 0; component < 3; ++component) {
    simulation_parameters.gravity[component] = state->gravity[component];
  }

  if (context->recompute_bender_boundary) {
    const BenderBoundaryBatchView boundary_batch = benderBatchView(*context);
    computeBenderBoundaryStateBatchedReplay(
        state->positions, state->velocities, context->active, particle_count,
        particle_count, boundary_batch, state->boundary_positions,
        state->boundary_volumes, state->boundary_velocities,
        state->boundary_surface_distances, state->diagnostics);
  } else if (context->recompute_akinci_boundary) {
    for (std::int64_t sample = 0; sample < context->boundary_count; ++sample) {
      const std::int64_t body = context->boundary_body_indices[sample];
      const Real *local = context->akinci_local_sample_positions + 3 * sample;
      const Real *rotation = context->body_rotations + 9 * body;
      Real *world = state->boundary_positions + 3 * sample;
      for (int row = 0; row < 3; ++row) {
        world[row] = context->body_positions[3 * body + row] +
                     rotation[3 * row] * local[0] +
                     rotation[3 * row + 1] * local[1] +
                     rotation[3 * row + 2] * local[2];
      }
      const Real arm[3] = {world[0] - context->body_positions[3 * body],
                           world[1] - context->body_positions[3 * body + 1],
                           world[2] - context->body_positions[3 * body + 2]};
      const Real *omega = context->body_angular_velocities + 3 * body;
      state->boundary_velocities[3 * sample] =
          context->body_velocities[3 * body] + omega[1] * arm[2] -
          omega[2] * arm[1];
      state->boundary_velocities[3 * sample + 1] =
          context->body_velocities[3 * body + 1] + omega[2] * arm[0] -
          omega[0] * arm[2];
      state->boundary_velocities[3 * sample + 2] =
          context->simulation_2d ? Real{0}
                                 : context->body_velocities[3 * body + 2] +
                                       omega[0] * arm[1] - omega[1] * arm[0];
      state->boundary_volumes[sample] = context->boundary_volumes[sample];
    }
  }

  FluidModelView fluid;
  fluid.positions = state->positions;
  fluid.velocities = state->velocities;
  fluid.densities = state->densities;
  fluid.volumes = state->volumes;
  fluid.active = context->active;
  fluid.boundary_positions =
      (context->recompute_bender_boundary || context->recompute_akinci_boundary)
          ? state->boundary_positions
          : context->boundary_positions;
  fluid.boundary_velocities =
      (context->recompute_bender_boundary || context->recompute_akinci_boundary)
          ? state->boundary_velocities
          : context->boundary_velocities;
  fluid.boundary_volumes =
      (context->recompute_bender_boundary || context->recompute_akinci_boundary)
          ? state->boundary_volumes
          : context->boundary_volumes;
  fluid.capacity = particle_count;
  fluid.active_count = particle_count;
  fluid.boundary_count = context->boundary_count;
  fluid.boundary_body_count = context->boundary_body_count;
  fluid.boundary_representation = context->boundary_representation;
  fluid.boundary_body_indices = context->boundary_body_indices;
  fluid.density0 = simulation_parameters.rest_density;
  fluid.support_radius = simulation_parameters.support_radius;
  fluid.sim2d = context->simulation_2d;
  fluid.boundary_pressure_weight = context->boundary_pressure_weight;
  fluid.kernel_method = simulation_parameters.kernel_method;
  fluid.neighborhood = {
      context->fluid_neighbor_offsets,
      context->fluid_neighbor_indices,
      state->fluid_volume_gradients,
      // The differentiable replay keeps the 3-vector gradient cache: it is
      // the form Enzyme already differentiates, and the replay is not on the
      // throughput path the scalar cache exists to relieve.
      nullptr,
      context->boundary_neighbor_offsets,
      context->boundary_neighbor_indices,
      state->boundary_volume_gradients,
      // The replay reconstructs the RKPM boundary gradients itself where it
      // needs them, so it carries no cache of its own here.
      nullptr, particle_count};
  fluid.body_force = state->body_forces;
  fluid.body_torque = state->body_torques;
  fluid.body_position = context->body_positions;
  fluid.body_inv_mass = context->body_inverse_masses;
  fluid.body_world_inertia_inverse = context->body_world_inverse_inertia;
  fluid.body_dynamic = context->dynamic_bodies;
  fluid.body_angular_velocity = context->body_angular_velocities;
  fluid.force_thread_stride = context->force_thread_stride;
  fluid.force_slot_reals = context->force_slot_reals;

  computeDensitiesAndNeighborhoodDataReplay(
      fluid, state->densities, state->neighbor_counts,
      state->fluid_volume_gradients, nullptr,
      state->boundary_volume_gradients);
  computeDFSPHFactorReplay(fluid, state->factors);

  SimulationDataDFSPHView simulation_data{
      state->factors, context->previous_pressure_multipliers,
      context->previous_divergence_multipliers, state->predicted_density,
      state->pressure_acceleration};
  TimeStepDFSPH::divergenceSolveDifferentiableReplay(
      fluid, simulation_data, context->time_step_size,
      context->divergence_parameters, state->neighbor_counts,
      context->divergence_iterations, state->divergence_velocities,
      state->divergence_multipliers);

  fluid.velocities = state->divergence_velocities;
  // Same point in the step as TimeStepDFSPH::step: after the divergence solve
  // has updated the velocities, before the viscous term reads the wall.
  computeNoSlipBoundaryVelocitiesReplay(
      fluid, fluid.boundary_velocities, context->boundary_count,
      state->boundary_noslip_rows, state->boundary_noslip_cursors,
      state->boundary_noslip_fluid_indices,
      state->boundary_noslip_velocities);
  fluid.boundary_noslip_velocities = state->boundary_noslip_velocities;
  fluid.boundary_surface_distance = state->boundary_surface_distances;
  // The forward step takes this from the boundary model; replay rebuilds
  // the view by hand and has to match it, or the recorded gradient is the
  // gradient of a different simulation.
  fluid.boundary_no_slip =
      fluid.boundary_representation == BoundaryRepresentation::VolumeMap ||
      fluid.boundary_noslip_velocities != nullptr;
  computeNonPressureForcesReplay(
      fluid, simulation_parameters, context->time_step_size,
      state->divergence_velocities, state->vorticity_state,
      state->viscosity_state, state->accelerations, state->diagnostics);
  for (std::int64_t index = 0; index < 3 * particle_count; ++index) {
    state->non_pressure_velocities[index] =
        state->divergence_velocities[index] +
        context->time_step_size * state->accelerations[index];
  }

  fluid.velocities = state->non_pressure_velocities;
  TimeStepDFSPH::pressureSolveDifferentiableReplay(
      fluid, simulation_data, context->time_step_size,
      context->pressure_parameters, context->pressure_iterations,
      state->output_velocities, state->pressure_multipliers);
  if (context->recompute_bender_boundary) {
    fluid.velocities = state->output_velocities;
    limitWallApproach(benderBatchView(*context), fluid, context->time_step_size,
                      state->output_velocities, false);
  }
  for (std::int64_t particle = 0; particle < particle_count; ++particle) {
    state->integrated_pressure_multipliers[particle] =
        state->pressure_multipliers[particle];
    state->integrated_divergence_multipliers[particle] =
        state->divergence_multipliers[particle];
  }
  integrateReplay(state->positions, state->output_velocities, state->densities,
                  state->volumes, context->active, particle_count,
                  particle_count, context->time_step_size,
                  state->output_positions, state->output_velocities,
                  state->integrated_densities, state->integrated_volumes,
                  state->integrated_active, state->diagnostics,
                  context->simulation_2d);
}

template <typename T>
void copyOptionalField(const T *source, std::int64_t count,
                       std::vector<T> &target) {
  if (source == nullptr || count == 0) {
    target.clear();
    return;
  }
  target.assign(source, source + count);
}

template <typename T>
void resizeShadowField(const std::vector<T> &primal, std::vector<T> &shadow) {
  shadow.resize(primal.size());
}

DFSPHTransitionContext makeShadowContext(const DFSPHTransitionContext &primal) {
  DFSPHTransitionContext shadow;
  std::memset(&shadow.simulation_parameters, 0,
              sizeof(shadow.simulation_parameters));
  std::memset(&shadow.divergence_parameters, 0,
              sizeof(shadow.divergence_parameters));
  std::memset(&shadow.pressure_parameters, 0,
              sizeof(shadow.pressure_parameters));
  resizeShadowField(primal.positions, shadow.positions);
  resizeShadowField(primal.velocities, shadow.velocities);
  resizeShadowField(primal.volumes, shadow.volumes);
  resizeShadowField(primal.previous_pressure_multipliers,
                    shadow.previous_pressure_multipliers);
  resizeShadowField(primal.previous_divergence_multipliers,
                    shadow.previous_divergence_multipliers);
  resizeShadowField(primal.fluid_neighbor_offsets,
                    shadow.fluid_neighbor_offsets);
  resizeShadowField(primal.fluid_neighbor_indices,
                    shadow.fluid_neighbor_indices);
  resizeShadowField(primal.boundary_neighbor_offsets,
                    shadow.boundary_neighbor_offsets);
  resizeShadowField(primal.boundary_neighbor_indices,
                    shadow.boundary_neighbor_indices);
  resizeShadowField(primal.boundary_body_indices, shadow.boundary_body_indices);
  resizeShadowField(primal.boundary_positions, shadow.boundary_positions);
  resizeShadowField(primal.boundary_velocities, shadow.boundary_velocities);
  resizeShadowField(primal.boundary_volumes, shadow.boundary_volumes);
  resizeShadowField(primal.body_positions, shadow.body_positions);
  resizeShadowField(primal.body_velocities, shadow.body_velocities);
  resizeShadowField(primal.body_inverse_masses, shadow.body_inverse_masses);
  resizeShadowField(primal.body_world_inverse_inertia,
                    shadow.body_world_inverse_inertia);
  resizeShadowField(primal.body_angular_velocities,
                    shadow.body_angular_velocities);
  resizeShadowField(primal.akinci_local_sample_positions,
                    shadow.akinci_local_sample_positions);
  shadow.active = std::make_unique<bool[]>(primal.particle_count);
  shadow.dynamic_bodies = std::make_unique<bool[]>(primal.boundary_body_count);
  resizeShadowField(primal.body_rotations, shadow.body_rotations);
  resizeShadowField(primal.box_min, shadow.box_min);
  resizeShadowField(primal.box_max, shadow.box_max);
  resizeShadowField(primal.map_domain_min, shadow.map_domain_min);
  resizeShadowField(primal.map_domain_max, shadow.map_domain_max);
  resizeShadowField(primal.map_resolution, shadow.map_resolution);
  resizeShadowField(primal.map_cell_size, shadow.map_cell_size);
  resizeShadowField(primal.map_inverse_cell_size, shadow.map_inverse_cell_size);
  resizeShadowField(primal.map_cell_offsets, shadow.map_cell_offsets);
  resizeShadowField(primal.map_cells, shadow.map_cells);
  resizeShadowField(primal.map_node_offsets, shadow.map_node_offsets);
  resizeShadowField(primal.signed_distance_nodes, shadow.signed_distance_nodes);
  resizeShadowField(primal.volume_nodes, shadow.volume_nodes);
  resizeShadowField(primal.map_support_radius, shadow.map_support_radius);
  resizeShadowField(primal.map_particle_radius, shadow.map_particle_radius);
  resizeShadowField(primal.map_thickness, shadow.map_thickness);
  resizeShadowField(primal.map_solid_inside, shadow.map_solid_inside);
  resizeShadowField(primal.map_closed_faces, shadow.map_closed_faces);
  resizeShadowField(primal.map_contact_geometry_kinds,
                    shadow.map_contact_geometry_kinds);
  return shadow;
}

} // namespace

class DFSPHStepRecord::Implementation {
public:
  Implementation(const SimulationParameters &simulation_parameters,
                 const DFSPHParameters &solver_parameters,
                 Real time_step_size) {
    context.simulation_parameters = simulation_parameters;
    context.time_step_size = time_step_size;
    context.divergence_parameters = {
        solver_parameters.maximum_divergence_iterations,
        solver_parameters.minimum_divergence_iterations,
        solver_parameters.maximum_divergence_error_percent,
        solver_parameters.relaxation, solver_parameters.divergence_warmstart,
        solver_parameters.free_surface};
    context.pressure_parameters = {
        solver_parameters.maximum_pressure_iterations,
        solver_parameters.minimum_pressure_iterations,
        solver_parameters.maximum_density_error_percent,
        solver_parameters.relaxation, solver_parameters.pressure_warmstart,
        solver_parameters.free_surface};
  }

  DFSPHTransitionContext context;
};

DFSPHStepRecord::DFSPHStepRecord(
    const SimulationParameters &simulation_parameters,
    const DFSPHParameters &solver_parameters, Real time_step_size)
    : implementation_(std::make_unique<Implementation>(
          simulation_parameters, solver_parameters, time_step_size)) {}

DFSPHStepRecord::~DFSPHStepRecord() = default;

void DFSPHStepRecord::captureInitialState(const FluidModelView &fluid) {
  DFSPHTransitionContext &context = implementation_->context;
  context.particle_count = fluid.active_count;
  context.simulation_2d = fluid.sim2d;
  context.boundary_pressure_weight = fluid.boundary_pressure_weight;
  context.positions.assign(fluid.positions,
                           fluid.positions + 3 * fluid.active_count);
  context.velocities.assign(fluid.velocities,
                            fluid.velocities + 3 * fluid.active_count);
}

void DFSPHStepRecord::capture(const FluidModelView &fluid,
                              const BoundaryModel &boundary_model,
                              const SimulationDataDFSPH &simulation_data,
                              const VorticityState &vorticity_state,
                              const ViscosityState &viscosity_state) {
  DFSPHTransitionContext &context = implementation_->context;
  context.boundary_count = fluid.boundary_count;
  context.boundary_body_count = fluid.boundary_body_count;
  context.boundary_representation = fluid.boundary_representation;
  context.force_thread_stride = fluid.force_thread_stride;
  context.force_slot_reals = fluid.force_slot_reals;
  context.volumes.assign(fluid.volumes, fluid.volumes + fluid.active_count);
  context.active = std::make_unique<bool[]>(fluid.active_count);
  std::copy_n(fluid.active, fluid.active_count, context.active.get());
  context.previous_pressure_multipliers = simulation_data.pressureMultipliers();
  context.previous_divergence_multipliers =
      simulation_data.divergenceMultipliers();
  const Real *history = viscosity_state.historyValues();
  context.previous_viscosity_history.clear();
  if (history != nullptr) {
    context.previous_viscosity_history.assign(
        history, history + viscosity_state.historyRealCount());
  }
  const Real *vorticity_history = vorticity_state.historyValues();
  context.previous_vorticity_history.clear();
  if (vorticity_history != nullptr) {
    context.previous_vorticity_history.assign(
        vorticity_history,
        vorticity_history + vorticity_state.historyRealCount());
  }

  const std::int64_t fluid_edge_count =
      fluid.neighborhood.fluid_neighbor_offsets[fluid.active_count];
  context.fluid_neighbor_count = fluid_edge_count;
  context.fluid_neighbor_offsets.assign(
      fluid.neighborhood.fluid_neighbor_offsets,
      fluid.neighborhood.fluid_neighbor_offsets + fluid.active_count + 1);
  copyOptionalField(fluid.neighborhood.fluid_neighbor_indices, fluid_edge_count,
                    context.fluid_neighbor_indices);
  context.boundary_neighbor_offsets.assign(
      fluid.neighborhood.boundary_neighbor_offsets,
      fluid.neighborhood.boundary_neighbor_offsets + fluid.active_count + 1);
  const std::int64_t boundary_edge_count =
      context.boundary_neighbor_offsets.back();
  copyOptionalField(fluid.neighborhood.boundary_neighbor_indices,
                    boundary_edge_count, context.boundary_neighbor_indices);
  copyOptionalField(fluid.boundary_body_indices, fluid.boundary_count,
                    context.boundary_body_indices);

  const std::int64_t boundary_slot_count =
      fluid.boundary_representation == BoundaryRepresentation::VolumeMap
          ? fluid.boundary_count * fluid.boundary_body_count
          : fluid.boundary_count;
  copyOptionalField(fluid.boundary_positions, 3 * boundary_slot_count,
                    context.boundary_positions);
  copyOptionalField(fluid.boundary_velocities, 3 * boundary_slot_count,
                    context.boundary_velocities);
  copyOptionalField(fluid.boundary_volumes, boundary_slot_count,
                    context.boundary_volumes);
  copyOptionalField(fluid.body_position, 3 * fluid.boundary_body_count,
                    context.body_positions);
  copyOptionalField(boundary_model.bodyVelocities(),
                    3 * fluid.boundary_body_count, context.body_velocities);
  copyOptionalField(fluid.body_inv_mass, fluid.boundary_body_count,
                    context.body_inverse_masses);
  copyOptionalField(fluid.body_world_inertia_inverse,
                    9 * fluid.boundary_body_count,
                    context.body_world_inverse_inertia);
  copyOptionalField(fluid.body_angular_velocity, 3 * fluid.boundary_body_count,
                    context.body_angular_velocities);
  context.dynamic_bodies = std::make_unique<bool[]>(fluid.boundary_body_count);
  if (fluid.body_dynamic == nullptr) {
    std::fill_n(context.dynamic_bodies.get(), fluid.boundary_body_count, false);
  } else {
    std::copy_n(fluid.body_dynamic, fluid.boundary_body_count,
                context.dynamic_bodies.get());
  }

  const BoundaryReplayView boundary = boundary_model.replayView();
  if (boundary.representation == BoundaryRepresentation::ParticleSamples) {
    context.recompute_akinci_boundary = true;
    context.recompute_bender_boundary = false;
    copyOptionalField(boundary.local_sample_positions,
                      3 * boundary.sample_count,
                      context.akinci_local_sample_positions);
    copyOptionalField(boundary.body_positions, 3 * boundary.body_count,
                      context.body_positions);
    copyOptionalField(boundary.body_rotations, 9 * boundary.body_count,
                      context.body_rotations);
    copyOptionalField(boundary.body_velocities, 3 * boundary.body_count,
                      context.body_velocities);
    copyOptionalField(boundary.body_angular_velocities, 3 * boundary.body_count,
                      context.body_angular_velocities);
    return;
  }

  context.recompute_akinci_boundary = false;
  context.recompute_bender_boundary = true;
  copyOptionalField(boundary.body_positions, 3 * boundary.body_count,
                    context.body_positions);
  copyOptionalField(boundary.body_rotations, 9 * boundary.body_count,
                    context.body_rotations);
  copyOptionalField(boundary.body_velocities, 3 * boundary.body_count,
                    context.body_velocities);
  copyOptionalField(boundary.body_angular_velocities, 3 * boundary.body_count,
                    context.body_angular_velocities);
  copyOptionalField(boundary.box_min, 3 * boundary.body_count, context.box_min);
  copyOptionalField(boundary.box_max, 3 * boundary.body_count, context.box_max);
  copyOptionalField(boundary.map_domain_min, 3 * boundary.body_count,
                    context.map_domain_min);
  copyOptionalField(boundary.map_domain_max, 3 * boundary.body_count,
                    context.map_domain_max);
  copyOptionalField(boundary.map_resolution, 3 * boundary.body_count,
                    context.map_resolution);
  copyOptionalField(boundary.map_cell_size, 3 * boundary.body_count,
                    context.map_cell_size);
  copyOptionalField(boundary.map_inverse_cell_size, 3 * boundary.body_count,
                    context.map_inverse_cell_size);
  copyOptionalField(boundary.map_cell_offsets, boundary.body_count + 1,
                    context.map_cell_offsets);
  const std::int64_t map_cell_value_count =
      static_cast<std::int64_t>(context.map_cell_offsets.back()) * 32;
  copyOptionalField(boundary.map_cells, map_cell_value_count,
                    context.map_cells);
  copyOptionalField(boundary.map_node_offsets, boundary.body_count + 1,
                    context.map_node_offsets);
  const std::int64_t map_node_count =
      static_cast<std::int64_t>(context.map_node_offsets.back());
  copyOptionalField(boundary.signed_distance_nodes, map_node_count,
                    context.signed_distance_nodes);
  copyOptionalField(boundary.volume_nodes, map_node_count,
                    context.volume_nodes);
  copyOptionalField(boundary.map_support_radius, boundary.body_count,
                    context.map_support_radius);
  copyOptionalField(boundary.map_particle_radius, boundary.body_count,
                    context.map_particle_radius);
  copyOptionalField(boundary.map_thickness, boundary.body_count,
                    context.map_thickness);
  copyOptionalField(boundary.map_solid_inside, boundary.body_count,
                    context.map_solid_inside);
  copyOptionalField(boundary.map_closed_faces, 6 * boundary.body_count,
                    context.map_closed_faces);
  copyOptionalField(boundary.map_contact_geometry_kinds, boundary.body_count,
                    context.map_contact_geometry_kinds);
}

void DFSPHStepRecord::complete(std::int64_t divergence_iterations,
                               std::int64_t pressure_iterations) {
  implementation_->context.divergence_iterations = divergence_iterations;
  implementation_->context.pressure_iterations = pressure_iterations;
}

std::int64_t DFSPHStepRecord::particleCount() const {
  return implementation_->context.particle_count;
}

std::int64_t DFSPHStepRecord::divergenceIterations() const {
  return implementation_->context.divergence_iterations;
}

std::int64_t DFSPHStepRecord::pressureIterations() const {
  return implementation_->context.pressure_iterations;
}

DFSPHGradients DFSPHStepRecord::pullback(const Real *position_cotangent,
                                         const Real *velocity_cotangent) const {
  const DFSPHTransitionContext &context = implementation_->context;
  DFSPHTransitionWorkspace primal(context);
  DFSPHTransitionWorkspace shadow(context);
  primal.positions = context.positions;
  primal.velocities = context.velocities;
  primal.volumes = context.volumes;
  if (!context.previous_viscosity_history.empty()) {
    std::copy(context.previous_viscosity_history.begin(),
              context.previous_viscosity_history.end(),
              primal.viscosity_state.historyValues());
  }
  if (!context.previous_vorticity_history.empty()) {
    std::copy(context.previous_vorticity_history.begin(),
              context.previous_vorticity_history.end(),
              primal.vorticity_state.historyValues());
  }
  primal.viscosity = context.simulation_parameters.viscosity;
  std::copy_n(context.simulation_parameters.gravity, 3, primal.gravity);
  std::copy_n(position_cotangent, 3 * context.particle_count,
              shadow.output_positions.data());
  std::copy_n(velocity_cotangent, 3 * context.particle_count,
              shadow.output_velocities.data());

  DFSPHTransitionState primal_state = primal.view();
  DFSPHTransitionState shadow_state = shadow.view();
  DFSPHTransitionContext shadow_context = makeShadowContext(context);
  DFSPHTransitionContextView primal_context_view = contextView(context);
  DFSPHTransitionContextView shadow_context_view = contextView(shadow_context);
  __enzyme_autodiff(reinterpret_cast<void *>(evaluateDFSPHStateTransition),
                    enzyme_dup, &primal_context_view, &shadow_context_view,
                    enzyme_dup, &primal_state, &shadow_state);

  DFSPHGradients gradients;
  gradients.positions = std::move(shadow.positions);
  gradients.velocities = std::move(shadow.velocities);
  gradients.volumes = std::move(shadow.volumes);
  gradients.pressure_multipliers =
      std::move(shadow_context.previous_pressure_multipliers);
  gradients.divergence_multipliers =
      std::move(shadow_context.previous_divergence_multipliers);
  const Real *history_gradient = shadow.viscosity_state.historyValues();
  if (history_gradient != nullptr) {
    gradients.viscosity_history.assign(
        history_gradient,
        history_gradient + shadow.viscosity_state.historyRealCount());
  }
  const Real *vorticity_history_gradient =
      shadow.vorticity_state.historyValues();
  if (vorticity_history_gradient != nullptr) {
    gradients.vorticity_history.assign(
        vorticity_history_gradient,
        vorticity_history_gradient + shadow.vorticity_state.historyRealCount());
  }
  gradients.boundary_positions = std::move(shadow_context.boundary_positions);
  gradients.boundary_velocities = std::move(shadow_context.boundary_velocities);
  gradients.boundary_volumes = std::move(shadow_context.boundary_volumes);
  gradients.akinci_local_sample_positions =
      std::move(shadow_context.akinci_local_sample_positions);
  gradients.signed_distance_nodes =
      std::move(shadow_context.signed_distance_nodes);
  gradients.boundary_volume_nodes = std::move(shadow_context.volume_nodes);
  gradients.body_positions = std::move(shadow_context.body_positions);
  gradients.body_velocities = std::move(shadow_context.body_velocities);
  gradients.body_angular_velocities =
      std::move(shadow_context.body_angular_velocities);
  gradients.body_inverse_masses = std::move(shadow_context.body_inverse_masses);
  gradients.body_world_inverse_inertia =
      std::move(shadow_context.body_world_inverse_inertia);
  gradients.body_rotations = std::move(shadow_context.body_rotations);
  gradients.boundary_map_support_radii =
      std::move(shadow_context.map_support_radius);
  gradients.viscosity = shadow_state.viscosity;
  gradients.boundary_viscosity =
      shadow_context_view.simulation_parameters.boundary_viscosity;
  gradients.rest_density =
      shadow_context_view.simulation_parameters.rest_density;
  gradients.support_radius =
      shadow_context_view.simulation_parameters.support_radius;
  gradients.time_step_size = shadow_context_view.time_step_size;
  gradients.weiler_tangential_distance_factor =
      shadow_context_view.simulation_parameters
          .weiler_tangential_distance_factor;
  gradients.vorticity_refinement_coefficient =
      shadow_context_view.simulation_parameters.vorticity
          .refinement_coefficient;
  gradients.vorticity_kinematic_viscosity =
      shadow_context_view.simulation_parameters.vorticity.kinematic_viscosity;
  std::copy_n(shadow_state.gravity, 3, gradients.gravity);
  return gradients;
}

} // namespace hagelslag
