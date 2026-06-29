from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import jax
import jax.numpy as jnp

from .domain_decomposition import DomainDecomposition, Int3
from .mpi import MpiRuntime


NEIGHBOR_OFFSETS: tuple[Int3, ...] = tuple(
    offset for offset in product((-1, 0, 1), repeat=3) if offset != (0, 0, 0)
)
_OFFSET_INDEX = {offset: index for index, offset in enumerate(NEIGHBOR_OFFSETS)}


def _opposite_offset(offset: Int3) -> Int3:
    return tuple(-int(v) for v in offset)


def _send_tag(offset: Int3, field: int) -> int:
    return _OFFSET_INDEX[_opposite_offset(offset)] * 6 + int(field)


def _recv_tag(offset: Int3, field: int) -> int:
    return _OFFSET_INDEX[offset] * 6 + int(field)


@dataclass(frozen=True, slots=True)
class PackedParticles:
    positions: jax.Array
    velocities: jax.Array
    densities: jax.Array
    pressure_rho2: jax.Array
    pressure_rho2_v: jax.Array
    count: jax.Array
    overflow: jax.Array


@dataclass(frozen=True, slots=True)
class HaloExchangeResult:
    positions: jax.Array
    velocities: jax.Array
    densities: jax.Array
    pressure_rho2: jax.Array
    pressure_rho2_v: jax.Array
    valid: jax.Array
    owner_rank: jax.Array
    local_overflow_count: jax.Array


@dataclass(frozen=True, slots=True)
class MigrationResult:
    positions: jax.Array
    velocities: jax.Array
    densities: jax.Array
    pressure_rho2: jax.Array
    pressure_rho2_v: jax.Array
    valid: jax.Array
    local_overflow_count: jax.Array


def pack_particles(
    positions,
    velocities,
    densities,
    mask,
    capacity: int,
    pressure_rho2=None,
    pressure_rho2_v=None,
) -> PackedParticles:
    capacity = int(capacity)
    if capacity <= 0:
        raise ValueError("capacity must be positive")
    positions = jnp.asarray(positions)
    velocities = jnp.asarray(velocities)
    densities = jnp.asarray(densities)
    if pressure_rho2 is None:
        pressure_rho2 = jnp.zeros_like(densities)
    if pressure_rho2_v is None:
        pressure_rho2_v = jnp.zeros_like(densities)
    pressure_rho2 = jnp.asarray(pressure_rho2)
    pressure_rho2_v = jnp.asarray(pressure_rho2_v)
    mask = jnp.asarray(mask, dtype=bool)

    ranks = jnp.cumsum(mask.astype(jnp.int32)) - 1
    count = jnp.sum(mask.astype(jnp.int32))
    keep = mask & (ranks < capacity)
    indices = jnp.where(keep, ranks, 0)

    def _pack(values):
        out = jnp.zeros((capacity,) + values.shape[1:], dtype=values.dtype)
        source = jnp.where(keep.reshape((-1,) + (1,) * (values.ndim - 1)), values, jnp.zeros_like(values))
        return out.at[indices].add(source)

    return PackedParticles(
        positions=_pack(positions),
        velocities=_pack(velocities),
        densities=_pack(densities),
        pressure_rho2=_pack(pressure_rho2),
        pressure_rho2_v=_pack(pressure_rho2_v),
        count=jnp.minimum(count, jnp.asarray(capacity, dtype=jnp.int32)),
        overflow=count > capacity,
    )


def empty_halo_like(
    positions,
    velocities,
    densities,
    pressure_rho2=None,
    pressure_rho2_v=None,
    capacity: int = 0,
) -> HaloExchangeResult:
    positions = jnp.asarray(positions)
    velocities = jnp.asarray(velocities)
    densities = jnp.asarray(densities)
    if pressure_rho2 is None:
        pressure_rho2 = jnp.zeros_like(densities)
    if pressure_rho2_v is None:
        pressure_rho2_v = jnp.zeros_like(densities)
    pressure_rho2 = jnp.asarray(pressure_rho2)
    pressure_rho2_v = jnp.asarray(pressure_rho2_v)
    capacity = int(capacity)
    return HaloExchangeResult(
        positions=jnp.zeros((capacity,) + positions.shape[1:], dtype=positions.dtype),
        velocities=jnp.zeros((capacity,) + velocities.shape[1:], dtype=velocities.dtype),
        densities=jnp.zeros((capacity,) + densities.shape[1:], dtype=densities.dtype),
        pressure_rho2=jnp.zeros((capacity,) + pressure_rho2.shape[1:], dtype=pressure_rho2.dtype),
        pressure_rho2_v=jnp.zeros((capacity,) + pressure_rho2_v.shape[1:], dtype=pressure_rho2_v.dtype),
        valid=jnp.zeros((capacity,), dtype=bool),
        owner_rank=jnp.full((capacity,), -1, dtype=jnp.int32),
        local_overflow_count=jnp.asarray(0, dtype=jnp.int32),
    )


def exchange_halo_particles(
    runtime: MpiRuntime,
    decomposition: DomainDecomposition,
    positions,
    velocities,
    densities,
    pressure_rho2,
    pressure_rho2_v,
    *,
    capacity_per_neighbor: int,
) -> HaloExchangeResult:
    """Exchange fixed-capacity halo particle buffers with all 26 neighboring ranks."""
    capacity = int(capacity_per_neighbor)
    if capacity <= 0:
        raise ValueError("capacity_per_neighbor must be positive")
    if not runtime.enabled:
        return empty_halo_like(positions, velocities, densities, pressure_rho2, pressure_rho2_v, capacity=0)
    if runtime.mpi4jax is None or runtime.comm is None:
        raise RuntimeError("mpi4jax runtime is not initialized")

    mpi4jax = runtime.mpi4jax
    recv_positions = []
    recv_velocities = []
    recv_densities = []
    recv_pressure_rho2 = []
    recv_pressure_rho2_v = []
    recv_valid = []
    recv_owner = []
    overflow_count = jnp.asarray(0, dtype=jnp.int32)

    for neighbor_index, offset in enumerate(NEIGHBOR_OFFSETS):
        neighbor = decomposition.neighbor_rank(offset)
        peer = neighbor if neighbor >= 0 else runtime.proc_null
        packed = pack_particles(
            positions,
            velocities,
            densities,
            decomposition.send_mask_for_neighbor(positions, neighbor),
            capacity,
            pressure_rho2=pressure_rho2,
            pressure_rho2_v=pressure_rho2_v,
        )
        overflow_count = overflow_count + packed.overflow.astype(jnp.int32)

        send_count = jnp.asarray([packed.count], dtype=jnp.int32)
        recv_count_buffer = jnp.zeros_like(send_count)
        recv_count = mpi4jax.sendrecv(
            send_count,
            recv_count_buffer,
            source=peer,
            dest=peer,
            sendtag=_send_tag(offset, 0),
            recvtag=_recv_tag(offset, 0),
            comm=runtime.comm,
        )
        rp = mpi4jax.sendrecv(
            packed.positions,
            jnp.zeros_like(packed.positions),
            source=peer,
            dest=peer,
            sendtag=_send_tag(offset, 1),
            recvtag=_recv_tag(offset, 1),
            comm=runtime.comm,
        )
        rv = mpi4jax.sendrecv(
            packed.velocities,
            jnp.zeros_like(packed.velocities),
            source=peer,
            dest=peer,
            sendtag=_send_tag(offset, 2),
            recvtag=_recv_tag(offset, 2),
            comm=runtime.comm,
        )
        rd = mpi4jax.sendrecv(
            packed.densities,
            jnp.zeros_like(packed.densities),
            source=peer,
            dest=peer,
            sendtag=_send_tag(offset, 3),
            recvtag=_recv_tag(offset, 3),
            comm=runtime.comm,
        )
        rp0 = mpi4jax.sendrecv(
            packed.pressure_rho2,
            jnp.zeros_like(packed.pressure_rho2),
            source=peer,
            dest=peer,
            sendtag=_send_tag(offset, 4),
            recvtag=_recv_tag(offset, 4),
            comm=runtime.comm,
        )
        rpv = mpi4jax.sendrecv(
            packed.pressure_rho2_v,
            jnp.zeros_like(packed.pressure_rho2_v),
            source=peer,
            dest=peer,
            sendtag=_send_tag(offset, 5),
            recvtag=_recv_tag(offset, 5),
            comm=runtime.comm,
        )

        valid = jnp.arange(capacity, dtype=jnp.int32) < recv_count[0]
        recv_positions.append(rp)
        recv_velocities.append(rv)
        recv_densities.append(rd)
        recv_pressure_rho2.append(rp0)
        recv_pressure_rho2_v.append(rpv)
        recv_valid.append(valid & (neighbor >= 0))
        recv_owner.append(jnp.full((capacity,), neighbor, dtype=jnp.int32))

    return HaloExchangeResult(
        positions=jnp.concatenate(recv_positions, axis=0),
        velocities=jnp.concatenate(recv_velocities, axis=0),
        densities=jnp.concatenate(recv_densities, axis=0),
        pressure_rho2=jnp.concatenate(recv_pressure_rho2, axis=0),
        pressure_rho2_v=jnp.concatenate(recv_pressure_rho2_v, axis=0),
        valid=jnp.concatenate(recv_valid, axis=0),
        owner_rank=jnp.concatenate(recv_owner, axis=0),
        local_overflow_count=overflow_count,
    )


def migrate_owned_particles(
    runtime: MpiRuntime,
    decomposition: DomainDecomposition,
    positions,
    velocities,
    densities,
    pressure_rho2,
    pressure_rho2_v,
    owner_valid,
    *,
    owner_capacity: int,
    capacity_per_rank: int,
) -> MigrationResult:
    owner_capacity = int(owner_capacity)
    capacity_per_rank = int(capacity_per_rank)
    if owner_capacity <= 0 or capacity_per_rank <= 0:
        raise ValueError("owner and migration capacities must be positive")

    positions = jnp.asarray(positions)
    velocities = jnp.asarray(velocities)
    densities = jnp.asarray(densities)
    pressure_rho2 = jnp.asarray(pressure_rho2)
    pressure_rho2_v = jnp.asarray(pressure_rho2_v)
    owner_valid = jnp.asarray(owner_valid, dtype=bool)

    if not runtime.enabled:
        packed = pack_particles(
            positions,
            velocities,
            densities,
            owner_valid,
            owner_capacity,
            pressure_rho2=pressure_rho2,
            pressure_rho2_v=pressure_rho2_v,
        )
        valid = jnp.arange(owner_capacity, dtype=jnp.int32) < packed.count
        return MigrationResult(
            positions=packed.positions,
            velocities=packed.velocities,
            densities=packed.densities,
            pressure_rho2=packed.pressure_rho2,
            pressure_rho2_v=packed.pressure_rho2_v,
            valid=valid,
            local_overflow_count=packed.overflow.astype(jnp.int32),
        )
    if runtime.mpi4jax is None or runtime.comm is None:
        raise RuntimeError("mpi4jax runtime is not initialized")

    owner_ranks = decomposition.owner_ranks(positions)
    send_positions = []
    send_velocities = []
    send_densities = []
    send_pressure = []
    send_pressure_v = []
    send_counts = []
    overflow_count = jnp.asarray(0, dtype=jnp.int32)
    for dest_rank in range(int(runtime.size)):
        packed = pack_particles(
            positions,
            velocities,
            densities,
            owner_valid & (owner_ranks == dest_rank),
            capacity_per_rank,
            pressure_rho2=pressure_rho2,
            pressure_rho2_v=pressure_rho2_v,
        )
        send_positions.append(packed.positions)
        send_velocities.append(packed.velocities)
        send_densities.append(packed.densities)
        send_pressure.append(packed.pressure_rho2)
        send_pressure_v.append(packed.pressure_rho2_v)
        send_counts.append(packed.count)
        overflow_count = overflow_count + packed.overflow.astype(jnp.int32)

    mpi4jax = runtime.mpi4jax
    send_counts_array = jnp.stack(send_counts, axis=0).astype(jnp.int32)
    recv_counts = mpi4jax.alltoall(send_counts_array, comm=runtime.comm)
    recv_positions = mpi4jax.alltoall(jnp.stack(send_positions, axis=0), comm=runtime.comm)
    recv_velocities = mpi4jax.alltoall(jnp.stack(send_velocities, axis=0), comm=runtime.comm)
    recv_densities = mpi4jax.alltoall(jnp.stack(send_densities, axis=0), comm=runtime.comm)
    recv_pressure = mpi4jax.alltoall(jnp.stack(send_pressure, axis=0), comm=runtime.comm)
    recv_pressure_v = mpi4jax.alltoall(jnp.stack(send_pressure_v, axis=0), comm=runtime.comm)

    slot = jnp.arange(capacity_per_rank, dtype=jnp.int32)
    recv_valid = slot[None, :] < recv_counts[:, None]
    flat_positions = recv_positions.reshape((int(runtime.size) * capacity_per_rank,) + positions.shape[1:])
    flat_velocities = recv_velocities.reshape((int(runtime.size) * capacity_per_rank,) + velocities.shape[1:])
    flat_densities = recv_densities.reshape((int(runtime.size) * capacity_per_rank,) + densities.shape[1:])
    flat_pressure = recv_pressure.reshape((int(runtime.size) * capacity_per_rank,) + pressure_rho2.shape[1:])
    flat_pressure_v = recv_pressure_v.reshape((int(runtime.size) * capacity_per_rank,) + pressure_rho2_v.shape[1:])
    flat_valid = recv_valid.reshape((int(runtime.size) * capacity_per_rank,))

    packed_received = pack_particles(
        flat_positions,
        flat_velocities,
        flat_densities,
        flat_valid,
        owner_capacity,
        pressure_rho2=flat_pressure,
        pressure_rho2_v=flat_pressure_v,
    )
    valid = jnp.arange(owner_capacity, dtype=jnp.int32) < packed_received.count
    overflow_count = overflow_count + packed_received.overflow.astype(jnp.int32)
    return MigrationResult(
        positions=packed_received.positions,
        velocities=packed_received.velocities,
        densities=packed_received.densities,
        pressure_rho2=packed_received.pressure_rho2,
        pressure_rho2_v=packed_received.pressure_rho2_v,
        valid=valid,
        local_overflow_count=overflow_count,
    )


def allreduce_max(runtime: MpiRuntime, value):
    if not runtime.enabled:
        return value
    if runtime.mpi4jax is None or runtime.mpi is None or runtime.comm is None:
        raise RuntimeError("mpi4jax runtime is not initialized")
    return runtime.mpi4jax.allreduce(value, runtime.mpi.MAX, comm=runtime.comm)


def allreduce_min(runtime: MpiRuntime, value):
    if not runtime.enabled:
        return value
    if runtime.mpi4jax is None or runtime.mpi is None or runtime.comm is None:
        raise RuntimeError("mpi4jax runtime is not initialized")
    return runtime.mpi4jax.allreduce(value, runtime.mpi.MIN, comm=runtime.comm)


def allreduce_sum(runtime: MpiRuntime, value):
    if not runtime.enabled:
        return value
    if runtime.mpi4jax is None or runtime.mpi is None or runtime.comm is None:
        raise RuntimeError("mpi4jax runtime is not initialized")
    return runtime.mpi4jax.allreduce(value, runtime.mpi.SUM, comm=runtime.comm)
