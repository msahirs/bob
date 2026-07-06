from __future__ import annotations

from dataclasses import dataclass
from itertools import product

from .jax_flags import configure_jax_runtime_env

configure_jax_runtime_env()

import jax
import jax.numpy as jnp
import numpy as np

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


def _mpi_result(value):
    if isinstance(value, tuple) and len(value) == 2:
        return value[0]
    return value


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
    capacity = max(int(capacity), 1)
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
    raw_count = jnp.sum(mask.astype(jnp.int32))
    count = jnp.minimum(raw_count, jnp.asarray(capacity, dtype=jnp.int32))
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
        count=count,
        overflow=raw_count > capacity,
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
    capacity = max(int(capacity), 0)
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


def _host_pack(values: np.ndarray, indices: np.ndarray, capacity: int) -> np.ndarray:
    out = np.zeros((capacity,) + values.shape[1:], dtype=values.dtype)
    if indices.size:
        out[: indices.size] = values[indices]
    return out


def _empty_host_payload(payload):
    count, *buffers = payload
    return (np.zeros_like(count), *(np.zeros_like(buffer) for buffer in buffers))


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
    capacity = max(int(capacity_per_neighbor), 1)
    if not runtime.enabled or runtime.comm is None:
        return empty_halo_like(positions, velocities, densities, pressure_rho2, pressure_rho2_v, capacity=0)
    if runtime.mpi4jax is None:
        return _exchange_halo_particles_host(
            runtime,
            decomposition,
            positions,
            velocities,
            densities,
            pressure_rho2,
            pressure_rho2_v,
            capacity_per_neighbor=capacity,
        )

    mpi4jax = runtime.mpi4jax
    recv_positions = []
    recv_velocities = []
    recv_densities = []
    recv_pressure_rho2 = []
    recv_pressure_rho2_v = []
    recv_valid = []
    recv_owner = []
    overflow_count = jnp.asarray(0, dtype=jnp.int32)

    for offset in NEIGHBOR_OFFSETS:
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
        recv_count = _mpi_result(
            mpi4jax.sendrecv(
                send_count,
                jnp.zeros_like(send_count),
                source=peer,
                dest=peer,
                sendtag=_send_tag(offset, 0),
                recvtag=_recv_tag(offset, 0),
                comm=runtime.comm,
            )
        )
        rp = _mpi_result(
            mpi4jax.sendrecv(
                packed.positions,
                jnp.zeros_like(packed.positions),
                source=peer,
                dest=peer,
                sendtag=_send_tag(offset, 1),
                recvtag=_recv_tag(offset, 1),
                comm=runtime.comm,
            )
        )
        rv = _mpi_result(
            mpi4jax.sendrecv(
                packed.velocities,
                jnp.zeros_like(packed.velocities),
                source=peer,
                dest=peer,
                sendtag=_send_tag(offset, 2),
                recvtag=_recv_tag(offset, 2),
                comm=runtime.comm,
            )
        )
        rd = _mpi_result(
            mpi4jax.sendrecv(
                packed.densities,
                jnp.zeros_like(packed.densities),
                source=peer,
                dest=peer,
                sendtag=_send_tag(offset, 3),
                recvtag=_recv_tag(offset, 3),
                comm=runtime.comm,
            )
        )
        rp0 = _mpi_result(
            mpi4jax.sendrecv(
                packed.pressure_rho2,
                jnp.zeros_like(packed.pressure_rho2),
                source=peer,
                dest=peer,
                sendtag=_send_tag(offset, 4),
                recvtag=_recv_tag(offset, 4),
                comm=runtime.comm,
            )
        )
        rpv = _mpi_result(
            mpi4jax.sendrecv(
                packed.pressure_rho2_v,
                jnp.zeros_like(packed.pressure_rho2_v),
                source=peer,
                dest=peer,
                sendtag=_send_tag(offset, 5),
                recvtag=_recv_tag(offset, 5),
                comm=runtime.comm,
            )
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
        positions=jnp.concatenate(tuple(recv_positions), axis=0),
        velocities=jnp.concatenate(tuple(recv_velocities), axis=0),
        densities=jnp.concatenate(tuple(recv_densities), axis=0),
        pressure_rho2=jnp.concatenate(tuple(recv_pressure_rho2), axis=0),
        pressure_rho2_v=jnp.concatenate(tuple(recv_pressure_rho2_v), axis=0),
        valid=jnp.concatenate(tuple(recv_valid), axis=0),
        owner_rank=jnp.concatenate(tuple(recv_owner), axis=0),
        local_overflow_count=overflow_count,
    )


def _exchange_halo_particles_host(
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
    capacity = max(int(capacity_per_neighbor), 1)
    positions = jax.device_get(jnp.asarray(positions))
    velocities = jax.device_get(jnp.asarray(velocities))
    densities = jax.device_get(jnp.asarray(densities))
    pressure_rho2 = jax.device_get(jnp.asarray(pressure_rho2))
    pressure_rho2_v = jax.device_get(jnp.asarray(pressure_rho2_v))
    recv_positions = []
    recv_velocities = []
    recv_densities = []
    recv_pressure_rho2 = []
    recv_pressure_rho2_v = []
    recv_valid = []
    recv_owner = []
    overflow_count = 0
    for offset in NEIGHBOR_OFFSETS:
        neighbor = decomposition.neighbor_rank(offset)
        peer = neighbor if neighbor >= 0 else runtime.proc_null
        mask = np.asarray(jax.device_get(decomposition.send_mask_for_neighbor(positions, neighbor)), dtype=bool)
        ids = np.flatnonzero(mask)
        overflow_count += int(ids.size > capacity)
        ids = ids[:capacity]
        payload = (
            np.asarray([ids.size], dtype=np.int32),
            _host_pack(positions, ids, capacity),
            _host_pack(velocities, ids, capacity),
            _host_pack(densities, ids, capacity),
            _host_pack(pressure_rho2, ids, capacity),
            _host_pack(pressure_rho2_v, ids, capacity),
        )
        if peer == runtime.proc_null:
            received = _empty_host_payload(payload)
        else:
            received = runtime.comm.sendrecv(
                payload,
                dest=peer,
                source=peer,
                sendtag=_send_tag(offset, 0),
                recvtag=_recv_tag(offset, 0),
            )
        recv_count, rp, rv, rd, rp0, rpv = received
        valid = np.arange(capacity, dtype=np.int32) < int(recv_count[0])
        recv_positions.append(rp)
        recv_velocities.append(rv)
        recv_densities.append(rd)
        recv_pressure_rho2.append(rp0)
        recv_pressure_rho2_v.append(rpv)
        recv_valid.append(valid & (neighbor >= 0))
        recv_owner.append(np.full((capacity,), neighbor, dtype=np.int32))
    return HaloExchangeResult(
        positions=jnp.asarray(np.concatenate(recv_positions, axis=0)),
        velocities=jnp.asarray(np.concatenate(recv_velocities, axis=0)),
        densities=jnp.asarray(np.concatenate(recv_densities, axis=0)),
        pressure_rho2=jnp.asarray(np.concatenate(recv_pressure_rho2, axis=0)),
        pressure_rho2_v=jnp.asarray(np.concatenate(recv_pressure_rho2_v, axis=0)),
        valid=jnp.asarray(np.concatenate(recv_valid, axis=0)),
        owner_rank=jnp.asarray(np.concatenate(recv_owner, axis=0)),
        local_overflow_count=jnp.asarray(overflow_count, dtype=jnp.int32),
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
    owner_capacity = max(int(owner_capacity), 1)
    capacity_per_rank = max(int(capacity_per_rank), 1)
    positions = jnp.asarray(positions)
    velocities = jnp.asarray(velocities)
    densities = jnp.asarray(densities)
    pressure_rho2 = jnp.asarray(pressure_rho2)
    pressure_rho2_v = jnp.asarray(pressure_rho2_v)
    owner_valid = jnp.asarray(owner_valid, dtype=bool)

    if not runtime.enabled or runtime.comm is None:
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
    if runtime.mpi4jax is None:
        return _migrate_owned_particles_host(
            runtime,
            decomposition,
            positions,
            velocities,
            densities,
            pressure_rho2,
            pressure_rho2_v,
            owner_valid,
            owner_capacity=owner_capacity,
            capacity_per_rank=capacity_per_rank,
        )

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
    recv_counts = _mpi_result(mpi4jax.alltoall(jnp.stack(tuple(send_counts), axis=0).astype(jnp.int32), comm=runtime.comm))
    recv_positions = _mpi_result(mpi4jax.alltoall(jnp.stack(tuple(send_positions), axis=0), comm=runtime.comm))
    recv_velocities = _mpi_result(mpi4jax.alltoall(jnp.stack(tuple(send_velocities), axis=0), comm=runtime.comm))
    recv_densities = _mpi_result(mpi4jax.alltoall(jnp.stack(tuple(send_densities), axis=0), comm=runtime.comm))
    recv_pressure = _mpi_result(mpi4jax.alltoall(jnp.stack(tuple(send_pressure), axis=0), comm=runtime.comm))
    recv_pressure_v = _mpi_result(mpi4jax.alltoall(jnp.stack(tuple(send_pressure_v), axis=0), comm=runtime.comm))

    slot = jnp.arange(capacity_per_rank, dtype=jnp.int32)
    recv_valid = slot[None, :] < recv_counts[:, None]
    flat_count = int(runtime.size) * capacity_per_rank
    flat_positions = recv_positions.reshape((flat_count,) + positions.shape[1:])
    flat_velocities = recv_velocities.reshape((flat_count,) + velocities.shape[1:])
    flat_densities = recv_densities.reshape((flat_count,) + densities.shape[1:])
    flat_pressure = recv_pressure.reshape((flat_count,) + pressure_rho2.shape[1:])
    flat_pressure_v = recv_pressure_v.reshape((flat_count,) + pressure_rho2_v.shape[1:])
    flat_valid = recv_valid.reshape((flat_count,))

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


def _migrate_owned_particles_host(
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
    positions = jax.device_get(jnp.asarray(positions))
    velocities = jax.device_get(jnp.asarray(velocities))
    densities = jax.device_get(jnp.asarray(densities))
    pressure_rho2 = jax.device_get(jnp.asarray(pressure_rho2))
    pressure_rho2_v = jax.device_get(jnp.asarray(pressure_rho2_v))
    owner_valid = np.asarray(jax.device_get(jnp.asarray(owner_valid, dtype=bool)), dtype=bool)
    owner_ranks = np.asarray(jax.device_get(decomposition.owner_ranks(positions)), dtype=np.int32)
    send_payloads = []
    overflow_count = 0
    for dest_rank in range(int(runtime.size)):
        ids = np.flatnonzero(owner_valid & (owner_ranks == dest_rank))
        overflow_count += int(ids.size > capacity_per_rank)
        ids = ids[:capacity_per_rank]
        send_payloads.append(
            (
                np.asarray([ids.size], dtype=np.int32),
                _host_pack(positions, ids, capacity_per_rank),
                _host_pack(velocities, ids, capacity_per_rank),
                _host_pack(densities, ids, capacity_per_rank),
                _host_pack(pressure_rho2, ids, capacity_per_rank),
                _host_pack(pressure_rho2_v, ids, capacity_per_rank),
            )
        )
    received = runtime.comm.alltoall(send_payloads)
    all_positions = []
    all_velocities = []
    all_densities = []
    all_pressure = []
    all_pressure_v = []
    for count, rp, rv, rd, rp0, rpv in received:
        n = int(count[0])
        if n:
            all_positions.append(rp[:n])
            all_velocities.append(rv[:n])
            all_densities.append(rd[:n])
            all_pressure.append(rp0[:n])
            all_pressure_v.append(rpv[:n])
    if all_positions:
        flat_positions = np.concatenate(all_positions, axis=0)
        flat_velocities = np.concatenate(all_velocities, axis=0)
        flat_densities = np.concatenate(all_densities, axis=0)
        flat_pressure = np.concatenate(all_pressure, axis=0)
        flat_pressure_v = np.concatenate(all_pressure_v, axis=0)
    else:
        flat_positions = np.zeros((0,) + positions.shape[1:], dtype=positions.dtype)
        flat_velocities = np.zeros((0,) + velocities.shape[1:], dtype=velocities.dtype)
        flat_densities = np.zeros((0,) + densities.shape[1:], dtype=densities.dtype)
        flat_pressure = np.zeros((0,) + pressure_rho2.shape[1:], dtype=pressure_rho2.dtype)
        flat_pressure_v = np.zeros((0,) + pressure_rho2_v.shape[1:], dtype=pressure_rho2_v.dtype)
    overflow_count += int(flat_positions.shape[0] > owner_capacity)
    keep = np.arange(min(flat_positions.shape[0], owner_capacity), dtype=np.int32)
    valid = np.zeros(owner_capacity, dtype=bool)
    valid[: keep.size] = True
    return MigrationResult(
        positions=jnp.asarray(_host_pack(flat_positions, keep, owner_capacity)),
        velocities=jnp.asarray(_host_pack(flat_velocities, keep, owner_capacity)),
        densities=jnp.asarray(_host_pack(flat_densities, keep, owner_capacity)),
        pressure_rho2=jnp.asarray(_host_pack(flat_pressure, keep, owner_capacity)),
        pressure_rho2_v=jnp.asarray(_host_pack(flat_pressure_v, keep, owner_capacity)),
        valid=jnp.asarray(valid),
        local_overflow_count=jnp.asarray(overflow_count, dtype=jnp.int32),
    )


def allreduce_max(runtime: MpiRuntime, value):
    if not runtime.enabled or runtime.mpi is None or runtime.comm is None:
        return value
    if runtime.mpi4jax is None:
        return jnp.asarray(runtime.comm.allreduce(jax.device_get(value), op=runtime.mpi.MAX))
    return _mpi_result(runtime.mpi4jax.allreduce(value, runtime.mpi.MAX, comm=runtime.comm))


def allreduce_min(runtime: MpiRuntime, value):
    if not runtime.enabled or runtime.mpi is None or runtime.comm is None:
        return value
    if runtime.mpi4jax is None:
        return jnp.asarray(runtime.comm.allreduce(jax.device_get(value), op=runtime.mpi.MIN))
    return _mpi_result(runtime.mpi4jax.allreduce(value, runtime.mpi.MIN, comm=runtime.comm))


def allreduce_sum(runtime: MpiRuntime, value):
    if not runtime.enabled or runtime.mpi is None or runtime.comm is None:
        return value
    if runtime.mpi4jax is None:
        return jnp.asarray(runtime.comm.allreduce(jax.device_get(value), op=runtime.mpi.SUM))
    return _mpi_result(runtime.mpi4jax.allreduce(value, runtime.mpi.SUM, comm=runtime.comm))
