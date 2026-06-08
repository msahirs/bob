from __future__ import annotations

from dataclasses import dataclass, field, fields
from functools import partial
import hashlib
from pathlib import Path
import pickle

import jax
import jax.numpy as jnp


_CLOSED_BOX_FACES = (True, True, True, True, True, True)


@jax.jit
def _cubic_extension_function(phi: jax.Array, h: float) -> jax.Array:
    phi = jnp.asarray(phi)
    q = phi / h
    inner = 6.0 * q**3 - 6.0 * q**2 + 1.0
    outer = 2.0 * (1.0 - q) ** 3
    return jnp.where(phi <= 0.0, 1.0, jnp.where(phi < h, jnp.where(q <= 0.5, inner, outer), 0.0))


@jax.jit
def cubic_lagrange_shape_values(xi: jax.Array) -> jax.Array:
    x = xi[:, 0]
    y = xi[:, 1]
    z = xi[:, 2]
    x2 = x * x
    y2 = y * y
    z2 = z * z
    one_mx = 1.0 - x
    one_my = 1.0 - y
    one_mz = 1.0 - z
    one_px = 1.0 + x
    one_py = 1.0 + y
    one_pz = 1.0 + z
    one_m3x = 1.0 - 3.0 * x
    one_m3y = 1.0 - 3.0 * y
    one_m3z = 1.0 - 3.0 * z
    one_p3x = 1.0 + 3.0 * x
    one_p3y = 1.0 + 3.0 * y
    one_p3z = 1.0 + 3.0 * z
    one_mx2 = 1.0 - x2
    one_my2 = 1.0 - y2
    one_mz2 = 1.0 - z2

    fac = (9.0 * (x2 + y2 + z2) - 19.0) / 64.0
    values = (
        fac * one_mx * one_my * one_mz,
        fac * one_px * one_my * one_mz,
        fac * one_mx * one_py * one_mz,
        fac * one_px * one_py * one_mz,
        fac * one_mx * one_my * one_pz,
        fac * one_px * one_my * one_pz,
        fac * one_mx * one_py * one_pz,
        fac * one_px * one_py * one_pz,
        9.0 * one_mx2 * one_m3x * one_my * one_mz / 64.0,
        9.0 * one_mx2 * one_p3x * one_my * one_mz / 64.0,
        9.0 * one_mx2 * one_m3x * one_my * one_pz / 64.0,
        9.0 * one_mx2 * one_p3x * one_my * one_pz / 64.0,
        9.0 * one_mx2 * one_m3x * one_py * one_mz / 64.0,
        9.0 * one_mx2 * one_p3x * one_py * one_mz / 64.0,
        9.0 * one_mx2 * one_m3x * one_py * one_pz / 64.0,
        9.0 * one_mx2 * one_p3x * one_py * one_pz / 64.0,
        9.0 * one_my2 * one_m3y * one_mx * one_mz / 64.0,
        9.0 * one_my2 * one_p3y * one_mx * one_mz / 64.0,
        9.0 * one_my2 * one_m3y * one_px * one_mz / 64.0,
        9.0 * one_my2 * one_p3y * one_px * one_mz / 64.0,
        9.0 * one_my2 * one_m3y * one_mx * one_pz / 64.0,
        9.0 * one_my2 * one_p3y * one_mx * one_pz / 64.0,
        9.0 * one_my2 * one_m3y * one_px * one_pz / 64.0,
        9.0 * one_my2 * one_p3y * one_px * one_pz / 64.0,
        9.0 * one_mz2 * one_m3z * one_mx * one_my / 64.0,
        9.0 * one_mz2 * one_p3z * one_mx * one_my / 64.0,
        9.0 * one_mz2 * one_m3z * one_mx * one_py / 64.0,
        9.0 * one_mz2 * one_p3z * one_mx * one_py / 64.0,
        9.0 * one_mz2 * one_m3z * one_px * one_my / 64.0,
        9.0 * one_mz2 * one_p3z * one_px * one_my / 64.0,
        9.0 * one_mz2 * one_m3z * one_px * one_py / 64.0,
        9.0 * one_mz2 * one_p3z * one_px * one_py / 64.0,
    )
    return jnp.stack(values, axis=1)


def _cubic_lagrange_shape_values_single(xi: jax.Array) -> jax.Array:
    return cubic_lagrange_shape_values(xi[None, :])[0]


@jax.jit
def cubic_lagrange_shape_gradients(xi: jax.Array) -> jax.Array:
    return jax.vmap(jax.jacfwd(_cubic_lagrange_shape_values_single))(xi)


@partial(jax.jit, static_argnames=("n", "dtype"))
def _legendre_gauss(n: int, dtype: jnp.dtype) -> tuple[jax.Array, jax.Array]:
    half = (n + 1) // 2
    i = jnp.arange(half, dtype=dtype)
    x0 = jnp.cos(jnp.pi * (i + 0.75) / (n + 0.5))

    def eval_legendre(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        def body(k: int, carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
            p0, p1 = carry
            kf = jnp.asarray(k, dtype=dtype)
            p2 = ((2.0 * kf - 1.0) * x * p1 - (kf - 1.0) * p0) / kf
            return p1, p2

        p_prev, p = jax.lax.fori_loop(2, n + 1, body, (jnp.ones_like(x), x))
        derivative = n * (x * p - p_prev) / (x * x - 1.0)
        return p, derivative

    def newton_step(_: int, x: jax.Array) -> jax.Array:
        p, derivative = eval_legendre(x)
        return x - p / derivative

    roots_pos = jax.lax.fori_loop(0, 10, newton_step, x0)
    _, derivatives = eval_legendre(roots_pos)
    weights_half = 2.0 / ((1.0 - roots_pos * roots_pos) * derivatives * derivatives)

    left = -roots_pos
    right = roots_pos[::-1]
    if n % 2:
        nodes = jnp.concatenate((left, right[1:]))
        weights = jnp.concatenate((weights_half, weights_half[::-1][1:]))
    else:
        nodes = jnp.concatenate((left, right))
        weights = jnp.concatenate((weights_half, weights_half[::-1]))
    return nodes.astype(dtype), weights.astype(dtype)


@jax.jit
def box_signed_distance(
    x: jax.Array,
    box_min: jax.Array,
    box_max: jax.Array,
    map_thickness: float,
) -> jax.Array:
    center = 0.5 * (box_min + box_max)
    half_extent = 0.5 * (box_max - box_min)
    q = jnp.abs(x - center[None, :]) - half_extent[None, :]
    positive = jnp.maximum(q, 0.0)
    outside = jnp.sqrt(jnp.sum(positive * positive, axis=1))
    inside = -jnp.minimum(jnp.max(q, axis=1), 0.0)
    return inside - outside - map_thickness


@jax.jit
def box_signed_distance_and_normal(
    x: jax.Array,
    box_min: jax.Array,
    box_max: jax.Array,
    map_thickness: float,
) -> tuple[jax.Array, jax.Array]:
    center = 0.5 * (box_min + box_max)
    half_extent = 0.5 * (box_max - box_min)
    q = jnp.abs(x - center[None, :]) - half_extent[None, :]
    outside_mask = jnp.any(q > 0.0, axis=1)

    positive = jnp.maximum(q, 0.0)
    outside = jnp.linalg.norm(positive, axis=1)
    dist_outside = -outside - map_thickness
    normal_out = -(positive * jnp.sign(x - center[None, :])) / jnp.maximum(outside[:, None], 1.0e-12)

    distances_to_faces = jnp.stack(
        (
            x[:, 0] - box_min[0],
            box_max[0] - x[:, 0],
            x[:, 1] - box_min[1],
            box_max[1] - x[:, 1],
            x[:, 2] - box_min[2],
            box_max[2] - x[:, 2],
        ),
        axis=1,
    )
    face_dist = jnp.min(distances_to_faces, axis=1)
    nearest = jnp.abs(distances_to_faces - face_dist[:, None]) <= 1.0e-6
    normal_inside = jnp.stack(
        (
            nearest[:, 0].astype(x.dtype) - nearest[:, 1].astype(x.dtype),
            nearest[:, 2].astype(x.dtype) - nearest[:, 3].astype(x.dtype),
            nearest[:, 4].astype(x.dtype) - nearest[:, 5].astype(x.dtype),
        ),
        axis=1,
    )
    normal_inside = normal_inside / jnp.maximum(jnp.linalg.norm(normal_inside, axis=1, keepdims=True), 1.0e-12)
    dist_inside = face_dist - map_thickness
    dist = jnp.where(outside_mask, dist_outside, dist_inside)
    normal = jnp.where(outside_mask[:, None], normal_out, normal_inside)
    return dist, normal


@jax.jit
def open_box_signed_distance(
    x: jax.Array,
    box_min: jax.Array,
    box_max: jax.Array,
    closed_faces: jax.Array,
    map_thickness: float,
) -> jax.Array:
    x = jnp.asarray(x)
    face_distance = jnp.stack(
        (
            x[:, 0] - box_min[0],
            box_max[0] - x[:, 0],
            x[:, 1] - box_min[1],
            box_max[1] - x[:, 1],
            x[:, 2] - box_min[2],
            box_max[2] - x[:, 2],
        ),
        axis=1,
    )
    closed = closed_faces.astype(bool)
    masked_distance = jnp.where(closed[None, :], face_distance, jnp.inf)
    inside_fluid_region = jnp.all(masked_distance >= 0.0, axis=1)
    positive_distance = jnp.min(masked_distance, axis=1)
    penetration = jnp.where(closed[None, :], jnp.maximum(-face_distance, 0.0), 0.0)
    negative_distance = -jnp.linalg.norm(penetration, axis=1)
    return jnp.where(inside_fluid_region, positive_distance, negative_distance) - map_thickness


@jax.jit
def open_box_signed_distance_and_normal(
    x: jax.Array,
    box_min: jax.Array,
    box_max: jax.Array,
    closed_faces: jax.Array,
    map_thickness: float,
) -> tuple[jax.Array, jax.Array]:
    x = jnp.asarray(x)
    face_distance = jnp.stack(
        (
            x[:, 0] - box_min[0],
            box_max[0] - x[:, 0],
            x[:, 1] - box_min[1],
            box_max[1] - x[:, 1],
            x[:, 2] - box_min[2],
            box_max[2] - x[:, 2],
        ),
        axis=1,
    )
    face_normals = jnp.asarray(
        (
            (1.0, 0.0, 0.0),
            (-1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, -1.0, 0.0),
            (0.0, 0.0, 1.0),
            (0.0, 0.0, -1.0),
        ),
        dtype=x.dtype,
    )
    closed = closed_faces.astype(bool)
    masked_distance = jnp.where(closed[None, :], face_distance, jnp.inf)
    inside_fluid_region = jnp.all(masked_distance >= 0.0, axis=1)
    positive_distance = jnp.min(masked_distance, axis=1)
    nearest = jnp.argmin(masked_distance, axis=1)
    normal_inside = face_normals[nearest]

    penetration = jnp.where(closed[None, :], jnp.maximum(-face_distance, 0.0), 0.0)
    negative_distance = -jnp.linalg.norm(penetration, axis=1)
    normal_outside = jnp.einsum("ij,jk->ik", penetration, face_normals)
    normal_outside = normal_outside / jnp.maximum(jnp.linalg.norm(normal_outside, axis=1, keepdims=True), 1.0e-12)
    dist = jnp.where(inside_fluid_region, positive_distance, negative_distance) - map_thickness
    normal = jnp.where(inside_fluid_region[:, None], normal_inside, normal_outside)
    return dist, normal


@jax.jit
def query_cubic_lagrange_field(
    x: jax.Array,
    domain_min: jax.Array,
    domain_max: jax.Array,
    resolution: jax.Array,
    cell_size: jax.Array,
    inv_cell_size: jax.Array,
    cells: jax.Array,
    field_nodes: jax.Array,
) -> jax.Array:
    x = jnp.asarray(x)
    valid = jnp.all((x >= domain_min[None, :]) & (x <= domain_max[None, :]), axis=1)
    mi = jnp.floor((x - domain_min[None, :]) * inv_cell_size[None, :]).astype(jnp.int32)
    mi = jnp.minimum(jnp.maximum(mi, 0), resolution[None, :] - 1)
    cell_id = mi[:, 0] + resolution[0] * (mi[:, 1] + resolution[1] * mi[:, 2])
    cell = cells[cell_id]
    subdomain_min = domain_min[None, :] + mi.astype(x.dtype) * cell_size[None, :]
    subdomain_max = subdomain_min + cell_size[None, :]
    denom = subdomain_max - subdomain_min
    xi = (2.0 / denom) * x - (subdomain_max + subdomain_min) / denom
    coeff = field_nodes[cell]
    values = jnp.einsum("ij,ij->i", coeff, cubic_lagrange_shape_values(xi))
    return jnp.where(valid, values, 0.0)


@jax.jit
def query_cubic_lagrange_field_and_gradient(
    x: jax.Array,
    domain_min: jax.Array,
    domain_max: jax.Array,
    resolution: jax.Array,
    cell_size: jax.Array,
    inv_cell_size: jax.Array,
    cells: jax.Array,
    field_nodes: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    x = jnp.asarray(x)
    valid = jnp.all((x >= domain_min[None, :]) & (x <= domain_max[None, :]), axis=1)
    mi = jnp.floor((x - domain_min[None, :]) * inv_cell_size[None, :]).astype(jnp.int32)
    mi = jnp.minimum(jnp.maximum(mi, 0), resolution[None, :] - 1)
    cell_id = mi[:, 0] + resolution[0] * (mi[:, 1] + resolution[1] * mi[:, 2])
    cell = cells[cell_id]
    subdomain_min = domain_min[None, :] + mi.astype(x.dtype) * cell_size[None, :]
    subdomain_max = subdomain_min + cell_size[None, :]
    denom = subdomain_max - subdomain_min
    xi = (2.0 / denom) * x - (subdomain_max + subdomain_min) / denom
    coeff = field_nodes[cell]
    values_shape = cubic_lagrange_shape_values(xi)
    gradients_shape = cubic_lagrange_shape_gradients(xi)
    values = jnp.einsum("ij,ij->i", coeff, values_shape)
    gradients_xi = jnp.einsum("ij,ijk->ik", coeff, gradients_shape)
    gradients = gradients_xi * (2.0 / denom)
    return jnp.where(valid, values, 0.0), jnp.where(valid[:, None], gradients, 0.0)


@partial(jax.jit, static_argnames=("chunk_size",))
def _build_boundary_volume_nodes(
    node_positions: jax.Array,
    dist: jax.Array,
    integration_offsets: jax.Array,
    integration_weights: jax.Array,
    box_min: jax.Array,
    box_max: jax.Array,
    closed_faces: jax.Array,
    solid_inside: jax.Array,
    support_radius: float,
    map_thickness: float,
    full_volume_value: float,
    chunk_size: int,
) -> jax.Array:
    full = dist <= -support_radius
    transition = (~full) & (dist < 2.0 * support_radius)
    volume = jnp.where(full, full_volume_value, jnp.zeros_like(dist))
    active_idx = jnp.nonzero(transition, size=transition.shape[0], fill_value=0)[0]
    active_count = jnp.sum(transition.astype(jnp.int32))
    n_chunks = (active_idx.shape[0] + chunk_size - 1) // chunk_size
    padded_size = n_chunks * chunk_size
    active_idx = jnp.pad(active_idx, (0, padded_size - active_idx.shape[0]))

    def body(chunk: int, current: jax.Array) -> jax.Array:
        start = chunk * chunk_size
        idx = jax.lax.dynamic_slice(active_idx, (start,), (chunk_size,))
        valid = jnp.arange(chunk_size, dtype=jnp.int32) + start < active_count
        sample_points = node_positions[idx, None, :] + integration_offsets[None, :, :]
        sample_points_flat = sample_points.reshape(-1, 3)
        raw_phi = jnp.where(
            jnp.all(closed_faces),
            box_signed_distance(sample_points_flat, box_min, box_max, map_thickness),
            open_box_signed_distance(sample_points_flat, box_min, box_max, closed_faces, map_thickness),
        )
        phi = jnp.where(solid_inside, -raw_phi, raw_phi).reshape(sample_points.shape[:2])
        values = 0.8 * (_cubic_extension_function(phi, support_radius) @ integration_weights)
        return current.at[idx].set(jnp.where(valid, values, current[idx]))

    return jax.lax.fori_loop(0, n_chunks, body, volume)


@dataclass(slots=True)
class CubicLagrangeDiscreteGrid:
    m_domain_min: jax.Array
    m_domain_max: jax.Array
    m_resolution: jax.Array
    m_cell_size: jax.Array = field(init=False)
    m_inv_cell_size: jax.Array = field(init=False)
    m_n_cells: int = field(init=False)
    m_n_fields: int = field(init=False, default=0)
    m_nodes: list[jax.Array] = field(init=False, default_factory=list)
    m_cells: jax.Array = field(init=False)
    m_cell_map: list[jax.Array] = field(init=False, default_factory=list)
    m_node_positions: jax.Array = field(init=False)

    def __post_init__(self) -> None:
        self.m_domain_min = jnp.asarray(self.m_domain_min)
        self.m_domain_max = jnp.asarray(self.m_domain_max, dtype=self.m_domain_min.dtype)
        self.m_resolution = jnp.asarray(self.m_resolution, dtype=jnp.int32)
        self.m_cell_size = (self.m_domain_max - self.m_domain_min) / self.m_resolution.astype(self.m_domain_min.dtype)
        self.m_inv_cell_size = 1.0 / self.m_cell_size
        nx, ny, nz = (int(v) for v in self.m_resolution.tolist())
        self.m_n_cells = nx * ny * nz
        self.m_cells = self._build_cells(nx, ny, nz)
        nv = (nx + 1) * (ny + 1) * (nz + 1)
        ne_x = nx * (ny + 1) * (nz + 1)
        ne_y = (nx + 1) * ny * (nz + 1)
        ne_z = (nx + 1) * (ny + 1) * nz
        self.m_node_positions = self.index_to_node_position(jnp.arange(nv + 2 * (ne_x + ne_y + ne_z), dtype=jnp.int32))

    def index_to_node_position(self, l: jax.Array) -> jax.Array:
        nx, ny, nz = (int(v) for v in self.m_resolution.tolist())
        nv = (nx + 1) * (ny + 1) * (nz + 1)
        ne_x = nx * (ny + 1) * (nz + 1)
        ne_y = (nx + 1) * ny * (nz + 1)
        l = jnp.asarray(l, dtype=jnp.int32)

        iz_v = l // ((ny + 1) * (nx + 1))
        temp_v = l - iz_v * ((ny + 1) * (nx + 1))
        iy_v = temp_v // (nx + 1)
        ix_v = temp_v - iy_v * (nx + 1)
        dtype = self.m_domain_min.dtype
        pos_v = self.m_domain_min + jnp.stack((ix_v, iy_v, iz_v), axis=1).astype(dtype) * self.m_cell_size

        lx = l - nv
        edge_x = lx // 2
        iz_x = edge_x // ((ny + 1) * nx)
        temp_x = edge_x - iz_x * ((ny + 1) * nx)
        iy_x = temp_x // nx
        ix_x = temp_x - iy_x * nx
        pos_x = self.m_domain_min + jnp.stack((ix_x, iy_x, iz_x), axis=1).astype(dtype) * self.m_cell_size
        pos_x = pos_x.at[:, 0].add(((1.0 + (lx % 2).astype(dtype)) / 3.0) * self.m_cell_size[0])

        ly = l - (nv + 2 * ne_x)
        edge_y = ly // 2
        ix_y = edge_y // ((nz + 1) * ny)
        temp_y = edge_y - ix_y * ((nz + 1) * ny)
        iz_y = temp_y // ny
        iy_y = temp_y - iz_y * ny
        pos_y = self.m_domain_min + jnp.stack((ix_y, iy_y, iz_y), axis=1).astype(dtype) * self.m_cell_size
        pos_y = pos_y.at[:, 1].add(((1.0 + (ly % 2).astype(dtype)) / 3.0) * self.m_cell_size[1])

        lz = l - (nv + 2 * (ne_x + ne_y))
        edge_z = lz // 2
        iy_z = edge_z // ((nx + 1) * nz)
        temp_z = edge_z - iy_z * ((nx + 1) * nz)
        ix_z = temp_z // nz
        iz_z = temp_z - ix_z * nz
        pos_z = self.m_domain_min + jnp.stack((ix_z, iy_z, iz_z), axis=1).astype(dtype) * self.m_cell_size
        pos_z = pos_z.at[:, 2].add(((1.0 + (lz % 2).astype(dtype)) / 3.0) * self.m_cell_size[2])

        return jnp.where((l < nv)[:, None], pos_v, jnp.where((l < nv + 2 * ne_x)[:, None], pos_x, jnp.where((l < nv + 2 * (ne_x + ne_y))[:, None], pos_y, pos_z)))

    def _build_cells(self, nx: int, ny: int, nz: int) -> jax.Array:
        nv = (nx + 1) * (ny + 1) * (nz + 1)
        ne_x = nx * (ny + 1) * (nz + 1)
        ne_y = (nx + 1) * ny * (nz + 1)
        l = jnp.arange(self.m_n_cells, dtype=jnp.int32)
        k = l // (ny * nx)
        temp = l - k * ny * nx
        j = temp // nx
        i = temp - j * nx
        c0 = (nx + 1) * (ny + 1) * k + (nx + 1) * j + i
        ex0 = nv + 2 * (nx * (ny + 1) * k + nx * j + i)
        ex1 = nv + 2 * (nx * (ny + 1) * (k + 1) + nx * j + i)
        ex2 = nv + 2 * (nx * (ny + 1) * k + nx * (j + 1) + i)
        ex3 = nv + 2 * (nx * (ny + 1) * (k + 1) + nx * (j + 1) + i)
        ey_base = nv + 2 * ne_x
        ey0 = ey_base + 2 * (ny * (nz + 1) * i + ny * k + j)
        ey1 = ey_base + 2 * (ny * (nz + 1) * (i + 1) + ny * k + j)
        ey2 = ey_base + 2 * (ny * (nz + 1) * i + ny * (k + 1) + j)
        ey3 = ey_base + 2 * (ny * (nz + 1) * (i + 1) + ny * (k + 1) + j)
        ez_base = nv + 2 * (ne_x + ne_y)
        ez0 = ez_base + 2 * (nz * (nx + 1) * j + nz * i + k)
        ez1 = ez_base + 2 * (nz * (nx + 1) * (j + 1) + nz * i + k)
        ez2 = ez_base + 2 * (nz * (nx + 1) * j + nz * (i + 1) + k)
        ez3 = ez_base + 2 * (nz * (nx + 1) * (j + 1) + nz * (i + 1) + k)
        return jnp.stack(
            (
                c0, c0 + 1, c0 + (nx + 1), c0 + (nx + 1) + 1,
                c0 + (nx + 1) * (ny + 1), c0 + (nx + 1) * (ny + 1) + 1,
                c0 + (nx + 1) * (ny + 1) + (nx + 1), c0 + (nx + 1) * (ny + 1) + (nx + 1) + 1,
                ex0, ex0 + 1, ex1, ex1 + 1, ex2, ex2 + 1, ex3, ex3 + 1,
                ey0, ey0 + 1, ey1, ey1 + 1, ey2, ey2 + 1, ey3, ey3 + 1,
                ez0, ez0 + 1, ez1, ez1 + 1, ez2, ez2 + 1, ez3, ez3 + 1,
            ),
            axis=1,
        ).astype(jnp.int32)


@dataclass(slots=True)
class BoxVolumeMap:
    box_min: jax.Array
    box_max: jax.Array
    support_radius: float
    particle_radius: float
    map_resolution: jax.Array
    map_thickness: float = 0.0
    cache_dir: str | None = None
    solid_inside: bool = False
    closed_faces: tuple[bool, bool, bool, bool, bool, bool] = _CLOSED_BOX_FACES
    spacing: float = field(init=False)
    m_map: CubicLagrangeDiscreteGrid = field(init=False)
    m_signed_distance_field_id: int = field(init=False)
    m_boundary_volume_field_id: int = field(init=False)
    m_integration_offsets: jax.Array = field(init=False)
    m_integration_weights: jax.Array = field(init=False)
    m_full_volume_value: float = field(init=False)

    def __post_init__(self) -> None:
        self.box_min = jnp.asarray(self.box_min)
        self.box_max = jnp.asarray(self.box_max, dtype=self.box_min.dtype)
        self.support_radius = float(self.support_radius)
        self.particle_radius = float(self.particle_radius)
        self.map_resolution = jnp.asarray(self.map_resolution, dtype=jnp.int32)
        self.map_thickness = float(self.map_thickness)
        self.cache_dir = None if self.cache_dir is None else str(self.cache_dir)
        self.solid_inside = bool(self.solid_inside)
        self.closed_faces = tuple(bool(v) for v in self.closed_faces)
        cache_file = self._cache_file()
        if cache_file is not None and cache_file.exists():
            self._load_cache(cache_file)
            return
        padding = 8.0 * self.support_radius + self.map_thickness
        domain_min = self.box_min - padding
        domain_max = self.box_max + padding
        span = domain_max - domain_min
        span_values = tuple(float(v) for v in span.tolist())
        resolution_values = tuple(int(v) for v in self.map_resolution.tolist())
        self.spacing = max(span_values[i] / resolution_values[i] for i in range(3))
        self.m_map = CubicLagrangeDiscreteGrid(domain_min, domain_max, self.map_resolution)
        self.m_integration_offsets, self.m_integration_weights = self._integration_rule()
        self.m_full_volume_value = float(0.8 * jnp.sum(self.m_integration_weights))
        signed_distance = self.signed_distance(self.m_map.m_node_positions)
        self.m_map.m_nodes.append(signed_distance)
        self.m_map.m_cell_map.append(jnp.arange(self.m_map.m_n_cells, dtype=jnp.int32))
        self.m_signed_distance_field_id = 0
        self.m_boundary_volume_field_id = self._add_boundary_volume_field(signed_distance)
        if cache_file is not None:
            self._write_cache(cache_file)

    def clone_with_fresh_query_buffers(self) -> "BoxVolumeMap":
        clone = object.__new__(type(self))
        for item in fields(self):
            setattr(clone, item.name, getattr(self, item.name))
        return clone

    def _cache_file(self) -> Path | None:
        if self.cache_dir is None:
            return None
        payload = "|".join(
            (
                ",".join(str(float(v)) for v in self.box_min.tolist()),
                ",".join(str(float(v)) for v in self.box_max.tolist()),
                str(self.box_min.dtype),
                str(self.support_radius),
                str(self.particle_radius),
                ",".join(str(int(v)) for v in self.map_resolution.tolist()),
                str(self.map_thickness),
                str(int(self.solid_inside)),
                ",".join(str(int(v)) for v in self.closed_faces),
            )
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
        return Path(self.cache_dir) / f"bender2019_volume_map_{digest}.pkl"

    def _write_cache(self, cache_file: Path) -> None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "dtype": str(self.box_min.dtype),
            "box_min": jax.device_get(self.box_min),
            "box_max": jax.device_get(self.box_max),
            "support_radius": self.support_radius,
            "particle_radius": self.particle_radius,
            "map_resolution": jax.device_get(self.map_resolution),
            "map_thickness": self.map_thickness,
            "solid_inside": self.solid_inside,
            "closed_faces": self.closed_faces,
            "spacing": self.spacing,
            "grid": {
                "domain_min": jax.device_get(self.m_map.m_domain_min),
                "domain_max": jax.device_get(self.m_map.m_domain_max),
                "resolution": jax.device_get(self.m_map.m_resolution),
                "cell_size": jax.device_get(self.m_map.m_cell_size),
                "inv_cell_size": jax.device_get(self.m_map.m_inv_cell_size),
                "n_cells": self.m_map.m_n_cells,
                "n_fields": self.m_map.m_n_fields,
                "nodes": [jax.device_get(node) for node in self.m_map.m_nodes],
                "cells": jax.device_get(self.m_map.m_cells),
                "cell_map": [jax.device_get(cell_map) for cell_map in self.m_map.m_cell_map],
                "node_positions": jax.device_get(self.m_map.m_node_positions),
            },
            "signed_distance_field_id": self.m_signed_distance_field_id,
            "boundary_volume_field_id": self.m_boundary_volume_field_id,
            "integration_offsets": jax.device_get(self.m_integration_offsets),
            "integration_weights": jax.device_get(self.m_integration_weights),
            "full_volume_value": self.m_full_volume_value,
        }
        with cache_file.open("wb") as fh:
            pickle.dump(data, fh, protocol=pickle.HIGHEST_PROTOCOL)

    def _load_cache(self, cache_file: Path) -> None:
        with cache_file.open("rb") as fh:
            data = pickle.load(fh)
        dtype = self.box_min.dtype
        self.box_min = jnp.asarray(data["box_min"], dtype=dtype)
        self.box_max = jnp.asarray(data["box_max"], dtype=dtype)
        self.support_radius = float(data["support_radius"])
        self.particle_radius = float(data["particle_radius"])
        self.map_resolution = jnp.asarray(data["map_resolution"], dtype=jnp.int32)
        self.map_thickness = float(data["map_thickness"])
        self.solid_inside = bool(data.get("solid_inside", False))
        self.closed_faces = tuple(bool(v) for v in data.get("closed_faces", _CLOSED_BOX_FACES))
        self.spacing = float(data["spacing"])

        grid_data = data["grid"]
        grid = object.__new__(CubicLagrangeDiscreteGrid)
        grid.m_domain_min = jnp.asarray(grid_data["domain_min"], dtype=dtype)
        grid.m_domain_max = jnp.asarray(grid_data["domain_max"], dtype=dtype)
        grid.m_resolution = jnp.asarray(grid_data["resolution"], dtype=jnp.int32)
        grid.m_cell_size = jnp.asarray(grid_data["cell_size"], dtype=dtype)
        grid.m_inv_cell_size = jnp.asarray(grid_data["inv_cell_size"], dtype=dtype)
        grid.m_n_cells = int(grid_data["n_cells"])
        grid.m_n_fields = int(grid_data["n_fields"])
        grid.m_nodes = [jnp.asarray(node, dtype=dtype) for node in grid_data["nodes"]]
        grid.m_cells = jnp.asarray(grid_data["cells"], dtype=jnp.int32)
        grid.m_cell_map = [jnp.asarray(cell_map, dtype=jnp.int32) for cell_map in grid_data["cell_map"]]
        grid.m_node_positions = jnp.asarray(grid_data["node_positions"], dtype=dtype)
        self.m_map = grid
        self.m_signed_distance_field_id = int(data["signed_distance_field_id"])
        self.m_boundary_volume_field_id = int(data["boundary_volume_field_id"])
        self.m_integration_offsets = jnp.asarray(data["integration_offsets"], dtype=dtype)
        self.m_integration_weights = jnp.asarray(data["integration_weights"], dtype=dtype)
        self.m_full_volume_value = float(data["full_volume_value"])

    def _integration_rule(self) -> tuple[jax.Array, jax.Array]:
        nodes_1d, weights_1d = _legendre_gauss(30, self.box_min.dtype)
        axis = self.support_radius * nodes_1d
        gx, gy, gz = jnp.meshgrid(axis, axis, axis, indexing="ij")
        offsets = jnp.stack((gx, gy, gz), axis=-1).reshape(-1, 3)
        wx, wy, wz = jnp.meshgrid(weights_1d, weights_1d, weights_1d, indexing="ij")
        weights = self.support_radius**3 * (wx * wy * wz).reshape(-1)
        inside = jnp.sum(offsets * offsets, axis=1) <= self.support_radius * self.support_radius
        idx = jnp.nonzero(inside, size=inside.shape[0], fill_value=0)[0]
        valid = jnp.arange(inside.shape[0], dtype=jnp.int32) < jnp.sum(inside.astype(jnp.int32))
        return offsets[idx][valid], weights[idx][valid]

    def signed_distance(self, x: jax.Array) -> jax.Array:
        x = jnp.asarray(x, dtype=self.box_min.dtype)
        if self.closed_faces == _CLOSED_BOX_FACES:
            dist = box_signed_distance(x, self.box_min, self.box_max, self.map_thickness)
        else:
            dist = open_box_signed_distance(
                x,
                self.box_min,
                self.box_max,
                jnp.asarray(self.closed_faces, dtype=jnp.bool_),
                self.map_thickness,
            )
        return -dist if self.solid_inside else dist

    def signed_distance_and_normal(self, x: jax.Array, *, return_feature_count: bool = False):
        x = jnp.asarray(x, dtype=self.box_min.dtype)
        if self.closed_faces == _CLOSED_BOX_FACES:
            dist, normal = box_signed_distance_and_normal(x, self.box_min, self.box_max, self.map_thickness)
        else:
            dist, normal = open_box_signed_distance_and_normal(
                x,
                self.box_min,
                self.box_max,
                jnp.asarray(self.closed_faces, dtype=jnp.bool_),
                self.map_thickness,
            )
        if self.solid_inside:
            dist = -dist
            normal = -normal
        distances_to_faces = jnp.stack(
            (
                x[:, 0] - self.box_min[0],
                self.box_max[0] - x[:, 0],
                x[:, 1] - self.box_min[1],
                self.box_max[1] - x[:, 1],
                x[:, 2] - self.box_min[2],
                self.box_max[2] - x[:, 2],
            ),
            axis=1,
        )
        face_dist = jnp.min(distances_to_faces, axis=1)
        nearest = jnp.abs(distances_to_faces - face_dist[:, None]) <= 1.0e-6
        if return_feature_count:
            feature_count = jnp.maximum(jnp.sum(nearest, axis=1).astype(jnp.int32), 1)
            return dist, normal, feature_count
        return dist, normal

    def query_boundary_state(self, x: jax.Array, *, need_volume: bool):
        x = jnp.asarray(x, dtype=self.box_min.dtype)
        dist, normals = self.signed_distance_and_normal(x)
        volume = self.query_boundary_volume(x) if need_volume else None
        return dist, normals, volume

    def query_boundary_volume(self, x: jax.Array) -> jax.Array:
        x = jnp.asarray(x, dtype=self.box_min.dtype)
        grid = self.m_map
        return query_cubic_lagrange_field(
            x,
            grid.m_domain_min,
            grid.m_domain_max,
            grid.m_resolution,
            grid.m_cell_size,
            grid.m_inv_cell_size,
            grid.m_cells,
            grid.m_nodes[self.m_boundary_volume_field_id],
        )

    def _boundary_volume_masks(self, dist: jax.Array) -> tuple[jax.Array, jax.Array]:
        full = dist <= -self.support_radius
        transition = (~full) & (dist < 2.0 * self.support_radius)
        return full, transition

    def _add_boundary_volume_field(self, dist: jax.Array) -> int:
        volume = _build_boundary_volume_nodes(
            self.m_map.m_node_positions,
            dist,
            self.m_integration_offsets,
            self.m_integration_weights,
            self.box_min,
            self.box_max,
            jnp.asarray(self.closed_faces, dtype=jnp.bool_),
            jnp.asarray(self.solid_inside, dtype=jnp.bool_),
            self.support_radius,
            self.map_thickness,
            self.m_full_volume_value,
            chunk_size=512,
        )
        self.m_map.m_nodes.append(volume)
        self.m_map.m_cell_map.append(jnp.arange(self.m_map.m_n_cells, dtype=jnp.int32))
        field_id = len(self.m_map.m_nodes) - 1
        self.m_map.m_n_fields = len(self.m_map.m_nodes)
        return field_id
