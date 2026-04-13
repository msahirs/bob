from __future__ import annotations

import numpy as np


def normalize_backend_name(name: str) -> str:
    backend = str(name).lower()
    valid = {"kdtree", "grid", "compactnsearch", "treensearch"}
    if backend not in valid:
        raise ValueError(f"Unsupported neighbor_search_backend: {name}")
    return backend


def build_cell_index(cell_ids: np.ndarray, cell_count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    counts = np.bincount(cell_ids, minlength=cell_count).astype(np.int64, copy=False) if cell_ids.size else np.zeros(cell_count, dtype=np.int64)
    ptr = np.empty(cell_count + 1, dtype=np.int64)
    ptr[0] = 0
    ptr[1:] = np.cumsum(counts)
    order = np.argsort(cell_ids, kind="stable").astype(np.int32, copy=False) if cell_ids.size else np.empty(0, dtype=np.int32)
    occupied = np.flatnonzero(counts).astype(np.int32, copy=False)
    return order, ptr, counts, occupied


def build_compact_cell_index(
    cell_ids: np.ndarray,
    cell_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if cell_ids.size == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.full(cell_count, -1, dtype=np.int32),
        )
    order = np.argsort(cell_ids, kind="stable").astype(np.int32, copy=False)
    sorted_ids = cell_ids[order]
    unique_ids, start_idx, counts = np.unique(sorted_ids, return_index=True, return_counts=True)
    unique_ids = unique_ids.astype(np.int32, copy=False)
    start_idx = start_idx.astype(np.int64, copy=False)
    counts = counts.astype(np.int64, copy=False)
    lookup = np.full(cell_count, -1, dtype=np.int32)
    lookup[unique_ids] = np.arange(unique_ids.size, dtype=np.int32)
    return order, unique_ids, start_idx, counts, lookup


def build_neighbor_offsets(
    cell_radius: int,
    grid_strides: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    full_offsets: list[tuple[int, int, int]] = []
    full_cell_offsets: list[int] = []
    fluid_offsets: list[tuple[int, int, int]] = []
    fluid_cell_offsets: list[int] = []
    stride_x, stride_y, stride_z = (int(v) for v in grid_strides)
    for dz in range(-cell_radius, cell_radius + 1):
        for dy in range(-cell_radius, cell_radius + 1):
            for dx in range(-cell_radius, cell_radius + 1):
                rel = (dx, dy, dz)
                cell_offset = dx * stride_x + dy * stride_y + dz * stride_z
                full_offsets.append(rel)
                full_cell_offsets.append(cell_offset)
                if cell_offset >= 0:
                    fluid_offsets.append(rel)
                    fluid_cell_offsets.append(cell_offset)
    return (
        np.asarray(full_offsets, dtype=np.int32),
        np.asarray(full_cell_offsets, dtype=np.int64),
        np.asarray(fluid_offsets, dtype=np.int32),
        np.asarray(fluid_cell_offsets, dtype=np.int64),
    )


def split_morton3(v: np.ndarray) -> np.ndarray:
    x = np.asarray(v, dtype=np.uint64) & np.uint64(0x1FFFFF)
    x = (x | (x << np.uint64(32))) & np.uint64(0x1F00000000FFFF)
    x = (x | (x << np.uint64(16))) & np.uint64(0x1F0000FF0000FF)
    x = (x | (x << np.uint64(8))) & np.uint64(0x100F00F00F00F00F)
    x = (x | (x << np.uint64(4))) & np.uint64(0x10C30C30C30C30C3)
    x = (x | (x << np.uint64(2))) & np.uint64(0x1249249249249249)
    return x


def morton3_codes(coords: np.ndarray) -> np.ndarray:
    if coords.size == 0:
        return np.empty(0, dtype=np.uint64)
    x = split_morton3(coords[:, 0])
    y = split_morton3(coords[:, 1]) << np.uint64(1)
    z = split_morton3(coords[:, 2]) << np.uint64(2)
    return x | y | z


def next_power_of_two(n: int) -> int:
    power = 1
    while power < n:
        power <<= 1
    return power


def build_tree_grid(
    domain_min: np.ndarray,
    domain_max: np.ndarray,
    cell_size: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center = 0.5 * (domain_min + domain_max)
    length = float(np.max(domain_max - domain_min))
    length += 100.0 * np.finfo(np.float64).eps
    n_cells = int(length / cell_size) + 1
    n_cells_pow2 = next_power_of_two(max(1, n_cells))
    world_length = cell_size * n_cells_pow2
    bottom = center - 0.5 * world_length
    dims = np.array([n_cells_pow2, n_cells_pow2, n_cells_pow2], dtype=np.int32)
    top = bottom + world_length
    return bottom.astype(np.float64, copy=False), top.astype(np.float64, copy=False), dims


def cell_pair_indices(
    pos_a: np.ndarray,
    idx_a: np.ndarray,
    pos_b: np.ndarray,
    idx_b: np.ndarray,
    radius2: float,
    same_set: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if idx_a.size == 0 or idx_b.size == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    norm_a = np.einsum("ij,ij->i", pos_a, pos_a)
    norm_b = np.einsum("ij,ij->i", pos_b, pos_b)
    dist2 = norm_a[:, None] + norm_b[None, :] - 2.0 * (pos_a @ pos_b.T)
    np.maximum(dist2, 0.0, out=dist2)
    mask = np.triu(dist2 <= radius2, k=1) if same_set else (dist2 <= radius2)
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    return idx_a[rows], idx_b[cols]


def query_pairs_to_candidates(
    owner_pos: np.ndarray,
    owner_idx: np.ndarray,
    candidate_pos: np.ndarray,
    candidate_idx: np.ndarray,
    radius2: float,
    *,
    exclude_self: bool,
    require_owner_lt: bool = False,
    block_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    if owner_idx.size == 0 or candidate_idx.size == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    candidate_pos_t = candidate_pos.T
    candidate_norm = np.einsum("ij,ij->i", candidate_pos, candidate_pos)
    owner_chunks: list[np.ndarray] = []
    neighbor_chunks: list[np.ndarray] = []
    total_pairs = owner_idx.size * candidate_idx.size
    if total_pairs <= 262144:
        owner_norm = np.einsum("ij,ij->i", owner_pos, owner_pos)
        dist2 = owner_norm[:, None] + candidate_norm[None, :] - 2.0 * (owner_pos @ candidate_pos_t)
        np.maximum(dist2, 0.0, out=dist2)
        mask = dist2 <= radius2
        if exclude_self:
            mask &= owner_idx[:, None] != candidate_idx[None, :]
        if require_owner_lt:
            mask &= owner_idx[:, None] < candidate_idx[None, :]
        rows, cols = np.nonzero(mask)
        if rows.size == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        return owner_idx[rows], candidate_idx[cols]
    for begin in range(0, owner_idx.size, block_size):
        end = min(begin + block_size, owner_idx.size)
        owner_pos_block = owner_pos[begin:end]
        owner_idx_block = owner_idx[begin:end]
        owner_norm = np.einsum("ij,ij->i", owner_pos_block, owner_pos_block)
        dist2 = owner_norm[:, None] + candidate_norm[None, :] - 2.0 * (owner_pos_block @ candidate_pos_t)
        np.maximum(dist2, 0.0, out=dist2)
        mask = dist2 <= radius2
        if exclude_self:
            mask &= owner_idx_block[:, None] != candidate_idx[None, :]
        if require_owner_lt:
            mask &= owner_idx_block[:, None] < candidate_idx[None, :]
        rows, cols = np.nonzero(mask)
        if rows.size:
            owner_chunks.append(owner_idx_block[rows])
            neighbor_chunks.append(candidate_idx[cols])
    if not owner_chunks:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    return np.concatenate(owner_chunks).astype(np.int32, copy=False), np.concatenate(neighbor_chunks).astype(np.int32, copy=False)


def expand_sorted_runs(
    sorted_indices: np.ndarray,
    sorted_positions: np.ndarray,
    starts: np.ndarray,
    counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if starts.size == 0:
        return np.empty(0, dtype=np.int32), np.empty((0, 3), dtype=sorted_positions.dtype)
    counts64 = np.asarray(counts, dtype=np.int64)
    total = int(np.sum(counts64, dtype=np.int64))
    if total == 0:
        return np.empty(0, dtype=np.int32), np.empty((0, 3), dtype=sorted_positions.dtype)
    starts64 = np.asarray(starts, dtype=np.int64)
    segment_offsets = np.cumsum(counts64, dtype=np.int64) - counts64
    flat_idx = np.repeat(starts64, counts64) + np.arange(total, dtype=np.int64) - np.repeat(segment_offsets, counts64)
    return sorted_indices[flat_idx].astype(np.int32, copy=False), sorted_positions[flat_idx]
