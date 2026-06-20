"""Host-side fixed-radius neighbour search, mirroring CompactNSearch.

CompactNSearch (Ihmsen et al. 2011) performs the SPH neighbourhood query on the CPU
with a uniform grid whose cell size equals the search radius ``h``: every particle is
binned into a cell, and for each particle the 27 surrounding cells are scanned and
pairs within ``h`` are collected into *resizable* arrays. There is no fixed capacity,
so the search can never overflow.

This module is the faithful Python/NumPy port of that query. It runs entirely on the
host with growable arrays and returns the *exact* set of interacting pairs; the result
is converted to (padded) JAX arrays only when it is fed to the JAX physics step.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HostNeighborPairs:
    """Exact, dynamically-sized fluid pair list from the host search.

    Each unordered interacting pair appears once as ``(i, j)`` with ``displacement =
    x_i - x_j`` and ``dist2 = |displacement|^2 < h^2``. ``count`` is the true number of
    pairs found (``i``/``j``/... all have length ``count`` -- nothing is padded here).
    """

    i: np.ndarray
    j: np.ndarray
    displacements: np.ndarray
    dist2: np.ndarray

    @property
    def count(self) -> int:
        return int(self.i.shape[0])


# Forward half of the 3x3x3 stencil (self cell + 13 neighbours with non-negative linear
# offset). Pairing each cell only with its forward neighbours, plus i<j inside the self
# cell, visits every unordered pair exactly once -- the CompactNSearch convention.
def _forward_offsets(dims: np.ndarray) -> list[tuple[int, int, int]]:
    sx = 1
    sy = int(dims[0])
    sz = int(dims[0]) * int(dims[1])
    offsets: list[tuple[int, int, int]] = []
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx * sx + dy * sy + dz * sz >= 0:
                    offsets.append((dx, dy, dz))
    return offsets


def build_fluid_pairs_host(positions: np.ndarray, support_radius: float) -> HostNeighborPairs:
    """Return every unordered fluid pair within ``support_radius`` (CompactNSearch grid).

    The cell size is the search radius, so any two particles closer than ``h`` fall in
    adjacent cells and are guaranteed to be found. Fully vectorised over the 14 forward
    stencil offsets; no per-particle Python loop.
    """
    pos = np.ascontiguousarray(np.asarray(positions, dtype=np.float64))
    n = pos.shape[0]
    h = float(support_radius)
    h2 = h * h
    if n == 0:
        empty_i = np.empty(0, dtype=np.int32)
        return HostNeighborPairs(empty_i, empty_i, np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.float64))

    origin = pos.min(axis=0)
    cell = np.floor((pos - origin) / h).astype(np.int64)
    dims = cell.max(axis=0) + 1
    strides = np.array([1, dims[0], dims[0] * dims[1]], dtype=np.int64)
    cell_id = cell @ strides

    order = np.argsort(cell_id, kind="stable")
    cell_id_sorted = cell_id[order]

    owners_chunks: list[np.ndarray] = []
    neighbors_chunks: list[np.ndarray] = []
    all_ids = np.arange(n, dtype=np.int64)
    for dx, dy, dz in _forward_offsets(dims):
        ncell = cell + np.array((dx, dy, dz), dtype=np.int64)
        in_bounds = np.all((ncell >= 0) & (ncell < dims), axis=1)
        ncell_id = ncell @ strides
        lo = np.searchsorted(cell_id_sorted, ncell_id, side="left")
        hi = np.searchsorted(cell_id_sorted, ncell_id, side="right")
        counts = np.where(in_bounds, hi - lo, 0)
        total = int(counts.sum())
        if total == 0:
            continue
        owners = np.repeat(all_ids, counts)
        # Expand each owner's [lo, hi) slice of the sorted order into flat neighbour ids.
        starts = np.repeat(lo, counts)
        within = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
        neighbors = order[starts + within]
        if (dx, dy, dz) == (0, 0, 0):
            keep = owners < neighbors  # unique pairs inside the self cell
            owners = owners[keep]
            neighbors = neighbors[keep]
        owners_chunks.append(owners)
        neighbors_chunks.append(neighbors)

    if not owners_chunks:
        empty_i = np.empty(0, dtype=np.int32)
        return HostNeighborPairs(empty_i, empty_i, np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.float64))

    i = np.concatenate(owners_chunks)
    j = np.concatenate(neighbors_chunks)
    displacements = pos[i] - pos[j]
    dist2 = np.einsum("ij,ij->i", displacements, displacements)
    radius_mask = dist2 < h2
    i = i[radius_mask].astype(np.int32)
    j = j[radius_mask].astype(np.int32)
    return HostNeighborPairs(i, j, displacements[radius_mask], dist2[radius_mask])
