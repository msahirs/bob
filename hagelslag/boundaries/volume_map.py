from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..solvers.kernels import cubic_kernel_value, cubic_kernel_value_array


@dataclass(slots=True)
class ShapeFunctionQuery:
    valid: np.ndarray
    cell: np.ndarray
    c0: np.ndarray
    N: np.ndarray
    dN: np.ndarray | None


def _cubic_extension_function(phi: np.ndarray, h: float) -> np.ndarray:
    phi = np.asarray(phi, dtype=np.float64)
    y = np.zeros_like(phi)
    solid = phi <= 0.0
    y[solid] = 1.0

    transition = (phi > 0.0) & (phi < h)
    if not np.any(transition):
        return y

    w0 = cubic_kernel_value(0.0, h)
    y[transition] = cubic_kernel_value_array(phi[transition], h) / w0
    return y


def _shape_function_(xi: np.ndarray, compute_gradient: bool) -> tuple[np.ndarray, np.ndarray | None]:
    x = xi[:, 0]
    y = xi[:, 1]
    z = xi[:, 2]

    x2 = x * x
    y2 = y * y
    z2 = z * z

    _1mx = 1.0 - x
    _1my = 1.0 - y
    _1mz = 1.0 - z
    _1px = 1.0 + x
    _1py = 1.0 + y
    _1pz = 1.0 + z
    _1m3x = 1.0 - 3.0 * x
    _1m3y = 1.0 - 3.0 * y
    _1m3z = 1.0 - 3.0 * z
    _1p3x = 1.0 + 3.0 * x
    _1p3y = 1.0 + 3.0 * y
    _1p3z = 1.0 + 3.0 * z

    _1mxt1my = _1mx * _1my
    _1mxt1py = _1mx * _1py
    _1pxt1my = _1px * _1my
    _1pxt1py = _1px * _1py
    _1mxt1mz = _1mx * _1mz
    _1mxt1pz = _1mx * _1pz
    _1pxt1mz = _1px * _1mz
    _1pxt1pz = _1px * _1pz
    _1myt1mz = _1my * _1mz
    _1myt1pz = _1my * _1pz
    _1pyt1mz = _1py * _1mz
    _1pyt1pz = _1py * _1pz
    _1mx2 = 1.0 - x2
    _1my2 = 1.0 - y2
    _1mz2 = 1.0 - z2

    n = xi.shape[0]
    N = np.empty((n, 32), dtype=np.float64)

    fac = (9.0 * (x2 + y2 + z2) - 19.0) / 64.0
    N[:, 0] = fac * _1mxt1my * _1mz
    N[:, 1] = fac * _1pxt1my * _1mz
    N[:, 2] = fac * _1mxt1py * _1mz
    N[:, 3] = fac * _1pxt1py * _1mz
    N[:, 4] = fac * _1mxt1my * _1pz
    N[:, 5] = fac * _1pxt1my * _1pz
    N[:, 6] = fac * _1mxt1py * _1pz
    N[:, 7] = fac * _1pxt1py * _1pz

    fac = 9.0 * _1mx2 / 64.0
    fact1m3x = fac * _1m3x
    fact1p3x = fac * _1p3x
    N[:, 8] = fact1m3x * _1myt1mz
    N[:, 9] = fact1p3x * _1myt1mz
    N[:, 10] = fact1m3x * _1myt1pz
    N[:, 11] = fact1p3x * _1myt1pz
    N[:, 12] = fact1m3x * _1pyt1mz
    N[:, 13] = fact1p3x * _1pyt1mz
    N[:, 14] = fact1m3x * _1pyt1pz
    N[:, 15] = fact1p3x * _1pyt1pz

    fac = 9.0 * _1my2 / 64.0
    fact1m3y = fac * _1m3y
    fact1p3y = fac * _1p3y
    N[:, 16] = fact1m3y * _1mxt1mz
    N[:, 17] = fact1p3y * _1mxt1mz
    N[:, 18] = fact1m3y * _1pxt1mz
    N[:, 19] = fact1p3y * _1pxt1mz
    N[:, 20] = fact1m3y * _1mxt1pz
    N[:, 21] = fact1p3y * _1mxt1pz
    N[:, 22] = fact1m3y * _1pxt1pz
    N[:, 23] = fact1p3y * _1pxt1pz

    fac = 9.0 * _1mz2 / 64.0
    fact1m3z = fac * _1m3z
    fact1p3z = fac * _1p3z
    N[:, 24] = fact1m3z * _1mxt1my
    N[:, 25] = fact1p3z * _1mxt1my
    N[:, 26] = fact1m3z * _1mxt1py
    N[:, 27] = fact1p3z * _1mxt1py
    N[:, 28] = fact1m3z * _1pxt1my
    N[:, 29] = fact1p3z * _1pxt1my
    N[:, 30] = fact1m3z * _1pxt1py
    N[:, 31] = fact1p3z * _1pxt1py

    if not compute_gradient:
        return N, None

    dN = np.empty((n, 32, 3), dtype=np.float64)

    _9t3x2py2pz2m19 = 9.0 * (3.0 * x2 + y2 + z2) - 19.0
    _9tx2p3y2pz2m19 = 9.0 * (x2 + 3.0 * y2 + z2) - 19.0
    _9tx2py2p3z2m19 = 9.0 * (x2 + y2 + 3.0 * z2) - 19.0
    _18x = 18.0 * x
    _18y = 18.0 * y
    _18z = 18.0 * z
    _3m9x2 = 3.0 - 9.0 * x2
    _3m9y2 = 3.0 - 9.0 * y2
    _3m9z2 = 3.0 - 9.0 * z2
    _2x = 2.0 * x
    _2y = 2.0 * y
    _2z = 2.0 * z
    _18xm9t3x2py2pz2m19 = _18x - _9t3x2py2pz2m19
    _18xp9t3x2py2pz2m19 = _18x + _9t3x2py2pz2m19
    _18ym9tx2p3y2pz2m19 = _18y - _9tx2p3y2pz2m19
    _18yp9tx2p3y2pz2m19 = _18y + _9tx2p3y2pz2m19
    _18zm9tx2py2p3z2m19 = _18z - _9tx2py2p3z2m19
    _18zp9tx2py2p3z2m19 = _18z + _9tx2py2p3z2m19

    dN[:, 0, 0] = _18xm9t3x2py2pz2m19 * _1myt1mz / 64.0
    dN[:, 0, 1] = _1mxt1mz * _18ym9tx2p3y2pz2m19 / 64.0
    dN[:, 0, 2] = _1mxt1my * _18zm9tx2py2p3z2m19 / 64.0
    dN[:, 1, 0] = _18xp9t3x2py2pz2m19 * _1myt1mz / 64.0
    dN[:, 1, 1] = _1pxt1mz * _18ym9tx2p3y2pz2m19 / 64.0
    dN[:, 1, 2] = _1pxt1my * _18zm9tx2py2p3z2m19 / 64.0
    dN[:, 2, 0] = _18xm9t3x2py2pz2m19 * _1pyt1mz / 64.0
    dN[:, 2, 1] = _1mxt1mz * _18yp9tx2p3y2pz2m19 / 64.0
    dN[:, 2, 2] = _1mxt1py * _18zm9tx2py2p3z2m19 / 64.0
    dN[:, 3, 0] = _18xp9t3x2py2pz2m19 * _1pyt1mz / 64.0
    dN[:, 3, 1] = _1pxt1mz * _18yp9tx2p3y2pz2m19 / 64.0
    dN[:, 3, 2] = _1pxt1py * _18zm9tx2py2p3z2m19 / 64.0
    dN[:, 4, 0] = _18xm9t3x2py2pz2m19 * _1myt1pz / 64.0
    dN[:, 4, 1] = _1mxt1pz * _18ym9tx2p3y2pz2m19 / 64.0
    dN[:, 4, 2] = _1mxt1my * _18zp9tx2py2p3z2m19 / 64.0
    dN[:, 5, 0] = _18xp9t3x2py2pz2m19 * _1myt1pz / 64.0
    dN[:, 5, 1] = _1pxt1pz * _18ym9tx2p3y2pz2m19 / 64.0
    dN[:, 5, 2] = _1pxt1my * _18zp9tx2py2p3z2m19 / 64.0
    dN[:, 6, 0] = _18xm9t3x2py2pz2m19 * _1pyt1pz / 64.0
    dN[:, 6, 1] = _1mxt1pz * _18yp9tx2p3y2pz2m19 / 64.0
    dN[:, 6, 2] = _1mxt1py * _18zp9tx2py2p3z2m19 / 64.0
    dN[:, 7, 0] = _18xp9t3x2py2pz2m19 * _1pyt1pz / 64.0
    dN[:, 7, 1] = _1pxt1pz * _18yp9tx2p3y2pz2m19 / 64.0
    dN[:, 7, 2] = _1pxt1py * _18zp9tx2py2p3z2m19 / 64.0

    _m3m9x2m2x = -_3m9x2 - _2x
    _p3m9x2m2x = _3m9x2 - _2x
    _1mx2t1m3x = _1mx2 * _1m3x
    _1mx2t1p3x = _1mx2 * _1p3x
    dN[:, 8, 0] = 9.0 * _m3m9x2m2x * _1myt1mz / 64.0
    dN[:, 8, 1] = -9.0 * _1mx2t1m3x * _1mz / 64.0
    dN[:, 8, 2] = -9.0 * _1mx2t1m3x * _1my / 64.0
    dN[:, 9, 0] = 9.0 * _p3m9x2m2x * _1myt1mz / 64.0
    dN[:, 9, 1] = -9.0 * _1mx2t1p3x * _1mz / 64.0
    dN[:, 9, 2] = -9.0 * _1mx2t1p3x * _1my / 64.0
    dN[:, 10, 0] = 9.0 * _m3m9x2m2x * _1myt1pz / 64.0
    dN[:, 10, 1] = -9.0 * _1mx2t1m3x * _1pz / 64.0
    dN[:, 10, 2] = 9.0 * _1mx2t1m3x * _1my / 64.0
    dN[:, 11, 0] = 9.0 * _p3m9x2m2x * _1myt1pz / 64.0
    dN[:, 11, 1] = -9.0 * _1mx2t1p3x * _1pz / 64.0
    dN[:, 11, 2] = 9.0 * _1mx2t1p3x * _1my / 64.0
    dN[:, 12, 0] = 9.0 * _m3m9x2m2x * _1pyt1mz / 64.0
    dN[:, 12, 1] = 9.0 * _1mx2t1m3x * _1mz / 64.0
    dN[:, 12, 2] = -9.0 * _1mx2t1m3x * _1py / 64.0
    dN[:, 13, 0] = 9.0 * _p3m9x2m2x * _1pyt1mz / 64.0
    dN[:, 13, 1] = 9.0 * _1mx2t1p3x * _1mz / 64.0
    dN[:, 13, 2] = -9.0 * _1mx2t1p3x * _1py / 64.0
    dN[:, 14, 0] = 9.0 * _m3m9x2m2x * _1pyt1pz / 64.0
    dN[:, 14, 1] = 9.0 * _1mx2t1m3x * _1pz / 64.0
    dN[:, 14, 2] = 9.0 * _1mx2t1m3x * _1py / 64.0
    dN[:, 15, 0] = 9.0 * _p3m9x2m2x * _1pyt1pz / 64.0
    dN[:, 15, 1] = 9.0 * _1mx2t1p3x * _1pz / 64.0
    dN[:, 15, 2] = 9.0 * _1mx2t1p3x * _1py / 64.0

    _m3m9y2m2y = -_3m9y2 - _2y
    _p3m9y2m2y = _3m9y2 - _2y
    _1my2t1m3y = _1my2 * _1m3y
    _1my2t1p3y = _1my2 * _1p3y
    dN[:, 16, 0] = -9.0 * _1my2t1m3y * _1mz / 64.0
    dN[:, 16, 1] = 9.0 * _m3m9y2m2y * _1mxt1mz / 64.0
    dN[:, 16, 2] = -9.0 * _1my2t1m3y * _1mx / 64.0
    dN[:, 17, 0] = -9.0 * _1my2t1p3y * _1mz / 64.0
    dN[:, 17, 1] = 9.0 * _p3m9y2m2y * _1mxt1mz / 64.0
    dN[:, 17, 2] = -9.0 * _1my2t1p3y * _1mx / 64.0
    dN[:, 18, 0] = 9.0 * _1my2t1m3y * _1mz / 64.0
    dN[:, 18, 1] = 9.0 * _m3m9y2m2y * _1pxt1mz / 64.0
    dN[:, 18, 2] = -9.0 * _1my2t1m3y * _1px / 64.0
    dN[:, 19, 0] = 9.0 * _1my2t1p3y * _1mz / 64.0
    dN[:, 19, 1] = 9.0 * _p3m9y2m2y * _1pxt1mz / 64.0
    dN[:, 19, 2] = -9.0 * _1my2t1p3y * _1px / 64.0
    dN[:, 20, 0] = -9.0 * _1my2t1m3y * _1pz / 64.0
    dN[:, 20, 1] = 9.0 * _m3m9y2m2y * _1mxt1pz / 64.0
    dN[:, 20, 2] = 9.0 * _1my2t1m3y * _1mx / 64.0
    dN[:, 21, 0] = -9.0 * _1my2t1p3y * _1pz / 64.0
    dN[:, 21, 1] = 9.0 * _p3m9y2m2y * _1mxt1pz / 64.0
    dN[:, 21, 2] = 9.0 * _1my2t1p3y * _1mx / 64.0
    dN[:, 22, 0] = 9.0 * _1my2t1m3y * _1pz / 64.0
    dN[:, 22, 1] = 9.0 * _m3m9y2m2y * _1pxt1pz / 64.0
    dN[:, 22, 2] = 9.0 * _1my2t1m3y * _1px / 64.0
    dN[:, 23, 0] = 9.0 * _1my2t1p3y * _1pz / 64.0
    dN[:, 23, 1] = 9.0 * _p3m9y2m2y * _1pxt1pz / 64.0
    dN[:, 23, 2] = 9.0 * _1my2t1p3y * _1px / 64.0

    _m3m9z2m2z = -_3m9z2 - _2z
    _p3m9z2m2z = _3m9z2 - _2z
    _1mz2t1m3z = _1mz2 * _1m3z
    _1mz2t1p3z = _1mz2 * _1p3z
    dN[:, 24, 0] = -9.0 * _1mz2t1m3z * _1my / 64.0
    dN[:, 24, 1] = -9.0 * _1mz2t1m3z * _1mx / 64.0
    dN[:, 24, 2] = 9.0 * _m3m9z2m2z * _1mxt1my / 64.0
    dN[:, 25, 0] = -9.0 * _1mz2t1p3z * _1my / 64.0
    dN[:, 25, 1] = -9.0 * _1mz2t1p3z * _1mx / 64.0
    dN[:, 25, 2] = 9.0 * _p3m9z2m2z * _1mxt1my / 64.0
    dN[:, 26, 0] = -9.0 * _1mz2t1m3z * _1py / 64.0
    dN[:, 26, 1] = 9.0 * _1mz2t1m3z * _1mx / 64.0
    dN[:, 26, 2] = 9.0 * _m3m9z2m2z * _1mxt1py / 64.0
    dN[:, 27, 0] = -9.0 * _1mz2t1p3z * _1py / 64.0
    dN[:, 27, 1] = 9.0 * _1mz2t1p3z * _1mx / 64.0
    dN[:, 27, 2] = 9.0 * _p3m9z2m2z * _1mxt1py / 64.0
    dN[:, 28, 0] = 9.0 * _1mz2t1m3z * _1my / 64.0
    dN[:, 28, 1] = -9.0 * _1mz2t1m3z * _1px / 64.0
    dN[:, 28, 2] = 9.0 * _m3m9z2m2z * _1pxt1my / 64.0
    dN[:, 29, 0] = 9.0 * _1mz2t1p3z * _1my / 64.0
    dN[:, 29, 1] = -9.0 * _1mz2t1p3z * _1px / 64.0
    dN[:, 29, 2] = 9.0 * _p3m9z2m2z * _1pxt1my / 64.0
    dN[:, 30, 0] = 9.0 * _1mz2t1m3z * _1py / 64.0
    dN[:, 30, 1] = 9.0 * _1mz2t1m3z * _1px / 64.0
    dN[:, 30, 2] = 9.0 * _m3m9z2m2z * _1pxt1py / 64.0
    dN[:, 31, 0] = 9.0 * _1mz2t1p3z * _1py / 64.0
    dN[:, 31, 1] = 9.0 * _1mz2t1p3z * _1px / 64.0
    dN[:, 31, 2] = 9.0 * _p3m9z2m2z * _1pxt1py / 64.0
    return N, dN


@dataclass(slots=True)
class CubicLagrangeDiscreteGrid:
    m_domain_min: np.ndarray
    m_domain_max: np.ndarray
    m_resolution: np.ndarray
    m_cell_size: np.ndarray = field(init=False)
    m_inv_cell_size: np.ndarray = field(init=False)
    m_n_cells: int = field(init=False)
    m_n_fields: int = field(init=False, default=0)
    m_nodes: list[np.ndarray] = field(init=False, default_factory=list)
    m_cells: np.ndarray = field(init=False)
    m_cell_map: list[np.ndarray] = field(init=False, default_factory=list)
    m_node_positions: np.ndarray = field(init=False)
    m_eval_value_buffer: np.ndarray = field(init=False)
    m_eval_grad_buffer: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.m_domain_min = np.asarray(self.m_domain_min, dtype=np.float64)
        self.m_domain_max = np.asarray(self.m_domain_max, dtype=np.float64)
        self.m_resolution = np.asarray(self.m_resolution, dtype=np.int32)
        self.m_cell_size = (self.m_domain_max - self.m_domain_min) / self.m_resolution.astype(np.float64)
        self.m_inv_cell_size = 1.0 / self.m_cell_size
        self.m_n_cells = int(np.prod(self.m_resolution, dtype=np.int64))
        self.m_cells = self._build_cells()
        self.m_node_positions = self.indexToNodePosition(np.arange(int(self.m_cells.max()) + 1, dtype=np.int64))
        self.m_eval_value_buffer = np.empty(0, dtype=np.float64)
        self.m_eval_grad_buffer = np.empty((0, 3), dtype=np.float64)

    def _ensure_eval_capacity(self, n: int) -> None:
        if self.m_eval_value_buffer.shape[0] < n:
            self.m_eval_value_buffer = np.empty(n, dtype=np.float64)
            self.m_eval_grad_buffer = np.empty((n, 3), dtype=np.float64)

    def indexToNodePosition(self, l: np.ndarray) -> np.ndarray:
        n = self.m_resolution.astype(np.int64)
        nx, ny, nz = (int(v) for v in n)
        nv = (nx + 1) * (ny + 1) * (nz + 1)
        ne_x = nx * (ny + 1) * (nz + 1)
        ne_y = (nx + 1) * ny * (nz + 1)
        ne_z = (nx + 1) * (ny + 1) * nz
        n_nodes = nv + 2 * (ne_x + ne_y + ne_z)
        l = np.asarray(l, dtype=np.int64)
        if np.any((l < 0) | (l >= n_nodes)):
            raise ValueError("Node index out of range.")
        x = np.empty((l.shape[0], 3), dtype=np.float64)

        mask_v = l < nv
        if np.any(mask_v):
            lv = l[mask_v]
            iz = lv // ((ny + 1) * (nx + 1))
            temp = lv % ((ny + 1) * (nx + 1))
            iy = temp // (nx + 1)
            ix = temp % (nx + 1)
            x[mask_v] = self.m_domain_min + np.column_stack((ix, iy, iz)) * self.m_cell_size

        mask_x = (l >= nv) & (l < nv + 2 * ne_x)
        if np.any(mask_x):
            lx = l[mask_x] - nv
            e_ind = lx // 2
            iz = e_ind // ((ny + 1) * nx)
            temp = e_ind % ((ny + 1) * nx)
            iy = temp // nx
            ix = temp % nx
            p = self.m_domain_min + np.column_stack((ix, iy, iz)) * self.m_cell_size
            p[:, 0] += ((1.0 + (lx % 2).astype(np.float64)) / 3.0) * self.m_cell_size[0]
            x[mask_x] = p

        mask_y = (l >= nv + 2 * ne_x) & (l < nv + 2 * (ne_x + ne_y))
        if np.any(mask_y):
            ly = l[mask_y] - (nv + 2 * ne_x)
            e_ind = ly // 2
            ix = e_ind // ((nz + 1) * ny)
            temp = e_ind % ((nz + 1) * ny)
            iz = temp // ny
            iy = temp % ny
            p = self.m_domain_min + np.column_stack((ix, iy, iz)) * self.m_cell_size
            p[:, 1] += ((1.0 + (ly % 2).astype(np.float64)) / 3.0) * self.m_cell_size[1]
            x[mask_y] = p

        mask_z = ~(mask_v | mask_x | mask_y)
        if np.any(mask_z):
            lz = l[mask_z] - (nv + 2 * (ne_x + ne_y))
            e_ind = lz // 2
            iy = e_ind // ((nx + 1) * nz)
            temp = e_ind % ((nx + 1) * nz)
            ix = temp // nz
            iz = temp % nz
            p = self.m_domain_min + np.column_stack((ix, iy, iz)) * self.m_cell_size
            p[:, 2] += ((1.0 + (lz % 2).astype(np.float64)) / 3.0) * self.m_cell_size[2]
            x[mask_z] = p
        return x

    def _build_cells(self) -> np.ndarray:
        nx, ny, nz = (int(v) for v in self.m_resolution)
        nv = (nx + 1) * (ny + 1) * (nz + 1)
        ne_x = nx * (ny + 1) * (nz + 1)
        ne_y = (nx + 1) * ny * (nz + 1)
        l = np.arange(self.m_n_cells, dtype=np.int64)
        k = l // (ny * nx)
        temp = l % (ny * nx)
        j = temp // nx
        i = temp % nx
        cell = np.empty((self.m_n_cells, 32), dtype=np.int64)
        cell[:, 0] = (nx + 1) * (ny + 1) * k + (nx + 1) * j + i
        cell[:, 1] = cell[:, 0] + 1
        cell[:, 2] = (nx + 1) * (ny + 1) * k + (nx + 1) * (j + 1) + i
        cell[:, 3] = cell[:, 2] + 1
        cell[:, 4] = (nx + 1) * (ny + 1) * (k + 1) + (nx + 1) * j + i
        cell[:, 5] = cell[:, 4] + 1
        cell[:, 6] = (nx + 1) * (ny + 1) * (k + 1) + (nx + 1) * (j + 1) + i
        cell[:, 7] = cell[:, 6] + 1

        offset = nv
        cell[:, 8] = offset + 2 * (nx * (ny + 1) * k + nx * j + i)
        cell[:, 9] = cell[:, 8] + 1
        cell[:, 10] = offset + 2 * (nx * (ny + 1) * (k + 1) + nx * j + i)
        cell[:, 11] = cell[:, 10] + 1
        cell[:, 12] = offset + 2 * (nx * (ny + 1) * k + nx * (j + 1) + i)
        cell[:, 13] = cell[:, 12] + 1
        cell[:, 14] = offset + 2 * (nx * (ny + 1) * (k + 1) + nx * (j + 1) + i)
        cell[:, 15] = cell[:, 14] + 1

        offset += 2 * ne_x
        cell[:, 16] = offset + 2 * (ny * (nz + 1) * i + ny * k + j)
        cell[:, 17] = cell[:, 16] + 1
        cell[:, 18] = offset + 2 * (ny * (nz + 1) * (i + 1) + ny * k + j)
        cell[:, 19] = cell[:, 18] + 1
        cell[:, 20] = offset + 2 * (ny * (nz + 1) * i + ny * (k + 1) + j)
        cell[:, 21] = cell[:, 20] + 1
        cell[:, 22] = offset + 2 * (ny * (nz + 1) * (i + 1) + ny * (k + 1) + j)
        cell[:, 23] = cell[:, 22] + 1

        offset += 2 * ne_y
        cell[:, 24] = offset + 2 * (nz * (nx + 1) * j + nz * i + k)
        cell[:, 25] = cell[:, 24] + 1
        cell[:, 26] = offset + 2 * (nz * (nx + 1) * (j + 1) + nz * i + k)
        cell[:, 27] = cell[:, 26] + 1
        cell[:, 28] = offset + 2 * (nz * (nx + 1) * j + nz * (i + 1) + k)
        cell[:, 29] = cell[:, 28] + 1
        cell[:, 30] = offset + 2 * (nz * (nx + 1) * (j + 1) + nz * (i + 1) + k)
        cell[:, 31] = cell[:, 30] + 1
        return cell

    def addFunction(self, func) -> int:
        # Discregrid stores one coefficient array and one cell-map per field.
        coeff = np.ascontiguousarray(func(self.m_node_positions), dtype=np.float64)
        self.m_nodes.append(coeff)
        self.m_cell_map.append(np.arange(self.m_n_cells, dtype=np.int64))
        field_id = self.m_n_fields
        self.m_n_fields += 1
        return field_id

    def determineShapeFunctions(self, field_id: int, x: np.ndarray, compute_gradient: bool = False) -> ShapeFunctionQuery:
        x = np.asarray(x, dtype=np.float64)
        valid = np.logical_and(x >= self.m_domain_min[None, :], x <= self.m_domain_max[None, :]).all(axis=1)
        cell = np.empty((0, 32), dtype=np.int64)
        c0 = np.empty((0, 3), dtype=np.float64)
        N = np.empty((0, 32), dtype=np.float64)
        dN = np.empty((0, 32, 3), dtype=np.float64) if compute_gradient else None
        if not np.any(valid):
            return ShapeFunctionQuery(valid=valid, cell=cell, c0=c0, N=N, dN=dN)

        x_valid = x[valid]
        mi = np.floor((x_valid - self.m_domain_min[None, :]) * self.m_inv_cell_size[None, :]).astype(np.int64)
        np.minimum(mi, self.m_resolution.astype(np.int64)[None, :] - 1, out=mi)
        cell_id = mi[:, 0] + self.m_resolution[0] * (mi[:, 1] + self.m_resolution[1] * mi[:, 2])
        mapped_cell_id = self.m_cell_map[field_id][cell_id]
        active = mapped_cell_id != np.iinfo(np.int64).max
        if not np.any(active):
            valid[:] = False
            return ShapeFunctionQuery(valid=valid, cell=cell, c0=c0, N=N, dN=dN)

        valid_idx = np.flatnonzero(valid)
        valid[:] = False
        valid[valid_idx[active]] = True
        x_valid = x_valid[active]
        mi = mi[active]
        cell = self.m_cells[mapped_cell_id[active]]
        subdomain_min = self.m_domain_min[None, :] + mi * self.m_cell_size[None, :]
        subdomain_max = subdomain_min + self.m_cell_size[None, :]
        denom = subdomain_max - subdomain_min
        c0 = 2.0 / denom
        c1 = (subdomain_max + subdomain_min) / denom
        xi = c0 * x_valid - c1
        N, dN = _shape_function_(xi, compute_gradient=compute_gradient)
        return ShapeFunctionQuery(valid=valid, cell=cell, c0=c0, N=N, dN=dN)

    def interpolate(
        self,
        field_id: int,
        x: np.ndarray,
        query: ShapeFunctionQuery | None = None,
        gradient: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        x = np.asarray(x, dtype=np.float64)
        self._ensure_eval_capacity(x.shape[0])
        values = self.m_eval_value_buffer[: x.shape[0]]
        values.fill(np.inf)
        gradients = self.m_eval_grad_buffer[: x.shape[0]] if gradient else None
        if gradients is not None:
            gradients.fill(0.0)

        if query is None:
            query = self.determineShapeFunctions(field_id, x, compute_gradient=gradient)
        if not np.any(query.valid):
            return values.copy(), gradients.copy() if gradients is not None else None

        coeff = self.m_nodes[field_id][query.cell]
        values_valid = np.einsum("ij,ij->i", coeff, query.N)
        values[query.valid] = values_valid
        if gradient and gradients is not None and query.dN is not None:
            gradients_valid = np.einsum("ij,ijk->ik", coeff, query.dN)
            gradients_valid *= query.c0
            gradients[query.valid] = gradients_valid
            return values.copy(), gradients.copy()
        return values.copy(), None


@dataclass(slots=True)
class BoxVolumeMap:
    box_min: np.ndarray
    box_max: np.ndarray
    support_radius: float
    particle_radius: float
    map_resolution: np.ndarray
    map_thickness: float = 0.0
    spacing: float = field(init=False)
    m_map: CubicLagrangeDiscreteGrid = field(init=False)
    m_signedDistanceFieldId: int = field(init=False)
    m_boundaryVolumeFieldId: int = field(init=False)
    m_boundaryKernelFieldId: int = field(init=False)
    m_integrationOffsets: np.ndarray = field(init=False)
    m_integrationWeights: np.ndarray = field(init=False)
    m_kernelIntegrationWeights: np.ndarray = field(init=False)
    m_fullVolumeValue: float = field(init=False)
    m_fullKernelValue: float = field(init=False)
    _kernel_distance_lut: np.ndarray = field(init=False)
    _kernel_value_lut: np.ndarray = field(init=False)
    _query_dist_buffer: np.ndarray = field(init=False)
    _query_volume_buffer: np.ndarray = field(init=False)
    _query_normal_buffer: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.box_min = np.asarray(self.box_min, dtype=np.float64)
        self.box_max = np.asarray(self.box_max, dtype=np.float64)
        self.support_radius = float(self.support_radius)
        self.particle_radius = float(self.particle_radius)
        self.map_resolution = np.asarray(self.map_resolution, dtype=np.int32)
        self.map_thickness = float(self.map_thickness)
        # SPlisHSPlasH pads volume-map domains by 8h plus the optional map
        # thickness so the cubic field is well defined in the full narrow band.
        padding = 8.0 * self.support_radius + self.map_thickness
        domain_min = self.box_min - padding
        domain_max = self.box_max + padding
        span = domain_max - domain_min
        self.spacing = float(np.max(span / self.map_resolution.astype(np.float64)))
        self.m_map = CubicLagrangeDiscreteGrid(domain_min, domain_max, self.map_resolution)
        self.m_integrationOffsets, self.m_integrationWeights = self._integrationRule()
        integration_norms = np.linalg.norm(self.m_integrationOffsets, axis=1)
        self.m_kernelIntegrationWeights = self.m_integrationWeights * cubic_kernel_value_array(
            integration_norms,
            self.support_radius,
        )
        self.m_fullVolumeValue = 0.8 * float(self.m_integrationWeights.sum())
        self.m_fullKernelValue = 0.8 * float(self.m_kernelIntegrationWeights.sum())
        self._query_dist_buffer = np.empty(0, dtype=np.float64)
        self._query_volume_buffer = np.empty(0, dtype=np.float64)
        self._query_normal_buffer = np.empty((0, 3), dtype=np.float64)
        self._kernel_distance_lut = np.linspace(0.0, self.support_radius, 4097, dtype=np.float64)
        self._kernel_value_lut = cubic_kernel_value_array(self._kernel_distance_lut, self.support_radius)
        # Following Bender et al. 2019, field 0 stores the signed distance
        # and field 1 stores only the boundary volume. Pressure gradients are
        # later computed with the SPH kernel, not by differentiating the map.
        self.m_signedDistanceFieldId = self.m_map.addFunction(self.signedDistance)
        self.m_boundaryVolumeFieldId = self._add_boundary_volume_field()
        self.m_boundaryKernelFieldId = self._add_boundary_kernel_field()

    def _ensure_query_capacity(self, n: int) -> None:
        if self._query_dist_buffer.shape[0] < n:
            self._query_dist_buffer = np.empty(n, dtype=np.float64)
            self._query_volume_buffer = np.empty(n, dtype=np.float64)
            self._query_normal_buffer = np.empty((n, 3), dtype=np.float64)

    def _evaluate_field_with_query(
        self,
        field_id: int,
        query: ShapeFunctionQuery,
        out_values: np.ndarray,
        invalid_value: float,
        out_gradients: np.ndarray | None = None,
    ) -> None:
        out_values.fill(invalid_value)
        if out_gradients is not None:
            out_gradients.fill(0.0)
        if not np.any(query.valid):
            return

        coeff = self.m_map.m_nodes[field_id][query.cell]
        out_values[query.valid] = np.einsum("ij,ij->i", coeff, query.N)
        if out_gradients is not None and query.dN is not None:
            out_gradients[query.valid] = np.einsum("ij,ijk->ik", coeff, query.dN) * query.c0

    def _integrationRule(self) -> tuple[np.ndarray, np.ndarray]:
        # MIG 2019 computes the volume map with Gauss-Legendre quadrature.
        # Using a 16^3 tensor rule gives 4096 samples, matching the paper's
        # "4k sampling points were already sufficient" observation.
        nodes_1d, weights_1d = np.polynomial.legendre.leggauss(16)
        axis = self.support_radius * nodes_1d
        offsets = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
        weights = (
            self.support_radius**3
            * np.multiply.outer(np.multiply.outer(weights_1d, weights_1d), weights_1d).reshape(-1)
        )
        inside = np.sum(offsets * offsets, axis=1) <= self.support_radius * self.support_radius
        return offsets[inside], weights[inside]

    def signedDistance(self, x: np.ndarray) -> np.ndarray:
        center = 0.5 * (self.box_min + self.box_max)
        half_extent = 0.5 * (self.box_max - self.box_min)
        q = np.abs(x - center) - half_extent
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        inside = -np.minimum(np.max(q, axis=1), 0.0)
        return inside - outside - self.map_thickness

    def signedDistanceAndNormal(
        self,
        x: np.ndarray,
        *,
        return_feature_count: bool = False,
    ) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=np.float64)
        center = 0.5 * (self.box_min + self.box_max)
        half_extent = 0.5 * (self.box_max - self.box_min)
        q = np.abs(x - center) - half_extent

        dist = np.empty(x.shape[0], dtype=np.float64)
        normal = np.zeros_like(x)
        feature_count = np.ones(x.shape[0], dtype=np.int32)

        outside_mask = np.any(q > 0.0, axis=1)
        if np.any(outside_mask):
            q_out = q[outside_mask]
            positive = np.maximum(q_out, 0.0)
            dist[outside_mask] = -np.linalg.norm(positive, axis=1) - self.map_thickness
            feature_count[outside_mask] = np.maximum(np.count_nonzero(positive > 0.0, axis=1), 1)
            positive_dir = x[outside_mask] - center
            positive_dir = np.sign(positive_dir)
            normal_out = positive * positive_dir
            normal_len = np.linalg.norm(normal_out, axis=1)
            valid = normal_len > 1.0e-12
            if np.any(valid):
                normal_out[valid] /= normal_len[valid, None]
            normal[outside_mask] = -normal_out

        inside_mask = ~outside_mask
        if np.any(inside_mask):
            distances_to_faces = np.column_stack(
                (
                    x[inside_mask, 0] - self.box_min[0],
                    self.box_max[0] - x[inside_mask, 0],
                    x[inside_mask, 1] - self.box_min[1],
                    self.box_max[1] - x[inside_mask, 1],
                    x[inside_mask, 2] - self.box_min[2],
                    self.box_max[2] - x[inside_mask, 2],
                )
            )
            face_dist = np.min(distances_to_faces, axis=1)
            dist_inside = face_dist - self.map_thickness
            dist[inside_mask] = dist_inside
            normal_inside = np.zeros((distances_to_faces.shape[0], 3), dtype=np.float64)
            tie_tol = 1.0e-12
            nearest = np.abs(distances_to_faces - face_dist[:, None]) <= tie_tol
            feature_count[inside_mask] = np.maximum(np.count_nonzero(nearest, axis=1), 1)
            normal_inside[nearest[:, 0], 0] += 1.0
            normal_inside[nearest[:, 1], 0] -= 1.0
            normal_inside[nearest[:, 2], 1] += 1.0
            normal_inside[nearest[:, 3], 1] -= 1.0
            normal_inside[nearest[:, 4], 2] += 1.0
            normal_inside[nearest[:, 5], 2] -= 1.0
            normal_len = np.linalg.norm(normal_inside, axis=1)
            valid = normal_len > 1.0e-12
            normal_inside[valid] /= normal_len[valid, None]
            normal[inside_mask] = normal_inside

        if return_feature_count:
            return dist, normal, feature_count
        return dist, normal

    def queryBoundaryVolume(self, x: np.ndarray, query: ShapeFunctionQuery | None = None) -> np.ndarray:
        volume = self.queryBoundaryVolumeOnly(x, query=query)
        return volume.copy()

    def queryBoundaryVolumeOnly(
        self,
        x: np.ndarray,
        query: ShapeFunctionQuery | None = None,
    ) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if query is None:
            query = self.m_map.determineShapeFunctions(
                self.m_boundaryVolumeFieldId,
                x,
                compute_gradient=False,
            )
        self._ensure_query_capacity(x.shape[0])
        volume = self._query_volume_buffer[: x.shape[0]]
        self._evaluate_field_with_query(
            self.m_boundaryVolumeFieldId,
            query,
            out_values=volume,
            invalid_value=0.0,
        )
        return volume

    def queryBoundaryKernelWeightOnly(
        self,
        x: np.ndarray,
        query: ShapeFunctionQuery | None = None,
    ) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if query is None:
            query = self.m_map.determineShapeFunctions(
                self.m_boundaryKernelFieldId,
                x,
                compute_gradient=False,
            )
        self._ensure_query_capacity(x.shape[0])
        kernel_weight = self._query_dist_buffer[: x.shape[0]]
        self._evaluate_field_with_query(
            self.m_boundaryKernelFieldId,
            query,
            out_values=kernel_weight,
            invalid_value=0.0,
        )
        return kernel_weight

    def kernelDistanceFromWeight(self, kernel_value: np.ndarray) -> np.ndarray:
        kernel_value = np.asarray(kernel_value, dtype=np.float64)
        clipped = np.clip(kernel_value, 0.0, self._kernel_value_lut[0])
        return np.interp(
            clipped,
            self._kernel_value_lut[::-1],
            self._kernel_distance_lut[::-1],
        )

    def queryBoundaryState(
        self,
        x: np.ndarray,
        query: ShapeFunctionQuery | None = None,
        *,
        need_volume: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        x = np.asarray(x, dtype=np.float64)
        if query is None:
            query = self.m_map.determineShapeFunctions(
                self.m_signedDistanceFieldId,
                x,
                compute_gradient=True,
            )

        self._ensure_query_capacity(x.shape[0])
        dist = self._query_dist_buffer[: x.shape[0]]
        normals = self._query_normal_buffer[: x.shape[0]]
        self._evaluate_field_with_query(
            self.m_signedDistanceFieldId,
            query,
            out_values=dist,
            invalid_value=np.inf,
            out_gradients=normals,
        )
        lengths = np.linalg.norm(normals, axis=1)
        valid = np.isfinite(lengths) & (lengths > 1.0e-12)
        normals[~valid] = 0.0
        normals[valid] /= lengths[valid, None]

        volume = None
        if need_volume:
            volume = self._query_volume_buffer[: x.shape[0]]
            self._evaluate_field_with_query(
                self.m_boundaryVolumeFieldId,
                query,
                out_values=volume,
                invalid_value=0.0,
            )
        return dist, normals, volume

    def querySignedDistanceAndNormal(
        self,
        x: np.ndarray,
        query: ShapeFunctionQuery | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        dist, normals, _ = self.queryBoundaryState(x, query=query, need_volume=False)
        return dist.copy(), normals.copy()

    def _boundary_volume_masks(self, dist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # For an exact signed-distance field, these regions are trivial:
        # dist <= -h  => the full support ball lies in the boundary region
        # dist >= 2h  => the full support ball lies in the fluid region
        full = dist <= -self.support_radius
        transition = (~full) & (dist < 2.0 * self.support_radius)
        return full, transition

    def _add_boundary_volume_field(self) -> int:
        x = self.m_map.m_node_positions
        dist = self.m_map.m_nodes[self.m_signedDistanceFieldId]
        Vb = np.zeros(x.shape[0], dtype=np.float64)
        full, transition = self._boundary_volume_masks(dist)
        Vb[full] = self.m_fullVolumeValue
        active_idx = np.flatnonzero(transition)
        chunk_size = 512
        for start in range(0, active_idx.size, chunk_size):
            idx = active_idx[start : start + chunk_size]
            sample_points = x[idx, None, :] + self.m_integrationOffsets[None, :, :]
            phi = self.signedDistance(sample_points.reshape(-1, 3)).reshape(sample_points.shape[:2])
            # MIG 2019 / SPlisHSPlasH compute the volume map as
            # 0.8 * integral gamma*(Phi(x + xi)) dxi over the support ball.
            Vb[idx] = 0.8 * (_cubic_extension_function(phi, self.support_radius) @ self.m_integrationWeights)
        self.m_map.m_nodes.append(Vb)
        self.m_map.m_cell_map.append(np.arange(self.m_map.m_n_cells, dtype=np.int64))
        field_id = self.m_map.m_n_fields
        self.m_map.m_n_fields += 1
        return field_id

    def _add_boundary_kernel_field(self) -> int:
        x = self.m_map.m_node_positions
        dist = self.m_map.m_nodes[self.m_signedDistanceFieldId]
        kernel_weight = np.zeros(x.shape[0], dtype=np.float64)
        full, transition = self._boundary_volume_masks(dist)
        kernel_weight[full] = self.m_fullKernelValue
        active_idx = np.flatnonzero(transition)
        chunk_size = 512
        for start in range(0, active_idx.size, chunk_size):
            idx = active_idx[start : start + chunk_size]
            sample_points = x[idx, None, :] + self.m_integrationOffsets[None, :, :]
            phi = self.signedDistance(sample_points.reshape(-1, 3)).reshape(sample_points.shape[:2])
            kernel_weight[idx] = 0.8 * (
                _cubic_extension_function(phi, self.support_radius) @ self.m_kernelIntegrationWeights
            )
        self.m_map.m_nodes.append(kernel_weight)
        self.m_map.m_cell_map.append(np.arange(self.m_map.m_n_cells, dtype=np.int64))
        field_id = self.m_map.m_n_fields
        self.m_map.m_n_fields += 1
        return field_id
