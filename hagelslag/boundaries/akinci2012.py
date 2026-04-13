from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ..runtime.config import DamBreakConfig
from ..solvers.kernels import cubic_kernel_value, cubic_kernel_value_array
from .base import BoundaryModel
from .rigid_body import RigidBodyState
from .shell import make_boundary_shell


class BoundaryModelAkinci2012(BoundaryModel):
    def __init__(self, config: DamBreakConfig) -> None:
        rigid_body = RigidBodyState.identity_box(
            np.asarray(config.domain_min, dtype=np.float64),
            np.asarray(config.domain_max, dtype=np.float64),
        )
        super().__init__(rigid_body)
        self.config = config
        self._sample_positions = make_boundary_shell(config)
        self._sample_volumes = self._compute_sample_volumes()

    @property
    def uses_explicit_neighbors(self) -> bool:
        return True

    @property
    def sample_positions(self) -> np.ndarray:
        return self._sample_positions

    @property
    def sample_volumes(self) -> np.ndarray:
        return self._sample_volumes

    def _compute_sample_volumes(self) -> np.ndarray:
        h = self.config.support_radius
        tree = cKDTree(self._sample_positions)
        # C++ BoundaryModel_Akinci2012::computeBoundaryVolume:
        #   delta = sim->W_zero()  // self-contribution W(0) is included
        #   for j in neighbors: delta += W(xi - xj)
        #   volume = 1.0 / delta
        w_self = cubic_kernel_value(0.0, h)
        pairs = tree.query_pairs(h, output_type="ndarray")
        if pairs.size == 0:
            return np.full(self._sample_positions.shape[0], 1.0 / max(w_self, 1.0e-12), dtype=np.float64)
        pi, pj = pairs[:, 0], pairs[:, 1]
        dists = np.linalg.norm(self._sample_positions[pi] - self._sample_positions[pj], axis=1)
        w_vals = cubic_kernel_value_array(dists, h)
        rho_sum = np.zeros(self._sample_positions.shape[0], dtype=np.float64)
        np.add.at(rho_sum, pi, w_vals)
        np.add.at(rho_sum, pj, w_vals)
        return 1.0 / np.maximum(w_self + rho_sum, 1.0e-12)

    def update_for_fluid(self, positions: np.ndarray, velocities: np.ndarray) -> None:
        del positions, velocities
