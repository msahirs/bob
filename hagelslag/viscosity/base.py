from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class ViscosityModel(ABC):
    @abstractmethod
    def apply(self, solver: object) -> np.ndarray:
        raise NotImplementedError
