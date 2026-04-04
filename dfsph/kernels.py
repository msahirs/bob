from __future__ import annotations

import math

import numpy as np


def cubic_kernel_value(distance: float, h: float) -> float:
    q = distance / h
    k = 8.0 / (math.pi * h**3)
    if q < 0.0:
        return 0.0
    if q <= 0.5:
        q2 = q * q
        q3 = q2 * q
        return k * (6.0 * q3 - 6.0 * q2 + 1.0)
    if q <= 1.0:
        return k * (2.0 * (1.0 - q) ** 3)
    return 0.0


def cubic_kernel_gradient(r: np.ndarray, h: float) -> np.ndarray:
    norm = float(np.linalg.norm(r))
    if norm <= 1.0e-12:
        return np.zeros(3, dtype=np.float64)
    q = norm / h
    if q > 1.0:
        return np.zeros(3, dtype=np.float64)
    grad_q = r / (norm * h)
    l = 48.0 / (math.pi * h**3)
    if q <= 0.5:
        return l * q * (3.0 * q - 2.0) * grad_q
    factor = 1.0 - q
    return -l * factor * factor * grad_q


def cubic_kernel_value_array(distances: np.ndarray, h: float) -> np.ndarray:
    distances = np.asarray(distances, dtype=np.float64)
    q = distances / h
    k = 8.0 / (math.pi * h**3)
    values = np.zeros_like(q)
    mask0 = (q >= 0.0) & (q <= 0.5)
    if np.any(mask0):
        q0 = q[mask0]
        q2 = q0 * q0
        q3 = q2 * q0
        values[mask0] = k * (6.0 * q3 - 6.0 * q2 + 1.0)
    mask1 = (q > 0.5) & (q <= 1.0)
    if np.any(mask1):
        q1 = q[mask1]
        values[mask1] = k * (2.0 * (1.0 - q1) ** 3)
    return values


def cubic_kernel_gradient_array(r: np.ndarray, h: float) -> np.ndarray:
    r = np.asarray(r, dtype=np.float64)
    if r.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    norms = np.linalg.norm(r, axis=1)
    grads = np.zeros_like(r)
    valid = norms > 1.0e-12
    if not np.any(valid):
        return grads
    q = np.zeros_like(norms)
    q[valid] = norms[valid] / h
    support = valid & (q <= 1.0)
    if not np.any(support):
        return grads
    grad_q = np.zeros_like(r)
    grad_q[support] = r[support] / (norms[support, None] * h)
    l = 48.0 / (math.pi * h**3)
    mask0 = support & (q <= 0.5)
    if np.any(mask0):
        grads[mask0] = (l * q[mask0] * (3.0 * q[mask0] - 2.0))[:, None] * grad_q[mask0]
    mask1 = support & (q > 0.5)
    if np.any(mask1):
        factor = 1.0 - q[mask1]
        grads[mask1] = (-l * factor * factor)[:, None] * grad_q[mask1]
    return grads


def cubic_kernel_gradient_and_value_array(
    r: np.ndarray,
    h: float,
    norms: np.ndarray | None = None,
    out_gradients: np.ndarray | None = None,
    out_values: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    r = np.asarray(r, dtype=np.float64)
    if r.size == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.float64)
    if norms is None:
        norms = np.linalg.norm(r, axis=1)
    else:
        norms = np.asarray(norms, dtype=np.float64)

    if out_gradients is None:
        grads = np.zeros_like(r)
    else:
        grads = out_gradients
        grads.fill(0.0)

    if out_values is None:
        values = np.zeros_like(norms)
    else:
        values = out_values
        values.fill(0.0)

    valid = norms > 1.0e-12
    if not np.any(valid):
        return grads, values

    q = np.zeros_like(norms)
    q[valid] = norms[valid] / h
    support = valid & (q <= 1.0)
    if not np.any(support):
        return grads, values

    k = 8.0 / (math.pi * h**3)
    l = 48.0 / (math.pi * h**3)
    grad_q = np.zeros_like(r)
    grad_q[support] = r[support] / (norms[support, None] * h)

    mask0 = support & (q <= 0.5)
    if np.any(mask0):
        q0 = q[mask0]
        q2 = q0 * q0
        q3 = q2 * q0
        values[mask0] = k * (6.0 * q3 - 6.0 * q2 + 1.0)
        grads[mask0] = (l * q0 * (3.0 * q0 - 2.0))[:, None] * grad_q[mask0]

    mask1 = support & (q > 0.5)
    if np.any(mask1):
        q1 = q[mask1]
        factor = 1.0 - q1
        values[mask1] = k * (2.0 * factor**3)
        grads[mask1] = (-l * factor * factor)[:, None] * grad_q[mask1]

    return grads, values
