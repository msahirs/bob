from __future__ import annotations

import jax
import jax.numpy as jnp


def _kernel_constants(h: jax.Array) -> tuple[jax.Array, jax.Array]:
    return 8.0 / (jnp.pi * h**3), 48.0 / (jnp.pi * h**3)


@jax.jit
def cubic_kernel_value(distance: jax.Array, h: float | jax.Array) -> jax.Array:
    distance = jnp.asarray(distance)
    h = jnp.asarray(h, dtype=distance.dtype)
    q = distance / h
    k, _ = _kernel_constants(h)
    inner = k * (6.0 * q**3 - 6.0 * q**2 + 1.0)
    outer = k * (2.0 * (1.0 - q) ** 3)
    return jnp.where((q >= 0.0) & (q <= 0.5), inner, jnp.where((q > 0.5) & (q <= 1.0), outer, 0.0))


@jax.jit
def cubic_kernel_gradient_and_value(r: jax.Array, h: float | jax.Array) -> tuple[jax.Array, jax.Array]:
    r = jnp.asarray(r)
    h = jnp.asarray(h, dtype=r.dtype)
    norm2 = jnp.sum(r * r, axis=-1)
    norm = jnp.sqrt(norm2)
    q = norm / h
    k, l = _kernel_constants(h)
    support = (norm2 > 1.0e-24) & (q <= 1.0)
    inner = q <= 0.5
    one_minus_q = 1.0 - q

    values = jnp.where(
        inner,
        k * (6.0 * q**3 - 6.0 * q**2 + 1.0),
        jnp.where(q <= 1.0, k * (2.0 * one_minus_q**3), 0.0),
    )

    # Select a single scalar gradient weight, then apply it to grad_q once, rather than
    # forming both branch gradient vectors and selecting -- identical result (same float
    # order as the original weight * grad_q), far less vector traffic. This is the dominant
    # cost of the neighbour precompute.
    safe_norm = jnp.maximum(norm, 1.0e-12)
    grad_q = r / (safe_norm[..., None] * h)
    grad_weight = jnp.where(inner, l * q * (3.0 * q - 2.0), -l * one_minus_q * one_minus_q)
    grad_weight = jnp.where(support, grad_weight, 0.0)
    gradients = grad_weight[..., None] * grad_q
    return gradients, values


@jax.jit
def cubic_kernel_gradient(r: jax.Array, h: float | jax.Array) -> jax.Array:
    r = jnp.asarray(r)
    h = jnp.asarray(h, dtype=r.dtype)
    norm2 = jnp.sum(r * r, axis=-1)
    norm = jnp.sqrt(norm2)
    q = norm / h
    _, l = _kernel_constants(h)
    safe_norm = jnp.maximum(norm, 1.0e-12)
    grad_q = r / (safe_norm[..., None] * h)
    support = (norm2 > 1.0e-24) & (q <= 1.0)
    grad_inner = (l * q * (3.0 * q - 2.0))[..., None] * grad_q
    factor = 1.0 - q
    grad_outer = (-l * factor * factor)[..., None] * grad_q
    gradients = jnp.where((support & (q <= 0.5))[..., None], grad_inner, 0.0)
    gradients = jnp.where((support & (q > 0.5))[..., None], grad_outer, gradients)
    return gradients
