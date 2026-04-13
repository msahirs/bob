from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from ..geometry.mesh_sampling import make_box_mesh, poisson_disk_sample_mesh, regular_triangle_sample_mesh
from ..runtime.config import DamBreakConfig


_BOUNDARY_CACHE: dict[str, np.ndarray] = {}


def make_boundary_shell(config: DamBreakConfig) -> np.ndarray:
    domain_min = np.asarray(config.domain_min, dtype=np.float64)
    domain_max = np.asarray(config.domain_max, dtype=np.float64)
    spacing = config.boundary_spacing
    cache_key = boundary_cache_key(config, domain_min, domain_max, spacing)
    if cache_key in _BOUNDARY_CACHE:
        return _BOUNDARY_CACHE[cache_key].copy()
    cache_file = boundary_cache_file(config, cache_key)
    if cache_file is not None and cache_file.exists():
        pts = np.load(cache_file)["positions"]
        _BOUNDARY_CACHE[cache_key] = pts
        return pts.copy()
    vertices, faces = make_box_mesh(domain_min, domain_max)
    if config.boundary_sampling_mode == 0:
        pts = poisson_disk_sample_mesh(
            vertices,
            faces,
            min_radius=spacing,
            num_trials=config.boundary_poisson_trials,
            distance_norm=config.boundary_poisson_distance_norm,
            seed=config.boundary_sampling_seed,
        )
    else:
        pts = regular_triangle_sample_mesh(vertices, faces, spacing)
    _BOUNDARY_CACHE[cache_key] = pts
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_file, positions=pts)
    return pts.copy()


def boundary_cache_key(
    config: DamBreakConfig,
    domain_min: np.ndarray,
    domain_max: np.ndarray,
    spacing: float,
) -> str:
    payload = (
        "unitbox_obj_v1",
        tuple(np.round(domain_min, 12)),
        tuple(np.round(domain_max, 12)),
        int(config.boundary_sampling_mode),
        float(round(spacing, 12)),
        int(config.boundary_poisson_trials),
        int(config.boundary_poisson_distance_norm),
        int(config.boundary_sampling_seed),
    )
    return hashlib.sha1(repr(payload).encode("ascii")).hexdigest()


def boundary_cache_file(config: DamBreakConfig, cache_key: str) -> Path | None:
    cache_dir = config.boundary_cache_path
    if cache_dir is None:
        return None
    return cache_dir / f"{cache_key}.npz"
