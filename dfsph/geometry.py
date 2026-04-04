from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

from .runtime import DamBreakConfig


_BOUNDARY_CACHE: dict[str, np.ndarray] = {}


def make_grid_points(min_corner: np.ndarray, max_corner: np.ndarray, spacing: float) -> np.ndarray:
    axes = [
        np.arange(min_corner[k], max_corner[k] + 0.25 * spacing, spacing, dtype=np.float64)
        for k in range(3)
    ]
    xx, yy, zz = np.meshgrid(*axes, indexing="ij")
    return np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))


def make_fluid_block(config: DamBreakConfig) -> np.ndarray:
    particle_radius = config.particle_radius
    diam = config.particle_diameter
    mode = config.fluid_block_mode
    eps = 1.0e-9
    xshift = diam
    yshift = diam
    if mode == 1:
        yshift = np.sqrt(3.0) * particle_radius + eps
    elif mode == 2:
        xshift = np.sqrt(6.0) * diam / 3.0 + eps
        yshift = np.sqrt(3.0) * particle_radius + eps

    min_x = np.asarray(config.fluid_min, dtype=np.float64)
    max_x = np.asarray(config.fluid_max, dtype=np.float64)
    diff = max_x - min_x
    if mode == 1:
        diff[0] -= diam
        diff[2] -= diam
    elif mode == 2:
        diff[0] -= xshift
        diff[2] -= diam

    steps_x = int(round(diff[0] / xshift)) - 1
    steps_y = int(round(diff[1] / yshift)) - 1
    steps_z = int(round(diff[2] / diam)) - 1
    if steps_x <= 1 or steps_y <= 1 or steps_z <= 1:
        return np.empty((0, 3), dtype=np.float64)

    start = min_x + diam * np.ones(3, dtype=np.float64)
    pts: list[np.ndarray] = []
    for j in range(steps_x):
        for k in range(steps_y):
            for l in range(steps_z):
                curr = np.array([j * xshift, k * yshift, l * diam], dtype=np.float64) + start
                if mode == 1:
                    if k % 2 == 0:
                        curr += np.array([0.0, 0.0, particle_radius], dtype=np.float64)
                    else:
                        curr += np.array([particle_radius, 0.0, 0.0], dtype=np.float64)
                elif mode == 2:
                    curr += np.array([0.0, 0.0, particle_radius], dtype=np.float64)
                    shift_vec = np.zeros(3, dtype=np.float64)
                    if j % 2:
                        shift_vec[2] += diam / (2.0 * (-1.0 if k % 2 else 1.0))
                    if k % 2 == 0:
                        shift_vec[0] += xshift / 2.0
                    curr += shift_vec
                pts.append(curr)
    return np.asarray(pts, dtype=np.float64)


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
    elif config.boundary_sampling_mode == 1:
        pts = regular_triangle_sample_mesh(vertices, faces, spacing)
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


def make_box_mesh(min_corner: np.ndarray, max_corner: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, z0 = min_corner
    x1, y1, z1 = max_corner
    vertices = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2], [0, 2, 3],
            [4, 6, 5], [4, 7, 6],
            [0, 4, 5], [0, 5, 1],
            [1, 5, 6], [1, 6, 2],
            [2, 6, 7], [2, 7, 3],
            [3, 7, 4], [3, 4, 0],
        ],
        dtype=np.int64,
    )
    return vertices, faces


def regular_triangle_sample_mesh(vertices: np.ndarray, faces: np.ndarray, max_distance: float) -> np.ndarray:
    samples: list[np.ndarray] = []
    samples.extend(vertices)
    edges = unique_edges(faces)
    append_edge_samples(max_distance, vertices, edges, samples, skip_vertices=True)
    append_face_samples(max_distance, vertices, faces, samples, skip_edges=True)
    pts = np.asarray(samples, dtype=np.float64)
    rounded = np.round(pts / (0.25 * max_distance + 1.0e-12)).astype(np.int64)
    _, unique_idx = np.unique(rounded, axis=0, return_index=True)
    unique_idx.sort()
    return pts[unique_idx]


def poisson_disk_sample_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    min_radius: float,
    num_trials: int,
    distance_norm: int,
    seed: int,
) -> np.ndarray:
    areas = triangle_areas(vertices, faces)
    total_area = float(np.sum(areas))
    if total_area <= 1.0e-12:
        return vertices.copy()
    circle_area = math.pi * min_radius * min_radius
    num_initial_points = max(int(40.0 * (total_area / circle_area)), 1)
    rng = np.random.default_rng(seed)
    face_normals = compute_face_normals(vertices, faces)
    candidate_face_ids = rng.choice(faces.shape[0], size=num_initial_points, p=areas / total_area)
    candidates = np.empty((num_initial_points, 3), dtype=np.float64)
    for i, face_id in enumerate(candidate_face_ids):
        sqrt_r1 = math.sqrt(float(rng.random()))
        bc1 = 1.0 - sqrt_r1
        bc2 = float(rng.random()) * sqrt_r1
        bc3 = 1.0 - bc1 - bc2
        tri = faces[face_id]
        candidates[i] = (
            bc1 * vertices[tri[0]] +
            bc2 * vertices[tri[1]] +
            bc3 * vertices[tri[2]]
        )

    cell_size = min_radius / math.sqrt(3.0)
    mins = np.min(vertices, axis=0)
    factor = 1.0 / cell_size
    cells = np.floor((candidates - mins[None, :]) * factor).astype(np.int64) + 1
    order = np.lexsort((cells[:, 2], cells[:, 1], cells[:, 0]))
    candidates = candidates[order]
    candidate_face_ids = candidate_face_ids[order]
    cells = cells[order]

    start_indices: dict[tuple[int, int, int], int] = {}
    selected_indices: dict[tuple[int, int, int], list[int]] = {}
    phase_groups: list[list[tuple[int, int, int]]] = [[] for _ in range(27)]
    for idx, cell in enumerate(cells):
        key = (int(cell[0]), int(cell[1]), int(cell[2]))
        if key not in start_indices:
            start_indices[key] = idx
            selected_indices[key] = []
            phase_groups[(key[0] % 3) + 3 * (key[1] % 3) + 9 * (key[2] % 3)].append(key)

    accepted: list[int] = []
    for trial in range(num_trials):
        for group in phase_groups:
            for cell in group:
                start_idx = start_indices[cell]
                test_idx = start_idx + trial
                if test_idx >= candidates.shape[0]:
                    continue
                if tuple(int(v) for v in cells[test_idx]) != cell:
                    continue
                if not has_poisson_conflict(
                    cells_map=selected_indices,
                    cell=cell,
                    test_idx=test_idx,
                    candidates=candidates,
                    candidate_face_ids=candidate_face_ids,
                    face_normals=face_normals,
                    min_radius=min_radius,
                    distance_norm=distance_norm,
                ):
                    selected_indices[cell].append(test_idx)
                    accepted.append(test_idx)
    if not accepted:
        return regular_triangle_sample_mesh(vertices, faces, 1.5 * min_radius)
    return candidates[np.asarray(accepted, dtype=np.int64)]


def triangle_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    a = vertices[faces[:, 0]]
    b = vertices[faces[:, 1]]
    c = vertices[faces[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def compute_face_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    a = vertices[faces[:, 0]]
    b = vertices[faces[:, 1]]
    c = vertices[faces[:, 2]]
    normals = np.cross(b - a, c - a)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms = np.maximum(norms, 1.0e-12)
    return normals / norms


def has_poisson_conflict(
    cells_map: dict[tuple[int, int, int], list[int]],
    cell: tuple[int, int, int],
    test_idx: int,
    candidates: np.ndarray,
    candidate_face_ids: np.ndarray,
    face_normals: np.ndarray,
    min_radius: float,
    distance_norm: int,
) -> bool:
    for level in range(3):
        for dx in range(-level, level + 1):
            for dy in range(-level, level + 1):
                for dz in range(-level, level + 1):
                    if max(abs(dx), abs(dy), abs(dz)) != level:
                        continue
                    neighbor_cell = (cell[0] + dx, cell[1] + dy, cell[2] + dz)
                    entries = cells_map.get(neighbor_cell)
                    if entries is None:
                        continue
                    for other_idx in entries:
                        dist = poisson_distance(
                            candidates[test_idx],
                            candidates[other_idx],
                            int(candidate_face_ids[test_idx]),
                            int(candidate_face_ids[other_idx]),
                            face_normals,
                            distance_norm,
                        )
                        if dist < min_radius:
                            return True
    return False


def poisson_distance(
    a: np.ndarray,
    b: np.ndarray,
    face_a: int,
    face_b: int,
    face_normals: np.ndarray,
    distance_norm: int,
) -> float:
    diff = a - b
    dist = float(np.linalg.norm(diff))
    if dist <= 1.0e-12:
        return 0.0
    if distance_norm == 0 or face_a == face_b:
        return dist
    if distance_norm == 1:
        direction = (b - a) / dist
        c1 = float(np.clip(np.dot(face_normals[face_a], direction), -1.0, 1.0))
        c2 = float(np.clip(np.dot(face_normals[face_b], direction), -1.0, 1.0))
        if abs(c1 - c2) > 1.0e-5:
            return dist * ((math.asin(c1) - math.asin(c2)) / (c1 - c2))
        denom = math.sqrt(max(1.0 - c1 * c1, 1.0e-12))
        return dist / denom
    return 0.0


def unique_edges(faces: np.ndarray) -> np.ndarray:
    edges: list[tuple[int, int]] = []
    for face in faces:
        for c in range(3):
            a = int(face[c])
            b = int(face[(c + 1) % 3])
            if a > b:
                a, b = b, a
            edges.append((a, b))
    return np.asarray(sorted(set(edges)), dtype=np.int64)


def append_edge_samples(
    max_distance: float,
    vertices: np.ndarray,
    edges: np.ndarray,
    samples: list[np.ndarray],
    skip_vertices: bool,
) -> None:
    i_skip = int(skip_vertices)
    for edge in edges:
        v0 = vertices[edge[0]]
        direction = vertices[edge[1]] - v0
        length = float(np.linalg.norm(direction))
        num_samples = int(np.ceil(length / max_distance)) + 1
        if num_samples == 1:
            samples.append(v0.copy())
            continue
        for i in range(i_skip, num_samples - i_skip):
            samples.append(v0 + (i / (num_samples - 1)) * direction)


def append_face_samples(
    max_distance: float,
    vertices: np.ndarray,
    faces: np.ndarray,
    samples: list[np.ndarray],
    skip_edges: bool,
) -> None:
    i_skip = int(skip_edges)
    for face in faces:
        v0 = np.zeros(3, dtype=np.float64)
        base = np.zeros(3, dtype=np.float64)
        to_top = np.zeros(3, dtype=np.float64)
        max_len_sq = -1.0
        for c in range(3):
            candidate = vertices[face[(c + 1) % 3]] - vertices[face[c]]
            length_sq = float(np.dot(candidate, candidate))
            if length_sq > max_len_sq:
                max_len_sq = length_sq
                v0 = vertices[face[c]]
                base = candidate
                to_top = vertices[face[(c + 2) % 3]] - vertices[face[c]]
        base_len = float(np.sqrt(max_len_sq))
        if base_len <= 1.0e-12:
            continue
        base_normalized = base / base_len
        height = float(np.linalg.norm(to_top - np.dot(to_top, base_normalized) * base_normalized))
        num_lines = int(np.ceil(height / max_distance)) + 1
        for line in range(i_skip, num_lines - i_skip):
            alpha = 0.0 if num_lines <= 1 else line / (num_lines - 1)
            line_start = v0 + alpha * to_top
            line_length = (1.0 - alpha) * base_len
            num_samples = int(np.ceil(line_length / max_distance)) + 1
            for i in range(i_skip, num_samples - i_skip):
                samples.append(line_start + (i * line_length / (num_samples - 1)) * base_normalized)
