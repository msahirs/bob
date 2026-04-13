from __future__ import annotations

import math

import numpy as np


def make_box_mesh(min_corner: np.ndarray, max_corner: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Mirror SPlisHSPlasH's data/models/UnitBox.obj topology exactly and
    # scale/translate it into the requested domain.
    unit_vertices = np.array(
        [
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [-0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
        ],
        dtype=np.float64,
    )
    unit_faces = np.array(
        [
            [0, 1, 2],
            [2, 1, 3],
            [2, 3, 4],
            [4, 3, 5],
            [4, 5, 6],
            [6, 5, 7],
            [6, 7, 0],
            [0, 7, 1],
            [1, 7, 3],
            [3, 7, 5],
            [6, 0, 4],
            [4, 0, 2],
        ],
        dtype=np.int64,
    )
    span = np.asarray(max_corner, dtype=np.float64) - np.asarray(min_corner, dtype=np.float64)
    center = 0.5 * (np.asarray(min_corner, dtype=np.float64) + np.asarray(max_corner, dtype=np.float64))
    vertices = center[None, :] + unit_vertices * span[None, :]
    return vertices, unit_faces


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
    candidate_face_ids = np.empty(num_initial_points, dtype=np.int64)
    max_area = float(np.max(areas))
    for i in range(num_initial_points):
        candidate_face_ids[i] = stochastic_accept_area_index(areas, max_area, rng)
    candidates = np.empty((num_initial_points, 3), dtype=np.float64)
    for i, face_id in enumerate(candidate_face_ids):
        sqrt_r1 = math.sqrt(float(rng.random()))
        bc1 = 1.0 - sqrt_r1
        bc2 = float(rng.random()) * sqrt_r1
        bc3 = 1.0 - bc1 - bc2
        tri = faces[face_id]
        candidates[i] = bc1 * vertices[tri[0]] + bc2 * vertices[tri[1]] + bc3 * vertices[tri[2]]

    cell_size = min_radius / math.sqrt(3.0)
    mins = np.min(vertices, axis=0)
    factor = 1.0 / cell_size
    cells = splash_floor((candidates - mins[None, :]) * factor).astype(np.int64) + 1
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


def stochastic_accept_area_index(areas: np.ndarray, max_area: float, rng: np.random.Generator) -> int:
    while True:
        index = int(rng.integers(0, areas.shape[0]))
        if float(rng.random()) < float(areas[index] / max_area):
            return index


def splash_floor(values: np.ndarray) -> np.ndarray:
    return (values + 32768.0).astype(np.int64) - 32768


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
