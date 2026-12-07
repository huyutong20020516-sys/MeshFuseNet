from collections import deque
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import trimesh


@dataclass(frozen=True)
class Mesh:
    x_in: np.ndarray
    faces: np.ndarray
    center: np.ndarray
    radius: float


def read_triangular_mesh(path: Path):
    if path.suffix.lower() not in {".obj", ".ply"}:
        raise ValueError("Input mesh must be an OBJ or PLY file")
    mesh = trimesh.load_mesh(path, process=False)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if not len(faces) or not np.isfinite(vertices).all():
        raise ValueError("Input must contain triangles and finite vertex coordinates")
    return vertices, faces


def unit_sphere(vertices):
    center = vertices.mean(axis=0)
    centered = vertices - center
    radius = float(np.linalg.norm(centered, axis=1).max())
    if radius <= 0:
        raise ValueError("Input mesh must have a positive radius")
    return centered / radius, center, radius


def sample_seed(master_seed, sample_id, noise_type, stream):
    identifier = repr((master_seed, sample_id, noise_type, stream)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(identifier).digest()[:8], "big") % 2**63


def load_mesh(path: Path) -> Mesh:
    if path.is_dir():
        candidates = sorted(path.glob("*_noise.obj"))
        if len(candidates) != 1:
            raise ValueError(f"Expected one *_noise.obj in {path}, found {len(candidates)}")
        path = candidates[0]
    vertices, faces = read_triangular_mesh(path)

    _, first, inverse = np.unique(vertices, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    vertices = vertices[first[order]]
    faces = np.argsort(order)[inverse][faces]
    a, b, c = vertices[faces].transpose(1, 0, 2)
    faces = faces[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 0]
    if not len(faces):
        raise ValueError("Input has no nondegenerate triangles")
    used, indices = np.unique(faces, return_inverse=True)
    x_in, center, radius = unit_sphere(vertices[used])
    return Mesh(x_in.astype(np.float32), indices.reshape(-1, 3), center, radius)


def triangle_topology(faces):
    directed = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    edges, inverse, counts = np.unique(
        np.sort(directed, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    if np.any(counts > 2):
        raise ValueError("Input has a nonmanifold edge shared by more than two triangles")
    order = np.argsort(inverse, kind="stable")
    start = np.cumsum(counts) - counts
    pairs = order[start[counts == 2, None] + np.arange(2)]
    signs = np.where(directed[:, 0] < directed[:, 1], 1, -1)
    return edges, edges[counts == 2], pairs // 3, signs[pairs]


def area_weighted_vertex_normals(face_cross, faces, vertex_count):
    normals = np.zeros((vertex_count, 3), dtype=face_cross.dtype)
    np.add.at(normals, faces.ravel(), np.repeat(face_cross, 3, axis=0))
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)


def geometric_features(mesh):
    x_in = mesh.x_in.astype(np.float64)
    faces = mesh.faces
    a, b, c = x_in[faces].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    double_area = np.linalg.norm(cross, axis=1)
    n_in = cross / np.maximum(double_area[:, None], 1e-15)
    area = np.zeros(len(x_in))
    np.add.at(area, faces.ravel(), np.repeat(double_area / 6, 3))
    vertex_normals = area_weighted_vertex_normals(cross, faces, len(x_in))

    lap = np.zeros_like(x_in)
    for corner in range(3):
        i, j, k = np.roll(faces, -corner, axis=1).T
        cot = np.einsum("ij,ij->i", x_in[j] - x_in[i], x_in[k] - x_in[i])
        cot /= np.maximum(double_area, 1e-15)
        delta = cot[:, None] * (x_in[j] - x_in[k])
        np.add.at(lap, j, delta)
        np.add.at(lap, k, -delta)
    H = np.einsum("ij,ij->i", lap, vertex_normals) / np.maximum(4 * area, 1e-15)
    H_0 = np.column_stack((x_in, vertex_normals, np.tanh(H)))
    return H_0.astype(np.float32), H, n_in.astype(np.float32)


def _incident_rows(keys, values, size):
    order = np.argsort(keys, kind="stable")
    return np.split(values[order], np.bincount(keys, minlength=size).cumsum()[:-1])


def local_subgraphs(faces, edges, vertex_count, patch_size):
    adjacent = _incident_rows(edges.T.ravel(), edges[:, ::-1].T.ravel(), vertex_count)
    incident = _incident_rows(faces.ravel(), np.repeat(np.arange(len(faces)), 3), vertex_count)
    visited = np.zeros(vertex_count, dtype=bool)
    frontier = deque()
    core_vertices = []
    for seed in range(vertex_count):
        if visited[seed]:
            continue
        frontier.append(seed)
        visited[seed] = True
        while frontier:
            vertex = frontier.popleft()
            core_vertices.append(vertex)
            for neighbor in adjacent[vertex]:
                if not visited[neighbor]:
                    visited[neighbor] = True
                    frontier.append(neighbor)
    for start in range(0, vertex_count, patch_size):
        core = np.array(core_vertices[start:start + patch_size])
        first_ring = np.unique(np.concatenate([incident[v] for v in core]))
        first_vertices = np.unique(faces[first_ring])
        face_ids = np.unique(np.concatenate([incident[v] for v in first_vertices]))
        vertex_ids = np.unique(faces[face_ids])
        yield core, vertex_ids, face_ids


def export_mesh(path, vertices, faces, vertex_normals):
    output = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        vertex_normals=vertex_normals,
        process=False,
    )
    if path.suffix.lower() == ".obj":
        output.export(path, include_normals=True, digits=16)
    else:
        output.export(path, vertex_normal=True)
