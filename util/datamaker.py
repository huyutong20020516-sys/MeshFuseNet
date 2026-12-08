from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_array
import torch

from .graph import graph_hierarchy
from .mesh import Mesh, geometric_features, read_triangular_mesh, triangle_topology, unit_sphere


@dataclass(frozen=True)
class Dataset:
    noisy: torch.Tensor
    x_pos: torch.Tensor
    x_norm: torch.Tensor
    H_0: torch.Tensor
    G_V: torch.Tensor
    G_F: torch.Tensor
    faces: torch.Tensor
    f2f: torch.Tensor
    vertex_mean: torch.Tensor
    hierarchy: list
    center: np.ndarray
    scale: float


def input_paths(path, smooth):
    if path.is_dir():
        files = sorted(path.glob("*_noise.obj"))
        if len(files) != 1:
            raise ValueError(f"Expected one *_noise.obj in {path}, found {len(files)}")
        path = files[0]
    if smooth is not None and not smooth.is_file():
        raise ValueError(f"Smoothed mesh does not exist: {smooth}")
    if smooth is None:
        stem = path.stem.removesuffix("_noise")
        companion = path.with_name(f"{stem}_smooth.obj")
        smooth = companion if companion.is_file() else None
    if smooth is not None and smooth.resolve() == path.resolve():
        raise ValueError("Choose a smoothed input path distinct from the noisy input")
    return path, smooth


def _vertex_mean(edges, size):
    directed = np.concatenate((edges, edges[:, ::-1]))
    degree = np.bincount(directed[:, 0], minlength=size)
    isolated = np.flatnonzero(degree == 0)
    src, dst = np.concatenate((directed, np.column_stack((isolated, isolated)))).T
    values = 1.0 / np.maximum(degree[src], 1)
    return csr_array((values, (src, dst)), shape=(size, size))


def _face_neighbors(face_edges, size):
    directed = np.concatenate((face_edges, face_edges[:, ::-1]))
    ordered = directed[np.argsort(directed[:, 0], kind="stable")]
    rows = ordered[:, 0]
    offsets = np.r_[0, np.cumsum(np.bincount(rows, minlength=size))[:-1]]
    neighbors = np.full((size, 3), -1, dtype=np.int64)
    neighbors[rows, np.arange(len(rows)) - offsets[rows]] = ordered[:, 1]
    return neighbors


def create_dataset(noisy_path, smooth_path, device, *, tau=1.0, levels=3, K_max=8):
    noisy, faces = read_triangular_mesh(noisy_path)
    edges, shared_edges, face_edges, _ = triangle_topology(faces)
    scale = float(np.linalg.norm(noisy[edges[:, 1]] - noisy[edges[:, 0]], axis=1).mean())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Input mesh must have a positive average edge length")
    center = (noisy.min(axis=0) + noisy.max(axis=0)) / 2
    average = _vertex_mean(edges, len(noisy))
    if smooth_path is None:
        boundary = edges[~np.isin(edges[:, 0] * len(noisy) + edges[:, 1],
                                shared_edges[:, 0] * len(noisy) + shared_edges[:, 1])]
        boundary_vertices = np.unique(boundary)
        boundary_mean = _vertex_mean(boundary, len(noisy))
        smooth = noisy.copy()
        for _ in range(30):
            updated = average @ smooth
            updated[boundary_vertices] = (boundary_mean @ smooth)[boundary_vertices]
            smooth = updated
    else:
        smooth, smooth_faces = read_triangular_mesh(smooth_path)
        if noisy.shape != smooth.shape or not np.array_equal(faces, smooth_faces):
            raise ValueError("The noisy and smoothed meshes must share vertex indices, face order and winding")

    x_noisy = (noisy - center) / scale
    x_pos = (smooth - center) / scale
    x_feature, feature_center, feature_scale = unit_sphere(noisy)
    H_0, H, _ = geometric_features(Mesh(x_feature, faces, feature_center, feature_scale))
    a, b, c = x_noisy[faces].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    x_norm = cross / (np.linalg.norm(cross, axis=1, keepdims=True) + 1e-24)

    def tensor(array):
        return torch.as_tensor(array, device=device)

    average = average.tocoo()
    vertex_mean = torch.sparse_coo_tensor(tensor(np.stack((average.row, average.col)).astype(np.int64)),
                                         tensor(average.data.astype(np.float32)), average.shape).coalesce()
    return Dataset(
        noisy=tensor(x_noisy.astype(np.float32)), x_pos=tensor(x_pos.astype(np.float32)),
        x_norm=tensor(x_norm.astype(np.float32)), H_0=tensor(H_0),
        G_V=tensor(np.concatenate((edges, edges[:, ::-1])).T.copy()),
        G_F=tensor(np.concatenate((face_edges, face_edges[:, ::-1])).T.copy()),
        faces=tensor(faces), f2f=tensor(_face_neighbors(face_edges, len(faces))),
        vertex_mean=vertex_mean, hierarchy=graph_hierarchy(edges, H, levels, tau, K_max, tensor),
        center=center, scale=scale,
    )
