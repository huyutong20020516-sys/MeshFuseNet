from dataclasses import dataclass
from itertools import islice

import numpy as np
import torch

from .mesh import geometric_features, local_subgraphs, triangle_topology


@dataclass(frozen=True)
class PoolingLevel:
    clique_index: torch.Tensor
    clique_size: torch.Tensor
    edge_index: torch.Tensor
    edge_weight: torch.Tensor


@dataclass(frozen=True)
class GraphBatch:
    x_in: torch.Tensor
    H_0: torch.Tensor
    n_in: torch.Tensor
    faces: torch.Tensor
    G_V: torch.Tensor
    G_F: torch.Tensor
    vertex_mask: torch.Tensor
    face_mask: torch.Tensor
    tv_edges: torch.Tensor
    tv_faces: torch.Tensor
    tv_signs: torch.Tensor
    hierarchy: list[PoolingLevel]
    output_vertices: np.ndarray


def _directed_edges(edges):
    return np.concatenate((edges, edges[:, ::-1]), axis=0)


def _cliques(edges, H, tau, K_max):
    neighbors = [set() for _ in H]
    for i, j in edges.tolist():
        neighbors[i].add(j)
        neighbors[j].add(i)
    assignment = np.full(len(H), -1, dtype=np.int64)
    clique = 0
    for seed in range(len(H)):
        if assignment[seed] >= 0:
            continue
        assignment[seed] = clique
        low = high = H[seed]
        size = 1
        candidates = neighbors[seed].copy()
        for vertex in sorted(candidates, key=lambda i: (abs(H[i] - H[seed]), i)):
            if size == K_max:
                break
            if vertex not in candidates or assignment[vertex] >= 0:
                continue
            new_low, new_high = min(low, H[vertex]), max(high, H[vertex])
            if new_high - new_low < tau:
                assignment[vertex] = clique
                low, high = new_low, new_high
                size += 1
                candidates.intersection_update(neighbors[vertex])
        clique += 1
    return assignment


def graph_hierarchy(edges, H, levels, tau, K_max, tensor):
    hierarchy = []
    edge_weights = np.ones(len(edges), dtype=np.float32)
    for _ in range(levels - 1):
        assignment = _cliques(edges, H, tau, K_max)
        size = np.bincount(assignment)
        parent_edges = assignment[edges]
        inter_clique = parent_edges[:, 0] != parent_edges[:, 1]
        edges, inverse = np.unique(
            np.sort(parent_edges[inter_clique], axis=1), axis=0, return_inverse=True
        )
        weights = np.bincount(inverse, weights=edge_weights[inter_clique], minlength=len(edges))
        edge_weights = (weights / size[edges].prod(axis=1)).astype(np.float32)
        H = np.bincount(assignment, weights=H) / size
        hierarchy.append(PoolingLevel(
            tensor(assignment), tensor(size),
            tensor(_directed_edges(edges).T.copy()), tensor(np.tile(edge_weights, 2)),
        ))
    return hierarchy


def neighbor_mean(features, edge_index):
    source, target = edge_index
    total = torch.zeros_like(features).index_add(0, target, features[source])
    count = features.new_zeros(len(features)).index_add(0, target, torch.ones_like(target, dtype=features.dtype))
    mean = total / count.clamp_min(1)[:, None]
    return torch.where(count[:, None] > 0, mean, features)


def graph_batches(mesh, B, patch_size, levels, tau, K_max, device):
    edges, _, _, _ = triangle_topology(mesh.faces)
    H_0, H, n_in = geometric_features(mesh)
    patches = local_subgraphs(mesh.faces, edges, len(mesh.x_in), patch_size)

    def tensor(array):
        return torch.as_tensor(array, device=device)

    while patches_in_batch := tuple(islice(patches, B)):
        node_lists, face_lists, triangles, masks = [], [], [], []
        offset = 0
        for core, vertices, face_ids in patches_in_batch:
            node_lists.append(vertices)
            face_lists.append(face_ids)
            triangles.append(np.searchsorted(vertices, mesh.faces[face_ids]) + offset)
            masks.append(np.isin(vertices, core))
            offset += len(vertices)

        vertex_ids = np.concatenate(node_lists)
        face_ids = np.concatenate(face_lists)
        faces = np.concatenate(triangles)
        vertex_mask = np.concatenate(masks)
        vertex_edges, shared_edges, shared_faces, signs = triangle_topology(faces)
        tv_mask = vertex_mask[shared_edges[:, 0]]
        yield GraphBatch(
            x_in=tensor(mesh.x_in[vertex_ids]),
            H_0=tensor(H_0[vertex_ids]),
            n_in=tensor(n_in[face_ids]),
            faces=tensor(faces),
            G_V=tensor(_directed_edges(vertex_edges).T.copy()),
            G_F=tensor(_directed_edges(shared_faces).T.copy()),
            vertex_mask=tensor(vertex_mask),
            face_mask=tensor(vertex_mask[faces.min(axis=1)]),
            tv_edges=tensor(shared_edges[tv_mask]),
            tv_faces=tensor(shared_faces[tv_mask]),
            tv_signs=tensor(signs[tv_mask].astype(np.float32)),
            hierarchy=graph_hierarchy(vertex_edges, H[vertex_ids], levels, tau, K_max, tensor),
            output_vertices=vertex_ids[vertex_mask],
        )
