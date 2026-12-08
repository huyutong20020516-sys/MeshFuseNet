from dataclasses import dataclass

import numpy as np
import torch



@dataclass(frozen=True)
class PoolingLevel:
    clique_index: torch.Tensor
    clique_size: torch.Tensor
    edge_index: torch.Tensor
    edge_weight: torch.Tensor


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
