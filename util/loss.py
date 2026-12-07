import math

import torch
from torch.nn import functional as F

from .graph import neighbor_mean


def L_pos(x_out, x_in):
    return torch.linalg.vector_norm(x_out - x_in) / math.sqrt(len(x_in))


def L_Lap(x_out, G_V, vertex_mask):
    S_Lap = neighbor_mean(x_out, G_V)
    return L_pos(x_out[vertex_mask], S_Lap[vertex_mask])


def L_nrm(n_out, n_in):
    return (n_out - n_in).abs().sum(dim=-1).sum() / max(len(n_in), 1)


def S_bnf(n_out, triangles, G_F, iterations):
    src, dst = G_F
    a, b, c = triangles.detach().unbind(dim=1)
    centers = (a + b + c) / 3
    area = 0.5 * torch.linalg.vector_norm(torch.linalg.cross(b - a, c - a), dim=1)
    spatial_distance = torch.linalg.vector_norm(centers[src] - centers[dst], dim=1)
    sigma_c = (spatial_distance.sum() / max(spatial_distance.numel(), 1)).clamp_min(1e-12)
    spatial_weight = torch.exp(-0.5 * (spatial_distance / sigma_c).square()) * area[src]
    filtered = n_out
    for _ in range(iterations):
        normal_distance_squared = (filtered[src] - filtered[dst]).square().sum(dim=1)
        weights = spatial_weight * torch.exp(-normal_distance_squared / (2 * 0.3 ** 2))
        weighted = (weights[:, None] * filtered[src])
        updated = (area[:, None] * filtered).index_add(0, dst, weighted)
        filtered = F.normalize(updated / area.clamp_min(1e-15)[:, None], dim=1)
    return filtered


def L_bnf(n_out, triangles, G_F, face_mask, iterations):
    filtered = S_bnf(n_out, triangles, G_F, iterations)
    return L_nrm(n_out[face_mask], filtered[face_mask])


def L_tv(x_out, n_out, edges, faces, signs):
    incident = n_out[faces]
    difference_squared = (incident[:, 0] - incident[:, 1]).square().sum(dim=1)
    omega = torch.exp(-difference_squared.square())
    jump = (signs[:, :, None] * incident).sum(dim=1)
    lengths = torch.linalg.vector_norm(x_out[edges[:, 0]] - x_out[edges[:, 1]], dim=1)
    return (omega * torch.linalg.vector_norm(jump, dim=1) * lengths.clamp_min(1e-12).sqrt()).sum()


def L_con(triangles, n_out, faces, vertex_mask, vertex_count):
    centroids = triangles.mean(dim=1, keepdim=True)
    offsets = ((centroids - triangles) * n_out[:, None]).sum(dim=-1).abs()
    return offsets[vertex_mask[faces]].sum() / vertex_count


def overall_loss(x_out, vertex_normals, batch, loss_weights, bnf_iterations):
    normal_mean = vertex_normals[batch.faces].mean(dim=1)
    n_out = F.normalize(normal_mean, dim=-1)
    triangles = x_out[batch.faces]
    x_core = x_out[batch.vertex_mask]
    terms = {
        "L_pos": L_pos(x_core, batch.x_in[batch.vertex_mask]),
        "L_Lap": L_Lap(x_out, batch.G_V, batch.vertex_mask),
        "L_nrm": L_nrm(n_out[batch.face_mask], batch.n_in[batch.face_mask]),
        "L_bnf": L_bnf(n_out, triangles, batch.G_F, batch.face_mask, bnf_iterations),
        "L_tv": L_tv(x_out, n_out, batch.tv_edges, batch.tv_faces, batch.tv_signs),
        "L_con": L_con(triangles, n_out, batch.faces, batch.vertex_mask, len(x_core)),
    }
    total = sum(weight * term for weight, term in zip(loss_weights, terms.values(), strict=True))
    return total, terms
