import torch


def L_pos(predicted, observed):
    difference = (observed - predicted).abs()
    return (difference.square().sum(dim=1).mean() + 1e-6).sqrt()


def L_Lap(predicted, vertex_mean):
    laplacian = predicted - torch.sparse.mm(vertex_mean, predicted)
    return (laplacian.square().sum(dim=1).mean() + 1e-12).sqrt()


def L_nrm(predicted, observed):
    return (predicted - observed).abs().sum(dim=1).mean()


def L_bnf(positions, normals, faces, f2f, iterations):
    triangles = positions.detach()[faces]
    centers = triangles.sum(dim=1) / 3
    cross = torch.linalg.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    area = 0.5 * (cross.square().sum(dim=1) + 1e-12).sqrt()

    distance = (centers[f2f] - centers[:, None]).square().sum(dim=2)
    sigma_c = (distance + 1e-12).sqrt().mean()
    spatial = torch.exp(-distance / (2 * sigma_c.square())) * area[f2f] * (f2f >= 0)
    filtered = normals
    for _ in range(iterations):
        adjacent = filtered[f2f]
        difference = (adjacent - filtered[:, None]).square().sum(dim=2)
        weights = spatial * torch.exp(-difference / (2 * 0.3 ** 2))
        filtered = (weights[:, :, None] * adjacent).sum(dim=1)
        length = (filtered.square().sum(dim=1, keepdim=True) + 1e-12).sqrt()
        filtered = filtered / (length + 1e-12)
    return L_nrm(filtered, normals)


def L_con(positions, normals, faces):
    triangles = positions[faces]
    offsets = triangles - triangles.sum(dim=1, keepdim=True) / 3
    return (offsets * normals[:, None]).sum(dim=2).abs().sum() / len(positions)


def overall_loss(positions, normals, dataset, weights, bnf_iterations, epoch):
    terms = {
        "L_pos": L_pos(positions, dataset.noisy),
        "L_Lap": L_Lap(positions, dataset.vertex_mean),
        "L_nrm": L_nrm(normals, dataset.x_norm),
        "L_bnf": positions.new_zeros(()),
        "L_con": L_con(positions, normals, dataset.faces),
    }
    if epoch > 100:
        terms["L_bnf"] = L_bnf(positions, normals, dataset.faces, dataset.f2f, bnf_iterations)
    total = sum(weight * term for weight, term in zip(weights, terms.values(), strict=True))
    return total, terms
