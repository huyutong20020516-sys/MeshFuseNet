import numpy as np
from scipy.sparse import csr_array

from .mesh import area_weighted_vertex_normals, triangle_topology


def _face_cross(triangles):
    a, b, c = triangles.transpose(1, 0, 2)
    return np.cross(b - a, c - a)


def _unit(vectors):
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(lengths, 1e-15)


def refine_geometry(mesh, vertices, steps):
    faces = mesh.faces
    edges, _, dual_edges, _ = triangle_topology(faces)
    x = vertices.astype(np.float64, copy=True)

    src, dst = np.concatenate((edges, edges[:, ::-1])).T
    vertex_degree = np.bincount(src, minlength=len(x))
    vertex_mean = csr_array((1.0 / vertex_degree[src], (src, dst)), shape=(len(x), len(x)))
    for _ in range(8):
        x += 0.60 * (vertex_mean @ x - x)
        x -= 0.62 * (vertex_mean @ x - x)

    scope = np.arange(len(faces))
    dual = np.concatenate((dual_edges, dual_edges[:, ::-1], np.column_stack((scope, scope))))
    src, dst = dual.T
    adjacency = csr_array((np.ones(len(dual), dtype=np.int16), (src, dst)),
                          shape=(len(faces), len(faces)))
    neighbors = adjacency @ adjacency @ adjacency
    neighbors.sort_indices()
    src = np.repeat(scope, np.diff(neighbors.indptr))
    dst = neighbors.indices

    lengths = np.linalg.norm(mesh.x_in[edges[:, 0]] - mesh.x_in[edges[:, 1]], axis=1)
    sigma_c = 1.75 * float(np.median(lengths))
    sigma_n = 0.24
    corners = faces.ravel()
    incident = np.bincount(corners, minlength=len(x))

    for _ in range(steps):
        triangles = x[faces]
        centers = triangles.mean(axis=1)
        spatial = np.sum((centers[src] - centers[dst]) ** 2, axis=1) / (2 * sigma_c ** 2)
        normals = _unit(_face_cross(triangles))
        for _ in range(6):
            angular = np.sum((normals[src] - normals[dst]) ** 2, axis=1) / (2 * sigma_n ** 2)
            weights = np.exp(-spatial - angular)
            operator = csr_array((weights, dst, neighbors.indptr), shape=neighbors.shape)
            normals = _unit(operator @ normals)

        for _ in range(12):
            triangles = x[faces]
            offsets = np.einsum("fvc,fc->fv", triangles.mean(axis=1)[:, None] - triangles, normals)
            displacements = offsets[:, :, None] * normals[:, None, :]
            update = np.zeros_like(x)
            for axis in range(x.shape[1]):
                update[:, axis] = np.bincount(corners, weights=displacements[:, :, axis].ravel(),
                                              minlength=len(x))
            x += update / incident[:, None]

    cross = _face_cross(x[faces])
    return x, area_weighted_vertex_normals(cross, faces, len(x))
