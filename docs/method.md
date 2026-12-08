# MeshFuseNet implementation

The network classes and losses correspond to Algorithm 1 and Eqs. 1–29 in the revision manuscript.

- `util/networks.py` implements [Multi-scale Mesh Position Denoiser](../fig/Fig3.png), [Mesh Refine Net](../fig/Fig4.png), and [Local Geometry-Enhanced Normal Estimator](../fig/Fig5.png).
- `util/graph.py` constructs the vertex and face graphs and the curvature-aware clique hierarchy.
- `util/loss.py` implements the six geometric loss terms and Overall Loss Function.
- `preprocess/noisemaker.py` implements Gaussian, Impulsive, and Mixed noise from [Synthetic Noise Generation](../fig/Fig6.png).
- `check/mesh_checker.py` checks the connectivity and winding of the denoised mesh.
- `check/evaluate.py` computes theta and gamma from Eqs. (30) and (31). See the [evaluation guide](evaluation.md).

The revision manuscript denotes the development curvature threshold by `tau_0`. This implementation uses 1.0 after unit-sphere normalization. Local subgraphs use 512 core vertices in breadth-first order with a two-ring face halo. Bilateral normal filtering uses five iterations, a normal bandwidth of 0.3, and the mean adjacent-centroid distance as its spatial bandwidth. The flags `--tau`, `--patch-size`, and `--bnf-iterations` expose these choices.

The vertex input features are normalized coordinates, area-weighted vertex normals, and the hyperbolic tangent of cotangent mean curvature. Face losses use the normalized mean of the three predicted vertex normals. `--sample-id` and `--noise-type` select the initialization stream for a given `--seed`.
