# MeshFuseNet implementation

`util/networks.py` implements [MMPD](../fig/Fig3.png), [Mesh Refine Net](../fig/Fig4.png), and [LGE-N](../fig/Fig5.png) from the manuscript. `util/graph.py` builds the vertex and face graphs and the curvature-aware clique hierarchy. The network uses 128 channels, three graph resolutions, a maximum clique size of eight, four attention groups, and dropout of 0.1. The curvature threshold defaults to 1.0 on unit-sphere coordinates.

`util/datamaker.py` builds one complete graph per mesh. The positions in the smoothed initialization are the position branch's anchor. The input noisy positions and face normals are the training targets. The normal branch predicts one unit vector per vertex, and the normalized mean of a triangle's vertex predictions is its face normal.

The training loop follows the single-mesh procedure of Hattori et al. with one joint backward pass and independent Adam updates for the position and normal branches. Both learning rates default to 0.01, and the normal branch's gradient norm is clipped to 0.8. Bilateral filtering enters the objective after epoch 100. [Hattori et al., ECCV 2022](https://doi.org/10.1007/978-3-031-20062-5_21)

| Training preset | `L_pos` | `L_Lap` | `L_nrm` | `L_bnf` | `L_con` | Filter iterations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clinical (`real`) | 3 | 0 | 3 | 4 | 2 | 5 |
| Synthetic (`synthetic`) | 3 | 4 | 4 | 4 | 1 | 1 |

The identifiers in `util/loss.py` use the manuscript notation. These presets include five loss terms. The optimized mesh is exported with the original vertex indices and face order.

The [evaluation guide](evaluation.md) describes theta and gamma and shows how to score a single pair or a batch of meshes.
