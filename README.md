<h1 align="center">MeshFuseNet</h1>

<p align="center"><strong>Geometry-Guided Self-Supervised Multi-Scale Graph Fusion for Dental Mesh Denoising</strong></p>

<p align="center">
  <a href="https://huyutong20020516-sys.github.io/MeshFuseNet/"><strong>Project website</strong></a>
  · <a href="#method">Method</a>
  · <a href="#results">Results</a>
</p>

<p align="center">
  <img src="docs/assets/arch-input.png" width="46%" alt="Reconstructed dental arch before denoising, with a rough posterior crown.">
  <img src="docs/assets/arch-meshfusenet.png" width="46%" alt="The same dental arch after MeshFuseNet denoising, with reduced surface roughness on the posterior crown.">
</p>

<p align="center"><strong>Noisy input</strong> (left) · <strong>MeshFuseNet</strong> (right)</p>

MeshFuseNet denoises 3D dental meshes by jointly refining vertex positions and estimating surface normals. Each input mesh supplies the geometric supervision for its own optimization.

## Method

<a href="docs/assets/method-pipeline.png"><img src="docs/assets/method-pipeline.png" alt="MeshFuseNet pipeline with a vertex graph for multi-scale position refinement and a local normal-estimation branch."></a>

- **Multi-scale Mesh Position Denoiser (MMPD)** refines vertex positions from coarse to fine with curvature-aware graph pooling and learned unpooling.
- **Local Geometry-Enhanced Normal Estimator (LGE-N)** uses graph convolution and grouped attention to estimate surface normals. A consistency objective couples the two branches.

## Results

### Crown detail

<p align="center">
  <img src="docs/assets/groove-input.png" width="46%" alt="Close-up of the noisy posterior crown with jagged facets around the main groove.">
  <img src="docs/assets/groove-meshfusenet.png" width="46%" alt="Close-up of the matched posterior crown after denoising, with the main groove still visible.">
</p>

<p align="center">Matched crown views before and after denoising.</p>

<details>
<summary>View matched curvature maps</summary>
<p align="center">
  <img src="docs/assets/groove-curvature-input.png" width="46%" alt="Signed mean curvature on the noisy crown.">
  <img src="docs/assets/groove-curvature-meshfusenet.png" width="46%" alt="Signed mean curvature on the denoised crown.">
</p>
<p align="center"><img src="docs/assets/curvature-scale.png" width="42%" alt="Curvature scale from minus 120 in blue through zero to plus 120 in orange."></p>
<p align="center">Signed mean curvature scaled by the input diagonal.</p>
</details>

### Error reduction after denoising

The table reports MeshFuseNet’s mean error reductions relative to the corresponding noisy inputs. The evaluation uses 120 held-out reference crowns and 360 noisy variants.

| Noise type | Normal angular error reduction | Normalized geometric distance reduction |
| --- | ---: | ---: |
| Gaussian | 77.4% | 63.5% |
| Impulsive | 77.9% | 59.0% |
| Mixed | 80.2% | 69.3% |

[Open the project website to explore the mesh pairs](https://huyutong20020516-sys.github.io/MeshFuseNet/).
