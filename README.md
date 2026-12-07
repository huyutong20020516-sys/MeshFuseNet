<h1 align="center">MeshFuseNet</h1>

<p align="center"><strong>Geometry-Guided Self-Supervised Multi-Scale Graph Fusion for Dental Mesh Denoising</strong></p>

<p align="center">
  <a href="https://huyutong20020516-sys.github.io/MeshFuseNet/"><strong>Project website</strong></a>
  · <a href="#quick-start">Quick start</a>
  · <a href="#results">Results</a>
  · <a href="#method">Method</a>
  · <a href="#runtime">Runtime</a>
</p>

<p align="center">
  <img src="media/readme-cover.png" width="100%" alt="Matched views of the same reconstructed dental arch. The noisy input is on the left and the MeshFuseNet result is on the right, each with a close-up of the outlined posterior crown.">
</p>

MeshFuseNet fits a separate network to each noisy dental mesh. The input geometry provides supervision for joint refinement of vertex positions and surface normals.

## Quick start

Run this example from the repository root on Linux with Python 3.12 and an NVIDIA GPU. The pinned environment uses PyTorch 2.6.0 and CUDA 12.4.

### 1. Install

```bash
git clone https://github.com/huyutong20020516-sys/MeshFuseNet.git
cd MeshFuseNet
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirement.txt
```

### 2. Generate noisy meshes

```bash
mkdir -p outputs
python -c 'import trimesh; trimesh.creation.icosphere(subdivisions=3).export("outputs/reference.obj")'
python -m preprocess.noisemaker -i outputs/reference.obj --noise gaussian
python -m preprocess.noisemaker -i outputs/reference.obj --noise impulsive
python -m preprocess.noisemaker -i outputs/reference.obj --noise mixed
```

### 3. Run MeshFuseNet

```bash
python main.py -i outputs/reference_mixed_noise.obj --device cuda:0 \
  --sample-id reference --noise-type mixed --epochs 1 \
  -o outputs/reference_MeshFuseNet.obj
```

### 4. Check the output

```bash
python -m check.mesh_checker -i outputs/reference_mixed_noise.obj \
  -o outputs/reference_MeshFuseNet.obj --checkpoint outputs/reference_MeshFuseNet.pt
```

The example builds a synthetic reference mesh. With an existing noisy OBJ or PLY, use its path in step 3 after installation. Omit `--epochs 1` to run the default 350 optimization epochs.

The [implementation notes](docs/method.md) map the code to the manuscript.

## Results

### Clinical mesh details

The shaded surface pairs show the noisy input on the left and the MeshFuseNet output on the right. Each pair uses a matched view of the same crown.

**Cusp contours**

<p align="center">
  <img src="docs/assets/cusp-input.png" width="46%" alt="Noisy crown with irregular facets around the cusp and fissure.">
  <img src="docs/assets/cusp-meshfusenet.png" width="46%" alt="The same crown after denoising, with the main cusp contours and fissure still visible.">
</p>

**Marginal ridge**

<p align="center">
  <img src="media/ridge-input.png" width="46%" alt="Noisy crown with rough facets along the marginal ridge.">
  <img src="media/ridge-meshfusenet.png" width="46%" alt="Denoised crown with the marginal ridge still traceable along its perimeter.">
</p>

**Signed curvature at the groove**

<p align="center">
  <img src="docs/assets/groove-curvature-input.png" width="46%" alt="Signed mean curvature around the groove of the noisy posterior crown.">
  <img src="docs/assets/groove-curvature-meshfusenet.png" width="46%" alt="Signed mean curvature around the matching groove after denoising.">
</p>

<p align="center"><img src="docs/assets/curvature-scale.png" width="42%" alt="Signed curvature scale from minus 120 in blue to plus 120 in orange through zero."></p>

The maps show signed mean curvature scaled by the input bounding-box diagonal. Blue marks negative curvature and orange marks positive curvature.

### Error reduction after denoising

The held-out evaluation uses **120 reference crowns** and **360 synthetic noisy inputs**, with one variant of each noise type per reference crown. Table cells show the mean for the noisy input followed by the mean after MeshFuseNet denoising.

| Noise type | Normal angular error (°) | Normalized geometric distance (×10⁻³) |
| --- | ---: | ---: |
| Gaussian | 23.275 → **5.258**<br>77.4% lower | 1.732 → **0.632**<br>63.5% lower |
| Impulsive | 21.734 → **4.812**<br>77.9% lower | 1.452 → **0.595**<br>59.0% lower |
| Mixed | 28.823 → **5.694**<br>80.2% lower | 2.234 → **0.685**<br>69.3% lower |

### Chamfer distance and surface overlap

| Noise type | Squared Chamfer distance | Voxelized surface IoU (%) |
| --- | ---: | ---: |
| Gaussian | 0.510 → **0.097**<br>81.0% lower | 28.49 → **79.70**<br>+51.21 percentage points |
| Impulsive | 0.387 → **0.065**<br>83.2% lower | 26.18 → **80.54**<br>+54.36 percentage points |
| Mixed | 0.463 → **0.095**<br>79.5% lower | 32.18 → **78.28**<br>+46.10 percentage points |

## Method

<p align="center">
  <a href="docs/assets/method-pipeline.png"><img src="docs/assets/method-pipeline.png" width="100%" alt="MeshFuseNet constructs vertex and face graphs from one noisy mesh and jointly optimizes vertex positions and local surface normals."></a>
</p>

| Component | Role |
| --- | --- |
| **Multi-scale Mesh Position Denoiser (MMPD)** | Refines vertices from coarse to fine with curvature-aware clique pooling and learnable unpooling. |
| **Local Geometry-Enhanced Normal Estimator (LGE-N)** | Uses graph convolution and grouped local attention to estimate surface orientations. |
| **Vertex–normal consistency** | Couples the refined vertices to the predicted normals of adjacent faces. |

### Multi-scale vertex refinement

<p align="center">
  <a href="media/vertex-refinement.png"><img src="media/vertex-refinement.png" width="100%" alt="Three graph resolutions in the vertex denoiser, with pooling toward the coarse levels and learned unpooling with feature fusion back to the fine graph."></a>
</p>

## Runtime

Total time includes constructing the clique hierarchy and fitting the network for 350 epochs on each mesh. Measurements use one NVIDIA GeForce RTX 4090 with automatic mixed precision. Time is reported as mean ± standard deviation.

| Mesh scale | Mean vertices | Total time per mesh (s) | Peak GPU memory (GB) |
| --- | ---: | ---: | ---: |
| Single crown | 13,148 | 4.32 ± 0.24 | 1.42 |
| Quadrant or half arch | 64,640 | 17.64 ± 0.96 | 2.94 |
| Full arch | 129,280 | 33.46 ± 1.75 | 4.86 |
