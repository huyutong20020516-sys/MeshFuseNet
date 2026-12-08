<h1 align="center">MeshFuseNet</h1>

<p align="center"><strong>Geometry-Guided Self-Supervised Multi-Scale Graph Fusion for Dental Mesh Denoising</strong></p>

<p align="center">
  <a href="#example-data">Example data</a>
  · <a href="#quick-start">Quick start</a>
  · <a href="#clinical-mesh-views">Clinical mesh views</a>
  · <a href="#method">Method</a>
</p>

<p align="center">
  <img src="media/readme-cover.png" width="100%" alt="Matched views of the same reconstructed dental arch. The noisy input is on the left and the MeshFuseNet result is on the right, each with a close-up of the outlined posterior crown.">
</p>

MeshFuseNet fits a separate network to each noisy dental mesh. The input geometry provides supervision for joint refinement of vertex positions and surface normals.

## Example data

The archive contains five complete reconstructed dental arches from clinical scans. Each mesh is provided as an OBJ. After extraction, use any OBJ as the input to the denoising command in step 4.

[Download the five clinical arch meshes (ZIP, 24.7 MiB)](https://raw.githubusercontent.com/huyutong20020516-sys/MeshFuseNet/67a66c59e7b444cd0d6ca6ee338f53207d9af10b/MeshFuseNet_clinical_subset.zip)

## Quick start

### 1. Install the dependencies

Use Linux x86_64, Python 3.12, and an NVIDIA GPU with a CUDA 12.4-compatible driver. Run these commands to clone the repository and install its pinned dependencies in a virtual environment.

```bash
git clone https://github.com/huyutong20020516-sys/MeshFuseNet.git
cd MeshFuseNet
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirement.txt
```

### 2. Prepare an OBJ mesh

If you already have a noisy OBJ, use it directly in step 4. To try the full workflow, create the example sphere below or use your own clean triangular OBJ.

```bash
mkdir -p outputs
python -c 'import trimesh; trimesh.creation.icosphere(subdivisions=3).export("outputs/reference.obj")'
```

### 3. Generate synthetic noise

Run the command for the noise type you want. `--level` controls noise strength in unit-sphere coordinates. You can run all three commands to generate three separate inputs.

```bash
python -m preprocess.noisemaker -i outputs/reference.obj --noise gaussian --level 0.15
python -m preprocess.noisemaker -i outputs/reference.obj --noise impulsive --level 0.05
python -m preprocess.noisemaker -i outputs/reference.obj --noise mixed --level 0.10
```

- **Gaussian** draws one displacement along the reference normal at each vertex. `--level` sets the standard deviation.
- **Impulsive** selects 10% of vertices without replacement. `--level` sets the maximum absolute displacement on each coordinate axis.
- **Mixed** adds normal-direction Gaussian noise and independent impulses at 5% of the vertices. `--level` sets the Gaussian standard deviation and scales the impulse amplitude proportionally. At `--level 0.10`, the impulse amplitude is 0.04 per axis.

The noisy OBJs are written to `outputs/`. The default master seed is 42. Use `--seed` to generate a different sample.

### 4. Denoise the mesh

Give the noisy OBJ to `-i` and choose the denoised OBJ path with `-o`. With a matching `*_smooth.obj`, the position network starts from that mesh. Use `--smooth` to supply it explicitly. When you supply only a noisy OBJ, the code prepares the initialization with uniform Laplacian smoothing.

```bash
python main.py -i outputs/reference_mixed_noise.obj \
  -o outputs/reference_MeshFuseNet.obj --training-mode synthetic --epochs 350 --device cuda:0
```

`--epochs` sets the number of optimization rounds and defaults to 350. A smaller value such as 10 is useful for a quick check. The command writes an OBJ in the input coordinate system and a same-name PNG with overview and oblique views. Use `--no-preview` to skip the PNG.

### 5. Check the exported OBJ

Pass the original noisy OBJ and the denoised OBJ to the checker. It verifies the vertex count, face indices, and winding.

```bash
python -m check.mesh_checker -i outputs/reference_mixed_noise.obj \
  -o outputs/reference_MeshFuseNet.obj
```

### 6. Evaluate the results

Use corresponding reference and prediction meshes in the same coordinate system and with the same vertex indices and face order. The evaluator reports mean face-normal angular error (theta, in degrees) and normalized nearest-vertex distance (gamma).

```bash
python -m check.evaluate pair --reference reference.obj --prediction outputs/reference_MeshFuseNet.obj
python -m check.evaluate batch --manifest pairs.csv --output outputs/evaluation
```

For a batch, use the CSV columns `sample_id,noise_type,method,reference,prediction`, with one row per sample, noise type, and method. Relative mesh paths are resolved from the CSV. Batch reports include per-pair scores and summaries grouped by noise type and method.

The `real` training preset uses weights `(3, 0, 3, 4, 2)` for `L_pos`, `L_Lap`, `L_nrm`, `L_bnf`, and `L_con`. The `synthetic` preset uses `(3, 4, 4, 4, 1)`. Bilateral normal regularization starts at epoch 101.

## Clinical mesh views

The shaded surface pairs show the noisy input on the left and the MeshFuseNet output on the right. Each pair uses a matched view of the same crown.

**Cusp contours**

<p align="center">
  <img src="media/cusp-input.png" width="46%" alt="Noisy crown with irregular facets around the cusp and fissure.">
  <img src="media/cusp-meshfusenet.png" width="46%" alt="The same crown after denoising, with the main cusp contours and fissure still visible.">
</p>

**Marginal ridge**

<p align="center">
  <img src="media/ridge-input.png" width="46%" alt="Noisy crown with rough facets along the marginal ridge.">
  <img src="media/ridge-meshfusenet.png" width="46%" alt="Denoised crown with the marginal ridge still traceable along its perimeter.">
</p>

**Signed curvature at the groove**

<p align="center">
  <img src="media/groove-curvature-input.png" width="46%" alt="Signed mean curvature around the groove of the noisy posterior crown.">
  <img src="media/groove-curvature-meshfusenet.png" width="46%" alt="Signed mean curvature around the matching groove after denoising.">
</p>

<p align="center"><img src="media/curvature-scale.png" width="42%" alt="Signed curvature scale from minus 120 in blue to plus 120 in orange through zero."></p>

The maps show signed mean curvature scaled by the input bounding-box diagonal. Blue marks negative curvature and orange marks positive curvature.

## Method

<p align="center">
  <a href="media/method-pipeline.png"><img src="media/method-pipeline.png" width="100%" alt="MeshFuseNet constructs vertex and face graphs from one noisy mesh and jointly optimizes vertex positions and local surface normals."></a>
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
