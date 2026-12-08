# MeshFuseNet

A self-supervised tool for denoising triangular dental meshes.

[Project guide](https://huyutong20020516-sys.github.io/MeshFuseNet/)

## 1. Install the dependencies

Use Linux x86_64, Python 3.12, and an NVIDIA GPU with a CUDA 12.4-compatible driver. Run these commands to clone the repository and install its pinned dependencies in a virtual environment.

```bash
git clone https://github.com/huyutong20020516-sys/MeshFuseNet.git
cd MeshFuseNet
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirement.txt
```

## 2. Prepare an OBJ mesh

If you already have a noisy OBJ, use it directly in step 4. To try the full workflow, create the example sphere below or use your own clean triangular OBJ.

```bash
mkdir -p outputs
python -c 'import trimesh; trimesh.creation.icosphere(subdivisions=3).export("outputs/reference.obj")'
```

## 3. Generate synthetic noise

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

## 4. Denoise the mesh

Give the noisy OBJ to `-i` and choose the denoised OBJ path with `-o`. MeshFuseNet optimizes on the input itself and writes a single denoised OBJ in the input coordinate system.

```bash
python main.py -i outputs/reference_mixed_noise.obj \
  -o outputs/reference_MeshFuseNet.obj --epochs 350 --device cuda:0
```

`--epochs` sets the number of optimization rounds. The default is 350. Change it to a smaller value such as 10 for a quick check of the pipeline.

## 5. Check the exported OBJ

Pass the original noisy OBJ and the denoised OBJ to the checker. It verifies the vertex count, face indices, and winding after input preprocessing.

```bash
python -m check.mesh_checker -i outputs/reference_mixed_noise.obj \
  -o outputs/reference_MeshFuseNet.obj
```
