# MeshFuseNet evaluation

Run these commands from the repository root after installing `requirement.txt`.

## Evaluate one mesh pair

```bash
python -m check.evaluate pair \
  --reference inputs/reference.obj --prediction outputs/denoised.obj
```

Use a corresponding reference and prediction in the same coordinate system. OBJ and PLY meshes are supported. Face rows and vertex indices must correspond so each triangle can be compared with its reference triangle. Face normals are computed from the triangle coordinates and winding.

- **Theta** is the mean face-normal angular error in degrees in Eq. (30). The implementation computes the angle between the two normals using their cross and dot products.
- **Gamma** is the larger of the two mean directed nearest-vertex distances divided by the reference bounding-box diagonal in Eq. (31). `gamma_x1e3` applies the manuscript's display factor of 1,000.

## Evaluate a batch

Create a UTF-8 CSV with one row per sample, noise type, and method. Paths may be absolute or relative to the CSV. For a given sample and noise type, all methods must use the same reference. The rows below illustrate the format.

```csv
sample_id,noise_type,method,reference,prediction
sample_01,gaussian,Noisy input,meshes/sample_01_ref.obj,meshes/sample_01_gaussian.obj
sample_01,gaussian,MeshFuseNet,meshes/sample_01_ref.obj,outputs/sample_01_meshfusenet.obj
sample_01,gaussian,OrthoTVNet,meshes/sample_01_ref.obj,outputs/sample_01_orthotvnet.obj
```

```bash
python -m check.evaluate batch --manifest pairs.csv --output outputs/evaluation \
  --noisy-method "Noisy input" --compare MeshFuseNet OrthoTVNet
```

- `scores.csv` lists both metrics for every mesh pair.
- `summary.csv` reports the mean and sample standard deviation by noise type and method. The standard deviation is blank for a group with one sample. `--noisy-method` adds percentage reductions relative to matched noisy inputs. Reduction is blank when the noisy input mean is zero.
- `significance.csv` reports the two-sided paired Wilcoxon signed-rank tests requested by `--compare`. The tests pair meshes by sample ID within each noise condition and apply Holm correction jointly across both metrics and the included conditions. Identical paired values receive a p-value of 1. The file contains only its header when `--compare` is omitted.

Both optional comparisons require identical sample ID sets within each noise type. Use one manifest per evaluation partition when generating paper summaries. The clinical example ZIP provides meshes for denoising. For quantitative scoring, supply corresponding references for the meshes in your manifest.
