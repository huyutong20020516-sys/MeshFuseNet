import argparse
from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from util.mesh import (
    area_weighted_vertex_normals,
    export_mesh,
    read_triangular_mesh,
    sample_seed,
    unit_sphere,
)


NOISE_LEVELS = {"gaussian": 0.15, "impulsive": 0.05, "mixed": 0.10}


def _noise_rng(master_seed, sample_id, noise_type, stream="noise"):
    return np.random.default_rng(sample_seed(master_seed, sample_id, noise_type, stream))


def gaussian_noise(v_r, n_r, noise_level, rng):
    noise = rng.normal(loc=0, scale=noise_level, size=(len(v_r), 1))
    return v_r + n_r * noise


def _add_impulses(vertices, count, amplitude, rng):
    selected = rng.choice(len(vertices), count, replace=False)
    m_I = np.zeros(len(vertices), dtype=bool)
    m_I[selected] = True
    v_n = vertices.copy()
    v_n[selected] += rng.uniform(-amplitude, amplitude, size=(count, 3))
    return v_n, m_I


def impulsive_noise(v_r, sample_id, master_seed=42, noise_level=NOISE_LEVELS["impulsive"]):
    rng = _noise_rng(master_seed, sample_id, "impulsive")
    return _add_impulses(v_r, len(v_r) // 10, noise_level, rng)


def mixed_noise(v_r, n_r, sample_id, master_seed=42, noise_level=NOISE_LEVELS["mixed"]):
    gaussian_rng = _noise_rng(master_seed, sample_id, "mixed", "gaussian")
    impulsive_rng = _noise_rng(master_seed, sample_id, "mixed", "impulsive")
    v_gaussian = gaussian_noise(v_r, n_r, noise_level, gaussian_rng)
    impulse_amplitude = noise_level * (0.04 / NOISE_LEVELS["mixed"])
    return _add_impulses(v_gaussian, len(v_r) // 20, impulse_amplitude, impulsive_rng)


def _vertex_normals(vertices, faces):
    a, b, c = vertices[faces].transpose(1, 0, 2)
    face_cross = np.cross(b - a, c - a)
    return area_weighted_vertex_normals(face_cross, faces, len(vertices))


def main(argv=None, *, default_noise="gaussian"):
    parser = argparse.ArgumentParser(description="MeshFuseNet synthetic noise generation")
    parser.add_argument("-i", "--input", required=True, type=Path, help="Reference OBJ or PLY")
    parser.add_argument("-o", "--output", type=Path, help="Noisy OBJ or PLY")
    parser.add_argument("--noise", choices=tuple(NOISE_LEVELS), default=default_noise)
    parser.add_argument(
        "--level", type=float,
        help="Gaussian standard deviation, impulsive per-axis amplitude, or mixed noise strength",
    )
    parser.add_argument("--reference-output", type=Path, help="Export the normalized reference")
    parser.add_argument("--sample-id", help="Stable sample ID, defaulting to the reference file stem")
    parser.add_argument("--seed", type=int, default=42, help="Master seed")
    args = parser.parse_args(argv)

    level = NOISE_LEVELS[args.noise] if args.level is None else args.level
    if not np.isfinite(level) or level < 0:
        parser.error("noise level must be finite and nonnegative")

    output = args.output or Path("outputs") / f"{args.input.stem}_{args.noise}_noise.obj"
    outputs = [output]
    if args.reference_output is not None:
        outputs.append(args.reference_output)
    if any(path.suffix.lower() not in {".obj", ".ply"} for path in outputs):
        parser.error("outputs must be OBJ or PLY files")
    if len({path.resolve() for path in [args.input, *outputs]}) != 1 + len(outputs):
        parser.error("choose distinct input, noisy output, and reference output paths")

    try:
        vertices, faces = read_triangular_mesh(args.input)
        v_r, _, _ = unit_sphere(vertices)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    sample_id = args.sample_id or args.input.stem
    n_r = _vertex_normals(v_r, faces)
    impulse_mask = None
    if args.noise == "gaussian":
        rng = _noise_rng(args.seed, sample_id, "gaussian")
        v_n = gaussian_noise(v_r, n_r, level, rng)
    elif args.noise == "impulsive":
        v_n, impulse_mask = impulsive_noise(v_r, sample_id, args.seed, level)
    else:
        v_n, impulse_mask = mixed_noise(v_r, n_r, sample_id, args.seed, level)

    output.parent.mkdir(parents=True, exist_ok=True)
    export_mesh(output, v_n, faces, _vertex_normals(v_n, faces))
    if args.reference_output is not None:
        args.reference_output.parent.mkdir(parents=True, exist_ok=True)
        export_mesh(args.reference_output, v_r, faces, n_r)

    if impulse_mask is not None:
        print(f"Impulse component selected {impulse_mask.sum():,} of {len(v_r):,} vertices")
    print(f"{args.noise.capitalize()} noise: {output}")


if __name__ == "__main__":
    main()
