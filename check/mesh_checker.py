import argparse
from pathlib import Path

import numpy as np
import torch

from util.mesh import load_mesh, read_triangular_mesh
from util.networks import MeshFuseNet


def main():
    parser = argparse.ArgumentParser(description="Check the output of MeshFuseNet or Impulsive noise")
    parser.add_argument("-i", "--input", required=True, type=Path)
    parser.add_argument("-o", "--output", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--impulsive", action="store_true", help="Compare with the normalized reference")
    args = parser.parse_args()

    try:
        vertices, faces = read_triangular_mesh(args.output)
        if args.impulsive:
            reference, input_faces = read_triangular_mesh(args.input)
        else:
            mesh = load_mesh(args.input)
            reference, input_faces = mesh.x_in, mesh.faces
        if vertices.shape != reference.shape or not np.array_equal(faces, input_faces):
            raise ValueError("The output must preserve vertex count, face indices, and winding")
        if args.impulsive:
            delta = np.abs(vertices - reference)
            selected = np.any(delta > 1e-7, axis=1)
            if int(selected.sum()) != len(vertices) // 10 or delta.max() > 0.05 + 1e-7:
                raise ValueError("Impulsive noise must affect 10% of vertices within the per-axis bounds")
        if args.checkpoint:
            checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            settings = checkpoint["settings"]
            if checkpoint["model"] != "MeshFuseNet":
                raise ValueError("Expected a MeshFuseNet checkpoint")
            model = MeshFuseNet(**{key: settings[key] for key in ("channels", "groups", "levels", "dropout")})
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
                raise ValueError("Checkpoint contains nonfinite parameters")
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Verified {len(vertices):,} vertices and {len(faces):,} faces")
    if args.checkpoint:
        print(f"MeshFuseNet checkpoint loaded from {args.checkpoint}")


if __name__ == "__main__":
    main()
