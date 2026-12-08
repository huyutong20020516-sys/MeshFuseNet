import argparse
from pathlib import Path

import numpy as np

from util.mesh import load_mesh, read_triangular_mesh


def main():
    parser = argparse.ArgumentParser(description="Check the output of MeshFuseNet or Impulsive noise")
    parser.add_argument("-i", "--input", required=True, type=Path)
    parser.add_argument("-o", "--output", required=True, type=Path)
    parser.add_argument("--impulsive", action="store_true", help="Compare with the normalized reference")
    args = parser.parse_args()

    try:
        vertices, faces = read_triangular_mesh(args.output)
        if args.impulsive:
            reference, input_faces = read_triangular_mesh(args.input)
        else:
            reference, input_faces = read_triangular_mesh(args.input)
            if vertices.shape != reference.shape or not np.array_equal(faces, input_faces):
                mesh = load_mesh(args.input)
                reference, input_faces = mesh.x_in, mesh.faces
        if vertices.shape != reference.shape or not np.array_equal(faces, input_faces):
            raise ValueError("The output must preserve vertex count, face indices, and winding")
        if args.impulsive:
            delta = np.abs(vertices - reference)
            selected = np.any(delta > 1e-7, axis=1)
            if int(selected.sum()) != len(vertices) // 10 or delta.max() > 0.05 + 1e-7:
                raise ValueError("Impulsive noise must affect 10% of vertices within the per-axis bounds")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Verified {len(vertices):,} vertices and {len(faces):,} faces")


if __name__ == "__main__":
    main()
