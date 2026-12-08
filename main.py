import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from util.datamaker import create_dataset, input_paths
from util.loss import overall_loss
from util.mesh import area_weighted_vertex_normals, export_mesh, sample_seed
from util.networks import MeshFuseNet
from util.preview import save_preview


def get_parser():
    parser = argparse.ArgumentParser(description="MeshFuseNet self-supervised mesh denoising")
    parser.add_argument("-i", "--input", required=True, type=Path, help="Noisy OBJ/PLY or its directory")
    parser.add_argument("-o", "--output", type=Path, help="Denoised OBJ")
    parser.add_argument("--smooth", type=Path, help="Matching smoothed initialization")
    parser.add_argument("--epochs", "--iter", type=int, default=350)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--training-mode", choices=("real", "synthetic"), default="real")
    parser.add_argument("--pos-lr", "--pos_lr", type=float, default=0.01)
    parser.add_argument("--norm-lr", "--norm_lr", type=float, default=0.01)
    for index in range(1, 6):
        parser.add_argument(f"--k{index}", type=float)
    parser.add_argument("--grad-clip", "--grad_crip", type=float, default=0.8)
    parser.add_argument("--bnf-iterations", "--bnfloop", type=int)
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-id")
    parser.add_argument("--noise-type", default="input")
    parser.add_argument("--preview", action=argparse.BooleanOptionalAction, default=True)
    return parser


def optimize(dataset, args, device, seed):
    torch.manual_seed(seed)
    model = MeshFuseNet().to(device)
    optimizer_pos = torch.optim.Adam(model.mmpd.parameters(), lr=args.pos_lr)
    optimizer_norm = torch.optim.Adam(model.lge_n.parameters(), lr=args.norm_lr)
    defaults = (3.0, 0.0, 3.0, 4.0, 2.0) if args.training_mode == "real" else (3.0, 4.0, 4.0, 4.0, 1.0)
    overrides = (args.k1, args.k2, args.k3, args.k4, args.k5)
    weights = tuple(default if value is None else value for value, default in zip(overrides, defaults, strict=True))
    iterations = args.bnf_iterations if args.bnf_iterations is not None else (5 if args.training_mode == "real" else 1)

    print(f"MeshFuseNet | {device} | {len(dataset.x_pos):,} vertices | {len(dataset.faces):,} faces", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer_pos.zero_grad(set_to_none=True)
        optimizer_norm.zero_grad(set_to_none=True)
        pos, vertex_normals = model(dataset)
        normals = F.normalize(vertex_normals[dataset.faces].mean(dim=1), dim=1)
        loss, terms = overall_loss(pos, normals, dataset, weights, iterations, epoch)
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"Nonfinite MeshFuseNet loss at epoch {epoch}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.lge_n.parameters(), args.grad_clip)
        optimizer_pos.step()
        optimizer_norm.step()

        if epoch == 1 or epoch % 25 == 0 or epoch == args.epochs:
            values = " ".join(f"{name}={value.item():.6g}" for name, value in terms.items())
            print(f"Epoch {epoch}/{args.epochs} L={loss.item():.6g} {values}", flush=True)

    model.eval()
    with torch.inference_mode():
        positions = model.mmpd(dataset).cpu().numpy()
    if not np.isfinite(positions).all():
        raise FloatingPointError("MeshFuseNet produced nonfinite positions")
    return positions.astype(np.float64) * dataset.scale + dataset.center


def main(argv=None):
    parser = get_parser()
    args = parser.parse_args(argv)
    if args.epochs < 1 or (args.bnf_iterations is not None and args.bnf_iterations < 1):
        parser.error("epochs and bilateral filtering iterations must be positive")
    if any(not np.isfinite(x) or x <= 0 for x in (args.pos_lr, args.norm_lr, args.grad_clip, args.tau)):
        parser.error("learning rates, gradient clip and tau must be finite and positive")
    if any(x is not None and (not np.isfinite(x) or x < 0) for x in (args.k1, args.k2, args.k3, args.k4, args.k5)):
        parser.error("loss weights must be finite and nonnegative")
    device_name = args.device
    if device_name == "auto":
        device_name = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    try:
        device = torch.device(device_name)
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
    if device.type not in {"cpu", "cuda"}:
        parser.error("device must be auto, cpu, cuda, or cuda:N")
    if device.type == "cuda" and (
        not torch.cuda.is_available() or (device.index is not None and device.index >= torch.cuda.device_count())
    ):
        parser.error(f"{device} is unavailable in this PyTorch installation")

    output = args.output or Path("outputs") / f"{args.input.stem}_MeshFuseNet.obj"
    if output.suffix.lower() != ".obj":
        parser.error("output must have an .obj extension")
    try:
        noisy, smooth = input_paths(args.input, args.smooth)
        inputs = {path.resolve() for path in (noisy, smooth) if path is not None}
        if output.resolve() in inputs:
            parser.error("choose an output path distinct from the inputs")
        dataset = create_dataset(noisy, smooth, device, tau=args.tau)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Noisy input: {noisy}", flush=True)
    print(f"Smoothed initialization: {smooth if smooth is not None else '30 uniform Laplacian steps'}", flush=True)
    seed = sample_seed(args.seed, args.sample_id or args.input.stem, args.noise_type, "model")
    vertices = optimize(dataset, args, device, seed)
    faces = dataset.faces.cpu().numpy()
    a, b, c = vertices[faces].transpose(1, 0, 2)
    normals = area_weighted_vertex_normals(np.cross(b - a, c - a), faces, len(vertices))
    output.parent.mkdir(parents=True, exist_ok=True)
    export_mesh(output, vertices, faces, normals)
    print(f"MeshFuseNet mesh: {output}", flush=True)
    if args.preview:
        preview = output.with_suffix(".png")
        save_preview(preview, vertices, faces)
        print(f"MeshFuseNet preview: {preview}", flush=True)


if __name__ == "__main__":
    main()
