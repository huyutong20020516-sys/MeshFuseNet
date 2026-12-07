import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from util.graph import graph_batches
from util.loss import overall_loss
from util.mesh import export_mesh, load_mesh, sample_seed
from util.networks import MeshFuseNet


@dataclass(frozen=True)
class Settings:
    epochs: int = 350
    learning_rate: float = 0.01
    batch_size: int = 16
    levels: int = 3
    channels: int = 128
    groups: int = 4
    K_max: int = 8
    dropout: float = 0.1
    lambda_weights: tuple = (5.0, 2.0, 4.5, 3.5, 3.0, 1.5)
    tau: float = 1.0
    patch_size: int = 512
    bnf_iterations: int = 5


def optimize(mesh, settings, device, seed):
    torch.manual_seed(seed)
    batches = list(graph_batches(
        mesh, settings.batch_size, settings.patch_size, settings.levels,
        settings.tau, settings.K_max, device
    ))
    print(f"MeshFuseNet | {device} | {len(mesh.x_in):,} vertices | "
          f"{len(mesh.faces):,} faces | {len(batches)} batches", flush=True)
    model = MeshFuseNet(
        channels=settings.channels, groups=settings.groups, levels=settings.levels,
        dropout=settings.dropout
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=settings.learning_rate, betas=(0.9, 0.999), eps=1e-8
    )
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    for epoch in range(1, settings.epochs + 1):
        model.train()
        totals = np.zeros(7)
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                x_out, vertex_normals = model(batch)
            loss, terms = overall_loss(
                x_out, vertex_normals, batch, settings.lambda_weights, settings.bnf_iterations
            )
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Nonfinite MeshFuseNet loss at epoch {epoch}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            totals += torch.stack((loss, *terms.values())).detach().cpu().numpy()
        if epoch == 1 or epoch % 10 == 0 or epoch == settings.epochs:
            means = totals / len(batches)
            values = " ".join(f"{name}={value:.6g}" for name, value in zip(terms, means[1:]))
            print(f"Epoch {epoch}/{settings.epochs} L={means[0]:.6g} {values}", flush=True)

    model.eval()
    x_out = np.empty_like(mesh.x_in)
    n_out = np.empty_like(mesh.x_in)
    with torch.inference_mode():
        for batch in batches:
            x_batch, n_batch = model(batch)
            x_out[batch.output_vertices] = x_batch[batch.vertex_mask].cpu().numpy()
            n_out[batch.output_vertices] = n_batch[batch.vertex_mask].cpu().numpy()
    if not np.isfinite(x_out).all() or not np.isfinite(n_out).all():
        raise FloatingPointError("MeshFuseNet produced nonfinite vertices or normals")
    return x_out, n_out, model


def main(argv=None):
    defaults = Settings()
    parser = argparse.ArgumentParser(description="MeshFuseNet self-supervised dental mesh denoising")
    parser.add_argument("-i", "--input", type=Path, required=True,
                        help="Noisy OBJ/PLY, or a directory containing one *_noise.obj")
    parser.add_argument("-o", "--output", type=Path, help="Output OBJ or PLY")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--gpu", type=int, default=0, help="CUDA device index used with --device auto")
    parser.add_argument("--epochs", "--iter", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--patch-size", type=int, default=defaults.patch_size,
                        help="Number of core vertices per local subgraph")
    parser.add_argument("--tau", type=float, default=defaults.tau,
                        help="Maximum within-clique mean-curvature difference on the normalized mesh")
    parser.add_argument("--bnf-iterations", type=int, default=defaults.bnf_iterations)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-id", help="Stable sample ID used to derive the initialization seed")
    parser.add_argument("--noise-type", default="input")
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch_size, args.patch_size, args.bnf_iterations) < 1:
        parser.error("epochs, batch size, patch size, and BNF iterations must be positive")
    if not np.isfinite(args.tau) or args.tau <= 0:
        parser.error("tau must be finite and positive")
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
    if output.suffix.lower() not in {".obj", ".ply"}:
        parser.error("output must have an .obj or .ply extension")
    if output.resolve() == args.input.resolve():
        parser.error("choose an output path distinct from the input")
    if args.input.is_dir() and output.resolve() in {
        p.resolve() for p in args.input.glob("*_noise.obj")
    }:
        parser.error("choose an output path distinct from the input")
    try:
        mesh = load_mesh(args.input)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    settings = Settings(
        epochs=args.epochs, batch_size=args.batch_size, patch_size=args.patch_size,
        tau=args.tau, bnf_iterations=args.bnf_iterations
    )
    seed = sample_seed(args.seed, args.sample_id or args.input.stem, args.noise_type, "model")
    x_out, normals, model = optimize(mesh, settings, device, seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    export_mesh(output, x_out * mesh.radius + mesh.center, mesh.faces, normals)
    checkpoint = output.with_suffix(".pt")
    torch.save({
        "model": "MeshFuseNet",
        "settings": asdict(settings),
        "seed": seed,
        "state_dict": {name: value.cpu() for name, value in model.state_dict().items()},
    }, checkpoint)
    print(f"MeshFuseNet mesh: {output}\nMeshFuseNet parameters: {checkpoint}", flush=True)


if __name__ == "__main__":
    main()
