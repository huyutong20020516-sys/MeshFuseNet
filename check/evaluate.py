import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import wilcoxon

from util.mesh import read_triangular_mesh


PAIR_COLUMNS = ("sample_id", "noise_type", "method", "reference", "prediction")
METRICS = ("theta_deg", "gamma")
SUMMARY_COLUMNS = (
    "noise_type", "method", "n", "theta_mean_deg", "theta_std_deg", "gamma_mean",
    "gamma_std", "gamma_mean_x1e3", "gamma_std_x1e3", "theta_reduction_pct", "gamma_reduction_pct",
)
TEST_COLUMNS = ("noise_type", "method", "baseline", "metric", "n_pairs", "statistic", "p_value", "p_holm")


def face_normals(vertices, faces):
    a, b, c = vertices[faces].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    lengths = np.linalg.norm(cross, axis=1)
    if np.any(lengths == 0) or not np.isfinite(lengths).all():
        raise ValueError("Face normals require nondegenerate triangles")
    return cross / lengths[:, None]


def theta(V_gt, F_gt, V_pre, F_pre):
    if len(V_gt) != len(V_pre) or not np.array_equal(np.sort(F_gt, axis=1), np.sort(F_pre, axis=1)):
        raise ValueError("Theta requires matching vertex indices and corresponding face rows")
    n_gt = face_normals(V_gt, F_gt)
    n_pre = face_normals(V_pre, F_pre)
    cosine = np.einsum("ij,ij->i", n_gt, n_pre)
    sine = np.linalg.norm(np.cross(n_gt, n_pre), axis=1)
    return float(np.degrees(np.arctan2(sine, cosine)).mean())


def d_avg(V_A, V_B):
    return float(cKDTree(V_B).query(V_A, k=1)[0].mean())


def gamma(V_gt, V_pre):
    D_gt = float(np.linalg.norm(np.ptp(V_gt, axis=0)))
    if D_gt <= 0 or not np.isfinite(D_gt):
        raise ValueError("Gamma requires a finite, positive reference bounding-box diagonal")
    return max(d_avg(V_gt, V_pre), d_avg(V_pre, V_gt)) / D_gt


def evaluate_pair(reference, prediction):
    V_gt, F_gt = read_triangular_mesh(reference)
    V_pre, F_pre = read_triangular_mesh(prediction)
    theta_deg = theta(V_gt, F_gt, V_pre, F_pre)
    distance = gamma(V_gt, V_pre)
    if not np.isfinite((theta_deg, distance, 1000 * distance)).all():
        raise ValueError("The metric calculation produced a nonfinite value")
    return {"theta_deg": theta_deg, "gamma": distance, "gamma_x1e3": 1000 * distance}


def read_manifest(path):
    pairs = []
    seen = set()
    references = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not set(PAIR_COLUMNS).issubset(reader.fieldnames):
            raise ValueError(f"Manifest columns required: {', '.join(PAIR_COLUMNS)}")
        for row in reader:
            values = [str(row.get(column) or "").strip() for column in PAIR_COLUMNS]
            if not all(values):
                raise ValueError(f"Manifest line {reader.line_num} contains an empty required field")
            sample, noise, method, reference, prediction = values
            key = (sample, noise, method)
            if key in seen:
                raise ValueError(f"Duplicate sample, noise, and method at manifest line {reader.line_num}: {key}")
            seen.add(key)
            ref = (path.parent / reference).resolve()
            result = (path.parent / prediction).resolve()
            if references.setdefault((sample, noise), ref) != ref:
                raise ValueError(f"Methods for {sample!r} and {noise!r} must use the same reference")
            pairs.append((key, ref, result))
    if not pairs:
        raise ValueError("The manifest has no mesh pairs")
    return pairs


def matched_pairs(groups, noise, method, baseline):
    group = groups.get((noise, method))
    control = groups.get((noise, baseline))
    if not group or not control or group.keys() != control.keys():
        raise ValueError(f"{method!r} and {baseline!r} require the same sample IDs for {noise!r}")
    return group, control


def summarize(groups, noisy_method):
    rows = []
    for (noise, method), group in sorted(groups.items()):
        angles = [score["theta_deg"] for score in group.values()]
        distances = [score["gamma"] for score in group.values()]
        count = len(group)
        theta_mean, gamma_mean = mean(angles), mean(distances)
        theta_std = stdev(angles) if count > 1 else None
        gamma_std = stdev(distances) if count > 1 else None
        row = dict(
            noise_type=noise, method=method, n=count,
            theta_mean_deg=theta_mean, theta_std_deg=theta_std,
            gamma_mean=gamma_mean, gamma_std=gamma_std, gamma_mean_x1e3=1000 * gamma_mean,
            gamma_std_x1e3=1000 * gamma_std if gamma_std is not None else None,
        )
        if noisy_method is not None:
            _, control = matched_pairs(groups, noise, method, noisy_method)
            for metric, current, column in zip(
                METRICS, (theta_mean, gamma_mean), ("theta_reduction_pct", "gamma_reduction_pct")
            ):
                input_mean = mean(score[metric] for score in control.values())
                row[column] = 100 * (input_mean - current) / input_mean if input_mean else None
        rows.append(row)
    return rows


def paired_tests(groups, method, baseline):
    if method == baseline:
        raise ValueError("Choose two different methods for the paired test")
    noises = sorted({noise for noise, name in groups if name in (method, baseline)})
    if not noises:
        raise ValueError("Neither comparison method appears in the manifest")
    rows = []
    for noise in noises:
        group, control = matched_pairs(groups, noise, method, baseline)
        for metric in METRICS:
            delta = np.array([group[sample][metric] - control[sample][metric] for sample in sorted(group)])
            if np.any(delta):
                test = wilcoxon(delta, zero_method="wilcox", alternative="two-sided", method="auto")
                statistic, p_value = float(test.statistic), float(test.pvalue)
            else:
                statistic, p_value = 0.0, 1.0
            rows.append(dict(
                noise_type=noise, method=method, baseline=baseline, metric=metric,
                n_pairs=len(group), statistic=statistic, p_value=p_value,
            ))
    adjusted = 0.0
    for index, row in enumerate(sorted(rows, key=lambda item: item["p_value"])):
        adjusted = min(1.0, max(adjusted, (len(rows) - index) * row["p_value"]))
        row["p_holm"] = adjusted
    return rows


def evaluate_batch(manifest, output, noisy_method, comparison):
    scores = []
    groups = defaultdict(dict)
    for (sample, noise, method), reference, prediction in read_manifest(manifest):
        try:
            result = evaluate_pair(reference, prediction)
        except (OSError, ValueError, IndexError) as error:
            raise ValueError(f"{sample} / {noise} / {method}: {error}") from error
        groups[noise, method][sample] = result
        scores.append(dict(
            sample_id=sample, noise_type=noise, method=method,
            reference=str(reference), prediction=str(prediction), **result,
        ))
    summary = summarize(groups, noisy_method)
    significance = paired_tests(groups, *comparison) if comparison is not None else []
    reports = (
        ("scores.csv", PAIR_COLUMNS + METRICS + ("gamma_x1e3",), scores),
        ("summary.csv", SUMMARY_COLUMNS, summary),
        ("significance.csv", TEST_COLUMNS, significance),
    )
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as staging:
        for name, columns, rows in reports:
            with (Path(staging) / name).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)
        for name, _, _ in reports:
            (Path(staging) / name).replace(output / name)
    print(f"Evaluated {len(scores)} mesh pairs. Reports written to {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate MeshFuseNet using theta and gamma")
    commands = parser.add_subparsers(dest="command", required=True)
    pair = commands.add_parser("pair", help="Evaluate one reference and prediction")
    pair.add_argument("--reference", type=Path, required=True)
    pair.add_argument("--prediction", type=Path, required=True)
    batch = commands.add_parser("batch", help="Evaluate the mesh pairs in a CSV manifest")
    batch.add_argument("--manifest", type=Path, required=True)
    batch.add_argument("-o", "--output", type=Path, default=Path("outputs/evaluation"))
    batch.add_argument("--noisy-method", help="Method name of the noisy input for relative reductions")
    batch.add_argument("--compare", nargs=2, metavar=("METHOD", "BASELINE"),
                       help="Run paired Wilcoxon tests with Holm correction")
    args = parser.parse_args(argv)
    try:
        if args.command == "pair":
            print(json.dumps(evaluate_pair(args.reference, args.prediction), indent=2, allow_nan=False))
        else:
            evaluate_batch(args.manifest, args.output, args.noisy_method, args.compare)
    except (OSError, ValueError, IndexError, csv.Error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
