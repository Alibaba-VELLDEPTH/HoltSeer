#!/usr/bin/env python
"""Evaluate paired RGB PNG images with standard PSNR, SSIM and LPIPS-Alex."""

import argparse
import csv
import json
import math
from pathlib import Path

from holtseer.io import versions, write_json


def read_pair(reference, candidate):
    runs = [
        json.loads((p / "run.json").read_text(encoding="utf-8")) for p in (reference, candidate)
    ]
    if any(r.get("status") != "completed" for r in runs):
        raise ValueError("Both runs must be completed")
    if runs[0].get("method") != "original":
        raise ValueError("Reference must be an original/full-compute run")
    if runs[0]["prompts"] != runs[1]["prompts"]:
        raise ValueError("Prompt pairing differs")
    for key in (
        "model",
        "model_path",
        "seed",
        "steps",
        "height",
        "width",
        "generator_device",
        "guidance_scale",
        "true_cfg_scale",
        "negative_prompt",
        "max_sequence_length",
    ):
        if runs[0]["config"].get(key) != runs[1]["config"].get(key):
            raise ValueError(f"Generation configurations differ: {key}")
    files = [
        {p.stem: p for p in (root / "images").glob("*.png")} for root in (reference, candidate)
    ]
    if not files[0] or set(files[0]) != set(files[1]) or set(files[0]) != set(runs[0]["prompts"]):
        raise ValueError("Images must exactly match the prompt IDs in both run manifests")
    return runs, [(key, files[0][key], files[1][key]) for key in sorted(files[0])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference",
        required=True,
        type=Path,
        help="Run directory containing run.json and images/",
    )
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    runs, pairs = read_pair(args.reference, args.candidate)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Use an empty metric output directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    import lpips
    import numpy as np
    import torch
    from PIL import Image
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    metric = lpips.LPIPS(net="alex", version="0.1").eval().to(args.device)
    rows = []
    for name, ref_file, candidate_file in pairs:
        with Image.open(ref_file) as image:
            reference = np.asarray(image.convert("RGB"))
        with Image.open(candidate_file) as image:
            candidate = np.asarray(image.convert("RGB"))
        if reference.shape != candidate.shape:
            raise ValueError(f"Image dimensions differ: {name}")

        def tensor(array):
            return (
                torch.from_numpy(array.copy()).permute(2, 0, 1).unsqueeze(0).float().to(args.device)
                / 127.5
                - 1
            )

        with torch.inference_mode():
            distance = metric(tensor(reference), tensor(candidate)).item()
        row = {
            "id": name,
            "psnr_db": float(peak_signal_noise_ratio(reference, candidate, data_range=255)),
            "ssim": float(
                structural_similarity(reference, candidate, data_range=255, channel_axis=-1)
            ),
            "lpips": float(distance),
        }
        rows.append(row)
        print(f"{len(rows)}/{len(pairs)} {name}", flush=True)
    with (args.output_dir / "per_image_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {key: sum(r[key] for r in rows) / len(rows) for key in ("psnr_db", "ssim", "lpips")}
    # JSON has no Infinity literal. CSV keeps the ordinary mathematical value.
    summary = {k: v if math.isfinite(v) else str(v) for k, v in summary.items()}
    summary.update(images=len(rows), versions=versions(), lpips_network="alex", lpips_version="0.1")
    if all(r.get("mean_latency_s", 0) > 0 for r in runs):
        summary["reference_latency_s"] = runs[0]["mean_latency_s"]
        summary["candidate_latency_s"] = runs[1]["mean_latency_s"]
        comparable = all(
            runs[0].get(k) == runs[1].get(k)
            for k in ("gpu", "cpu_offload", "versions", "dtype", "timer", "warmup_runs")
        )
        summary["timing_comparable"] = comparable
        if comparable:
            summary["speedup"] = runs[0]["mean_latency_s"] / runs[1]["mean_latency_s"]
    write_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
