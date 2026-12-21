#!/usr/bin/env python
"""Single-GPU Wan2.1 T2V-1.3B generation with the supplied Holt adapter."""

import argparse
import json
import sys
import time
import types
from pathlib import Path

from holtseer.io import load_prompts, versions, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/wan21.yaml")
    parser.add_argument("--model-path")
    prompts = parser.add_mutually_exclusive_group(required=True)
    prompts.add_argument("--prompt")
    prompts.add_argument("--prompt-file")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--method", choices=["original", "holt", "reuse"], default="holt")
    for name in ("N", "K", "seed", "steps"):
        parser.add_argument(f"--{name}", type=int)
    parser.add_argument("--t5-cpu", action="store_true")
    parser.add_argument("--offload-model", action="store_true")
    args = parser.parse_args()
    import yaml

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    for key in ("N", "K", "seed", "steps", "model_path"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    if cfg["frames"] < 1 or (cfg["frames"] - 1) % 4:
        parser.error("frames must equal 4n+1")
    if cfg["seed"] < 0 or min(cfg["steps"], cfg["N"], cfg["K"]) < 1:
        parser.error("Use positive steps/N/K and a nonnegative seed")
    if cfg["width"] % 16 or cfg["height"] % 16:
        parser.error("Dimensions must be divisible by 16")
    prompt_list = load_prompts(args.prompt, args.prompt_file)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Use an empty output directory")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Wan2.1 requires a CUDA GPU and flash-attn; see README")
    sys.path.insert(0, str(Path(__file__).parent / "third_party/Wan2.1"))
    from wan import WanT2V
    from wan.configs import WAN_CONFIGS
    from wan.utils.utils import cache_video

    generator = WanT2V(WAN_CONFIGS["t2v-1.3B"], cfg["model_path"], t5_cpu=args.t5_cpu)
    manager = None
    if args.method != "original":
        from adapters.wan21.cache import CacheManager
        from adapters.wan21.forward import fast_forward, fast_generate

        manager = CacheManager(
            N=cfg["N"],
            cache_window=cfg["K"],
            approximate_method=args.method,
            alpha=cfg["alpha"],
            beta=cfg["beta"],
            gamma=cfg["gamma"],
            max_warmup_steps=cfg["warmup_steps"],
            warmup_interval=cfg["warmup_interval"],
            num_inference_steps=cfg["steps"],
        )
        generator.model.cache_manager = manager
        generator.model.forward = types.MethodType(fast_forward, generator.model)
        generator.generate = types.MethodType(fast_generate, generator)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        status="running",
        config=cfg,
        method=args.method,
        versions=versions(),
        prompts=dict(prompt_list),
        gpu=torch.cuda.get_device_name(0),
        t5_cpu=args.t5_cpu,
        offload_model=args.offload_model,
        timer="CUDA-synchronized generation including text encoding and VAE decode, excluding model loading and MP4 writing; no discarded warmup",
    )
    write_json(args.output_dir / "run.json", metadata)
    try:
        for index, (name, text) in enumerate(prompt_list):
            if manager:
                manager.reset(cfg["steps"])
            torch.cuda.synchronize()
            start = time.perf_counter()
            video = generator.generate(
                text,
                size=(cfg["width"], cfg["height"]),
                frame_num=cfg["frames"],
                sampling_steps=cfg["steps"],
                seed=cfg["seed"],
                shift=cfg["shift"],
                guide_scale=cfg["guide_scale"],
                offload_model=args.offload_model,
            )
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            result = cache_video(
                video[None], save_file=str(args.output_dir / f"{name}.mp4"), fps=cfg["fps"], nrow=1
            )
            if result is None:
                raise RuntimeError(f"Failed to write video {name}")
            record = dict(id=name, seconds=seconds)
            if manager:
                record["compute_steps"] = manager.summary["compute_step"].copy()
            with (args.output_dir / "timings.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            write_json(
                args.output_dir / "progress.json",
                dict(completed=index + 1, total=len(prompt_list), last=record),
            )
            print(f"{index + 1}/{len(prompt_list)} {seconds:.3f}s", flush=True)
            del video
        metadata["status"] = "completed"
    except Exception as error:
        metadata.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(args.output_dir / "run.json", metadata)


if __name__ == "__main__":
    main()
