#!/usr/bin/env python
"""Run paired FLUX.1-dev or Qwen-Image experiments on a single CUDA GPU."""

import argparse
import importlib
import json
import time
import types
from pathlib import Path

from holtseer.io import load_prompts, prepare_output, prompt_digest, versions, write_json


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/flux.yaml")
    parser.add_argument("--model-path")
    prompts = parser.add_mutually_exclusive_group(required=True)
    prompts.add_argument("--prompt")
    prompts.add_argument("--prompt-file")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--method", choices=["original", "holt", "reuse"], default="holt")
    for name in ("N", "K", "steps", "seed", "height", "width", "warmup-runs", "Fn", "Bn"):
        parser.add_argument(f"--{name}", type=int, default=None)
    for name in ("alpha", "beta", "gamma"):
        parser.add_argument(f"--{name}", type=float, default=None)
    parser.add_argument(
        "--cpu-offload", action="store_true", help="Reduce VRAM; changes the timing baseline"
    )
    args = parser.parse_args()
    import yaml

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or cfg.get("model") not in {"flux", "qwen_image"}:
        parser.error("Config must be a mapping with model: flux or qwen_image")
    for key in (
        "N",
        "K",
        "steps",
        "seed",
        "height",
        "width",
        "warmup_runs",
        "Fn",
        "Bn",
        "alpha",
        "beta",
        "gamma",
    ):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    if args.model_path:
        cfg["model_path"] = args.model_path
    if any(
        not isinstance(cfg[k], int) or cfg[k] < 1 for k in ("steps", "height", "width", "N", "K")
    ):
        parser.error("Steps, dimensions, N and K must be positive integers")
    if cfg.get("warmup_runs", 1) < 0 or cfg["seed"] < 0:
        parser.error("warmup-runs and seed must be nonnegative")
    if cfg["height"] % 16 or cfg["width"] % 16:
        parser.error("Image dimensions must be divisible by 16")
    return args, cfg


def main():
    args, cfg = parse_args()
    prompts = load_prompts(args.prompt, args.prompt_file)
    suffix = cfg.get("prompt_suffix", "")
    prompts = [(name, text + suffix) for name, text in prompts]
    import diffusers
    import torch

    if diffusers.__version__ != "0.35.2":
        raise RuntimeError("These adapters target diffusers==0.35.2; install environment.yaml")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for these BF16 model configurations")
    out = prepare_output(args.output_dir)
    device = "cuda:0"
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This configuration requires BF16-capable CUDA hardware")
    if args.method == "original":
        pipe_cls = diffusers.FluxPipeline if cfg["model"] == "flux" else diffusers.QwenImagePipeline
    else:
        mod = importlib.import_module(f"adapters.{cfg['model']}.pipeline")
        pipe_cls = mod.MyFluxPipeline if cfg["model"] == "flux" else mod.MyQwenimagePipeline
    pipe = pipe_cls.from_pretrained(cfg["model_path"], torch_dtype=torch.bfloat16)
    manager = None
    if args.method != "original":
        cache_cls = importlib.import_module(f"adapters.{cfg['model']}.cache").CacheManager
        manager = cache_cls(
            approximate_method=args.method,
            N=cfg["N"],
            cache_window=cfg["K"],
            alpha=cfg["alpha"],
            beta=cfg["beta"],
            gamma=cfg["gamma"],
            Fn=cfg["Fn"],
            Bn=cfg["Bn"],
            num_inference_steps=cfg["steps"],
            max_warmup_steps=cfg["warmup_steps"],
            warmup_interval=cfg["warmup_interval"],
        )
        pipe.transformer.cache_manager = manager
        forward = importlib.import_module(f"adapters.{cfg['model']}.forward").MyCacheForward
        pipe.transformer.forward = types.MethodType(forward, pipe.transformer)
    if args.cpu_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    metadata = {
        "status": "running",
        "config": cfg,
        "method": args.method,
        "cpu_offload": args.cpu_offload,
        "versions": versions(),
        "gpu": torch.cuda.get_device_name(0),
        "dtype": "bfloat16",
        "prompt_sha256": prompt_digest(prompts),
        "prompts": dict(prompts),
        "timer": "CUDA-synchronized pipeline call: text encoding, denoising, decode; excludes loading and image IO",
        "warmup_runs": cfg.get("warmup_runs", 1),
    }
    write_json(out / "run.json", metadata)

    def generate(text):
        options = dict(
            prompt=text,
            height=cfg["height"],
            width=cfg["width"],
            num_inference_steps=cfg["steps"],
            generator=torch.Generator(device=cfg["generator_device"]).manual_seed(cfg["seed"]),
            max_sequence_length=cfg.get("max_sequence_length", 512),
        )
        if cfg["model"] == "flux":
            options["guidance_scale"] = cfg["guidance_scale"]
        else:
            options["true_cfg_scale"] = cfg.get("true_cfg_scale", 1.0)
            options["negative_prompt"] = cfg.get("negative_prompt")
        with torch.inference_mode():
            return pipe(**options).images[0]

    try:
        for _ in range(cfg.get("warmup_runs", 1)):
            generate(prompts[0][1])
        records = []
        for name, text in prompts:
            torch.cuda.synchronize()
            started = time.perf_counter()
            image = generate(text)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            image.save(out / "images" / f"{name}.png")
            record = {"id": name, "seconds": seconds, "seed": cfg["seed"]}
            if manager is not None:
                record["compute_steps"] = manager.summary["compute_step"].copy()
                if manager.current_step != cfg["steps"]:
                    raise RuntimeError("Unexpected number of denoising calls")
            records.append(record)
            with (out / "timings.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            write_json(
                out / "progress.json",
                {"completed": len(records), "total": len(prompts), "last": record},
            )
            print(f"{len(records)}/{len(prompts)}  {name}  {seconds:.3f}s", flush=True)
        metadata["status"] = "completed"
        metadata["mean_latency_s"] = sum(r["seconds"] for r in records) / len(records)
        metadata["completed_images"] = len(records)
        write_json(out / "run.json", metadata)
    except Exception as error:
        metadata.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(out / "run.json", metadata)
        raise


if __name__ == "__main__":
    main()
