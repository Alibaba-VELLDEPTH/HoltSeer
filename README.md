# HoltSeer

**HoltSeer: Exponential Smoothing for Robust Cache-then-Forecast in Highly Accelerated Diffusion Sampling**

HoltSeer forecasts cached transformer residuals with rolling Holt smoothing. This release supports single-GPU **FLUX.1-dev**, **Qwen-Image**, and **Wan2.1 T2V-1.3B** inference.

## Code layout

All core code lives directly in `holtseer/`:

```text
holtseer/
  cache.py       # Shared cache state and refresh schedule
  flux.py        # FLUX cache, forward pass, and pipeline
  qwen_image.py  # Qwen cache, forward pass, and pipeline
  wan21.py       # Wan cache, forward pass, and generation
  io.py          # Prompts and experiment metadata
```

The root scripts `run_image.py`, `run_video.py`, and `evaluate.py` provide the commands below. Settings, recorded results, and upstream Wan source remain in `configs/`, `results/`, and `third_party/`.

## Installation

Linux, Python 3.11, an NVIDIA GPU with BF16 support, and a driver supporting CUDA 12.8 are required for the supplied configurations.

```bash
conda env create -f environment.yaml
conda activate holtseer
hf auth login  # if needed for gated model access
hf download black-forest-labs/FLUX.1-dev --local-dir weights/FLUX.1-dev
```

Accept the model provider's access conditions before downloading. Checkpoint files are not included. Run the commands below from the repository root. The model modules target **diffusers 0.35.2**; do not upgrade it independently.

## Generate an image

```bash
python run_image.py --config configs/flux.yaml \
  --prompt "A small robot painting a landscape." --output-dir outputs/flux_demo
```

Defaults: 50 steps, seed 42, BF16, N=10, K=3, alpha=0.8, beta=0.3, gamma=0.3. Override settings with `--N`, `--K`, `--gamma`, `--seed`, or `--steps`; use `--model-path` for an existing checkpoint directory. `--cpu-offload` reduces VRAM but changes latency. Each invocation needs a new/empty output directory.

For Qwen-Image, download `Qwen/Qwen-Image` to `weights/Qwen-Image` and use `--config configs/qwen_image.yaml`. The supplied Qwen example retains the source batch script's prompt suffix and disables true CFG; edit its YAML to change these settings. Both baseline and Holt runs use the same prompt processing.

## DrawBench and image metrics

```bash
python run_image.py --config configs/flux.yaml --method original \
  --prompt-file data/DrawBench200.json --output-dir outputs/flux_original
python run_image.py --config configs/flux.yaml --method holt \
  --prompt-file data/DrawBench200.json --output-dir outputs/flux_holt_N10_K3
python evaluate.py --reference outputs/flux_original \
  --candidate outputs/flux_holt_N10_K3 --output-dir outputs/flux_metrics
```

Images, prompts, settings, versions, refresh steps, progress, and CUDA-synchronized per-image latency are recorded. The image runner discards one full pipeline warmup call by default (`--warmup-runs 0` disables it). Timers include text encoding, denoising, and decoding; model loading and image writing are excluded. Use the same GPU, environment, and offload settings for speed comparisons.

The evaluator reports **standard PSNR (dB)**, SSIM, and LPIPS-Alex (v0.1), with strict prompt/seed/image pairing and no resizing. LPIPS downloads pretrained AlexNet weights on first use. Use `--device cuda` to accelerate evaluation. `--method reuse` provides a residual-reuse control with the same refresh schedule; it is not an official TaylorSeer implementation.

## Generate a video

Wan uses a separate environment and FlashAttention build. A CUDA 12.8 toolkit/compiler compatible with PyTorch is needed to build it on Linux.

```bash
conda env create -f environment-wan.yaml
conda activate holtseer-wan
pip install flash-attn==2.8.3 --no-build-isolation
hf download Wan-AI/Wan2.1-T2V-1.3B --local-dir weights/Wan2.1-T2V-1.3B
python run_video.py --config configs/wan21.yaml \
  --prompt "A fox running through a snowy forest." --output-dir outputs/wan_demo
```

Use `--method original` for the unmodified Wan generation path. `--t5-cpu --offload-model` reduces GPU memory usage and changes latency. This entry point supports single-GPU T2V-1.3B only. VBench evaluation is performed with the [official benchmark](https://github.com/Vchitect/VBench); it is not bundled here.

## Results and experiment data

Selected **paper-reported** results (N=10, K=3; values transcribed without recalculation):

| Model | Latency (s) | Speedup | SSIM ↑ | PSNR, as reported ↑ | LPIPS ↓ |
|---|---:|---:|---:|---:|---:|
| FLUX.1-dev | 7.37 | 4.13× | 0.6731 | 29.1191 | 0.3922 |
| Qwen-Image | 4.63 | 5.63× | 0.7242 | 29.6076 | 0.4191 |
| Wan2.1 T2V-1.3B | 33.37 | 4.26× | 0.5923 | 28.4887 | 0.4513 |

- [Paper result tables and ablations](results/paper/)
- [Archived FLUX N=10, K=3 recheck](results/recheck_flux_N10_K3/)
- [Archived native TaylorSeer shared-gamma experiment](results/recheck_taylor_shared_gamma/)
- [Data provenance, metric definitions, and limits](docs/EXPERIMENTS.md)

Paper tables and later rechecks are separate records. In archived rechecks, `psnr_times2_display` is a legacy display transformation, **not standard PSNR**. The new evaluator never doubles PSNR. Full generated image/video sets and the original complete paper benchmark manifests are not included. Example configs are derived from the supplied source; they are not a verified recreation of every paper table.

## License and acknowledgements

Original project code is released under [Apache-2.0](LICENSE). Third-party code, prompts, and model weights retain their respective terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Built on [Diffusers](https://github.com/huggingface/diffusers) and [Wan2.1](https://github.com/Wan-Video/Wan2.1).

See [release notes](docs/RELEASE_NOTES.md) and [validation scope](docs/VALIDATION.md) before reproducing benchmarks.
