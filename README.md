<div align="center">

# ⚡ HoltSeer

### Exponential Smoothing for Robust Cache-then-Forecast<br>in Highly Accelerated Diffusion Sampling

**Training-free acceleration · Rolling temporal prediction · Image & video generation**

[![arXiv](https://img.shields.io/badge/arXiv-2612.34558-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.34558)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](environment.yaml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8.0-EE4C2C?logo=pytorch&logoColor=white)](environment.yaml)
[![Diffusers](https://img.shields.io/badge/Diffusers-0.35.2-FFD21E)](environment.yaml)
[![License](https://img.shields.io/badge/License-Apache--2.0-22A699)](LICENSE)

**[Accepted at ICLR 2027](https://openreview.net/forum?id=e2iACCguyD)** · [arXiv](https://arxiv.org/abs/2612.34558) · [Google Scholar](https://scholar.google.com/scholar_lookup?arxiv_id=2612.34558) · [BibTeX](#citation)

[English](README.md) · [简体中文](README_zh.md)

[Latest News](#-latest-news) · [Showcase](#-showcase) · [Quick Start](#-quick-start) · [Evaluation](#-drawbench--evaluation) · [Results](#-results)

</div>

HoltSeer uses **rolling Holt exponential smoothing** to forecast cached transformer residuals during diffusion sampling. It supports **FLUX.1-dev**, **Qwen-Image**, and **Wan2.1 T2V-1.3B** without retraining the pretrained models.

<p align="center">
  <a href="assets/teaser-qwen.jpg">
    <img src="assets/teaser-qwen.jpg" alt="HoltSeer Qwen-Image showcase with photorealistic portraits, illustrations, text rendering, and colorful scenes" width="100%">
  </a>
</p>

<p align="center"><em>Qwen-Image showcase. Click the image to view it at full resolution.</em></p>

## 🔥 Latest News

- 🎉 HoltSeer was accepted at **ICLR 2027**. Read the [conference version on OpenReview](https://openreview.net/forum?id=e2iACCguyD).
- 🖼️ **Qwen-Image showcase** is available below.
- 🧩 **Simplified code layout:** each model's cache, forward pass, and generation logic live in one file under `holtseer/`.
- 🚀 **Code and experiment records are available:** image/video generation, DrawBench prompts, PSNR/SSIM/LPIPS evaluation, and recorded results.




## 🚀 Quick Start

### 1. Install and download weights

Linux, Python 3.11, an NVIDIA GPU with BF16 support, and a driver supporting CUDA 12.8 are required for the supplied configurations.

```bash
conda env create -f environment.yaml
conda activate holtseer
hf auth login  # if needed for gated model access
hf download black-forest-labs/FLUX.1-dev --local-dir weights/FLUX.1-dev
```

Accept the model provider's access conditions before downloading. Checkpoint files are not included. Run the commands below from the repository root. The model modules target **diffusers 0.35.2**; do not upgrade it independently.

### 2. Generate an image

```bash
python run_image.py --config configs/flux.yaml \
  --prompt "A small robot painting a landscape." --output-dir outputs/flux_demo
```

Use `--model-path` for existing checkpoints. Each run needs a **new or empty output directory**. `--cpu-offload` reduces VRAM usage and changes latency.

### ⚙️ Main parameters

| Setting | Default | Meaning |
| :--- | :---: | :--- |
| `--N` | `10` | Refresh interval after warmup; `1` computes every step |
| `--K` | `3` | History window for rolling Holt prediction |
| `--alpha` / `--beta` | `0.8` / `0.3` | Level and trend smoothing coefficients |
| `--gamma` | `0.3` | Weight of the trend in the next prediction |
| `--steps` / `--seed` | `50` / `42` | Sampling steps and random seed |
| `--method` | `holt` | `original`, `holt`, or residual `reuse` |

Resolution, guidance, cache boundaries, and warmup settings are in [`configs/`](configs/).

For **Qwen-Image**, download the checkpoint and switch configurations:

```bash
hf download Qwen/Qwen-Image --local-dir weights/Qwen-Image
python run_image.py --config configs/qwen_image.yaml \
  --prompt "A small robot painting a landscape." --output-dir outputs/qwen_demo
```
The supplied Qwen example retains the source batch script's prompt suffix and disables true CFG; edit its YAML to change these settings. Both baseline and Holt runs use the same prompt processing.

## 📊 DrawBench & Evaluation

```bash
python run_image.py --config configs/flux.yaml --method original \
  --prompt-file data/DrawBench200.json --output-dir outputs/flux_original

python run_image.py --config configs/flux.yaml --method holt \
  --prompt-file data/DrawBench200.json --output-dir outputs/flux_holt_N10_K3

python evaluate.py --reference outputs/flux_original \
  --candidate outputs/flux_holt_N10_K3 --output-dir outputs/flux_metrics
```

- **Quality:** standard PSNR (dB), SSIM, and LPIPS-Alex (v0.1), with strict prompt/seed/image pairing and no resizing.
- **Timing:** CUDA-synchronized per-image latency; one discarded warmup call by default. Includes text encoding, denoising, and decoding; excludes model loading and image writing.
- **Outputs:** images, prompts, settings, versions, refresh steps, progress, and per-image metric records.

LPIPS downloads pretrained AlexNet weights on first use. Add `--device cuda` to the evaluation command for GPU evaluation. Use the same GPU, environment, and offload settings for speed comparisons. `--warmup-runs 0` disables generation warmup. `--method reuse` is a residual-reuse control, not the official TaylorSeer implementation.

## 🎬 Video Generation

<details>
<summary><b>Wan2.1 T2V-1.3B — installation and example</b></summary>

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

</details>

## 🏆 Results

Selected **paper-reported** results (N=10, K=3; values transcribed without recalculation):

| Model | Latency (s) | Speedup | SSIM ↑ | PSNR, as reported ↑ | LPIPS ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| FLUX.1-dev | 7.37 | **4.13×** | 0.6731 | 29.1191 | 0.3922 |
| Qwen-Image | 4.63 | **5.63×** | 0.7242 | 29.6076 | 0.4191 |
| Wan2.1 T2V-1.3B | 33.37 | **4.26×** | 0.5923 | 28.4887 | 0.4513 |

- [Paper result tables and ablations](results/paper/)
- [Archived FLUX N=10, K=3 recheck](results/recheck_flux_N10_K3/)
- [Archived native TaylorSeer shared-gamma experiment](results/recheck_taylor_shared_gamma/)
- [Data provenance, metric definitions, and limits](docs/EXPERIMENTS.md)

<details>
<summary><b>Metric conventions and reproducibility notes</b></summary>

Paper tables and later rechecks are separate records. In archived rechecks, `psnr_times2_display` is a legacy display transformation, **not standard PSNR**. The new evaluator never doubles PSNR. Full generated image/video sets and the original complete paper benchmark manifests are not included. Example configs are derived from the supplied source; they are not a verified recreation of every paper table.

The release has passed CPU tests and tiny-model checks; it has not been fully rerun on GPU. See [experiment provenance](docs/EXPERIMENTS.md) and [validation scope](docs/VALIDATION.md).

</details>

## 🧩 Code at a Glance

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

## Citation

If you use HoltSeer in your research, please cite our paper. The following [Google Scholar](https://scholar.google.com/scholar_lookup?arxiv_id=2612.34558) entry is for the arXiv preprint.

```bibtex
@article{huang2026holtseer,
  title={HoltSeer: Exponential Smoothing for Robust Cache-then-Forecast in Highly Accelerated Diffusion Sampling},
  author={Huang, Bukun and Cui, Benlei and Ye, Zhizeng and Dong, Xuemei and Tang, Jingqun and Xue, Hui and Huang, Longtao and Hong, Haiwen and Chen, Tuo},
  journal={arXiv preprint arXiv:2612.34558},
  year={2026}
}
```

## 📄 License & Acknowledgements

Original project code is released under [Apache-2.0](LICENSE). Third-party code, prompts, and model weights retain their respective terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Built on [Diffusers](https://github.com/huggingface/diffusers) and [Wan2.1](https://github.com/Wan-Video/Wan2.1).

See [release notes](docs/RELEASE_NOTES.md) and [validation scope](docs/VALIDATION.md) before reproducing benchmarks.
