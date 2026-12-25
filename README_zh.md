<div align="center">

# ⚡ HoltSeer

### 利用指数平滑实现高加速比下的稳健缓存预测

**无需训练 · 滚动时序预测 · 图像与视频生成**

[![arXiv](https://img.shields.io/badge/arXiv-2612.34558-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.34558)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](environment.yaml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8.0-EE4C2C?logo=pytorch&logoColor=white)](environment.yaml)
[![Diffusers](https://img.shields.io/badge/Diffusers-0.35.2-FFD21E)](environment.yaml)
[![License](https://img.shields.io/badge/License-Apache--2.0-22A699)](LICENSE)

**[已被 ICLR 2027 录用](https://openreview.net/forum?id=e2iACCguyD)** · [arXiv](https://arxiv.org/abs/2612.34558) · [Google Scholar](https://scholar.google.com/scholar_lookup?arxiv_id=2612.34558) · [BibTeX](#引用)

[English](README.md) · [简体中文](README_zh.md)

</div>

HoltSeer 使用 **Holt 指数平滑与滚动预测**，在扩散采样中估计缓存的 Transformer 残差，支持 **FLUX.1-dev、Qwen-Image 和 Wan2.1 T2V-1.3B**。

## 🔥 最新动态

- 🎉 HoltSeer 已被 **ICLR 2027** 录用，欢迎在 [OpenReview](https://openreview.net/forum?id=e2iACCguyD) 查看会议版论文。
- 🖼️ 新增 **Qwen-Image Showcase**，展示图见下方。
- 🧩 核心代码已简化：每个模型的缓存、前向与生成逻辑集中在一个文件中。
- 🚀 已提供图像/视频生成入口、DrawBench 提示词、PSNR/SSIM/LPIPS 评测及实验记录。

## 🎨 Showcase

<p align="center">
  <a href="assets/teaser-qwen.jpg">
    <img src="assets/teaser-qwen.jpg" alt="HoltSeer 在 Qwen-Image 上的展示图，包含写实人像、插画、文字和多种场景" width="100%">
  </a>
</p>

<p align="center"><em>Qwen-Image 效果展示，点击可查看原图。</em></p>

## 🚀 快速开始

```bash
conda env create -f environment.yaml
conda activate holtseer
hf auth login
hf download black-forest-labs/FLUX.1-dev --local-dir weights/FLUX.1-dev
python run_image.py --config configs/flux.yaml \
  --prompt "A small robot painting a landscape." --output-dir outputs/demo
```

默认 50 步、seed=42、N=10、K=3、α=0.8、β=0.3、γ=0.3。模型需先取得访问权限。可通过 `--model-path` 指定已有权重，通过 `--N`、`--K` 等修改参数。环境面向 Linux + NVIDIA CUDA 12.8；图像入口使用 BF16。每次使用新的空输出目录，避免覆盖结果。

### ⚙️ 常用参数

| 参数 | 默认值 | 说明 |
| :--- | :---: | :--- |
| `--N` | `10` | 预热后的刷新间隔；`1` 表示每步完整计算 |
| `--K` | `3` | Holt 滚动预测的历史窗口长度 |
| `--alpha` / `--beta` | `0.8` / `0.3` | 水平与趋势平滑系数 |
| `--gamma` | `0.3` | 趋势项对下一步预测的贡献权重 |
| `--steps` / `--seed` | `50` / `42` | 采样步数与随机种子 |
| `--method` | `holt` | `original` 原始生成、`holt` 加速或 `reuse` 纯复用 |

分辨率、guidance、缓存边界和预热设置见 [`configs/`](configs/)。Qwen 示例沿用源代码的提示词后缀，并关闭 true CFG；基线与 Holt 使用相同的提示词处理。

## 📊 DrawBench 与指标评测

```bash
python run_image.py --config configs/flux.yaml --method original \
  --prompt-file data/DrawBench200.json --output-dir outputs/original
python run_image.py --config configs/flux.yaml --method holt \
  --prompt-file data/DrawBench200.json --output-dir outputs/holt
python evaluate.py --reference outputs/original --candidate outputs/holt \
  --output-dir outputs/metrics
```

输出包括图片、参数、每图延迟、刷新步、进度和 PSNR/SSIM/LPIPS。PSNR 使用标准 dB 计算，**不翻倍**。首次使用 LPIPS 会下载 AlexNet 权重。默认丢弃一次完整生成作为性能预热，计时包含文本编码、去噪和解码，不含模型加载和写图。

Qwen 使用 `configs/qwen_image.yaml`；Wan 视频的独立环境和命令见 [英文 README](README.md)。

## 🎬 视频生成

Wan2.1 T2V-1.3B 使用独立环境 `environment-wan.yaml`，安装和运行命令见 [英文 README](README.md#-video-generation)。视频评测使用官方 VBench 工具。

## 🏆 实验结果

以下为 **论文报告值**，配置 N=10、K=3；不是本次整理重新测得的结果。

| 模型 | 延迟（秒）↓ | 加速比 ↑ | SSIM ↑ | 论文报告 PSNR ↑ | LPIPS ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| FLUX.1-dev | 7.37 | **4.13×** | 0.6731 | 29.1191 | 0.3922 |
| Qwen-Image | 4.63 | **5.63×** | 0.7242 | 29.6076 | 0.4191 |
| Wan2.1 T2V-1.3B | 33.37 | **4.26×** | 0.5923 | 28.4887 | 0.4513 |

📂 [论文表格与消融](results/paper/) · [FLUX 复测](results/recheck_flux_N10_K3/) · [TaylorSeer 实验记录](results/recheck_taylor_shared_gamma/)

## 🧩 代码结构

核心代码集中在 `holtseer/`，每个模型的缓存、前向和生成逻辑放在同一个文件：

- `cache.py`：公共缓存状态与刷新调度。
- `flux.py`：FLUX 的缓存、前向与 pipeline。
- `qwen_image.py`：Qwen 的缓存、前向与 pipeline。
- `wan21.py`：Wan 的缓存、前向与视频生成。
- `io.py`：提示词读取与实验记录。

根目录的 `run_image.py`、`run_video.py` 和 `evaluate.py` 是运行入口。

## 引用

如果你的研究使用了 HoltSeer，欢迎引用我们的论文。以下是 [Google Scholar](https://scholar.google.com/scholar_lookup?arxiv_id=2612.34558) 收录的 arXiv 预印本引用信息。

```bibtex
@article{huang2026holtseer,
  title={HoltSeer: Exponential Smoothing for Robust Cache-then-Forecast in Highly Accelerated Diffusion Sampling},
  author={Huang, Bukun and Cui, Benlei and Ye, Zhizeng and Dong, Xuemei and Tang, Jingqun and Xue, Hui and Huang, Longtao and Hong, Haiwen and Chen, Tuo},
  journal={arXiv preprint arXiv:2612.34558},
  year={2026}
}
```

## 📄 实验数据与许可证

- `results/paper/`：论文主实验、消融、显存和量化结果的逐字转录。
- `results/recheck_*/`：已保存的云端复测汇总及逐图指标，与论文结果分开。
- `data/`：从已保存实验记录恢复的 200 条 DrawBench 提示词。
- `assets/`：首页展示图和此前保存的图片对比预览；不是全部生成结果。
- `LICENSE`：原创代码 Apache-2.0；第三方代码、提示词和权重沿用各自条款。

论文值与后续复测的 PSNR/计时不能混用，详情见 [实验说明](docs/EXPERIMENTS.md)。当前整理版本未在 GPU 上完整重跑，验证范围见 [验证记录](docs/VALIDATION.md)。
