# HoltSeer 使用说明

## 代码位置

核心代码集中在 `holtseer/`，每个模型的缓存、前向和生成逻辑放在同一个文件：

- `cache.py`：公共缓存状态与刷新调度。
- `flux.py`：FLUX 的缓存、前向与 pipeline。
- `qwen_image.py`：Qwen 的缓存、前向与 pipeline。
- `wan21.py`：Wan 的缓存、前向与视频生成。
- `io.py`：提示词读取与实验记录。

根目录的 `run_image.py`、`run_video.py` 和 `evaluate.py` 是运行入口。

## 安装和运行

```bash
conda env create -f environment.yaml
conda activate holtseer
hf auth login
hf download black-forest-labs/FLUX.1-dev --local-dir weights/FLUX.1-dev
python run_image.py --config configs/flux.yaml \
  --prompt "A small robot painting a landscape." --output-dir outputs/demo
```

默认 50 步、seed=42、N=10、K=3、α=0.8、β=0.3、γ=0.3。模型需先取得访问权限。可通过 `--model-path` 指定已有权重，通过 `--N`、`--K` 等修改参数。环境面向 Linux + NVIDIA CUDA 12.8；图像入口使用 BF16。每次使用新的空输出目录，避免覆盖结果。

## DrawBench 指标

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

## 实验数据与许可证

- `results/paper/`：论文主实验、消融、显存和量化结果的逐字转录。
- `results/recheck_*/`：已保存的云端复测汇总及逐图指标，与论文结果分开。
- `data/`：从已保存实验记录恢复的 200 条 DrawBench 提示词。
- `assets/`：此前已保存的图片对比预览；不是全部生成结果。
- `LICENSE`：原创代码 Apache-2.0；第三方代码、提示词和权重沿用各自条款。

论文值与后续复测的 PSNR/计时不能混用，详情见 [实验说明](docs/EXPERIMENTS.md)。当前整理版本未在 GPU 上完整重跑，验证范围见 [验证记录](docs/VALIDATION.md)。
