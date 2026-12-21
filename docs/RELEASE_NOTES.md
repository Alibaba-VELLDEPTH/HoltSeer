# Release preparation

## Simplified core layout

Model cache, forward, and pipeline/generation code now live together in `holtseer/flux.py`, `holtseer/qwen_image.py`, and `holtseer/wan21.py`. The nested `adapters/` package was removed, and entry-point imports and tests were updated. Command-line arguments and numerical methods are unchanged. Configuration, experiment archives, and upstream dependencies retain their separate directories.

## Initial preparation

Original source files were left unchanged. This independent release tree:

- provides concise image/video entry points, portable YAML configuration and environments;
- removes dead/commented experiments, duplicated imports, diagnostic tensor histories, hardcoded cloud checkpoint/output paths, and the unused FLUX xfuser import from the supported path;
- uses per-instance forward binding, leaving unrelated pipeline instances untouched;
- resets histories, counters and refresh masks for every sample;
- validates cache boundaries, parameters and image/metric pairing;
- records prompts, settings, software versions, refresh steps, progress and timings;
- adds licenses, upstream attribution, prompt data and separate paper/recheck result archives.

The model-specific update_cache, approximate, reuse, taylor_approximate and holt_approximate numerical method bodies are retained from the supplied source. In particular, the initial trend uses `(history[-1] - history[0]) / (K - 1)` even before a K-element history is full; this has not been silently replaced by a history-length denominator. Rolling predictions continue to enter the history. Gamma scales the single final trend contribution in Holt; it is not a Taylor shared-gamma adapter.

The original N10/W6/I2 schedule yields full computations at steps 0,2,4,14,24,34,44 for 50 denoising steps. N=1 is explicitly handled as full computation. Zero warmup still computes the first step; short schedules clamp warmup indices to the available steps. These edge-case guards avoid an uninitialized cache rather than reproducing the old invalid behavior.

Supported entry points: FLUX.1-dev text-to-image with distilled guidance; Qwen-Image text-to-image; single-GPU Wan2.1 T2V-1.3B. ControlNet, FLUX true CFG, OSS scheduling, distributed inference, I2V/VACE, quantization and training are not exposed by these entry points. Upstream Wan modules for additional tasks may remain in its attributed source snapshot; they are not release-supported features.

`docs/source_manifest.json` stores hashes of the source files used for the adapters. Engineering cleanup changes diagnostic/memory/timing behavior, so source-run latency is not a guaranteed property of the release. Consult VALIDATION.md for tests actually performed.
