# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by the HoltSeer contributors: residual caching and rolling forecasting.
# Upstream notices: see THIRD_PARTY_NOTICES.md and NOTICE.
"""wan21: cache, transformer forward."""

import gc
import math
import random
import sys
from contextlib import contextmanager

import torch
import torch.cuda.amp as amp
import torch.distributed as dist
from tqdm import tqdm
from wan.modules.model import sinusoidal_embedding_1d
from wan.utils.fm_solvers import (
    FlowDPMSolverMultistepScheduler,
    get_sampling_sigmas,
    retrieve_timesteps,
)
from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler

from holtseer.cache import CacheState


class CacheManager(CacheState):
    def __init__(self, **kwargs):
        super().__init__(modes=("cond", "uncond"), separate_cfg=False, **kwargs)

    def update_cache(self, mode, input, output):
        difference_distance = self.current_step - self.last_compute_step
        updated_taylor_factors = {}
        updated_taylor_factors[0] = output - input
        if self.approximate_method == "taylor":
            for i in range(self.order):
                if self.cache_dic["taylor_factors"][mode].get(i, None) is not None:
                    updated_taylor_factors[i + 1] = (
                        updated_taylor_factors[i] - self.cache_dic["taylor_factors"][mode][i]
                    ) / difference_distance
                else:
                    break
            self.cache_dic["taylor_factors"][mode] = updated_taylor_factors
        self.cache_dic["hidden_states_residual"][mode].append(updated_taylor_factors[0])

    def approximate(self, mode):
        if self.approximate_method == "reuse":
            return self.reuse(mode)
        elif self.approximate_method == "taylor":
            return self.taylor_approximate(mode)
        elif self.approximate_method == "holt":
            return self.holt_approximate(mode)
        else:
            raise ValueError("current supported methods : reuse, taylor, exponential, holt")

    def reuse(self, mode):
        return self.cache_dic["hidden_states_residual"][mode][-1]

    def taylor_approximate(self, mode):
        x = self.current_step - self.last_compute_step
        output = 0
        for i in range(len(self.cache_dic["taylor_factors"][mode])):
            output += 1 / math.factorial(i) * self.cache_dic["taylor_factors"][mode][i] * x**i
        return output

    def holt_approximate(self, mode):
        history = self.cache_dic["hidden_states_residual"][mode]
        if min(len(history), self.cache_window) == 1:
            level = [history[-1]]
            trend = [0]
        else:
            level = [history[0]]
            trend = [(history[-1] - history[0]) / (self.cache_window - 1)]
            for t in range(1, min(len(history), self.cache_window)):
                new_level = self.alpha * history[t] + (1 - self.alpha) * (
                    level[t - 1] + trend[t - 1]
                )
                level.append(new_level)
                new_trend = self.beta * (level[t] - level[t - 1]) + (1 - self.beta) * trend[t - 1]
                trend.append(new_trend)
        output = level[-1] + self.gamma * trend[-1]
        self.cache_dic["hidden_states_residual"][mode].append(output)
        return output


def fast_generate(
    self,
    input_prompt,
    size=(1280, 720),
    frame_num=81,
    shift=5.0,
    sample_solver="unipc",
    sampling_steps=50,
    guide_scale=5.0,
    n_prompt="",
    seed=-1,
    offload_model=True,
):
    """
    Generates video frames from text prompt using diffusion process.

    Args:
        input_prompt (`str`):
            Text prompt for content generation
        size (tupele[`int`], *optional*, defaults to (1280,720)):
            Controls video resolution, (width,height).
        frame_num (`int`, *optional*, defaults to 81):
            How many frames to sample from a video. The number should be 4n+1
        shift (`float`, *optional*, defaults to 5.0):
            Noise schedule shift parameter. Affects temporal dynamics
        sample_solver (`str`, *optional*, defaults to 'unipc'):
            Solver used to sample the video.
        sampling_steps (`int`, *optional*, defaults to 40):
            Number of diffusion sampling steps. Higher values improve quality but slow generation
        guide_scale (`float`, *optional*, defaults 5.0):
            Classifier-free guidance scale. Controls prompt adherence vs. creativity
        n_prompt (`str`, *optional*, defaults to ""):
            Negative prompt for content exclusion. If not given, use `config.sample_neg_prompt`
        seed (`int`, *optional*, defaults to -1):
            Random seed for noise generation. If -1, use random seed.
        offload_model (`bool`, *optional*, defaults to True):
            If True, offloads models to CPU during generation to save VRAM

    Returns:
        torch.Tensor:
            Generated video frames tensor. Dimensions: (C, N H, W) where:
            - C: Color channels (3 for RGB)
            - N: Number of frames (81)
            - H: Frame height (from size)
            - W: Frame width from size)
    """
    F = frame_num
    target_shape = (
        self.vae.model.z_dim,
        (F - 1) // self.vae_stride[0] + 1,
        size[1] // self.vae_stride[1],
        size[0] // self.vae_stride[2],
    )
    seq_len = (
        math.ceil(
            target_shape[2]
            * target_shape[3]
            / (self.patch_size[1] * self.patch_size[2])
            * target_shape[1]
            / self.sp_size
        )
        * self.sp_size
    )
    if n_prompt == "":
        n_prompt = self.sample_neg_prompt
    seed = seed if seed >= 0 else random.randint(0, sys.maxsize)
    seed_g = torch.Generator(device=self.device)
    seed_g.manual_seed(seed)
    if not self.t5_cpu:
        self.text_encoder.model.to(self.device)
        context = self.text_encoder([input_prompt], self.device)
        context_null = self.text_encoder([n_prompt], self.device)
        if offload_model:
            self.text_encoder.model.cpu()
    else:
        context = self.text_encoder([input_prompt], torch.device("cpu"))
        context_null = self.text_encoder([n_prompt], torch.device("cpu"))
        context = [t.to(self.device) for t in context]
        context_null = [t.to(self.device) for t in context_null]
    noise = [
        torch.randn(
            target_shape[0],
            target_shape[1],
            target_shape[2],
            target_shape[3],
            dtype=torch.float32,
            device=self.device,
            generator=seed_g,
        )
    ]

    @contextmanager
    def noop_no_sync():
        yield

    no_sync = getattr(self.model, "no_sync", noop_no_sync)
    with amp.autocast(dtype=self.param_dtype), torch.no_grad(), no_sync():
        if sample_solver == "unipc":
            sample_scheduler = FlowUniPCMultistepScheduler(
                num_train_timesteps=self.num_train_timesteps, shift=1, use_dynamic_shifting=False
            )
            sample_scheduler.set_timesteps(sampling_steps, device=self.device, shift=shift)
            timesteps = sample_scheduler.timesteps
        elif sample_solver == "dpm++":
            sample_scheduler = FlowDPMSolverMultistepScheduler(
                num_train_timesteps=self.num_train_timesteps, shift=1, use_dynamic_shifting=False
            )
            sampling_sigmas = get_sampling_sigmas(sampling_steps, shift)
            timesteps, _ = retrieve_timesteps(
                sample_scheduler, device=self.device, sigmas=sampling_sigmas
            )
        else:
            raise NotImplementedError("Unsupported solver.")
        latents = noise
        arg_c = {"context": context, "seq_len": seq_len, "mode": "cond"}
        arg_null = {"context": context_null, "seq_len": seq_len, "mode": "uncond"}
        for idx, t in enumerate(tqdm(timesteps)):
            self.model.cache_manager.accelerate = self.model.cache_manager.begin_step()
            latent_model_input = latents
            timestep = [t]
            timestep = torch.stack(timestep)
            self.model.to(self.device)
            noise_pred_cond = self.model(latent_model_input, t=timestep, **arg_c)[0]
            noise_pred_uncond = self.model(latent_model_input, t=timestep, **arg_null)[0]
            noise_pred = noise_pred_uncond + guide_scale * (noise_pred_cond - noise_pred_uncond)
            temp_x0 = sample_scheduler.step(
                noise_pred.unsqueeze(0),
                t,
                latents[0].unsqueeze(0),
                return_dict=False,
                generator=seed_g,
            )[0]
            latents = [temp_x0.squeeze(0)]
            self.model.cache_manager.end_step()
        x0 = latents
        if offload_model:
            self.model.cpu()
            torch.cuda.empty_cache()
        videos = self.vae.decode(x0)
    del noise, latents
    del sample_scheduler
    if offload_model:
        gc.collect()
        torch.cuda.synchronize()
    if dist.is_initialized():
        dist.barrier()
    return videos[0]


def fast_forward(self, x, t, context, seq_len, mode, clip_fea=None, y=None):
    """
    Forward pass through the diffusion model

    Args:
        x (List[Tensor]):
            List of input video tensors, each with shape [C_in, F, H, W]
        t (Tensor):
            Diffusion timesteps tensor of shape [B]
        context (List[Tensor]):
            List of text embeddings each with shape [L, C]
        seq_len (`int`):
            Maximum sequence length for positional encoding
        clip_fea (Tensor, *optional*):
            CLIP image features for image-to-video mode
        y (List[Tensor], *optional*):
            Conditional video inputs for image-to-video mode, same shape as x

    Returns:
        List[Tensor]:
            List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
    """
    if self.model_type == "i2v" or self.model_type == "flf2v":
        assert clip_fea is not None and y is not None
    device = self.patch_embedding.weight.device
    if self.freqs.device != device:
        self.freqs = self.freqs.to(device)
    if y is not None:
        x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]
    x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
    grid_sizes = torch.stack([torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
    x = [u.flatten(2).transpose(1, 2) for u in x]
    seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
    assert seq_lens.max() <= seq_len
    x = torch.cat(
        [torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))], dim=1) for u in x]
    )
    with amp.autocast(dtype=torch.float32):
        e = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, t).float())
        e0 = self.time_projection(e).unflatten(1, (6, self.dim))
        assert e.dtype == torch.float32 and e0.dtype == torch.float32
    context_lens = None
    context = self.text_embedding(
        torch.stack(
            [torch.cat([u, u.new_zeros(self.text_len - u.size(0), u.size(1))]) for u in context]
        )
    )
    if clip_fea is not None:
        context_clip = self.img_emb(clip_fea)
        context = torch.concat([context_clip, context], dim=1)
    kwargs = dict(
        e=e0,
        seq_lens=seq_lens,
        grid_sizes=grid_sizes,
        freqs=self.freqs,
        context=context,
        context_lens=context_lens,
    )
    accelerate = self.cache_manager.accelerate
    if accelerate == True:
        x = x + self.cache_manager.approximate(mode=mode)
    else:
        x_in = x
        for index, block in enumerate(self.blocks):
            x = block(x, **kwargs)
        self.cache_manager.update_cache(mode=mode, input=x_in, output=x)
    x = self.head(x, e)
    x = self.unpatchify(x, grid_sizes)
    return [u.float() for u in x]
