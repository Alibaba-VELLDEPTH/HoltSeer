# Copyright 2025 Black Forest Labs and The HuggingFace Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by the HoltSeer contributors: residual caching and rolling forecasting.
import torch
from typing import Any, Dict, Optional, Union
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.utils import USE_PEFT_BACKEND, logging, scale_lora_layers, unscale_lora_layers

logger = logging.get_logger(__name__)


def MyCacheForward(
    self,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor = None,
    pooled_projections: torch.Tensor = None,
    timestep: torch.LongTensor = None,
    img_ids: torch.Tensor = None,
    txt_ids: torch.Tensor = None,
    guidance: torch.Tensor = None,
    joint_attention_kwargs: Optional[Dict[str, Any]] = None,
    controlnet_block_samples=None,
    controlnet_single_block_samples=None,
    return_dict: bool = True,
    controlnet_blocks_repeat: bool = False,
) -> Union[torch.Tensor, Transformer2DModelOutput]:
    self.cache_manager.validate_blocks(
        len(self.transformer_blocks), len(self.single_transformer_blocks)
    )
    if controlnet_block_samples is not None or controlnet_single_block_samples is not None:
        raise NotImplementedError("ControlNet is not supported by this HoltSeer adapter.")
    if joint_attention_kwargs is not None:
        joint_attention_kwargs = joint_attention_kwargs.copy()
        lora_scale = joint_attention_kwargs.pop("scale", 1.0)
    else:
        lora_scale = 1.0
    if USE_PEFT_BACKEND:
        scale_lora_layers(self, lora_scale)
    elif (
        joint_attention_kwargs is not None and joint_attention_kwargs.get("scale", None) is not None
    ):
        logger.warning(
            "Passing `scale` via `joint_attention_kwargs` when not using the PEFT backend is ineffective."
        )
    hidden_states = self.x_embedder(hidden_states)
    timestep = timestep.to(hidden_states.dtype) * 1000
    if guidance is not None:
        guidance = guidance.to(hidden_states.dtype) * 1000
    temb = (
        self.time_text_embed(timestep, pooled_projections)
        if guidance is None
        else self.time_text_embed(timestep, guidance, pooled_projections)
    )
    encoder_hidden_states = self.context_embedder(encoder_hidden_states)
    if txt_ids.ndim == 3:
        logger.warning(
            "Passing `txt_ids` 3d torch.Tensor is deprecated.Please remove the batch dimension and pass it as a 2d torch Tensor"
        )
        txt_ids = txt_ids[0]
    if img_ids.ndim == 3:
        logger.warning(
            "Passing `img_ids` 3d torch.Tensor is deprecated.Please remove the batch dimension and pass it as a 2d torch Tensor"
        )
        img_ids = img_ids[0]
    ids = torch.cat((txt_ids, img_ids), dim=0)
    image_rotary_emb = self.pos_embed(ids)
    if joint_attention_kwargs is not None and "ip_adapter_image_embeds" in joint_attention_kwargs:
        ip_adapter_image_embeds = joint_attention_kwargs.pop("ip_adapter_image_embeds")
        ip_hidden_states = self.encoder_hid_proj(ip_adapter_image_embeds)
        joint_attention_kwargs.update({"ip_hidden_states": ip_hidden_states})
    accelerate = self.cache_manager.begin_step()
    for index_block, block in enumerate(self.transformer_blocks):
        if index_block == self.cache_manager.Fn:
            encoder_hidden_states_input = encoder_hidden_states
            hidden_states_input = hidden_states
            self.cache_manager.last_output = hidden_states
        if accelerate == True and index_block >= self.cache_manager.Fn:
            continue
        encoder_hidden_states, hidden_states = block(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            temb=temb,
            image_rotary_emb=image_rotary_emb,
            joint_attention_kwargs=joint_attention_kwargs,
        )
    if accelerate == True:
        encoder_hidden_states = encoder_hidden_states + self.cache_manager.approximate(mode="txt")
        hidden_states = hidden_states + self.cache_manager.approximate(mode="img")
    for index_block, block in enumerate(self.single_transformer_blocks):
        if (
            accelerate == False
            and index_block == len(self.single_transformer_blocks) - self.cache_manager.Bn
        ):
            self.cache_manager.update_cache(
                mode="txt", input=encoder_hidden_states_input, output=encoder_hidden_states
            )
            self.cache_manager.update_cache(
                mode="img", input=hidden_states_input, output=hidden_states
            )
        if (
            accelerate == True
            and index_block < len(self.single_transformer_blocks) - self.cache_manager.Bn
        ):
            continue
        encoder_hidden_states, hidden_states = block(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            temb=temb,
            image_rotary_emb=image_rotary_emb,
            joint_attention_kwargs=joint_attention_kwargs,
        )
    if accelerate == False and self.cache_manager.Bn == 0:
        self.cache_manager.update_cache(
            mode="txt", input=encoder_hidden_states_input, output=encoder_hidden_states
        )
        self.cache_manager.update_cache(mode="img", input=hidden_states_input, output=hidden_states)
    hidden_states = self.norm_out(hidden_states, temb)
    output = self.proj_out(hidden_states)
    self.cache_manager.end_step()
    if USE_PEFT_BACKEND:
        unscale_lora_layers(self, lora_scale)
    if not return_dict:
        return (output,)
    return Transformer2DModelOutput(sample=output)
