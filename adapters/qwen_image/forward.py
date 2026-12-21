# Copyright 2025 The Qwen Team and The HuggingFace Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by the HoltSeer contributors: residual caching and rolling forecasting.
from typing import Any, Dict, List, Optional, Tuple, Union
import torch
from diffusers.utils import USE_PEFT_BACKEND, logging, scale_lora_layers, unscale_lora_layers
from diffusers.models.modeling_outputs import Transformer2DModelOutput

logger = logging.get_logger(__name__)


def MyCacheForward(
    self,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor = None,
    encoder_hidden_states_mask: torch.Tensor = None,
    timestep: torch.LongTensor = None,
    img_shapes: Optional[List[Tuple[int, int, int]]] = None,
    txt_seq_lens: Optional[List[int]] = None,
    guidance: torch.Tensor = None,
    attention_kwargs: Optional[Dict[str, Any]] = None,
    return_dict: bool = True,
) -> Union[torch.Tensor, Transformer2DModelOutput]:
    self.cache_manager.validate_blocks(len(self.transformer_blocks))
    if attention_kwargs is not None:
        attention_kwargs = attention_kwargs.copy()
        lora_scale = attention_kwargs.pop("scale", 1.0)
    else:
        lora_scale = 1.0
    if USE_PEFT_BACKEND:
        scale_lora_layers(self, lora_scale)
    elif attention_kwargs is not None and attention_kwargs.get("scale", None) is not None:
        logger.warning(
            "Passing `scale` via `joint_attention_kwargs` when not using the PEFT backend is ineffective."
        )
    hidden_states = self.img_in(hidden_states)
    timestep = timestep.to(hidden_states.dtype)
    encoder_hidden_states = self.txt_norm(encoder_hidden_states)
    encoder_hidden_states = self.txt_in(encoder_hidden_states)
    if guidance is not None:
        guidance = guidance.to(hidden_states.dtype) * 1000
    temb = (
        self.time_text_embed(timestep, hidden_states)
        if guidance is None
        else self.time_text_embed(timestep, guidance, hidden_states)
    )
    image_rotary_emb = self.pos_embed(img_shapes, txt_seq_lens, device=hidden_states.device)
    accelerate = self.cache_manager.accelerate
    complete_approximate = False
    for index_block, block in enumerate(self.transformer_blocks):
        if index_block == self.cache_manager.Fn:
            encoder_hidden_states_input = encoder_hidden_states
            hidden_states_input = hidden_states
            self.cache_manager.last_output = hidden_states
        if (
            accelerate == False
            and index_block == len(self.transformer_blocks) - self.cache_manager.Bn
        ):
            self.cache_manager.update_cache(
                mode="txt", input=encoder_hidden_states_input, output=encoder_hidden_states
            )
            self.cache_manager.update_cache(
                mode="img", input=hidden_states_input, output=hidden_states
            )
        if (
            accelerate == True
            and self.cache_manager.Fn
            <= index_block
            < len(self.transformer_blocks) - self.cache_manager.Bn
        ):
            if complete_approximate == False:
                encoder_hidden_states = encoder_hidden_states + self.cache_manager.approximate(
                    mode="txt"
                )
                hidden_states = hidden_states + self.cache_manager.approximate(mode="img")
                complete_approximate = True
            continue
        encoder_hidden_states, hidden_states = block(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            encoder_hidden_states_mask=encoder_hidden_states_mask,
            temb=temb,
            image_rotary_emb=image_rotary_emb,
            joint_attention_kwargs=attention_kwargs,
        )
    if accelerate == False and self.cache_manager.Bn == 0:
        self.cache_manager.update_cache(
            mode="txt", input=encoder_hidden_states_input, output=encoder_hidden_states
        )
        self.cache_manager.update_cache(mode="img", input=hidden_states_input, output=hidden_states)
    hidden_states = self.norm_out(hidden_states, temb)
    output = self.proj_out(hidden_states)
    if USE_PEFT_BACKEND:
        unscale_lora_layers(self, lora_scale)
    if not return_dict:
        return (output,)
    return Transformer2DModelOutput(sample=output)
