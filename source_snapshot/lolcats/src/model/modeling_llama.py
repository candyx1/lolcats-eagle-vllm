# coding=utf-8
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Thin wrappers and replacement classes for LlamaForCausalLM
"""
from typing import Optional, Tuple, List, Union

import inspect
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers.models.llama.modeling_llama import (
        LlamaModel, LlamaForCausalLM, LLAMA_INPUTS_DOCSTRING,
    )
except ImportError:
    from transformers.models.llama.modeling_llama import (
        LlamaModel, LlamaForCausalLM,
    )
    LLAMA_INPUTS_DOCSTRING = ""
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.cache_utils import Cache, DynamicCache
from transformers.utils import (
    add_start_docstrings_to_model_forward, logging,
)

from .convert_model import get_attention_cache

logger = logging.get_logger(__name__)


def ensure_llama_compat_config(config):
    if getattr(config, 'head_dim', None) is None:
        config.head_dim = config.hidden_size // config.num_attention_heads
    return config


def _get_past_seen_tokens(past_key_values):
    if past_key_values is None:
        return 0
    try:
        return past_key_values.get_seq_length()
    except TypeError:
        return past_key_values.get_seq_length(0)
    except AttributeError:
        try:
            return past_key_values[0][0].shape[-2]
        except (IndexError, TypeError, AttributeError):
            return 0


def _get_input_sequence_length(input_ids, inputs_embeds):
    if input_ids is not None:
        return input_ids.shape[-1]
    if inputs_embeds is not None:
        return inputs_embeds.shape[-2]
    return 0


def _build_4d_causal_mask(attention_mask, inputs_embeds, cache_position, past_key_values):
    """
    Fallback for newer Transformers versions where model-specific
    _update_causal_mask helpers are not available on the model class.
    """
    batch_size, sequence_length = inputs_embeds.shape[:2]
    dtype, device = inputs_embeds.dtype, inputs_embeds.device
    past_seen_tokens = _get_past_seen_tokens(past_key_values)

    if attention_mask is not None and attention_mask.dim() == 4:
        return attention_mask

    target_length = past_seen_tokens + sequence_length
    if attention_mask is not None:
        target_length = max(target_length, attention_mask.shape[-1])
    if cache_position is not None and cache_position.numel() > 0:
        target_length = max(target_length, int(cache_position[-1].item()) + 1)

    min_dtype = torch.finfo(dtype).min
    mask = torch.full(
        (sequence_length, target_length),
        fill_value=min_dtype,
        dtype=dtype,
        device=device,
    )
    mask_cond = torch.arange(target_length, device=device)
    if cache_position is None:
        cache_position = torch.arange(
            past_seen_tokens,
            past_seen_tokens + sequence_length,
            device=device,
        )
    mask *= mask_cond.unsqueeze(0) > cache_position.reshape(-1, 1)
    mask = mask[None, None, :, :].expand(batch_size, 1, -1, -1)

    if attention_mask is not None and attention_mask.dim() == 2:
        mask = mask.clone()
        mask_length = attention_mask.shape[-1]
        padding_mask = mask[:, :, :, :mask_length] + attention_mask[:, None, None, :].to(device)
        padding_mask = padding_mask == 0
        mask[:, :, :, :mask_length] = mask[:, :, :, :mask_length].masked_fill(padding_mask, min_dtype)

    return mask


def _update_causal_mask_compat(model, attention_mask, inputs_embeds, cache_position, past_key_values, output_attentions):
    update_causal_mask = getattr(model, "_update_causal_mask", None)
    if update_causal_mask is not None:
        try:
            return update_causal_mask(
                attention_mask, inputs_embeds, cache_position, past_key_values, output_attentions
            )
        except TypeError:
            pass
    return _build_4d_causal_mask(attention_mask, inputs_embeds, cache_position, past_key_values)


def _self_attn_forward_compat(
    self_attn,
    hidden_states,
    attention_mask,
    position_ids,
    past_key_values,
    output_attentions,
    use_cache,
    cache_position,
    position_embeddings,
):
    kwargs = {
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "output_attentions": output_attentions,
        "use_cache": use_cache,
        "cache_position": cache_position,
        "position_embeddings": position_embeddings,
    }
    try:
        params = inspect.signature(self_attn.forward).parameters
    except (TypeError, ValueError):
        params = {}
    if "past_key_values" in params:
        kwargs["past_key_values"] = past_key_values
    else:
        kwargs["past_key_value"] = past_key_values
    kwargs = {k: v for k, v in kwargs.items() if v is not None or k in {"output_attentions", "use_cache"}}

    outputs = self_attn(hidden_states, **kwargs)
    if not isinstance(outputs, tuple):
        return outputs, None, None
    if len(outputs) == 2:
        return outputs[0], outputs[1], None
    return outputs[0], outputs[1], outputs[2]


def _decoder_layer_forward_compat(
    decoder_layer,
    hidden_states,
    attention_mask,
    position_ids,
    past_key_values,
    output_attentions,
    use_cache,
    cache_position,
    position_embeddings,
):
    residual = hidden_states
    hidden_states = decoder_layer.input_layernorm(hidden_states)

    hidden_states, self_attn_weights, present_key_value = _self_attn_forward_compat(
        decoder_layer.self_attn,
        hidden_states,
        attention_mask,
        position_ids,
        past_key_values,
        output_attentions,
        use_cache,
        cache_position,
        position_embeddings,
    )
    hidden_states = residual + hidden_states

    residual = hidden_states
    hidden_states = decoder_layer.post_attention_layernorm(hidden_states)
    hidden_states = decoder_layer.mlp(hidden_states)
    hidden_states = residual + hidden_states

    outputs = (hidden_states,)
    if output_attentions:
        outputs += (self_attn_weights,)
    if use_cache:
        outputs += (present_key_value if present_key_value is not None else past_key_values,)
    return outputs


# Modified from transformers.models.llama.modeling_llama.LlamaModel (v4.43)
class LolcatsLlamaModel(LlamaModel):
    """
    Wrapper for Llama or Mistral-like base model

    Modified from transformers.models.llama.modeling_llama.LlamaModel
    -> Only difference is using KV state for past_key_values instead of cache
    """
    def __init__(self, *args: any, **kwargs: any):
        if args:
            ensure_llama_compat_config(args[0])
        super().__init__(*args, **kwargs)
        self.layerwise_cpu = False

    def get_runtime_hybrid_cfg(self):
            #print("working-----------------")
            return getattr(self,"_runtime_hybrid_cfg",None)

    @add_start_docstrings_to_model_forward(LLAMA_INPUTS_DOCSTRING)
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[Cache, List[torch.FloatTensor]]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You cannot specify both input_ids and inputs_embeds at the same time, and must specify either one"
            )

        if self.gradient_checkpointing and self.training and use_cache:
            logger.warning_once(
                "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`."
            )
            use_cache = False

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        batch_size, seq_length = inputs_embeds.shape[:2]

        return_legacy_cache = False   
        if use_cache:
            if past_key_values is None or isinstance(past_key_values, DynamicCache): # Determine and setup our KV cache or state
                attention_type = getattr(self.layers[0].self_attn, 'attention_type', None)
                past_key_values = get_attention_cache(attention_type)
            else:
                past_key_values.get_usable_length(seq_length)   
                
        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        causal_mask = _update_causal_mask_compat(
            self, attention_mask, inputs_embeds, cache_position, past_key_values, output_attentions
        )
        hidden_states = inputs_embeds
        #print("checking------------------")
        #print(hidden_states.device)
        #print(position_ids.device)
        position_embeddings = self.rotary_emb( hidden_states,  position_ids.to(hidden_states.device)   )

        # create position embeddings to be shared across the decoder layers
        # --- device align for model parallel / device_map=auto ---


        # decoder layers
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = None
        '''
        for decoder_layer in self.layers:
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    _decoder_layer_forward_compat,
                    decoder_layer,
                    hidden_states,
                    causal_mask,
                    position_ids,
                    past_key_values,
                    output_attentions,
                    use_cache,
                    cache_position,
                    position_embeddings,
                )
            else:
                layer_outputs = _decoder_layer_forward_compat(
                    decoder_layer,
                    hidden_states,
                    causal_mask,
                    position_ids,
                    past_key_values,
                    output_attentions,
                    use_cache,
                    cache_position,
                    position_embeddings,
                )

            hidden_states = layer_outputs[0]

            if use_cache:
                next_decoder_cache = layer_outputs[2 if output_attentions else 1]

            if output_attentions:
                all_self_attns += (layer_outputs[1],)'''
        
    
        
        runtime_cfg = self.get_runtime_hybrid_cfg()
        for layer_idx, decoder_layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            # ---------- 把 runtime hybrid cfg 注入到当前层的 self_attn ----------
            if hasattr(decoder_layer, "self_attn"):
                if runtime_cfg is None:
                    setattr(decoder_layer.self_attn, "_runtime_hybrid_cfg", None)
                else:
                    layer_runtime_cfg = dict(runtime_cfg)
                    layer_runtime_cfg["layer_idx"] = layer_idx
                    layer_runtime_cfg["num_layers"] = len(self.layers)
                    setattr(decoder_layer.self_attn, "_runtime_hybrid_cfg", layer_runtime_cfg)

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    _decoder_layer_forward_compat,
                    decoder_layer,
                    hidden_states,
                    causal_mask,
                    position_ids,
                    past_key_values,
                    output_attentions,
                    use_cache,
                    cache_position,
                    position_embeddings,
                )
            else:
                layer_outputs = _decoder_layer_forward_compat(
                    decoder_layer,
                    hidden_states,
                    causal_mask,
                    position_ids,
                    past_key_values,
                    output_attentions,
                    use_cache,
                    cache_position,
                    position_embeddings,
                )

            hidden_states = layer_outputs[0]

            if use_cache:
                next_decoder_cache = layer_outputs[2 if output_attentions else 1]

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)

        # add hidden states from the last decoder layer
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        next_cache = next_decoder_cache if use_cache else None
        if return_legacy_cache:
            next_cache = next_cache.to_legacy_cache()

        if not return_dict:
            return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )
    
    


class LolcatsLlamaForCausalLM(LlamaForCausalLM):
    """
    Wrapper for Llama-like autoregressive language model
    """
    def __init__(self, config):
        # Adapt config to LlamaConfig
        ensure_llama_compat_config(config)
        if getattr(config, 'attention_bias', None) is None:
            config.attention_bias = False
        if getattr(config, 'rope_scaling', None) is None:
            config.rope_scaling = None
        if getattr(config, 'pretraining_tp', None) is None:
            config.pretraining_tp = 1
        super().__init__(config)
        self.model = LolcatsLlamaModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def forward(self, *args: any, labels: Optional[torch.LongTensor] = None, **kwargs: any):
        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model(*args, **kwargs)
        hidden_states = outputs[0]
        # if False:  # getattr(self.model.layers[0].self_attn, 'train_attention', False):
        #     logits = None  # MZ 8/25: Sorry, was trying stuff
        # regular training
        if self.config.pretraining_tp > 1:
            lm_head_slices = self.lm_head.weight.split(self.vocab_size // self.config.pretraining_tp, dim=0)
            logits = [F.linear(hidden_states, lm_head_slices[i]) 
                        for i in range(self.config.pretraining_tp)]
            logits = torch.cat(logits, dim=-1)
        else:
            logits = self.lm_head(hidden_states)
        logits = logits.float()
            
        return CausalLMOutputWithPast(
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class LooooolcatsLlamaForCausalLM(LolcatsLlamaForCausalLM):
    """
    Wrapper for Llama or Mistral-like autoregressive language model
    -> Experimental / WIP; but goal is to combine chunked linear attention during training
       to process long contexts with minimally-growing memory usage
    """
    def chunk_forward(self, *args: any, **kwargs: any):
        """Call this when training / processing one chunk"""
        return super().forward(*args, **kwargs)

    def forward(
    self,
    input_ids=None,
    attention_mask=None,
    position_ids=None,
    past_key_values=None,
    inputs_embeds=None,
    labels=None,
    use_cache=None,
    output_attentions=None,
    output_hidden_states=None,
    return_dict=None,
    cache_position=None,
):
        # teacher-forcing 训练/评估：走标准全序列路径
        if labels is not None or use_cache is False:
            return super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=False if use_cache is False else use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )

        self.generating = False

        if use_cache is not True:
            use_cache = True

        if attention_mask is not None and use_cache:
            warnings.warn(
                "Sorry padding currently not supported. Setting attention_mask to None (will still be causal)."
            )
            attention_mask = None

        if past_key_values is None:
            attention_type = getattr(self.model.layers[0].self_attn, 'attention_type', None)
            past_key_values = get_attention_cache(attention_type)

        input_sequence_length = _get_input_sequence_length(input_ids, inputs_embeds)
        if input_sequence_length == 1:
            return super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=None,
                use_cache=True,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )

        assert self.training is False

        if input_ids is None:
            raise ValueError("Chunked generation requires input_ids; inputs_embeds-only generation is not supported here.")
        input_ids = torch.split(input_ids, self.state_chunk_len, dim=-1)
        if position_ids is not None:
            position_ids = torch.split(position_ids, self.state_chunk_len, dim=-1)

        all_logits = []
        for _idx, _input_ids in enumerate(input_ids):
            outputs = super().forward(
                _input_ids,
                None,
                position_ids[_idx] if position_ids is not None else None,
                past_key_values,
                inputs_embeds,
                labels=None,
                use_cache=True,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
            )
            past_key_values = outputs.past_key_values
            all_logits.append(outputs.logits)

        return CausalLMOutputWithPast(
            logits=torch.cat(all_logits, dim=-2),
            past_key_values=past_key_values,
        )
