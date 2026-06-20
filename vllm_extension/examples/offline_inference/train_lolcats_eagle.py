# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import argparse
import copy
import json
import math
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModelForCausalLM


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * x


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    return hidden_states if n_rep == 1 else hidden_states.repeat_interleave(n_rep, dim=1)


class LolcatsFeatureMapAct(nn.Module):
    def __init__(self, eps: float = 1e-12):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class LolcatsPosELU(LolcatsFeatureMapAct):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (1 + F.elu(x)).clamp(min=self.eps)


class LolcatsReLU(LolcatsFeatureMapAct):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x).clamp(min=self.eps)


class LolcatsSoftmaxDim(LolcatsFeatureMapAct):
    def __init__(self, eps: float = 1e-12, fullspace: bool = True):
        super().__init__(eps=eps)
        self.fullspace = fullspace

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fullspace:
            x = torch.cat([torch.softmax(x, dim=-1), torch.softmax(-x, dim=-1)], dim=-1)
        else:
            x = torch.softmax(x, dim=-1)
        return x.clamp(min=self.eps)


class LolcatsFeatureMapMLP(nn.Module):
    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        feature_dim: int,
        dtype: torch.dtype,
        device: torch.device,
        skip_connection: bool = False,
        bias: bool = False,
        zero_init: bool = False,
    ) -> None:
        super().__init__()
        self.skip_connection = skip_connection
        self.layer = nn.Parameter(
            torch.empty(num_heads, head_dim, feature_dim, dtype=dtype, device=device)
        )
        nn.init.kaiming_uniform_(self.layer)
        if bias:
            self.bias = nn.Parameter(
                torch.zeros(1, num_heads, 1, feature_dim, dtype=dtype, device=device)
            )
        else:
            self.register_parameter("bias", None)
        if zero_init:
            with torch.no_grad():
                self.layer.zero_()
                if skip_connection and head_dim == feature_dim:
                    eye = torch.eye(head_dim, dtype=dtype, device=device)
                    self.layer.copy_(eye.unsqueeze(0).expand(num_heads, -1, -1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.einsum("hdf,bhld->bhlf", self.layer, x)
        if self.bias is not None:
            y = y + self.bias
        return y + x if self.skip_connection else y


class LolcatsFeatureMap(nn.Module):
    def __init__(
        self,
        activation_name: str,
        eps: float = 1e-12,
        fullspace: bool = True,
        mlp: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.mlp = mlp if mlp is not None else nn.Identity()
        if activation_name == "softmax_dim":
            self.activation = LolcatsSoftmaxDim(eps=eps, fullspace=fullspace)
        elif activation_name == "pos_elu":
            self.activation = LolcatsPosELU(eps=eps)
        elif activation_name == "relu":
            self.activation = LolcatsReLU(eps=eps)
        else:
            raise ValueError(f"Unsupported lolcats feature map: {activation_name}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.mlp(x))


def _causal_linear_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, eps: float) -> torch.Tensor:
    kv = torch.einsum("bhlf,bhld->bhlfd", k.float(), v.float()).cumsum(dim=2)
    k_cumsum = k.float().cumsum(dim=2)
    y = torch.einsum("bhlf,bhlfd->bhld", q.float(), kv)
    z = torch.einsum("bhlf,bhlf->bhl", q.float(), k_cumsum).unsqueeze(-1) + eps
    return (y / z).to(dtype=v.dtype)


def _hybrid_window_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    f_q: torch.Tensor,
    f_k: torch.Tensor,
    v: torch.Tensor,
    *,
    scaling: float,
    window_factors: torch.Tensor,
    linear_factors: torch.Tensor,
    window_size: int,
    eps: float,
) -> torch.Tensor:
    seq_len = q.shape[2]
    idx = torch.arange(seq_len, device=q.device)
    causal = idx[:, None] >= idx[None, :]
    linear_mask = causal & ((idx[:, None] - idx[None, :]) >= window_size)
    window_mask = causal & ~linear_mask
    mask_window = window_mask[None, None, ...]
    mask_linear = linear_mask[None, None, ...]
    a_sm = torch.einsum("bhmd,bhnd->bhmn", q.float(), k.float()) * scaling
    a_sm = a_sm.masked_fill(~mask_window, torch.finfo(a_sm.dtype).min)
    a_sm_max = torch.amax(a_sm, dim=-1, keepdim=True)
    a_sm = window_factors * torch.exp(a_sm - a_sm_max)
    sum_sm = a_sm.sum(dim=-1, keepdim=True)
    a_ln = torch.einsum("bhmd,bhnd->bhmn", f_q.float(), f_k.float())
    a_ln = linear_factors * a_ln.masked_fill(~mask_linear, 0)
    sum_ln = a_ln.sum(dim=-1, keepdim=True)
    y = torch.einsum("bhmn,bhnd->bhmd", a_sm + a_ln, v.float())
    return (y / (sum_sm + sum_ln + eps)).to(dtype=v.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, rope_theta: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, positions: torch.Tensor, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = torch.outer(positions.float(), self.inv_freq.to(device=positions.device))
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().unsqueeze(1).to(dtype=q.dtype)
        sin = emb.sin().unsqueeze(1).to(dtype=q.dtype)
        return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


class FusionBlock(nn.Module):
    def __init__(self, hidden_size: int, cond_hidden_size: int, eps: float, use_prefusion_norm: bool) -> None:
        super().__init__()
        self.prefusion_norm = RMSNorm(hidden_size + cond_hidden_size, eps=eps) if use_prefusion_norm else nn.Identity()
        self.proj = nn.Linear(hidden_size + cond_hidden_size, hidden_size, bias=False)
        with torch.no_grad():
            self.proj.weight.zero_()
            self.proj.weight[:, :hidden_size] = torch.eye(hidden_size)

    def forward(self, input_embeds: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.proj(self.prefusion_norm(torch.cat((input_embeds, hidden_states), dim=-1)))


def _forward_norm(
    norm: nn.Module,
    x: torch.Tensor,
    residual: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if residual is not None:
        x = x + residual
        residual = x

    if isinstance(norm, nn.Identity):
        return x if residual is None else (x, residual)

    weight = getattr(norm, "weight", None)
    eps = float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6)))
    x_fp32 = x.to(torch.float32)
    x_fp32 = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
    x = x_fp32.to(dtype=x.dtype)
    if weight is not None:
        x = x * weight.to(dtype=x.dtype, device=x.device)
    return x if residual is None else (x, residual)


class LolcatsTrainAttention(nn.Module):
    def __init__(self, base_attn: nn.Module, config) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = getattr(config, "num_key_value_heads", self.num_heads)
        self.num_key_value_groups = self.num_heads // self.num_kv_heads
        self.head_dim = getattr(config, "head_dim", None) or (self.hidden_size // self.num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.qk_norm = bool(getattr(config, "qk_norm", False))
        self.attention_type = getattr(config, "attention_type", "lolcats_llama_window_sw")
        self.window_size = int(getattr(config, "window_size", 64))
        self.affine_attention_factors = bool(getattr(config, "affine_attention_factors", False))
        self.eps = float(getattr(config, "attention_eps", 1e-12))
        q_bias = getattr(base_attn.q_proj, "bias", None)
        k_bias = getattr(base_attn.k_proj, "bias", None)
        v_bias = getattr(base_attn.v_proj, "bias", None)
        use_qkv_bias = any(bias is not None for bias in (q_bias, k_bias, v_bias))
        self.qkv_proj = nn.Linear(
            self.hidden_size,
            self.q_size + 2 * self.kv_size,
            bias=use_qkv_bias,
        )
        with torch.no_grad():
            self.qkv_proj.weight.copy_(
                torch.cat(
                    [
                        base_attn.q_proj.weight.detach(),
                        base_attn.k_proj.weight.detach(),
                        base_attn.v_proj.weight.detach(),
                    ],
                    dim=0,
                )
            )
            if use_qkv_bias:
                zero_q = torch.zeros(self.q_size, dtype=self.qkv_proj.bias.dtype)
                zero_kv = torch.zeros(self.kv_size, dtype=self.qkv_proj.bias.dtype)
                self.qkv_proj.bias.copy_(
                    torch.cat(
                        [
                            q_bias.detach().cpu() if q_bias is not None else zero_q,
                            k_bias.detach().cpu() if k_bias is not None else zero_kv,
                            v_bias.detach().cpu() if v_bias is not None else zero_kv,
                        ],
                        dim=0,
                    ).to(self.qkv_proj.bias.device, dtype=self.qkv_proj.bias.dtype)
                )
        self.o_proj = copy.deepcopy(base_attn.o_proj)
        self.rotary_emb = RotaryEmbedding(self.head_dim, rope_theta=float(getattr(config, "rope_theta", 10000.0)))
        if self.qk_norm:
            self.q_norm = copy.deepcopy(base_attn.q_norm)
            self.k_norm = copy.deepcopy(base_attn.k_norm)
        self._init_feature_maps(config)
        self._init_attention_factors(config)

    def _init_feature_maps(self, config) -> None:
        feature_map_kwargs = dict(getattr(config, "feature_map_kwargs", {}) or {})
        learned_kernel_kwargs = dict(getattr(config, "learned_kernel_kwargs", {}) or {})
        mlp_kwargs = dict(
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            feature_dim=int(learned_kernel_kwargs.get("feature_dim", 64)),
            dtype=self.qkv_proj.weight.dtype,
            device=self.qkv_proj.weight.device,
            skip_connection=bool(learned_kernel_kwargs.get("skip_connection", False)),
            bias=bool(learned_kernel_kwargs.get("bias", False)),
            zero_init=bool(learned_kernel_kwargs.get("zero_init", False)),
        )
        learned_kernel = getattr(config, "learned_kernel", "untied_head_einsum")
        mlp = LolcatsFeatureMapMLP(**mlp_kwargs) if learned_kernel == "untied_head_einsum" else None
        if learned_kernel not in ("untied_head_einsum", "", "none", None):
            raise ValueError(f"Unsupported lolcats learned_kernel: {learned_kernel}")
        self.feature_map_q = LolcatsFeatureMap(
            activation_name=getattr(config, "feature_map", "softmax_dim"),
            eps=float(feature_map_kwargs.get("eps", self.eps)),
            fullspace=bool(feature_map_kwargs.get("fullspace", True)),
            mlp=mlp,
        )
        if bool(getattr(config, "tie_qk_kernels", False)):
            self.feature_map_k = self.feature_map_q
        elif mlp is not None:
            self.feature_map_k = LolcatsFeatureMap(
                activation_name=getattr(config, "feature_map", "softmax_dim"),
                eps=float(feature_map_kwargs.get("eps", self.eps)),
                fullspace=bool(feature_map_kwargs.get("fullspace", True)),
                mlp=LolcatsFeatureMapMLP(**mlp_kwargs),
            )
        else:
            self.feature_map_k = LolcatsFeatureMap(
                activation_name=getattr(config, "feature_map", "softmax_dim"),
                eps=float(feature_map_kwargs.get("eps", self.eps)),
                fullspace=bool(feature_map_kwargs.get("fullspace", True)),
            )

    def _init_attention_factors(self, config) -> None:
        init = torch.full(
            (1, self.num_heads, 1, 1),
            float(getattr(config, "init_window_factor", 0.0)),
            dtype=self.qkv_proj.weight.dtype,
            device=self.qkv_proj.weight.device,
        )
        if bool(getattr(config, "train_window_factor", True)):
            self.window_factors = nn.Parameter(init)
        else:
            self.register_buffer("window_factors", init)

    def _forward_one_sequence(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        seq_len = hidden_states.shape[0]
        if self.qk_norm:
            q = self.q_norm(q.view(seq_len, self.num_heads, self.head_dim)).view(
                seq_len, self.q_size
            )
            k = self.k_norm(
                k.view(seq_len, self.num_kv_heads, self.head_dim)
            ).view(seq_len, self.kv_size)
        q = q.view(seq_len, self.num_heads, self.head_dim)
        k = k.view(seq_len, self.num_kv_heads, self.head_dim)
        v = v.view(seq_len, self.num_kv_heads, self.head_dim)
        q, k = self.rotary_emb(positions, q, k)
        q = q.permute(1, 0, 2).unsqueeze(0)
        k = _repeat_kv(k.permute(1, 0, 2).unsqueeze(0), self.num_key_value_groups)
        v = _repeat_kv(v.permute(1, 0, 2).unsqueeze(0), self.num_key_value_groups)
        f_q = self.feature_map_q(q)
        f_k = self.feature_map_k(k)
        if "window" in self.attention_type:
            window_factors = torch.sigmoid(self.window_factors).to(dtype=q.dtype, device=q.device)
            linear_factors = 1 - window_factors if self.affine_attention_factors else torch.ones_like(window_factors)
            y = _hybrid_window_attention(
                q,
                k,
                f_q,
                f_k,
                v,
                scaling=self.scaling,
                window_factors=window_factors,
                linear_factors=linear_factors,
                window_size=self.window_size,
                eps=self.eps,
            )
        else:
            y = _causal_linear_attention(f_q, f_k, v, self.eps)
        y = y.squeeze(0).permute(1, 0, 2).reshape(seq_len, -1)
        return self.o_proj(y)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = torch.zeros_like(hidden_states)
        positions = attention_mask.long().cumsum(dim=-1) - 1
        positions = positions.clamp_min(0)
        for row in range(hidden_states.shape[0]):
            valid = int(attention_mask[row].sum().item())
            if valid > 0:
                outputs[row, :valid] = self._forward_one_sequence(positions[row, :valid], hidden_states[row, :valid])
        return outputs


class LolcatsTrainDecoderLayer(nn.Module):
    def __init__(self, base_layer: nn.Module, config, disable_input_layernorm: bool):
        super().__init__()
        self.input_layernorm = nn.Identity() if disable_input_layernorm else copy.deepcopy(base_layer.input_layernorm)
        self.self_attn = LolcatsTrainAttention(base_layer.self_attn, config)
        self.post_attention_layernorm = copy.deepcopy(base_layer.post_attention_layernorm)
        self.mlp = copy.deepcopy(base_layer.mlp)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = _forward_norm(self.input_layernorm, hidden_states)
        else:
            hidden_states, residual = _forward_norm(self.input_layernorm, hidden_states, residual)

        hidden_states = self.self_attn(hidden_states, attention_mask)
        hidden_states, residual = _forward_norm(self.post_attention_layernorm, hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class ShardedHiddenStateDataset(Dataset):
    def __init__(self, dataset_dir: Path, max_samples: int | None = None):
        metadata_path = dataset_dir / "export_metadata.json"
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            print(
                "Loaded dataset metadata:",
                {
                    "model": metadata.get("model"),
                    "model_type": metadata.get("model_type"),
                    "architectures": metadata.get("architectures"),
                    "alignment": metadata.get("alignment"),
                },
            )
        else:
            print(
                "Dataset metadata not found. If this dataset was exported before "
                "the EAGLE shift fix, it may be misaligned for training."
            )
        samples: list[dict[str, torch.Tensor]] = []
        for shard_path in sorted(dataset_dir.glob("*.pt")):
            shard_samples = torch.load(shard_path, map_location="cpu")
            if not isinstance(shard_samples, list):
                raise ValueError(f"Unexpected shard format: {shard_path}")
            samples.extend(shard_samples)
            if max_samples is not None and len(samples) >= max_samples:
                samples = samples[:max_samples]
                break
        if not samples:
            raise ValueError(f"No .pt shards found under {dataset_dir}")
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.samples[idx]


def collate_batch(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    batch_size = len(batch)
    max_len = max(int(sample["input_ids"].shape[0]) for sample in batch)
    hidden_size = int(batch[0]["hidden_states"].shape[-1])
    input_ids = torch.zeros(batch_size, max_len, dtype=torch.long)
    labels = torch.full((batch_size, max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros(batch_size, max_len, dtype=torch.long)
    hidden_states = torch.zeros(batch_size, max_len, hidden_size, dtype=torch.float32)
    for row_idx, sample in enumerate(batch):
        seq_len = int(sample["input_ids"].shape[0])
        input_ids[row_idx, :seq_len] = sample["input_ids"].long()
        labels[row_idx, :seq_len] = sample["next_token_ids"].long()
        attention_mask[row_idx, :seq_len] = sample["attention_mask"].long()
        hidden_states[row_idx, :seq_len] = sample["hidden_states"].float()
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
        "hidden_states": hidden_states,
    }


class LolcatsEagleTrainModel(nn.Module):
    def __init__(self, base_model_name: str, torch_dtype: torch.dtype, trust_remote_code: bool, gradient_checkpointing: bool, **cfg) -> None:
        super().__init__()
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
        )
        self.config = copy.deepcopy(base_model.config)
        for key, value in cfg.items():
            setattr(self.config, key, value)
        self.hidden_size = self.config.hidden_size
        self.use_final_norm = bool(getattr(self.config, "lolcats_final_norm", True))
        self.gradient_checkpointing = gradient_checkpointing
        self.embed_tokens = base_model.model.embed_tokens
        self.layers = nn.ModuleList(
            [
                LolcatsTrainDecoderLayer(layer, self.config, disable_input_layernorm=(idx == 0))
                for idx, layer in enumerate(base_model.model.layers)
            ]
        )
        self.final_norm = copy.deepcopy(base_model.model.norm) if self.use_final_norm else nn.Identity()
        self.teacher_lm_head = copy.deepcopy(base_model.lm_head)
        for p in self.teacher_lm_head.parameters():
            p.requires_grad = False
        self.lm_head = base_model.lm_head
        self.fusion = FusionBlock(
            hidden_size=self.hidden_size,
            cond_hidden_size=self.hidden_size,
            eps=self.config.rms_norm_eps,
            use_prefusion_norm=bool(getattr(self.config, "lolcats_prefusion_norm", True)),
        )
        del base_model

    def _run_layer(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return layer(hidden_states, attention_mask, residual)

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
        kl_weight: float = 0.0,
        kl_temperature: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        if hidden_states.shape[-1] != self.hidden_size:
            raise ValueError(f"Expected hidden size {self.hidden_size}, got {hidden_states.shape[-1]}")
        teacher_hidden_states = hidden_states
        hidden_states = self.fusion(self.embed_tokens(input_ids), hidden_states)
        residual = None
        for layer in self.layers:
            if self.gradient_checkpointing and self.training and residual is not None:
                hidden_states, residual = checkpoint(
                    self._run_layer,
                    layer,
                    hidden_states,
                    attention_mask,
                    residual,
                    use_reentrant=False,
                )
            else:
                hidden_states, residual = layer(hidden_states, attention_mask, residual)
        if residual is not None:
            hidden_states = hidden_states + residual
        hidden_states = _forward_norm(self.final_norm, hidden_states)
        logits = self.lm_head(hidden_states)
        out = {"logits": logits}
        if labels is not None:
            ce_loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                labels.reshape(-1),
                ignore_index=-100,
            )
            out["ce_loss"] = ce_loss

            valid_mask = labels.ne(-100)
            if valid_mask.any():
                preds = logits.argmax(dim=-1)
                out["token_accuracy"] = (preds.eq(labels) & valid_mask).sum() / valid_mask.sum()
            else:
                out["token_accuracy"] = logits.new_tensor(0.0)

            loss = ce_loss
            if kl_weight > 0:
                with torch.no_grad():
                    teacher_logits = self.teacher_lm_head(teacher_hidden_states)
                temperature = float(kl_temperature)
                student_log_probs = F.log_softmax(logits / temperature, dim=-1)
                teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
                token_kl = F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(dim=-1)
                if valid_mask.any():
                    kl_loss = token_kl.masked_select(valid_mask).mean() * (temperature**2)
                else:
                    kl_loss = logits.new_tensor(0.0)
                out["kl_loss"] = kl_loss
                loss = loss + float(kl_weight) * kl_loss
            else:
                out["kl_loss"] = logits.new_tensor(0.0)
            out["loss"] = loss
        return out

    def set_trainable_parts(self, train_last_n_layers: int, train_embeddings: bool, train_lm_head: bool) -> None:
        for p in self.parameters():
            p.requires_grad = False
        for p in self.fusion.parameters():
            p.requires_grad = True
        if train_last_n_layers > 0:
            for layer in self.layers[-train_last_n_layers:]:
                for p in layer.parameters():
                    p.requires_grad = True
            for p in self.final_norm.parameters():
                p.requires_grad = True
        if train_embeddings:
            for p in self.embed_tokens.parameters():
                p.requires_grad = True
        if train_lm_head:
            for p in self.lm_head.parameters():
                p.requires_grad = True
        self.fusion.float()
        if train_last_n_layers > 0:
            for layer in self.layers[-train_last_n_layers:]:
                layer.float()
            self.final_norm.float()
        if train_embeddings:
            self.embed_tokens.float()
        if train_lm_head:
            self.lm_head.float()

    def export_vllm_state_dict(self, save_embed_tokens: bool) -> dict[str, torch.Tensor]:
        exported: dict[str, torch.Tensor] = {}
        if save_embed_tokens:
            exported["model.embed_tokens.weight"] = self.embed_tokens.weight.detach().cpu().contiguous()
        for name, tensor in self.fusion.state_dict().items():
            exported[f"model.fusion.{name}"] = tensor.detach().cpu().contiguous()
        for name, tensor in self.layers.state_dict().items():
            exported[f"model.layers.{name}"] = tensor.detach().cpu().contiguous()
        if self.use_final_norm:
            for name, tensor in self.final_norm.state_dict().items():
                tensor = tensor.detach().cpu().contiguous()
                exported[f"final_norm.{name}"] = tensor
                exported[f"norm.{name}"] = tensor.clone()

        return exported


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--per-device-batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=16)
    parser.add_argument("--num-epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--train-last-n-layers", type=int, default=4)
    parser.add_argument("--train-embeddings", action="store_true")
    parser.add_argument("--train-lm-head", action="store_true")
    parser.add_argument("--save-embed-tokens", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--attention-type", default="lolcats_llama_window_sw")
    parser.add_argument("--window-size", type=int, default=64)
    parser.add_argument("--affine-attention-factors", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--attention-eps", type=float, default=1e-12)
    parser.add_argument("--feature-map", default="softmax_dim", choices=["softmax_dim", "pos_elu", "relu"])
    parser.add_argument("--feature-map-fullspace", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--learned-kernel", default="untied_head_einsum", choices=["untied_head_einsum", "none"])
    parser.add_argument("--feature-dim", type=int, default=64)
    parser.add_argument("--tie-qk-kernels", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--init-window-factor", type=float, default=0.0)
    parser.add_argument("--train-window-factor", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--learned-kernel-skip-connection", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--learned-kernel-bias", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--learned-kernel-zero-init", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--use-prefusion-norm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-final-norm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--kl-weight", type=float, default=0.0)
    parser.add_argument("--kl-temperature", type=float, default=1.0)
    return parser.parse_args()


def resolve_dtype(name: str) -> torch.dtype:
    return {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[name]


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def map_lolcats_architecture_name(arch: str) -> str:
    if arch.startswith("Lolcats"):
        return arch
    if arch == "Qwen2ForCausalLM":
        return "LolcatsEagleQwen2ForCausalLM"
    if arch == "MistralForCausalLM":
        return "LolcatsEagleMistralForCausalLM"
    return f"LolcatsEagle{arch}"


def build_config_dict(args: argparse.Namespace) -> dict:
    base_config = AutoConfig.from_pretrained(
        args.base_model, trust_remote_code=args.trust_remote_code
    )
    base_config_dict = base_config.to_dict()
    architectures = getattr(base_config, "architectures", None)
    if not architectures:
        raise ValueError(
            "Base model config must define `architectures` so vLLM can map the "
            "lolcats_eagle wrapper to a concrete model class."
        )

    return {
        "model_type": "lolcats_eagle",
        "architectures": [
            map_lolcats_architecture_name(arch) for arch in architectures
        ],
        "method": "eagle",
        "attention_type": args.attention_type,
        "state_chunk_len": 512,
        "window_size": args.window_size,
        "affine_attention_factors": args.affine_attention_factors,
        "attention_eps": args.attention_eps,
        "feature_map": args.feature_map,
        "feature_map_kwargs": {
            "eps": args.attention_eps,
            "fullspace": args.feature_map_fullspace,
        },
        "learned_kernel": args.learned_kernel,
        "learned_kernel_kwargs": {
            "feature_dim": args.feature_dim,
            "skip_connection": args.learned_kernel_skip_connection,
            "bias": args.learned_kernel_bias,
            "zero_init": args.learned_kernel_zero_init,
        },
        "tie_qk_kernels": args.tie_qk_kernels,
        "init_window_factor": args.init_window_factor,
        "train_window_factor": args.train_window_factor,
        "lolcats_prefusion_norm": args.use_prefusion_norm,
        "lolcats_final_norm": args.use_final_norm,
        "model": base_config_dict,
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    dataset = ShardedHiddenStateDataset(Path(args.dataset_dir), max_samples=args.max_samples)
    dataloader = DataLoader(dataset, batch_size=args.per_device_batch_size, shuffle=True, collate_fn=collate_batch)
    dtype = resolve_dtype(args.dtype)
    device = torch.device(args.device)
    model = LolcatsEagleTrainModel(
        base_model_name=args.base_model,
        torch_dtype=dtype,
        trust_remote_code=args.trust_remote_code,
        gradient_checkpointing=args.gradient_checkpointing,
        attention_type=args.attention_type,
        window_size=args.window_size,
        affine_attention_factors=args.affine_attention_factors,
        attention_eps=args.attention_eps,
        feature_map=args.feature_map,
        feature_map_kwargs={"eps": args.attention_eps, "fullspace": args.feature_map_fullspace},
        learned_kernel=args.learned_kernel,
        learned_kernel_kwargs={
            "feature_dim": args.feature_dim,
            "skip_connection": args.learned_kernel_skip_connection,
            "bias": args.learned_kernel_bias,
            "zero_init": args.learned_kernel_zero_init,
        },
        tie_qk_kernels=args.tie_qk_kernels,
        init_window_factor=args.init_window_factor,
        train_window_factor=args.train_window_factor,
        lolcats_prefusion_norm=args.use_prefusion_norm,
        lolcats_final_norm=args.use_final_norm,
    )
    model.set_trainable_parts(args.train_last_n_layers, args.train_embeddings, args.train_lm_head)
    model.to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("No trainable parameters selected.")
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, math.ceil(len(dataloader) * args.num_epochs / max(1, args.grad_accum_steps)))
    warmup_steps = int(total_steps * args.warmup_ratio)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / max(1, warmup_steps)
        progress = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda" and dtype == torch.float16))
    global_step = 0
    optimizer.zero_grad(set_to_none=True)
    model.train()
    for epoch in range(args.num_epochs):
        for step, batch in enumerate(dataloader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda" and dtype != torch.float32)):
                outputs = model(
                    **batch,
                    kl_weight=args.kl_weight,
                    kl_temperature=args.kl_temperature,
                )
                loss = outputs["loss"] / args.grad_accum_steps
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            if step % args.grad_accum_steps == 0:
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1
                if global_step % args.log_every == 0:
                    print(
                        "epoch="
                        f"{epoch + 1} "
                        f"step={global_step} "
                        f"loss={outputs['loss'].item():.4f} "
                        f"ce={outputs['ce_loss'].item():.4f} "
                        f"kl={outputs['kl_loss'].item():.4f} "
                        f"acc={outputs['token_accuracy'].item():.4f} "
                        f"lr={scheduler.get_last_lr()[0]:.6e}"
                    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_file(model.export_vllm_state_dict(save_embed_tokens=args.save_embed_tokens), str(output_dir / "model.safetensors"), metadata={"format": "pt"})
    with (output_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(build_config_dict(args), f, indent=2, sort_keys=True)
        f.write("\n")
    with (output_dir / "train_args.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"Saved checkpoint to {output_dir}")


if __name__ == "__main__":
    main()
