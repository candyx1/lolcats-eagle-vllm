# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import time
from collections.abc import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LlamaConfig, Qwen2Config

from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig
from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.attention import (
    Attention,
    get_attention_context,
    unified_kv_cache_update,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
    sharded_weight_loader,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.transformers_utils.config import set_default_rope_theta
from vllm.v1.attention.backend import AttentionType
from vllm.model_executor.models.llama import LlamaDecoderLayer, LlamaForCausalLM
from vllm.model_executor.models.qwen2 import Qwen2ForCausalLM, Qwen2MLP

from .utils import (
    AutoWeightsLoader,
    get_draft_quant_config,
    extract_layer_index,
    make_empty_intermediate_tensors_factory,
    maybe_prefix,
    process_eagle_weight,
)

logger = init_logger(__name__)
_LOLCATS_PROFILE = os.getenv("LOLCATS_PROFILE", "0").lower() not in (
    "",
    "0",
    "false",
    "no",
)
_LOLCATS_DEBUG_SYNC = os.getenv("LOLCATS_DEBUG_SYNC", "0").lower() not in (
    "",
    "0",
    "false",
    "no",
)


def _log_missing_loaded_weights(
    model: nn.Module,
    loaded_params: set[str],
    *,
    model_name: str,
) -> None:
    params_and_buffers = {
        *dict(model.named_parameters()).keys(),
        *dict(model.named_buffers()).keys(),
    }
    missing: list[str] = []
    for name in sorted(params_and_buffers):
        if name in loaded_params:
            continue
        if (
            hasattr(model, "has_own_embed_tokens")
            and not getattr(model, "has_own_embed_tokens")
            and "embed_tokens" in name
        ):
            continue
        if (
            hasattr(model, "has_own_lm_head")
            and not getattr(model, "has_own_lm_head")
            and "lm_head" in name
        ):
            continue
        missing.append(name)
    if missing:
        preview = ", ".join(missing[:12])
        if len(missing) > 12:
            preview += ", ..."
        logger.warning(
            "%s loaded with %d missing parameter/buffer names. First missing: %s",
            model_name,
            len(missing),
            preview,
        )


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    return hidden_states.repeat_interleave(n_rep, dim=1)


def _iter_sequence_spans(positions: torch.Tensor) -> list[tuple[int, int]]:
    positions = positions.flatten()
    if positions.numel() == 0:
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    for idx in range(1, positions.numel()):
        if positions[idx] <= positions[idx - 1]:
            spans.append((start, idx))
            start = idx
    spans.append((start, positions.numel()))
    return spans


def _iter_request_spans_from_query_start_loc(
    query_start_loc_cpu: torch.Tensor | None,
    num_tokens: int,
) -> list[tuple[int, int]]:
    if query_start_loc_cpu is None or query_start_loc_cpu.numel() <= 1:
        return [(0, num_tokens)] if num_tokens > 0 else []
    spans: list[tuple[int, int]] = []
    for idx in range(query_start_loc_cpu.numel() - 1):
        start = int(query_start_loc_cpu[idx].item())
        end = int(query_start_loc_cpu[idx + 1].item())
        if end > start:
            spans.append((start, end))
    return spans


def _get_query_start_loc_cpu(attn_metadata: object) -> torch.Tensor | None:
    query_start_loc_cpu = getattr(attn_metadata, "query_start_loc_cpu", None)
    if query_start_loc_cpu is not None:
        return query_start_loc_cpu
    query_start_loc = getattr(attn_metadata, "query_start_loc", None)
    if isinstance(query_start_loc, torch.Tensor):
        return query_start_loc.to("cpu")
    return None


def _get_request_query_len(attn_metadata: object, request_idx: int) -> int | None:
    query_start_loc_cpu = _get_query_start_loc_cpu(attn_metadata)
    if query_start_loc_cpu is None:
        return None
    if request_idx + 1 >= query_start_loc_cpu.numel():
        return None
    start = int(query_start_loc_cpu[request_idx].item())
    end = int(query_start_loc_cpu[request_idx + 1].item())
    return max(end - start, 0)


def _get_block_table(attn_metadata: object) -> torch.Tensor | None:
    block_table = getattr(attn_metadata, "block_table_tensor", None)
    if block_table is not None:
        return block_table
    block_table = getattr(attn_metadata, "block_table", None)
    if isinstance(block_table, torch.Tensor):
        return block_table
    return None


def _get_lolcats_attn_context(
    layer_name: str,
) -> tuple[tuple[object, torch.Tensor] | None, str]:
    if not is_forward_context_available():
        return None, "forward_context_unavailable"

    forward_context = get_forward_context()
    attn_layer = forward_context.no_compile_layers.get(layer_name)
    if attn_layer is None:
        sample_keys = list(forward_context.no_compile_layers.keys())[:3]
        return None, f"missing_no_compile_layer sample={sample_keys}"

    attn_metadata = forward_context.attn_metadata
    if isinstance(attn_metadata, dict):
        layer_attn_metadata = attn_metadata.get(layer_name)
        if layer_attn_metadata is None:
            sample_keys = list(attn_metadata.keys())[:3]
            return None, f"missing_attn_metadata_dict sample={sample_keys}"
    elif isinstance(attn_metadata, list):
        layer_attn_metadata = None
        for metadata_dict in attn_metadata:
            if isinstance(metadata_dict, dict) and layer_name in metadata_dict:
                layer_attn_metadata = metadata_dict[layer_name]
                break
        if layer_attn_metadata is None:
            sample_keys: list[str] = []
            for metadata_dict in attn_metadata:
                if isinstance(metadata_dict, dict):
                    sample_keys.extend(list(metadata_dict.keys())[:2])
            return None, f"missing_attn_metadata_list sample={sample_keys[:4]}"
    else:
        return None, f"unsupported_attn_metadata_type={type(attn_metadata).__name__}"

    kv_cache = attn_layer.kv_cache[0]
    if not isinstance(kv_cache, torch.Tensor) or kv_cache.numel() == 0:
        return None, "empty_kv_cache"

    return (layer_attn_metadata, kv_cache), "ok"


def _maybe_cuda_sync(*tensors: torch.Tensor) -> None:
    if not _LOLCATS_PROFILE or torch.compiler.is_compiling():
        return
    for tensor in tensors:
        if isinstance(tensor, torch.Tensor) and tensor.is_cuda:
            torch.cuda.synchronize(tensor.device)
            return


def _log_profile(stage: str, start_time: float, *tensors: torch.Tensor, extra: str = "") -> None:
    if not _LOLCATS_PROFILE or torch.compiler.is_compiling():
        return
    _maybe_cuda_sync(*tensors)
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    suffix = f" {extra}" if extra else ""
    logger.info(
        "lolcats_profile tp_rank=%d stage=%s elapsed_ms=%.2f%s",
        get_tensor_model_parallel_rank(),
        stage,
        elapsed_ms,
        suffix,
    )


def _debug_sync(label: str, *tensors: torch.Tensor) -> None:
    if not _LOLCATS_DEBUG_SYNC:
        return

    sync_device: torch.device | None = None
    for tensor in tensors:
        if isinstance(tensor, torch.Tensor):
            if sync_device is None and tensor.is_cuda:
                sync_device = tensor.device
            if tensor.is_floating_point():
                finite = torch.isfinite(tensor).all()
                if not bool(finite.item()):
                    raise ValueError(
                        f"Non-finite tensor detected after {label}: "
                        f"shape={tuple(tensor.shape)} dtype={tensor.dtype}"
                    )

    if sync_device is not None:
        torch.cuda.synchronize(sync_device)


def _profile_now() -> float:
    if not _LOLCATS_PROFILE or torch.compiler.is_compiling():
        return 0.0
    return time.perf_counter()


def _disable_lolcats_torch_compile(_: VllmConfig) -> bool:
    # The custom lolcats EAGLE drafter still relies on Python-side control flow
    # and shape handling that is not robust under vLLM's AOT/fullgraph path.
    # Keep it on eager execution so speculative debug can run reliably.
    return False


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
            return torch.cat(
                [torch.softmax(x, dim=-1), torch.softmax(-x, dim=-1)],
                dim=-1,
            ).clamp(min=self.eps)
        return torch.softmax(x, dim=-1).clamp(min=self.eps)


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
        projected = torch.einsum("hdf,bhld->bhlf", self.layer, x)
        if self.bias is not None:
            projected = projected + self.bias
        return projected + x if self.skip_connection else projected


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

    def q_map(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)

    def k_map(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)


def _set_lolcats_feature_map_weight_attrs(feature_map: "LolcatsFeatureMap") -> None:
    mlp = getattr(feature_map, "mlp", None)
    if not isinstance(mlp, LolcatsFeatureMapMLP):
        return
    set_weight_attrs(mlp.layer, {"weight_loader": sharded_weight_loader(0)})
    if mlp.bias is not None:
        set_weight_attrs(mlp.bias, {"weight_loader": sharded_weight_loader(1)})


def _causal_linear_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    kv = torch.einsum("bhlf,bhld->bhlfd", k.float(), v.float()).cumsum(dim=2)
    k_cumsum = k.float().cumsum(dim=2)
    y = torch.einsum("bhlf,bhlfd->bhld", q.float(), kv)
    z = torch.einsum("bhlf,bhlf->bhl", q.float(), k_cumsum).unsqueeze(-1) + eps
    return (y / z).to(dtype=v.dtype)


def _sliding_window_masks(
    seq_len: int,
    window_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    idx = torch.arange(seq_len, device=device)
    causal = idx[:, None] >= idx[None, :]
    linear_mask = causal & ((idx[:, None] - idx[None, :]) >= window_size)
    window_mask = causal & ~linear_mask
    return window_mask[None, None, ...], linear_mask[None, None, ...]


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
    profile_start = _profile_now()
    seq_len = q.shape[2]
    mask_window, mask_linear = _sliding_window_masks(seq_len, window_size, q.device)

    a_sm = torch.einsum("bhmd,bhnd->bhmn", q.float(), k.float()) * scaling
    a_sm = a_sm.masked_fill(~mask_window, torch.finfo(a_sm.dtype).min)
    a_sm_max = torch.amax(a_sm, dim=-1, keepdim=True)
    a_sm = window_factors * torch.exp(a_sm - a_sm_max)
    sum_sm = a_sm.sum(dim=-1, keepdim=True)

    a_ln = torch.einsum("bhmd,bhnd->bhmn", f_q.float(), f_k.float())
    a_ln = linear_factors * a_ln.masked_fill(~mask_linear, 0)
    sum_ln = a_ln.sum(dim=-1, keepdim=True)

    y = torch.einsum("bhmn,bhnd->bhmd", a_sm + a_ln, v.float())
    output = (y / (sum_sm + sum_ln + eps)).to(dtype=v.dtype)
    _log_profile(
        "_hybrid_window_attention",
        profile_start,
        output,
        extra=f"seq_len={seq_len} num_heads={q.shape[1]}",
    )
    return output


def _masked_feature_map_attention(
    f_q: torch.Tensor,
    f_k: torch.Tensor,
    v: torch.Tensor,
    *,
    query_positions: torch.Tensor,
    key_positions: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    causal = query_positions[:, None] >= key_positions[None, :]
    weights = torch.einsum("bhmd,bhnd->bhmn", f_q.float(), f_k.float())
    weights = weights.masked_fill(~causal[None, None, ...], 0)
    denom = weights.sum(dim=-1, keepdim=True) + eps
    numer = torch.einsum("bhmn,bhnd->bhmd", weights, v.float())
    return (numer / denom).to(dtype=v.dtype)


def _hybrid_window_attention_with_history(
    q: torch.Tensor,
    k: torch.Tensor,
    f_q: torch.Tensor,
    f_k: torch.Tensor,
    v: torch.Tensor,
    *,
    query_positions: torch.Tensor,
    key_positions: torch.Tensor,
    scaling: float,
    window_factors: torch.Tensor,
    linear_factors: torch.Tensor,
    window_size: int,
    eps: float,
) -> torch.Tensor:
    causal = query_positions[:, None] >= key_positions[None, :]
    linear_mask = causal & ((query_positions[:, None] - key_positions[None, :]) >= window_size)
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


class LolcatsAttention(nn.Module):
    def __init__(
        self,
        config: LlamaConfig,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        max_position_embeddings: int = 8192,
        quant_config: QuantizationConfig | None = None,
        bias: bool = False,
        bias_o_proj: bool = False,
        cache_config: CacheConfig | None = None,
        prefix: str = "",
        attn_type: str = "decoder",
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = num_heads
        self.total_num_kv_heads = num_kv_heads
        self.num_heads = self.total_num_heads // tp_size
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.num_key_value_groups = self.num_heads // self.num_kv_heads
        self.head_dim = getattr(config, "head_dim", None) or (
            hidden_size // self.total_num_heads
        )
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.max_position_embeddings = max_position_embeddings
        self.attention_type = getattr(config, "attention_type", "lolcats_llama_window_sw")
        self.window_size = getattr(config, "window_size", 64)
        self.affine_attention_factors = getattr(
            config, "affine_attention_factors", False
        )
        self.eps = getattr(config, "attention_eps", 1e-12)

        self.qkv_proj = QKVParallelLinear(
            hidden_size=hidden_size,
            head_size=self.head_dim,
            total_num_heads=self.total_num_heads,
            total_num_kv_heads=self.total_num_kv_heads,
            bias=bias,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            input_size=self.total_num_heads * self.head_dim,
            output_size=hidden_size,
            bias=bias_o_proj,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        self.layer_idx = extract_layer_index(prefix)
        self._init_rotary_emb(config, quant_config)
        self._init_feature_maps(config)
        self._init_attention_factors(config)
        # Use a standard Attention layer as the KV-cache owner so the custom
        # lolcats attention path can read real decode history from vLLM's
        # block table + KV cache instead of implicitly degenerating to
        # single-token attention during speculative decoding.
        self.attn = Attention(
            num_heads=self.num_heads,
            head_size=self.head_dim,
            scale=self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            attn_type=attn_type or AttentionType.DECODER,
        )

    def _proj_param(self) -> torch.nn.Parameter:
        return next(self.qkv_proj.parameters())

    def _init_rotary_emb(
        self,
        config: LlamaConfig,
        quant_config: QuantizationConfig | None,
    ) -> None:
        is_neox_style = not (
            quant_config and quant_config.get_name() == "gguf" and config.model_type == "llama"
        )
        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=self.max_position_embeddings,
            rope_parameters=getattr(config, "rope_parameters", None),
            is_neox_style=is_neox_style,
        )

    def _init_feature_maps(self, config: LlamaConfig) -> None:
        feature_map_name = getattr(config, "feature_map", "softmax_dim")
        feature_map_kwargs = dict(getattr(config, "feature_map_kwargs", {}) or {})
        feature_map_eps = float(feature_map_kwargs.get("eps", self.eps))
        feature_map_fullspace = bool(feature_map_kwargs.get("fullspace", True))

        learned_kernel = getattr(config, "learned_kernel", "untied_head_einsum")
        learned_kernel_kwargs = dict(getattr(config, "learned_kernel_kwargs", {}) or {})
        learned_kernel_module: nn.Module | None = None
        if learned_kernel == "untied_head_einsum":
            proj_param = self._proj_param()
            learned_kernel_module = LolcatsFeatureMapMLP(
                num_heads=self.num_heads,
                head_dim=self.head_dim,
                feature_dim=int(learned_kernel_kwargs.get("feature_dim", 64)),
                dtype=proj_param.dtype,
                device=proj_param.device,
                skip_connection=bool(learned_kernel_kwargs.get("skip_connection", False)),
                bias=bool(learned_kernel_kwargs.get("bias", False)),
                zero_init=bool(learned_kernel_kwargs.get("zero_init", False)),
            )
        elif learned_kernel not in (None, "", "none"):
            raise ValueError(f"Unsupported lolcats learned_kernel: {learned_kernel}")

        self.feature_map_q = LolcatsFeatureMap(
            activation_name=feature_map_name,
            eps=feature_map_eps,
            fullspace=feature_map_fullspace,
            mlp=learned_kernel_module,
        )
        if bool(getattr(config, "tie_qk_kernels", False)):
            self.feature_map_k = self.feature_map_q
        elif learned_kernel_module is not None:
            proj_param = self._proj_param()
            self.feature_map_k = LolcatsFeatureMap(
                activation_name=feature_map_name,
                eps=feature_map_eps,
                fullspace=feature_map_fullspace,
                mlp=LolcatsFeatureMapMLP(
                    num_heads=self.num_heads,
                    head_dim=self.head_dim,
                    feature_dim=int(learned_kernel_kwargs.get("feature_dim", 64)),
                    dtype=proj_param.dtype,
                    device=proj_param.device,
                    skip_connection=bool(learned_kernel_kwargs.get("skip_connection", False)),
                    bias=bool(learned_kernel_kwargs.get("bias", False)),
                    zero_init=bool(learned_kernel_kwargs.get("zero_init", False)),
                ),
            )
        else:
            self.feature_map_k = LolcatsFeatureMap(
                activation_name=feature_map_name,
                eps=feature_map_eps,
                fullspace=feature_map_fullspace,
            )

        _set_lolcats_feature_map_weight_attrs(self.feature_map_q)
        if self.feature_map_k is not self.feature_map_q:
            _set_lolcats_feature_map_weight_attrs(self.feature_map_k)

    def _init_attention_factors(self, config: LlamaConfig) -> None:
        init_window_factor = float(getattr(config, "init_window_factor", 0.0))
        train_window_factor = bool(getattr(config, "train_window_factor", True))
        proj_param = self._proj_param()
        shape = (1, self.num_heads, 1, 1)
        init = init_window_factor * torch.ones(
            shape,
            device=proj_param.device,
            dtype=proj_param.dtype,
        )
        if train_window_factor:
            self.window_factors = nn.Parameter(init)
        else:
            self.register_buffer("window_factors", init)
        set_weight_attrs(self.window_factors, {"weight_loader": sharded_weight_loader(1)})

    def _project_qkv(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        seq_len = hidden_states.shape[0]
        q = q.view(seq_len, self.num_heads, self.head_dim)
        k = k.view(seq_len, self.num_kv_heads, self.head_dim)
        v = v.view(seq_len, self.num_kv_heads, self.head_dim)
        _debug_sync("project_qkv", q, k, v)
        return q, k, v

    def _run_lolcats_attention(
        self,
        *,
        query_positions: torch.Tensor,
        q: torch.Tensor,
        key_positions: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        q_attn = q.permute(1, 0, 2).unsqueeze(0)
        k_attn = k.permute(1, 0, 2).unsqueeze(0)
        v_attn = v.permute(1, 0, 2).unsqueeze(0)
        k_attn = _repeat_kv(k_attn, self.num_key_value_groups)
        v_attn = _repeat_kv(v_attn, self.num_key_value_groups)

        f_q = self.feature_map_q(q_attn)
        f_k = self.feature_map_k(k_attn)
        if torch.compiler.is_compiling():
            # Avoid data-dependent bools like torch.equal(...) during Dynamo
            # capture. In compiled warmup we only rely on static shape and
            # Python object identity to recognize the self-attention path.
            same_sequence = (
                query_positions.shape == key_positions.shape
                and query_positions is key_positions
            )
        else:
            same_sequence = (
                query_positions.shape == key_positions.shape
                and torch.equal(query_positions, key_positions)
            )
        if "window" in self.attention_type:
            window_factors = torch.sigmoid(self.window_factors).to(
                dtype=q_attn.dtype, device=q_attn.device
            )
            linear_factors = (
                1 - window_factors
                if self.affine_attention_factors
                else torch.ones_like(window_factors)
            )
            if same_sequence:
                attn_output = _hybrid_window_attention(
                    q_attn,
                    k_attn,
                    f_q,
                    f_k,
                    v_attn,
                    scaling=self.scaling,
                    window_factors=window_factors,
                    linear_factors=linear_factors,
                    window_size=self.window_size,
                    eps=self.eps,
                )
            else:
                attn_output = _hybrid_window_attention_with_history(
                    q_attn,
                    k_attn,
                    f_q,
                    f_k,
                    v_attn,
                    query_positions=query_positions,
                    key_positions=key_positions,
                    scaling=self.scaling,
                    window_factors=window_factors,
                    linear_factors=linear_factors,
                    window_size=self.window_size,
                    eps=self.eps,
                )
        else:
            if same_sequence:
                attn_output = _causal_linear_attention(f_q, f_k, v_attn, self.eps)
            else:
                attn_output = _masked_feature_map_attention(
                    f_q,
                    f_k,
                    v_attn,
                    query_positions=query_positions,
                    key_positions=key_positions,
                    eps=self.eps,
                )

        attn_output = attn_output.squeeze(0).permute(1, 0, 2).reshape(q.shape[0], -1)
        output, _ = self.o_proj(attn_output)
        _debug_sync("run_lolcats_attention", output)
        return output

    def _gather_request_kv_cache(
        self,
        kv_cache: torch.Tensor,
        block_table_row: torch.Tensor,
        seq_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key_cache, value_cache = kv_cache.unbind(1)
        block_size = key_cache.shape[1]
        if seq_len <= 0:
            raise ValueError(f"Expected positive seq_len, got {seq_len}")
        block_table_row = block_table_row.reshape(-1)
        token_positions = torch.arange(seq_len, device=block_table_row.device, dtype=torch.long)
        block_indices = torch.div(token_positions, block_size, rounding_mode="floor")
        if block_indices.numel() > 0:
            max_block_index = int(block_indices.max().item())
            if max_block_index >= block_table_row.shape[0]:
                raise ValueError(
                    f"Block table too small for seq_len={seq_len}: "
                    f"max_block_index={max_block_index}, block_table_row_len={block_table_row.shape[0]}"
                )
        block_indices_cpu = block_indices.to("cpu")
        block_table_row_cpu = block_table_row.to("cpu")
        block_numbers_cpu = block_table_row_cpu.index_select(0, block_indices_cpu).to(torch.long)
        if block_numbers_cpu.numel() > 0 and int(block_numbers_cpu.min().item()) < 0:
            raise ValueError(
                f"Encountered negative block numbers while gathering KV cache: "
                f"min_block={int(block_numbers_cpu.min().item())}, seq_len={seq_len}"
            )
        block_numbers = block_numbers_cpu.to(device=block_table_row.device, non_blocking=False)
        slot_ids = block_numbers * block_size + (token_positions % block_size)
        flat_key_cache = key_cache.reshape(-1, self.num_kv_heads, self.head_dim)
        flat_value_cache = value_cache.reshape(-1, self.num_kv_heads, self.head_dim)
        if slot_ids.numel() > 0:
            min_slot = int(slot_ids.min().item())
            max_slot = int(slot_ids.max().item())
            if min_slot < 0 or max_slot >= flat_key_cache.shape[0]:
                raise ValueError(
                    f"KV cache slot ids out of range: min_slot={min_slot}, max_slot={max_slot}, "
                    f"cache_slots={flat_key_cache.shape[0]}, seq_len={seq_len}, block_size={block_size}"
                )
        gathered_k = flat_key_cache.index_select(0, slot_ids)
        gathered_v = flat_value_cache.index_select(0, slot_ids)
        _debug_sync("gather_request_kv_cache", gathered_k, gathered_v)
        return (gathered_k, gathered_v)

    def _forward_one_request(
        self,
        request_idx: int,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        attn_context: tuple[object, torch.Tensor] | None,
    ) -> torch.Tensor:
        profile_start = _profile_now()
        q, k, v = self._project_qkv(positions, hidden_states)
        if attn_context is not None:
            unified_kv_cache_update(k, v, self.attn.layer_name)
            _debug_sync("unified_kv_cache_update", k, v)

        query_len = hidden_states.shape[0]
        if attn_context is None:
            output = self._run_lolcats_attention(
                query_positions=positions,
                q=q,
                key_positions=positions,
                k=k,
                v=v,
            )
        else:
            attn_metadata, kv_cache = attn_context
            if request_idx >= int(attn_metadata.seq_lens.shape[0]):
                raise ValueError(
                    f"request_idx={request_idx} out of range for seq_lens "
                    f"(num_reqs={int(attn_metadata.seq_lens.shape[0])})"
                )
            total_seq_len = int(attn_metadata.seq_lens[request_idx].item())
            metadata_query_len = _get_request_query_len(attn_metadata, request_idx)
            effective_query_len = metadata_query_len if metadata_query_len is not None else query_len
            if effective_query_len != query_len:
                raise ValueError(
                    f"Query length mismatch for request_idx={request_idx}: "
                    f"metadata_query_len={effective_query_len}, local_query_len={query_len}"
                )
            context_len = max(total_seq_len - effective_query_len, 0)
            if context_len == 0:
                output = self._run_lolcats_attention(
                    query_positions=positions,
                    q=q,
                    key_positions=positions,
                    k=k,
                    v=v,
                )
            else:
                block_table = _get_block_table(attn_metadata)
                if block_table is None:
                    raise ValueError(
                        f"Attention metadata for {self.attn.layer_name} does not expose a block table"
                    )
                if request_idx >= int(block_table.shape[0]):
                    raise ValueError(
                        f"request_idx={request_idx} out of range for block_table "
                        f"(num_rows={int(block_table.shape[0])})"
                    )
                past_k, past_v = self._gather_request_kv_cache(
                    kv_cache,
                    block_table[request_idx],
                    context_len,
                )
                full_k = torch.cat((past_k.to(dtype=k.dtype), k), dim=0)
                full_v = torch.cat((past_v.to(dtype=v.dtype), v), dim=0)
                history_positions = torch.arange(
                    context_len,
                    device=positions.device,
                    dtype=positions.dtype,
                )
                key_positions = torch.cat((history_positions, positions), dim=0)
                output = self._run_lolcats_attention(
                    query_positions=positions,
                    q=q,
                    key_positions=key_positions,
                    k=full_k,
                    v=full_v,
                )
        _log_profile(
            "_forward_one_sequence",
            profile_start,
            output,
            extra=f"seq_len={query_len} hidden={hidden_states.shape[-1]} req={request_idx}",
        )
        return output

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        profile_start = _profile_now()
        if hidden_states.ndim != 2:
            raise ValueError(
                f"LolcatsAttention expects flattened [num_tokens, hidden] input, got {tuple(hidden_states.shape)}"
            )
        attn_context: tuple[object, torch.Tensor] | None = None
        cache_reason = "disabled"
        spans: list[tuple[int, int]]
        if torch.compiler.is_compiling():
            # Dynamo cannot trace span discovery based on runtime token values.
            # During compiled warmup/profile runs we conservatively treat the
            # flattened token buffer as a single request span.
            spans = [(0, hidden_states.shape[0])]
            cache_reason = "compile_single_span"
        elif is_forward_context_available():
            attn_context, cache_reason = _get_lolcats_attn_context(self.attn.layer_name)
            if attn_context is not None:
                attn_metadata, _ = attn_context
                spans = _iter_request_spans_from_query_start_loc(
                    _get_query_start_loc_cpu(attn_metadata),
                    hidden_states.shape[0],
                )
            else:
                spans = _iter_sequence_spans(positions)
        else:
            spans = _iter_sequence_spans(positions)
        outputs = torch.empty_like(hidden_states)
        for request_idx, (start, end) in enumerate(spans):
            outputs[start:end] = self._forward_one_request(
                request_idx,
                positions[start:end],
                hidden_states[start:end],
                attn_context,
            )
        _log_profile(
            "LolcatsAttention.forward",
            profile_start,
            outputs,
            extra=(
                f"num_tokens={hidden_states.shape[0]} spans={len(spans)} "
                f"cache={'yes' if attn_context is not None else 'no'} reason={cache_reason}"
            ),
        )
        return outputs


class LolcatsFusion(nn.Module):
    """Minimal hidden-state fusion block for a lolcats-style EAGLE drafter.

    This intentionally keeps the fusion logic simple and leaves a single,
    explicit replacement point for the actual lolcats-oL linear attention stack.
    """

    def __init__(
        self,
        hidden_size: int,
        eps: float,
        params_dtype: torch.dtype,
        quant_config: QuantizationConfig | None,
        prefix: str,
        use_prefusion_norm: bool = True,
    ) -> None:
        super().__init__()
        self.use_prefusion_norm = use_prefusion_norm
        self.prefusion_norm = (
            RMSNorm(hidden_size * 2, eps=eps) if use_prefusion_norm else nn.Identity()
        )
        self.proj = ReplicatedLinear(
            input_size=hidden_size * 2,
            output_size=hidden_size,
            bias=False,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=prefix,
            return_bias=False,
        )

    def forward(
        self,
        input_embeds: torch.Tensor,
        target_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        fused = torch.cat((input_embeds, target_hidden_states), dim=-1)
        fused = self.prefusion_norm(fused)
        return self.proj(fused)


class LolcatsDecoderLayer(LlamaDecoderLayer):
    def __init__(
        self,
        vllm_config: VllmConfig,
        disable_input_layernorm: bool,
        prefix: str = "",
        config: LlamaConfig | None = None,
    ) -> None:
        super().__init__(
            vllm_config,
            prefix=prefix,
            config=config,
            attn_layer_type=LolcatsAttention,
        )

        # Match the existing EAGLE drafter behavior in the first block.
        if disable_input_layernorm:
            del self.input_layernorm
            self.input_layernorm = nn.Identity()

    def get_quant_config(self, vllm_config: VllmConfig) -> QuantizationConfig | None:
        return get_draft_quant_config(vllm_config)


class LolcatsQwen2Attention(LolcatsAttention):
    def __init__(
        self,
        config: Qwen2Config,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        rope_parameters: dict,
        max_position: int = 4096 * 32,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        attn_type: str = AttentionType.DECODER,
        dual_chunk_attention_config: dict | None = None,
        qk_norm: bool = False,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        config.rope_parameters = rope_parameters
        if dual_chunk_attention_config is not None:
            config.dual_chunk_attention_config = dual_chunk_attention_config
        super().__init__(
            config=config,
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            max_position_embeddings=max_position,
            quant_config=quant_config,
            bias=True,
            bias_o_proj=False,
            cache_config=cache_config,
            prefix=prefix,
            attn_type=attn_type,
        )
        self.qk_norm = qk_norm
        if self.qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)

    def _project_qkv(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        if self.qk_norm:
            total_tokens = q.shape[0]
            q = q.view(total_tokens, self.num_heads, self.head_dim)
            k = k.view(total_tokens, self.num_kv_heads, self.head_dim)
            q = self.q_norm(q)
            k = self.k_norm(k)
            q = q.view(total_tokens, self.q_size)
            k = k.view(total_tokens, self.kv_size)

        q, k = self.rotary_emb(positions, q, k)
        seq_len = hidden_states.shape[0]
        q = q.view(seq_len, self.num_heads, self.head_dim)
        k = k.view(seq_len, self.num_kv_heads, self.head_dim)
        v = v.view(seq_len, self.num_kv_heads, self.head_dim)
        _debug_sync("project_qkv", q, k, v)
        return q, k, v


class LolcatsQwen2DecoderLayer(nn.Module):
    def __init__(
        self,
        config: Qwen2Config,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        set_default_rope_theta(config, default_theta=1000000)
        dual_chunk_attention_config = getattr(
            config, "dual_chunk_attention_config", None
        )
        if getattr(config, "is_causal", True):
            attn_type = AttentionType.DECODER
        else:
            attn_type = AttentionType.ENCODER_ONLY
        qk_norm = getattr(config, "qk_norm", False)

        self.self_attn = LolcatsQwen2Attention(
            config=config,
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            max_position=config.max_position_embeddings,
            num_kv_heads=config.num_key_value_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            rope_parameters=config.rope_parameters,
            prefix=f"{prefix}.self_attn",
            attn_type=attn_type,
            dual_chunk_attention_config=dual_chunk_attention_config,
            qk_norm=qk_norm,
            rms_norm_eps=config.rms_norm_eps,
        )
        self.mlp = Qwen2MLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
        )
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


@support_torch_compile(enable_if=_disable_lolcats_torch_compile)
class LolcatsLlamaModel(nn.Module):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        start_layer_id: int = 0,
    ) -> None:
        super().__init__()
        self.config = vllm_config.speculative_config.draft_model_config.hf_config
        self.vocab_size = self.config.vocab_size
        self.quant_config = get_draft_quant_config(vllm_config)

        self.embed_tokens = VocabParallelEmbedding(
            self.config.vocab_size,
            self.config.hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )

        self.fusion = LolcatsFusion(
            hidden_size=self.config.hidden_size,
            eps=self.config.rms_norm_eps,
            params_dtype=vllm_config.model_config.dtype,
            quant_config=self.quant_config,
            prefix=maybe_prefix(prefix, "fusion"),
            use_prefusion_norm=getattr(self.config, "lolcats_prefusion_norm", True),
        )

        self.layers = nn.ModuleList(
            [
                LolcatsDecoderLayer(
                    vllm_config,
                    i == 0,
                    prefix=maybe_prefix(prefix, f"layers.{i + start_layer_id}"),
                    config=self.config,
                )
                for i in range(self.config.num_hidden_layers)
            ]
        )
        self.final_norm = (
            RMSNorm(self.config.hidden_size, eps=self.config.rms_norm_eps)
            if getattr(self.config, "lolcats_final_norm", False)
            else nn.Identity()
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        profile_start = _profile_now()
        input_embeds = self.embed_tokens(input_ids)
        hidden_states = self.fusion(input_embeds, hidden_states)

        # TODO: swap the vanilla decoder stack below with the real lolcats-oL
        # linear-attention blocks. The forward signature already matches what
        # vLLM EAGLE expects: token ids + positions + target hidden states.
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(
                positions,
                hidden_states,
                residual,
            )
        hidden_states = self.final_norm(hidden_states + residual)
        _log_profile(
            "LolcatsLlamaModel.forward",
            profile_start,
            hidden_states,
            extra=f"num_tokens={input_ids.shape[0]} num_layers={len(self.layers)}",
        )
        return hidden_states, hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            (".qkv_proj", ".q_proj", "q"),
            (".qkv_proj", ".k_proj", "k"),
            (".qkv_proj", ".v_proj", "v"),
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
        ]
        params_dict = dict(self.named_parameters())
        params_dict.update(dict(self.named_buffers()))
        loaded_params: set[str] = set()
        for name, loaded_weight in weights:
            if self.quant_config is not None and (
                scale_name := self.quant_config.get_cache_scale(name)
            ):
                param = params_dict[scale_name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                loaded_weight = (
                    loaded_weight if loaded_weight.dim() == 0 else loaded_weight[0]
                )
                weight_loader(param, loaded_weight)
                loaded_params.add(scale_name)
                continue
            if "scale" in name or "zero_point" in name:
                name = maybe_remap_kv_scale_name(name, params_dict)
                if name is None:
                    continue
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
            loaded_params.add(name)
        return loaded_params


@support_torch_compile(enable_if=_disable_lolcats_torch_compile)
class LolcatsQwen2Model(nn.Module):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        start_layer_id: int = 0,
    ) -> None:
        super().__init__()
        self.config = vllm_config.speculative_config.draft_model_config.hf_config
        if hasattr(self.config, "get_text_config"):
            self.config = self.config.get_text_config()
        self.quant_config = get_draft_quant_config(vllm_config)
        self.vocab_size = self.config.vocab_size

        self.embed_tokens = VocabParallelEmbedding(
            self.config.vocab_size,
            self.config.hidden_size,
            quant_config=self.quant_config,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )

        self.fusion = LolcatsFusion(
            hidden_size=self.config.hidden_size,
            eps=self.config.rms_norm_eps,
            params_dtype=vllm_config.model_config.dtype,
            quant_config=self.quant_config,
            prefix=maybe_prefix(prefix, "fusion"),
            use_prefusion_norm=getattr(self.config, "lolcats_prefusion_norm", True),
        )

        self.layers = nn.ModuleList(
            [
                LolcatsQwen2DecoderLayer(
                    config=self.config,
                    cache_config=vllm_config.cache_config,
                    quant_config=self.quant_config,
                    prefix=maybe_prefix(prefix, f"layers.{i + start_layer_id}"),
                )
                for i in range(self.config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(self.config.hidden_size, eps=self.config.rms_norm_eps)
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], self.config.hidden_size
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        input_embeds = (
            inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
        )
        if intermediate_tensors is not None:
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]
        else:
            hidden_states = input_embeds
            residual = None

        hidden_states = self.fusion(input_embeds, hidden_states)
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states, hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            (".qkv_proj", ".q_proj", "q"),
            (".qkv_proj", ".k_proj", "k"),
            (".qkv_proj", ".v_proj", "v"),
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
        ]
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            if ".final_norm." in name:
                name = name.replace(".final_norm.", ".norm.")
            if self.quant_config is not None and (
                scale_name := self.quant_config.get_cache_scale(name)
            ):
                param = params_dict[scale_name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                loaded_weight = (
                    loaded_weight if loaded_weight.dim() == 0 else loaded_weight[0]
                )
                weight_loader(param, loaded_weight)
                loaded_params.add(scale_name)
                continue
            if "scale" in name or "zero_point" in name:
                name = maybe_remap_kv_scale_name(name, params_dict)
                if name is None:
                    continue
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                if name.endswith(".bias") and name not in params_dict:
                    continue
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                if weight_loader == default_weight_loader:
                    weight_loader(param, loaded_weight)
                else:
                    weight_loader(param, loaded_weight, shard_id)
                break
            else:
                if name.endswith(".bias") and name not in params_dict:
                    continue
                param = params_dict.get(name)
                if param is None:
                    continue
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
            loaded_params.add(name)
        return loaded_params


class LolcatsEagleLlamaForCausalLM(LlamaForCausalLM):
    """Minimal EAGLE drafter backed by a lolcats-shaped fusion module.

    This class is intentionally wire-compatible with vLLM's existing EAGLE
    proposer. It is a safe place to incrementally replace the fusion stack with
    the actual lolcats-oL linear attention implementation.
    """

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        nn.Module.__init__(self)
        self.config = vllm_config.speculative_config.draft_model_config.hf_config
        if getattr(self.config, "draft_vocab_size", None) is None:
            self.config.draft_vocab_size = getattr(self.config, "vocab_size", None)
        target_layer_num = vllm_config.model_config.get_num_layers(
            vllm_config.parallel_config
        )
        self.model = LolcatsLlamaModel(
            vllm_config=vllm_config,
            prefix="model",
            start_layer_id=target_layer_num,
        )

        self.has_own_embed_tokens = False
        self.has_own_lm_head = False

        logit_scale = getattr(self.config, "logit_scale", 1.0)
        self.logits_processor = LogitsProcessor(
            self.config.vocab_size,
            scale=logit_scale,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if inputs_embeds is not None:
            raise NotImplementedError(
                f"{type(self).__name__} does not support multimodal inputs yet."
            )
        return self.model(input_ids, positions, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        def transform(inputs: tuple[str, torch.Tensor]) -> tuple[str, torch.Tensor]:
            name, loaded_weight = inputs
            if "lm_head" not in name:
                name = "model." + name
            process_eagle_weight(self, name)
            return name, loaded_weight

        loader = AutoWeightsLoader(
            self,
            skip_prefixes=None,
        )
        loaded_params = loader.load_weights(map(transform, weights))
        _log_missing_loaded_weights(self, loaded_params, model_name=type(self).__name__)


class LolcatsEagleQwen2ForCausalLM(Qwen2ForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        nn.Module.__init__(self)
        self.config = vllm_config.speculative_config.draft_model_config.hf_config
        if hasattr(self.config, "get_text_config"):
            self.config = self.config.get_text_config()
        if getattr(self.config, "draft_vocab_size", None) is None:
            self.config.draft_vocab_size = getattr(self.config, "vocab_size", None)
        target_layer_num = vllm_config.model_config.get_num_layers(
            vllm_config.parallel_config
        )
        self.model = LolcatsQwen2Model(
            vllm_config=vllm_config,
            prefix="model",
            start_layer_id=target_layer_num,
        )
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

        self.has_own_embed_tokens = False
        self.has_own_lm_head = False

        logit_scale = getattr(self.config, "logit_scale", 1.0)
        self.logits_processor = LogitsProcessor(
            self.config.vocab_size,
            scale=logit_scale,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if inputs_embeds is not None:
            raise NotImplementedError(
                f"{type(self).__name__} does not support multimodal inputs yet."
            )
        return self.model(
            input_ids=input_ids,
            positions=positions,
            inputs_embeds=None,
            intermediate_tensors={"hidden_states": hidden_states, "residual": None},
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        def transform(inputs: tuple[str, torch.Tensor]) -> tuple[str, torch.Tensor]:
            name, loaded_weight = inputs
            if "lm_head" not in name:
                name = "model." + name
            process_eagle_weight(self, name)
            return name, loaded_weight

        loader = AutoWeightsLoader(
            self,
            skip_prefixes=None,
        )
        loaded_params = loader.load_weights(map(transform, weights))
        _log_missing_loaded_weights(self, loaded_params, model_name=type(self).__name__)
