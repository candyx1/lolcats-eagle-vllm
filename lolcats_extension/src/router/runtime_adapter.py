from __future__ import annotations
from typing import Any

import torch.nn as nn


def unwrap_model(model: nn.Module) -> nn.Module:
    seen = set()
    m = model
    while True:
        if id(m) in seen:
            break
        seen.add(id(m))
        if hasattr(m, "module"):
            m = m.module
        elif hasattr(m, "base_model"):
            m = m.base_model
        elif hasattr(m, "model"):
            m = m.model
        else:
            break
    return m


def _is_target_attention_module(module: nn.Module) -> bool:
    name = module.__class__.__name__.lower()
    return ("attention" in name) or ("attn" in name) or ("lolcats" in name)


def apply_hybrid_action_to_model(model: nn.Module, action: Any) -> None:
    root = unwrap_model(model)

    runtime_cfg = {
        "window_size": action.window_size,
        "mix_alpha": action.mix_alpha,
        "mode": action.mode,
        "preserve_softmax_layers": action.preserve_softmax_layers,
        "action_name": action.name,
    }

    # 1. 仍然给 root 挂一份
    setattr(root, "_runtime_hybrid_cfg", runtime_cfg)

    # 2. 再广播到所有 attention 模块
    for module in root.modules():
        if _is_target_attention_module(module):
            setattr(module, "_runtime_hybrid_cfg", runtime_cfg)


def clear_runtime_hybrid_cfg(model: nn.Module) -> None:
    root = unwrap_model(model)
    if hasattr(root, "_runtime_hybrid_cfg"):
        delattr(root, "_runtime_hybrid_cfg")

    for module in root.modules():
        if hasattr(module, "_runtime_hybrid_cfg"):
            delattr(module, "_runtime_hybrid_cfg")


def get_runtime_hybrid_cfg(module: nn.Module):
    return getattr(module, "_runtime_hybrid_cfg", None)