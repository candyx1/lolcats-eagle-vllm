from __future__ import annotations
import math
from typing import Dict, Any

import torch


def extract_router_features_from_batch(batch: Dict[str, Any]) -> torch.Tensor:
    """
    约定:
      batch 里最好至少有 input_ids / attention_mask
    返回:
      [B, d]
    """
    input_ids = batch["input_ids"]
    attention_mask = batch.get("attention_mask", None)

    if attention_mask is None:
        lengths = torch.full(
            (input_ids.size(0),),
            fill_value=input_ids.size(1),
            dtype=torch.float32,
            device=input_ids.device,
        )
    else:
        lengths = attention_mask.sum(dim=-1).float()

    log_lengths = torch.log(lengths + 1.0)

    # 一个极简 feature 版本
    features = torch.stack([
        lengths,
        log_lengths,
        (lengths > 1024).float(),
        (lengths > 2048).float(),
    ], dim=-1)

    return features


def build_preference_tensor(
    batch_size: int,
    quality_weight: float = 1.0,
    cost_weight: float = 0.3,
    latency_weight: float = 0.3,
    device: str = "cpu",
) -> torch.Tensor:
    pref = torch.tensor(
        [quality_weight, cost_weight, latency_weight],
        dtype=torch.float32,
        device=device,
    )
    return pref.unsqueeze(0).repeat(batch_size, 1)