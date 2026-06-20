from __future__ import annotations
from typing import Dict, Any, Optional

import torch


def compute_action_cost_penalty(
    action_name: str,
    window_size: int,
    mix_alpha: float,
    preserve_softmax_layers: int,
    mode: str,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    第一版粗 proxy：
    - self-attn 比例越大，代价越高
    - window 越大，代价越高
    - preserve_softmax_layers 越多，代价越高
    """
    mode_cost = {
        #"cheap": 0.10,
        "balanced": 0.40,
        "accurate": 1.00,
        "retrieval": 0.75,
        "latency": 0.05,
    }

    cost = 0.0
    cost += float(mix_alpha) * 1.0
    cost += float(window_size) / 128.0
    cost += 0.20 * float(preserve_softmax_layers)
    cost += mode_cost.get(mode, 0.40)

    return torch.tensor(cost, dtype=torch.float32, device=device)


def compute_total_loss(
    lm_loss: torch.Tensor,
    action,
    lambda_cost: float = 0.01,
) -> Dict[str, Any]:
    cost_penalty = compute_action_cost_penalty(
        action_name=action.name,
        window_size=action.window_size,
        mix_alpha=action.mix_alpha,
        preserve_softmax_layers=action.preserve_softmax_layers,
        mode=action.mode,
        device=lm_loss.device,
    )
    total_loss = lm_loss + lambda_cost * cost_penalty
    return {
        "total_loss": total_loss,
        "lm_loss": lm_loss,
        "cost_penalty": cost_penalty,
    }


def compute_runtime_reward(
    lm_loss_value: float,
    forward_ms: float,
    action_cost_value: float,
    quality_weight: float = 1.0,
    latency_weight: float = 0.3,
    cost_weight: float = 0.3,
) -> float:
    """
    如果你后面做 bandit / RL，可直接把这个 reward 记到日志里。
    reward 越大越好，所以这里对 loss / latency / cost 取负。
    """
    reward = (
        - quality_weight * lm_loss_value
        - latency_weight * (forward_ms / 100.0)
        - cost_weight * action_cost_value
    )
    return float(reward)