import time
from dataclasses import asdict
from typing import Dict, Any, List, Optional

import torch
import torch.nn.functional as F

from feature_extractor import (
    extract_router_features_from_batch,
    build_preference_tensor,
)
from hybrid_router import PreferenceConditionedRouter
from action_templates import DEFAULT_ACTIONS
from runtime_adapter import apply_hybrid_action_to_model
from replay_logger import ReplayLogger


class HybridRoutingController:
    def __init__(
        self,
        router: PreferenceConditionedRouter,
        actions: Optional[List] = None,
        logger: Optional[ReplayLogger] = None,
        device: str = "cuda",
        greedy: bool = False,
    ):
        self.router = router
        self.actions = actions or DEFAULT_ACTIONS
        self.logger = logger
        self.device = device
        self.greedy = greedy

    def build_batch_features_and_prefs(
        self,
        batch: Dict[str, Any],
        quality_weight: float = 1.0,
        cost_weight: float = 0.3,
        latency_weight: float = 0.3,
    ):
        features = extract_router_features_from_batch(batch)
        prefs = build_preference_tensor(
            batch_size=features.size(0),
            quality_weight=quality_weight,
            cost_weight=cost_weight,
            latency_weight=latency_weight,
            device=features.device,
        )
        return features, prefs

    def select_batch_action(
        self,
        batch: Dict[str, Any],
        quality_weight: float = 1.0,
        cost_weight: float = 0.3,
        latency_weight: float = 0.3,
    ):
        features, prefs = self.build_batch_features_and_prefs(
            batch, quality_weight, cost_weight, latency_weight
        )

        logits = self.router(features, prefs)          # [B, A]
        probs = F.softmax(logits, dim=-1)              # [B, A]

        # 第一版：先聚合成 batch-level action
        batch_probs = probs.mean(dim=0, keepdim=True)  # [1, A]

        if self.greedy:
            action_id = batch_probs.argmax(dim=-1).item()
        else:
            dist = torch.distributions.Categorical(batch_probs)
            action_id = dist.sample().item()

        action = self.actions[action_id]
        info = {
            "action_id": action_id,
            "action_name": action.name,
            "batch_probs": batch_probs.squeeze(0).detach().cpu().tolist(),
            "mean_features": features.mean(dim=0).detach().cpu().tolist(),
            "prefs": prefs[0].detach().cpu().tolist(),
        }
        return action, info

    def apply_action(self, model, action):
        apply_hybrid_action_to_model(model, action)

    def log_step(self, record: Dict[str, Any]):
        if self.logger is not None:
            self.logger.log(record)