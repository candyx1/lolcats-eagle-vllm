from __future__ import annotations
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class PreferenceConditionedRouter(nn.Module):
    def __init__(self, feature_dim: int, num_actions: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim + 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, features: torch.Tensor, prefs: torch.Tensor) -> torch.Tensor:
        x = torch.cat([features, prefs], dim=-1)
        return self.net(x)

    @torch.no_grad()
    def select_action(
        self,
        features: torch.Tensor,
        prefs: torch.Tensor,
        greedy: bool = True,
    ) -> torch.Tensor:
        logits = self.forward(features, prefs)
        probs = F.softmax(logits, dim=-1)
        if greedy:
            return probs.argmax(dim=-1)
        dist = torch.distributions.Categorical(probs=probs)
        return dist.sample()


def load_router_checkpoint(
    router: nn.Module,
    ckpt_path: Optional[str],
    device: str = "cpu",
) -> nn.Module:
    if ckpt_path is None:
        return router
    state = torch.load(ckpt_path, map_location=device)
    if "model" in state:
        state = state["model"]
    router.load_state_dict(state, strict=True)
    return router