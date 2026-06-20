from __future__ import annotations
from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class HybridActionTemplate:
    name: str
    window_size: int
    mix_alpha: float
    mode: str
    preserve_softmax_layers: int = 0


DEFAULT_ACTIONS: List[HybridActionTemplate] = [
    #HybridActionTemplate(
    #    name="small_window",
    #    window_size=32,
    #    mix_alpha=0.20,
    #    mode="cheap",
    #    preserve_softmax_layers=0,
    #),
    HybridActionTemplate(
        name="medium_window",
        window_size=64,
        mix_alpha=0.50,
        mode="balanced",
        preserve_softmax_layers=0,
    ),
    HybridActionTemplate(
        name="large_window",
        window_size=128,
        mix_alpha=0.80,
        mode="accurate",
        preserve_softmax_layers=0,
    ),
    HybridActionTemplate(
        name="retrieval_heavy",
        window_size=96,
        mix_alpha=0.70,
        mode="retrieval",
        preserve_softmax_layers=4,
    ),
    HybridActionTemplate(
        name="latency_heavy",
        window_size=16,
        mix_alpha=0.10,
        mode="latency",
        preserve_softmax_layers=0,
    ),
]