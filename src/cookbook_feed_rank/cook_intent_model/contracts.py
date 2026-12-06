"""Data contracts for multi-head household save/cook intent scoring and calibrated abstention."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class IntentModelWeights:
    """Linear head weights over the 11-dim PreparedRecipeSignal feature vector."""

    save_weights: tuple[float, ...] = (
        2.40, 0.75, 0.90, 0.85, 0.30, 0.25, 0.18, 0.12, 0.45, 0.15, 0.10,
    )
    save_bias: float = -1.65
    cook_weights: tuple[float, ...] = (
        0.95, 2.55, 1.10, 1.25, 0.65, 0.50, 0.32, 0.08, 0.52, 0.10, 0.12,
    )
    cook_bias: float = -2.05
    skip_weights: tuple[float, ...] = (
        -1.10, -1.35, -0.95, -0.90, -0.55, -0.45, -0.25, 0.10, -0.60, 0.05, -0.08,
    )
    skip_bias: float = 1.15


@dataclass(frozen=True)
class CookIntentScore:
    """Calibrated multi-class intent prediction and abstention decision for one recipe."""

    recipe_id: str
    raw_logits: tuple[float, float, float]
    calibrated_probs: tuple[float, float, float]
    save_prob: float
    cook_prob: float
    skip_prob: float
    intent_score: float
    confidence: float
    margin: float
    log_partition: float
    abstained: bool = False
    abstention_reason: str = ""
    degraded_input: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_id": self.recipe_id,
            "raw_logits": [round(x, 6) for x in self.raw_logits],
            "calibrated_probs": [round(x, 6) for x in self.calibrated_probs],
            "save_prob": round(self.save_prob, 6),
            "cook_prob": round(self.cook_prob, 6),
            "skip_prob": round(self.skip_prob, 6),
            "intent_score": round(self.intent_score, 6),
            "confidence": round(self.confidence, 6),
            "margin": round(self.margin, 6),
            "log_partition": round(self.log_partition, 6),
            "abstained": self.abstained,
            "abstention_reason": self.abstention_reason,
            "degraded_input": self.degraded_input,
        }


@dataclass(frozen=True)
class CalibrationMetrics:
    """Summary calibration diagnostics for a scored batch."""

    temperature: float
    abstention_min_prob: float
    abstention_min_margin: float
    mean_confidence: float
    mean_entropy: float
    abstained_count: int
    total_count: int
    ece_estimate: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": round(self.temperature, 4),
            "abstention_min_prob": round(self.abstention_min_prob, 4),
            "abstention_min_margin": round(self.abstention_min_margin, 4),
            "mean_confidence": round(self.mean_confidence, 6),
            "mean_entropy": round(self.mean_entropy, 6),
            "abstained_count": self.abstained_count,
            "total_count": self.total_count,
            "ece_estimate": round(self.ece_estimate, 6),
        }


@dataclass(frozen=True)
class CookIntentBatchResult:
    """Batch output from M2 intent scoring."""

    request_id: str
    scores: tuple[CookIntentScore, ...]
    metrics: CalibrationMetrics
    score_by_id: dict[str, CookIntentScore] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "metrics": self.metrics.to_dict(),
            "scores": [s.to_dict() for s in self.scores],
        }
