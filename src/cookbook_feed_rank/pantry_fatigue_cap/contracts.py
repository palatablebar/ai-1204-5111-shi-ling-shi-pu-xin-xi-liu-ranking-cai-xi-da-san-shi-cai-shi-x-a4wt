"""Data contracts for primary-ingredient fatigue windows and deterministic rule conflict resolution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ExposureRecord:
    """Single historical impression of a primary ingredient inside a household feed."""

    ingredient: str
    hours_ago: float
    recipe_id: str = ""
    impression_count: int = 1

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ExposureRecord":
        try:
            hours = max(0.0, float(raw.get("hours_ago", 999.0)))
        except (TypeError, ValueError):
            hours = 999.0
        try:
            impressions = max(1, int(raw.get("impression_count", 1)))
        except (TypeError, ValueError):
            impressions = 1
        return cls(
            ingredient=str(raw.get("ingredient") or "").strip(),
            hours_ago=hours,
            recipe_id=str(raw.get("recipe_id") or "").strip(),
            impression_count=impressions,
        )


@dataclass(frozen=True)
class RuleEvaluation:
    """One candidate rule fired during pantry fatigue and safety arbitration."""

    rule_code: str
    priority: int
    action: str
    multiplier: float
    hard_block: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_code": self.rule_code,
            "priority": self.priority,
            "action": self.action,
            "multiplier": round(self.multiplier, 6),
            "hard_block": self.hard_block,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ConflictResolutionTrace:
    """Explicit precedence audit showing how conflicting rules were arbitrated."""

    triggered_rules: tuple[RuleEvaluation, ...]
    winning_rule: str
    winning_priority: int
    overridden_rules: tuple[str, ...]
    conflict_detected: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "triggered_rules": [r.to_dict() for r in self.triggered_rules],
            "winning_rule": self.winning_rule,
            "winning_priority": self.winning_priority,
            "overridden_rules": list(self.overridden_rules),
            "conflict_detected": self.conflict_detected,
        }


@dataclass(frozen=True)
class FatigueDecision:
    """Final per-recipe fatigue cap and safety ruling."""

    recipe_id: str
    primary_ingredient: str
    edition_id: str
    policy_version: int
    window_exposure_count: int
    min_hours_since_exposure: float | None
    final_action: str
    fatigue_multiplier: float
    hard_blocked: bool
    conflict_trace: ConflictResolutionTrace

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_id": self.recipe_id,
            "primary_ingredient": self.primary_ingredient,
            "edition_id": self.edition_id,
            "policy_version": self.policy_version,
            "window_exposure_count": self.window_exposure_count,
            "min_hours_since_exposure": (
                None if self.min_hours_since_exposure is None else round(self.min_hours_since_exposure, 2)
            ),
            "final_action": self.final_action,
            "fatigue_multiplier": round(self.fatigue_multiplier, 6),
            "hard_blocked": self.hard_blocked,
            "conflict_trace": self.conflict_trace.to_dict(),
        }


@dataclass(frozen=True)
class FatigueBatchResult:
    """Batch output from M5 carrying propagated policy edition metadata."""

    request_id: str
    edition_id: str
    policy_version: int
    decisions: tuple[FatigueDecision, ...]
    decision_by_id: dict[str, FatigueDecision] = field(default_factory=dict)
    suppressed_count: int = 0
    conflict_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "edition_id": self.edition_id,
            "policy_version": self.policy_version,
            "suppressed_count": self.suppressed_count,
            "conflict_count": self.conflict_count,
            "decisions": [d.to_dict() for d in self.decisions],
        }
