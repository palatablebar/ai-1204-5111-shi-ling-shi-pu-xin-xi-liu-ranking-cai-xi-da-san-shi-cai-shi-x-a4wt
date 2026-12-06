"""Data contracts for seasonal policy editions and conserved cuisine quota plans."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SeasonalEdition:
    """Immutable snapshot of an active solar-term policy edition committed in SQLite WAL."""

    edition_id: str
    solar_term: str
    version: int
    menu_size: int
    cuisine_min_gap: int
    off_season_floor: float
    decay_multiplier: float
    pantry_exposure_limit: int
    pantry_window_hours: float
    temperature: float
    abstention_min_prob: float
    abstention_min_margin: float
    in_season_ingredients: tuple[str, ...]
    cuisine_weights: dict[str, float]
    channel_fusion_weights: dict[str, float]
    ingredient_half_life_hours: dict[str, float]
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "edition_id": self.edition_id,
            "solar_term": self.solar_term,
            "version": self.version,
            "menu_size": self.menu_size,
            "cuisine_min_gap": self.cuisine_min_gap,
            "off_season_floor": self.off_season_floor,
            "decay_multiplier": self.decay_multiplier,
            "pantry_exposure_limit": self.pantry_exposure_limit,
            "pantry_window_hours": self.pantry_window_hours,
            "temperature": self.temperature,
            "abstention_min_prob": self.abstention_min_prob,
            "abstention_min_margin": self.abstention_min_margin,
            "in_season_ingredients": list(self.in_season_ingredients),
            "cuisine_weights": dict(self.cuisine_weights),
            "channel_fusion_weights": dict(self.channel_fusion_weights),
            "ingredient_half_life_hours": dict(self.ingredient_half_life_hours),
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "SeasonalEdition":
        raw_ing = raw.get("in_season_ingredients") or []
        in_season = tuple(str(x).strip() for x in raw_ing if str(x).strip())
        cuisine_w = {
            str(k): max(0.0, float(v))
            for k, v in (raw.get("cuisine_weights") or {}).items()
            if str(k).strip()
        }
        channel_w = {
            str(k): max(0.0, float(v))
            for k, v in (raw.get("channel_fusion_weights") or {}).items()
            if str(k).strip()
        }
        half_lives = {
            str(k): max(1.0, float(v))
            for k, v in (raw.get("ingredient_half_life_hours") or {}).items()
            if str(k).strip()
        }
        return cls(
            edition_id=str(raw.get("edition_id") or "solar-default-v1"),
            solar_term=str(raw.get("solar_term") or "谷雨"),
            version=max(1, int(raw.get("version", 1))),
            menu_size=max(1, int(raw.get("menu_size", 10))),
            cuisine_min_gap=max(0, int(raw.get("cuisine_min_gap", 2))),
            off_season_floor=min(1.0, max(0.05, float(raw.get("off_season_floor", 0.42)))),
            decay_multiplier=min(3.0, max(0.2, float(raw.get("decay_multiplier", 1.0)))),
            pantry_exposure_limit=max(1, int(raw.get("pantry_exposure_limit", 2))),
            pantry_window_hours=max(1.0, float(raw.get("pantry_window_hours", 48.0))),
            temperature=max(0.05, float(raw.get("temperature", 1.15))),
            abstention_min_prob=min(0.95, max(0.0, float(raw.get("abstention_min_prob", 0.28)))),
            abstention_min_margin=min(0.9, max(0.0, float(raw.get("abstention_min_margin", 0.08)))),
            in_season_ingredients=in_season,
            cuisine_weights=cuisine_w,
            channel_fusion_weights=channel_w,
            ingredient_half_life_hours=half_lives,
            updated_at=str(raw.get("updated_at") or ""),
        )


@dataclass(frozen=True)
class PolicyUpdateRequest:
    """Payload for an optimistic-locked seasonal policy update."""

    expected_version: int
    solar_term: str | None = None
    edition_id: str | None = None
    menu_size: int | None = None
    cuisine_min_gap: int | None = None
    off_season_floor: float | None = None
    decay_multiplier: float | None = None
    pantry_exposure_limit: int | None = None
    pantry_window_hours: float | None = None
    temperature: float | None = None
    in_season_ingredients: tuple[str, ...] | None = None
    cuisine_weights: dict[str, float] | None = None
    actor: str = "operator"
    change_note: str = "seasonal policy update"


@dataclass(frozen=True)
class QuotaSlotBreakdown:
    """Detailed integer allocation trace for a single cuisine bucket."""

    cuisine: str
    normalized_weight: float
    exact_quota: float
    floor_quota: int
    remainder: float
    extra_assigned: int
    allocated_slots: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "cuisine": self.cuisine,
            "normalized_weight": round(self.normalized_weight, 6),
            "exact_quota": round(self.exact_quota, 6),
            "floor_quota": self.floor_quota,
            "remainder": round(self.remainder, 6),
            "extra_assigned": self.extra_assigned,
            "allocated_slots": self.allocated_slots,
        }


@dataclass(frozen=True)
class QuotaAllocationPlan:
    """Conserved menu slot quota plan derived via Largest Remainder Method."""

    edition_id: str
    policy_version: int
    solar_term: str
    total_slots: int
    allocations: dict[str, int]
    breakdowns: tuple[QuotaSlotBreakdown, ...] = field(default_factory=tuple)
    conservation_delta: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "edition_id": self.edition_id,
            "policy_version": self.policy_version,
            "solar_term": self.solar_term,
            "total_slots": self.total_slots,
            "allocations": dict(self.allocations),
            "breakdowns": [b.to_dict() for b in self.breakdowns],
            "conservation_delta": self.conservation_delta,
        }
