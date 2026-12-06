"""Data contracts for solar-term freshness decay and off-season demotion scoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class IngredientFreshnessDetail:
    """Half-life decay trace for a single ingredient inside a recipe."""

    name: str
    category: str
    in_season: bool
    age_hours: float
    shelf_life_hours: float
    half_life_hours: float
    expired: bool
    freshness_factor: float
    weight: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category,
            "in_season": self.in_season,
            "age_hours": round(self.age_hours, 2),
            "shelf_life_hours": round(self.shelf_life_hours, 2),
            "half_life_hours": round(self.half_life_hours, 2),
            "expired": self.expired,
            "freshness_factor": round(self.freshness_factor, 6),
            "weight": round(self.weight, 4),
        }


@dataclass(frozen=True)
class SeasonalDecayAssessment:
    """Recipe-level freshness score, solar-term boost, and off-season demotion factor."""

    recipe_id: str
    edition_id: str
    policy_version: int
    solar_term: str
    in_season_weight_ratio: float
    raw_freshness_index: float
    seasonal_multiplier: float
    off_season_demoted: bool
    has_expired_ingredient: bool
    expired_ingredients: tuple[str, ...] = field(default_factory=tuple)
    ingredient_details: tuple[IngredientFreshnessDetail, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_id": self.recipe_id,
            "edition_id": self.edition_id,
            "policy_version": self.policy_version,
            "solar_term": self.solar_term,
            "in_season_weight_ratio": round(self.in_season_weight_ratio, 6),
            "raw_freshness_index": round(self.raw_freshness_index, 6),
            "seasonal_multiplier": round(self.seasonal_multiplier, 6),
            "off_season_demoted": self.off_season_demoted,
            "has_expired_ingredient": self.has_expired_ingredient,
            "expired_ingredients": list(self.expired_ingredients),
            "ingredient_details": [d.to_dict() for d in self.ingredient_details],
        }


@dataclass(frozen=True)
class SeasonalDecayBatchResult:
    """Batch output from M3 carrying propagated seasonal policy edition metadata."""

    request_id: str
    edition_id: str
    policy_version: int
    solar_term: str
    assessments: tuple[SeasonalDecayAssessment, ...]
    assessment_by_id: dict[str, SeasonalDecayAssessment] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "edition_id": self.edition_id,
            "policy_version": self.policy_version,
            "solar_term": self.solar_term,
            "count": len(self.assessments),
            "assessments": [a.to_dict() for a in self.assessments],
        }
