"""Data contracts for raw household recipe records and packed dense signal batches."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class IngredientSignal:
    """Cleaned ingredient-level telemetry attached to a recipe candidate."""

    name: str
    category: str
    age_hours: float
    shelf_life_hours: float
    grams: float
    weight: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category,
            "age_hours": round(self.age_hours, 4),
            "shelf_life_hours": round(self.shelf_life_hours, 4),
            "grams": round(self.grams, 2),
            "weight": round(self.weight, 4),
        }


@dataclass(frozen=True)
class RawRecipeInput:
    """Unvalidated input candidate passed from upstream recall or JSON feed."""

    recipe_id: str
    title: str
    cuisine: str
    recall_channel: str
    channel_raw_score: Any
    prep_minutes: Any
    difficulty: Any
    hist_save_rate: Any
    hist_cook_rate: Any
    hist_finish_rate: Any
    pantry_overlap: Any
    editorial_seasonal_pin: bool
    primary_ingredient: str
    ingredients: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    step_tokens: tuple[str, ...] = field(default_factory=tuple)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "RawRecipeInput":
        raw_ings = raw.get("ingredients")
        ing_tuple = tuple(item for item in raw_ings if isinstance(item, dict)) if isinstance(raw_ings, list) else ()
        raw_steps = raw.get("step_tokens")
        step_tuple = tuple(str(s) for s in raw_steps) if isinstance(raw_steps, list) else ()
        return cls(
            recipe_id=str(raw.get("recipe_id") or "").strip(),
            title=str(raw.get("title") or "").strip(),
            cuisine=str(raw.get("cuisine") or "家常菜").strip() or "家常菜",
            recall_channel=str(raw.get("recall_channel") or "pantry_match").strip() or "pantry_match",
            channel_raw_score=raw.get("channel_raw_score", 0.0),
            prep_minutes=raw.get("prep_minutes", 20.0),
            difficulty=raw.get("difficulty", 2),
            hist_save_rate=raw.get("hist_save_rate", 0.25),
            hist_cook_rate=raw.get("hist_cook_rate", 0.20),
            hist_finish_rate=raw.get("hist_finish_rate", 0.70),
            pantry_overlap=raw.get("pantry_overlap", 0.50),
            editorial_seasonal_pin=bool(raw.get("editorial_seasonal_pin", False)),
            primary_ingredient=str(raw.get("primary_ingredient") or "").strip(),
            ingredients=ing_tuple,
            step_tokens=step_tuple,
        )


@dataclass(frozen=True)
class PreparedRecipeSignal:
    """Normalized, fixed-width feature vector and masked sequence statistics for one recipe."""

    recipe_id: str
    title: str
    cuisine: str
    recall_channel: str
    channel_raw_score: float
    primary_ingredient: str
    editorial_seasonal_pin: bool
    ingredients: tuple[IngredientSignal, ...]
    step_count: int
    feature_vector: tuple[float, ...]
    padded_ing_matrix: tuple[tuple[float, ...], ...]
    ing_valid_mask: tuple[int, ...]
    sanitized_flags: tuple[str, ...] = field(default_factory=tuple)
    degraded: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_id": self.recipe_id,
            "title": self.title,
            "cuisine": self.cuisine,
            "recall_channel": self.recall_channel,
            "channel_raw_score": round(self.channel_raw_score, 6),
            "primary_ingredient": self.primary_ingredient,
            "editorial_seasonal_pin": self.editorial_seasonal_pin,
            "ingredients": [ing.to_dict() for ing in self.ingredients],
            "step_count": self.step_count,
            "feature_vector": [round(x, 8) for x in self.feature_vector],
            "valid_ingredient_slots": sum(self.ing_valid_mask),
            "sanitized_flags": list(self.sanitized_flags),
            "degraded": self.degraded,
        }


@dataclass(frozen=True)
class SignalBatch:
    """Packed batch of prepared recipe signals ready for downstream scoring."""

    request_id: str
    signals: tuple[PreparedRecipeSignal, ...]
    max_ingredient_len: int
    duplicate_ids_dropped: tuple[str, ...] = field(default_factory=tuple)
    empty_fallback_used: bool = False
    degraded_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "count": len(self.signals),
            "max_ingredient_len": self.max_ingredient_len,
            "duplicate_ids_dropped": list(self.duplicate_ids_dropped),
            "empty_fallback_used": self.empty_fallback_used,
            "degraded_count": self.degraded_count,
            "signals": [s.to_dict() for s in self.signals],
        }
