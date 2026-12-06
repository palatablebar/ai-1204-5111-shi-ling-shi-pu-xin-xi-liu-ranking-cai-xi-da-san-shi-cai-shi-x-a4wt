"""Data contracts for raw household recipe records and packed dense signal batches."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Same-dish identity thresholds, published as part of the M1 public contract so that the
# reranker and the audit ledger can explain the 漏并/误并 trade-off without importing M1
# internal engine files. See ``recipe_signal_prep/dish_identity.py`` for semantics.
DISH_TITLE_EDIT_MATCH = 0.80
DISH_TITLE_NEAR_IDENTICAL_EDIT = 0.97
DISH_TITLE_CONTAINMENT_MATCH = 0.999
DISH_TITLE_LENGTH_RATIO_MATCH = 0.64
DISH_INGREDIENT_CONTAINMENT_EDIT_MATCH = 0.80
DISH_INGREDIENT_CONTAINMENT_SUPERSTRING_MATCH = 0.85
DISH_INGREDIENT_ONE_CHAR_CONTAINMENT_MATCH = 0.60
DISH_INGREDIENT_JACCARD_MATCH = 0.85
DISH_INGREDIENT_ONLY_JACCARD_MATCH = 0.85
DISH_EXACT_TITLE_INGREDIENT_CONFLICT = 0.25

DISH_IDENTITY_POLICY = {
    "title_edit_match": DISH_TITLE_EDIT_MATCH,
    "title_near_identical_edit": DISH_TITLE_NEAR_IDENTICAL_EDIT,
    "title_containment_match": DISH_TITLE_CONTAINMENT_MATCH,
    "title_length_ratio_match": DISH_TITLE_LENGTH_RATIO_MATCH,
    "ingredient_containment_edit_match": DISH_INGREDIENT_CONTAINMENT_EDIT_MATCH,
    "ingredient_containment_superstring_match": DISH_INGREDIENT_CONTAINMENT_SUPERSTRING_MATCH,
    "ingredient_one_char_containment_match": DISH_INGREDIENT_ONE_CHAR_CONTAINMENT_MATCH,
    "ingredient_jaccard_match": DISH_INGREDIENT_JACCARD_MATCH,
    "ingredient_only_jaccard_match": DISH_INGREDIENT_ONLY_JACCARD_MATCH,
    "exact_title_ingredient_conflict": DISH_EXACT_TITLE_INGREDIENT_CONFLICT,
    "primary_ingredient_alone_sufficient": False,
    "numbered_title_treated_as_distinct": True,
    "rationale": (
        "require combined title+ingredient evidence; bias to under-merge (漏并 tolerated) "
        "over over-merge (误并 forbidden) when primary ingredient alone is insufficient"
    ),
}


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
    # Same-dish identity: every recall variant of one dish shares this key.
    dish_key: str = ""
    dish_title_key: str = ""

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
            "dish_key": self.dish_key,
            "dish_title_key": self.dish_title_key,
            "sanitized_flags": list(self.sanitized_flags),
            "degraded": self.degraded,
        }


@dataclass(frozen=True)
class DishMergeRecord:
    """Audit record for one same-dish recall cluster folded into a single represent dish."""

    dish_key: str
    canonical_title: str
    keep_recipe_id: str
    member_recipe_ids: tuple[str, ...]
    member_titles: tuple[str, ...]
    member_channels: tuple[str, ...]
    match_reasons: tuple[str, ...]
    keep_reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "dish_key": self.dish_key,
            "canonical_title": self.canonical_title,
            "keep_recipe_id": self.keep_recipe_id,
            "member_recipe_ids": list(self.member_recipe_ids),
            "member_titles": list(self.member_titles),
            "member_channels": list(self.member_channels),
            "match_reasons": list(self.match_reasons),
            "keep_reason": self.keep_reason,
        }


@dataclass(frozen=True)
class DishIdentityReport:
    """Request-level same-dish reconciliation summary published to M4 and M7."""

    policy: dict[str, Any]
    label_count: int
    dish_count: int
    merged_clusters: tuple[DishMergeRecord, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": dict(self.policy),
            "label_count": self.label_count,
            "dish_count": self.dish_count,
            "merged_cluster_count": len(self.merged_clusters),
            "merged_clusters": [c.to_dict() for c in self.merged_clusters],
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
    dish_identity: DishIdentityReport = field(
        default_factory=lambda: DishIdentityReport(policy={}, label_count=0, dish_count=0)
    )
    # Recall variants folded into their kept representative; they never reach the menu.
    merged_recipe_ids: tuple[str, ...] = field(default_factory=tuple)

    @property
    def dish_key_by_id(self) -> dict[str, str]:
        return {sig.recipe_id: sig.dish_key for sig in self.signals}

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "count": len(self.signals),
            "max_ingredient_len": self.max_ingredient_len,
            "duplicate_ids_dropped": list(self.duplicate_ids_dropped),
            "empty_fallback_used": self.empty_fallback_used,
            "degraded_count": self.degraded_count,
            "merged_recipe_ids": list(self.merged_recipe_ids),
            "dish_identity": self.dish_identity.to_dict(),
            "signals": [s.to_dict() for s in self.signals],
        }

