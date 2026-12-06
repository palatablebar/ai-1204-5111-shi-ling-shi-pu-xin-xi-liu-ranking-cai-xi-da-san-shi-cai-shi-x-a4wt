"""Solar-term half-life freshness decay and off-season demotion curve engine."""

from __future__ import annotations

import math
from typing import Mapping

from cookbook_feed_rank.menu_quota_planner.contracts import SeasonalEdition
from cookbook_feed_rank.recipe_signal_prep.contracts import IngredientSignal, PreparedRecipeSignal

from .contracts import IngredientFreshnessDetail, SeasonalDecayAssessment


DEFAULT_HALF_LIVES: dict[str, float] = {
    "seafood": 12.0,
    "leafy_green": 18.0,
    "spring_shoot": 28.0,
    "poultry_meat": 36.0,
    "tofu_egg": 48.0,
    "root_veg": 96.0,
    "dry_pantry": 720.0,
}


def compute_half_life_decay(
    age_hours: float,
    half_life_hours: float,
    decay_multiplier: float = 1.0,
) -> float:
    """Compute strictly monotone exponential half-life freshness factor in (0, 1]."""
    safe_age = max(0.0, float(age_hours))
    safe_hl = max(1.0, float(half_life_hours))
    safe_mult = max(0.1, float(decay_multiplier))
    exponent = -math.log(2.0) * (safe_age * safe_mult) / safe_hl
    return max(0.01, min(1.0, math.exp(exponent)))


def _resolve_half_life(category: str, custom_map: Mapping[str, float]) -> float:
    if category in custom_map and custom_map[category] > 0.0:
        return float(custom_map[category])
    return DEFAULT_HALF_LIVES.get(category, 48.0)


def _matches_solar_term(ingredient_name: str, in_season_set: set[str]) -> bool:
    if ingredient_name in in_season_set:
        return True
    return any(term and (term in ingredient_name or ingredient_name in term) for term in in_season_set)


def evaluate_ingredient_freshness(
    ingredient: IngredientSignal,
    edition: SeasonalEdition,
    in_season_set: set[str],
) -> IngredientFreshnessDetail:
    """Evaluate half-life decay and expiration status for one ingredient."""
    half_life = _resolve_half_life(ingredient.category, edition.ingredient_half_life_hours)
    expired = ingredient.age_hours > ingredient.shelf_life_hours
    in_season = _matches_solar_term(ingredient.name, in_season_set)
    base_decay = compute_half_life_decay(
        age_hours=ingredient.age_hours,
        half_life_hours=half_life,
        decay_multiplier=edition.decay_multiplier,
    )
    if expired:
        # Sharp safety demotion for past-shelf-life ingredients
        freshness_factor = min(base_decay * 0.15, 0.05)
    elif in_season:
        freshness_factor = base_decay
    else:
        # Out-of-season non-pantry ingredients lose freshness faster
        penalty = 0.92 if ingredient.category == "dry_pantry" else 0.72
        freshness_factor = max(0.05, base_decay * penalty)

    return IngredientFreshnessDetail(
        name=ingredient.name,
        category=ingredient.category,
        in_season=in_season,
        age_hours=ingredient.age_hours,
        shelf_life_hours=ingredient.shelf_life_hours,
        half_life_hours=half_life,
        expired=expired,
        freshness_factor=freshness_factor,
        weight=ingredient.weight,
    )


def assess_recipe_seasonality(
    signal: PreparedRecipeSignal,
    edition: SeasonalEdition,
) -> SeasonalDecayAssessment:
    """Compute recipe seasonal freshness multiplier under active solar-term edition."""
    in_season_set = set(edition.in_season_ingredients)
    if not signal.ingredients:
        primary_match = _matches_solar_term(signal.primary_ingredient, in_season_set)
        ratio = 0.50 if primary_match else 0.0
        multiplier = (
            max(edition.off_season_floor, 0.78)
            if primary_match
            else edition.off_season_floor
        )
        return SeasonalDecayAssessment(
            recipe_id=signal.recipe_id,
            edition_id=edition.edition_id,
            policy_version=edition.version,
            solar_term=edition.solar_term,
            in_season_weight_ratio=ratio,
            raw_freshness_index=0.45,
            seasonal_multiplier=multiplier,
            off_season_demoted=not primary_match,
            has_expired_ingredient=False,
            expired_ingredients=(),
            ingredient_details=(),
        )

    details = tuple(
        evaluate_ingredient_freshness(ing, edition, in_season_set)
        for ing in signal.ingredients
    )
    weight_sum = sum(d.weight for d in details) or 1.0
    in_season_ratio = sum(d.weight for d in details if d.in_season) / weight_sum
    raw_freshness = sum(d.weight * d.freshness_factor for d in details) / weight_sum
    expired_names = tuple(d.name for d in details if d.expired)
    has_expired = len(expired_names) > 0

    if has_expired:
        seasonal_multiplier = min(edition.off_season_floor * 0.35, 0.15)
        off_season_demoted = True
    elif in_season_ratio >= 0.25:
        # In-season boost scales smoothly with seasonal share and freshness index
        solar_boost = 1.0 + 0.32 * min(1.0, in_season_ratio)
        seasonal_multiplier = max(
            edition.off_season_floor,
            min(1.38, solar_boost * (0.55 + 0.45 * raw_freshness)),
        )
        off_season_demoted = False
    else:
        # Off-season demotion curve bounded below by edition.off_season_floor
        demote_curve = edition.off_season_floor + (0.86 - edition.off_season_floor) * (
            0.35 * in_season_ratio + 0.65 * raw_freshness * 0.75
        )
        seasonal_multiplier = max(edition.off_season_floor, min(0.88, demote_curve))
        off_season_demoted = True

    return SeasonalDecayAssessment(
        recipe_id=signal.recipe_id,
        edition_id=edition.edition_id,
        policy_version=edition.version,
        solar_term=edition.solar_term,
        in_season_weight_ratio=in_season_ratio,
        raw_freshness_index=raw_freshness,
        seasonal_multiplier=seasonal_multiplier,
        off_season_demoted=off_season_demoted,
        has_expired_ingredient=has_expired,
        expired_ingredients=expired_names,
        ingredient_details=details,
    )
