"""Deterministic masked sequence packing and dirty-field sanitization engine."""

from __future__ import annotations

import math
from typing import Any, Sequence

from .contracts import IngredientSignal, PreparedRecipeSignal, RawRecipeInput, SignalBatch


CATEGORY_PERISHABILITY: dict[str, float] = {
    "seafood": 1.00,
    "leafy_green": 0.85,
    "spring_shoot": 0.72,
    "poultry_meat": 0.65,
    "tofu_egg": 0.55,
    "root_veg": 0.35,
    "dry_pantry": 0.10,
}

INGREDIENT_EMBED_DIM = 4


def sanitize_float(
    raw_value: Any,
    default: float,
    low: float,
    high: float,
    field_name: str,
    flags: list[str],
) -> float:
    """Convert raw numeric input safely, replacing NaN/Inf/non-numeric values with bounded defaults."""
    if raw_value is None or isinstance(raw_value, bool):
        flags.append(f"{field_name}:defaulted")
        return default
    try:
        parsed = float(raw_value)
    except (TypeError, ValueError):
        flags.append(f"{field_name}:non_numeric")
        return default
    if not math.isfinite(parsed):
        flags.append(f"{field_name}:non_finite")
        return default
    if parsed < low or parsed > high:
        flags.append(f"{field_name}:clamped")
        return min(high, max(low, parsed))
    return parsed


def _encode_single_ingredient(ing: IngredientSignal) -> tuple[float, float, float, float]:
    """Map an ingredient signal into a 4-dim dense representation independent of batch size."""
    perish = CATEGORY_PERISHABILITY.get(ing.category, 0.50)
    shelf_ratio = min(2.0, ing.age_hours / max(1.0, ing.shelf_life_hours))
    log_grams = math.log1p(max(0.0, ing.grams)) / math.log1p(1000.0)
    return (perish, 1.0 - min(1.0, shelf_ratio), log_grams, ing.weight)


def masked_mean_pool(
    padded_rows: Sequence[Sequence[float]],
    valid_mask: Sequence[int],
) -> tuple[float, ...]:
    """Compute masked average over active sequence slots only.

    Padding rows (mask == 0) are strictly excluded from both numerator and denominator,
    guaranteeing bit-identical pooled embeddings between single-item inference (pad_len=L)
    and mixed-length batched inference (pad_len=max_L).
    """
    if not padded_rows or not valid_mask:
        return (0.0,) * INGREDIENT_EMBED_DIM

    dim = len(padded_rows[0])
    accum = [0.0] * dim
    active_count = 0
    for row, flag in zip(padded_rows, valid_mask):
        if flag == 0:
            continue
        active_count += 1
        for idx in range(dim):
            accum[idx] += row[idx]

    if active_count == 0:
        return (0.0,) * dim
    inv = 1.0 / active_count
    return tuple(val * inv for val in accum)


def clean_ingredient_list(
    raw_items: Sequence[dict[str, Any]],
    flags: list[str],
) -> tuple[IngredientSignal, ...]:
    """Sanitize raw ingredient dictionaries and normalize ingredient weights."""
    cleaned: list[IngredientSignal] = []
    for idx, item in enumerate(raw_items):
        name = str(item.get("name") or "").strip()
        if not name:
            flags.append(f"ing[{idx}]:missing_name")
            continue
        category = str(item.get("category") or "root_veg").strip().lower()
        if category not in CATEGORY_PERISHABILITY:
            flags.append(f"ing[{idx}]:unknown_category")
            category = "root_veg"
        age_hours = sanitize_float(
            item.get("age_hours"),
            default=12.0,
            low=0.0,
            high=2400.0,
            field_name=f"ing[{idx}].age_hours",
            flags=flags,
        )
        shelf_life = sanitize_float(
            item.get("shelf_life_hours"),
            default=48.0,
            low=1.0,
            high=8760.0,
            field_name=f"ing[{idx}].shelf_life_hours",
            flags=flags,
        )
        grams = sanitize_float(
            item.get("grams"),
            default=150.0,
            low=1.0,
            high=5000.0,
            field_name=f"ing[{idx}].grams",
            flags=flags,
        )
        weight = sanitize_float(
            item.get("weight"),
            default=1.0,
            low=0.01,
            high=10.0,
            field_name=f"ing[{idx}].weight",
            flags=flags,
        )
        cleaned.append(
            IngredientSignal(
                name=name,
                category=category,
                age_hours=age_hours,
                shelf_life_hours=shelf_life,
                grams=grams,
                weight=weight,
            )
        )

    if not cleaned:
        return ()

    weight_sum = sum(i.weight for i in cleaned)
    if weight_sum <= 0.0:
        uniform = 1.0 / len(cleaned)
        return tuple(
            IngredientSignal(
                name=i.name,
                category=i.category,
                age_hours=i.age_hours,
                shelf_life_hours=i.shelf_life_hours,
                grams=i.grams,
                weight=uniform,
            )
            for i in cleaned
        )
    return tuple(
        IngredientSignal(
            name=i.name,
            category=i.category,
            age_hours=i.age_hours,
            shelf_life_hours=i.shelf_life_hours,
            grams=i.grams,
            weight=i.weight / weight_sum,
        )
        for i in cleaned
    )


def pack_recipe_signals(
    request_id: str,
    raw_candidates: Sequence[RawRecipeInput],
) -> SignalBatch:
    """Sanitize, deduplicate, and pad variable-length ingredient sequences safely."""
    if not raw_candidates:
        return SignalBatch(
            request_id=request_id,
            signals=(),
            max_ingredient_len=0,
            duplicate_ids_dropped=(),
            empty_fallback_used=True,
            degraded_count=0,
        )

    deduped: list[RawRecipeInput] = []
    seen_ids: set[str] = set()
    dropped_dups: list[str] = []
    for idx, item in enumerate(raw_candidates):
        rid = item.recipe_id or f"anon-recipe-{idx + 1}"
        if rid in seen_ids:
            dropped_dups.append(rid)
            continue
        seen_ids.add(rid)
        deduped.append(item)

    pre_records: list[tuple[RawRecipeInput, str, tuple[IngredientSignal, ...], list[str], dict[str, float]]] = []
    max_ing_len = 0
    for idx, item in enumerate(deduped):
        flags: list[str] = []
        rid = item.recipe_id or f"anon-recipe-{idx + 1}"
        if not item.recipe_id:
            flags.append("recipe_id:synthesized")
        cleaned_ings = clean_ingredient_list(item.ingredients, flags)
        if not cleaned_ings:
            flags.append("ingredients:empty_fallback")
        max_ing_len = max(max_ing_len, len(cleaned_ings))

        scalars = {
            "channel_raw_score": sanitize_float(
                item.channel_raw_score, 0.0, -1e6, 1e6, "channel_raw_score", flags
            ),
            "prep_minutes": sanitize_float(
                item.prep_minutes, 25.0, 2.0, 240.0, "prep_minutes", flags
            ),
            "difficulty": sanitize_float(
                item.difficulty, 2.0, 1.0, 5.0, "difficulty", flags
            ),
            "hist_save_rate": sanitize_float(
                item.hist_save_rate, 0.25, 0.0, 1.0, "hist_save_rate", flags
            ),
            "hist_cook_rate": sanitize_float(
                item.hist_cook_rate, 0.20, 0.0, 1.0, "hist_cook_rate", flags
            ),
            "hist_finish_rate": sanitize_float(
                item.hist_finish_rate, 0.70, 0.0, 1.0, "hist_finish_rate", flags
            ),
            "pantry_overlap": sanitize_float(
                item.pantry_overlap, 0.50, 0.0, 1.0, "pantry_overlap", flags
            ),
        }
        pre_records.append((item, rid, cleaned_ings, flags, scalars))

    pad_width = max(1, max_ing_len)
    zero_row = (0.0,) * INGREDIENT_EMBED_DIM
    signals: list[PreparedRecipeSignal] = []
    degraded_count = 0

    for item, rid, cleaned_ings, flags, scalars in pre_records:
        encoded = [_encode_single_ingredient(ing) for ing in cleaned_ings]
        valid_len = len(encoded)
        padded_rows = tuple(encoded + [zero_row] * (pad_width - valid_len))
        valid_mask = tuple([1] * valid_len + [0] * (pad_width - valid_len))
        pooled = masked_mean_pool(padded_rows, valid_mask)

        step_tokens = [s.strip() for s in item.step_tokens if s.strip()]
        step_count = len(step_tokens)
        if step_count == 0:
            flags.append("step_tokens:empty")

        prep_speed = 1.0 / (1.0 + scalars["prep_minutes"] / 30.0)
        ease_score = (6.0 - scalars["difficulty"]) / 5.0
        step_compactness = 1.0 / (1.0 + step_count / 6.0) if step_count > 0 else 0.35

        # Fixed 11-dim dense vector computed strictly per-item (zero cross-batch normalization leakage)
        feature_vector = (
            scalars["hist_save_rate"],
            scalars["hist_cook_rate"],
            scalars["hist_finish_rate"],
            scalars["pantry_overlap"],
            prep_speed,
            ease_score,
            step_compactness,
            pooled[0],
            pooled[1],
            pooled[2],
            pooled[3],
        )

        primary = item.primary_ingredient
        if not primary and cleaned_ings:
            primary = cleaned_ings[0].name
        elif not primary:
            primary = "通用食材"
            flags.append("primary_ingredient:fallback")

        is_degraded = len(flags) > 0
        if is_degraded:
            degraded_count += 1

        signals.append(
            PreparedRecipeSignal(
                recipe_id=rid,
                title=item.title or f"未命名食谱-{rid}",
                cuisine=item.cuisine,
                recall_channel=item.recall_channel,
                channel_raw_score=scalars["channel_raw_score"],
                primary_ingredient=primary,
                editorial_seasonal_pin=item.editorial_seasonal_pin,
                ingredients=cleaned_ings,
                step_count=step_count,
                feature_vector=feature_vector,
                padded_ing_matrix=padded_rows,
                ing_valid_mask=valid_mask,
                sanitized_flags=tuple(flags),
                degraded=is_degraded,
            )
        )

    return SignalBatch(
        request_id=request_id,
        signals=tuple(signals),
        max_ingredient_len=max_ing_len,
        duplicate_ids_dropped=tuple(dropped_dups),
        empty_fallback_used=False,
        degraded_count=degraded_count,
    )
