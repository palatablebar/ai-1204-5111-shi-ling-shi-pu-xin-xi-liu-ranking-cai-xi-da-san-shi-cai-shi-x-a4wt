"""Largest Remainder Method (Hamilton) integer quota allocator and policy validation engine."""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_FLOOR
from typing import Mapping

from .contracts import QuotaAllocationPlan, QuotaSlotBreakdown, SeasonalEdition


def sanitize_cuisine_weights(raw_weights: Mapping[str, float]) -> dict[str, float]:
    """Keep finite positive cuisine weights and normalize them to sum to 1.0."""
    cleaned: dict[str, float] = {}
    for cuisine, raw_val in raw_weights.items():
        key = str(cuisine).strip()
        if not key:
            continue
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            continue
        if math.isfinite(val) and val > 0.0:
            cleaned[key] = val

    if not cleaned:
        return {"家常菜": 1.0}

    total = sum(cleaned.values())
    return {k: v / total for k, v in cleaned.items()}


def allocate_largest_remainder(
    edition: SeasonalEdition,
    total_slots: int | None = None,
    available_cuisines: set[str] | None = None,
) -> QuotaAllocationPlan:
    """Allocate integer menu slots across cuisines with strict conservation.

    Uses high-precision Decimal arithmetic for floor and fractional remainder calculation
    so that sum(allocated_slots) == target_slots with deterministic tie-breaking:
    1. Higher fractional remainder first;
    2. Higher normalized weight second;
    3. Lexicographical cuisine name ascending as final deterministic tie-breaker.
    """
    target_slots = edition.menu_size if total_slots is None else int(total_slots)
    if target_slots <= 0:
        return QuotaAllocationPlan(
            edition_id=edition.edition_id,
            policy_version=edition.version,
            solar_term=edition.solar_term,
            total_slots=0,
            allocations={},
            breakdowns=(),
            conservation_delta=0,
        )

    source_weights = dict(edition.cuisine_weights)
    if available_cuisines is not None:
        filtered = {
            c: w for c, w in source_weights.items() if c in available_cuisines and w > 0.0
        }
        if filtered:
            source_weights = filtered
        elif available_cuisines:
            uniform = 1.0 / len(available_cuisines)
            source_weights = {c: uniform for c in sorted(available_cuisines)}

    normalized = sanitize_cuisine_weights(source_weights)
    dec_total_slots = Decimal(str(target_slots))
    dec_weight_sum = sum((Decimal(str(w)) for w in normalized.values()), Decimal("0"))

    intermediate: list[tuple[str, float, Decimal, int, Decimal]] = []
    floor_sum = 0
    for cuisine in sorted(normalized.keys()):
        weight_float = normalized[cuisine]
        dec_norm = Decimal(str(weight_float)) / dec_weight_sum
        exact = dec_norm * dec_total_slots
        floored = int(exact.to_integral_value(rounding=ROUND_FLOOR))
        remainder = exact - Decimal(floored)
        floor_sum += floored
        intermediate.append((cuisine, weight_float, exact, floored, remainder))

    remaining_slots = target_slots - floor_sum
    ranked_for_extra = sorted(
        intermediate,
        key=lambda row: (-row[4], -Decimal(str(row[1])), row[0]),
    )

    extras: dict[str, int] = {row[0]: 0 for row in intermediate}
    idx = 0
    while remaining_slots > 0 and ranked_for_extra:
        chosen_cuisine = ranked_for_extra[idx % len(ranked_for_extra)][0]
        extras[chosen_cuisine] += 1
        remaining_slots -= 1
        idx += 1

    allocations: dict[str, int] = {}
    breakdowns: list[QuotaSlotBreakdown] = []
    for cuisine, weight_float, exact, floored, remainder in intermediate:
        extra = extras[cuisine]
        allocated = floored + extra
        allocations[cuisine] = allocated
        breakdowns.append(
            QuotaSlotBreakdown(
                cuisine=cuisine,
                normalized_weight=weight_float,
                exact_quota=float(exact),
                floor_quota=floored,
                remainder=float(remainder),
                extra_assigned=extra,
                allocated_slots=allocated,
            )
        )

    conservation_delta = sum(allocations.values()) - target_slots
    return QuotaAllocationPlan(
        edition_id=edition.edition_id,
        policy_version=edition.version,
        solar_term=edition.solar_term,
        total_slots=target_slots,
        allocations=allocations,
        breakdowns=tuple(breakdowns),
        conservation_delta=conservation_delta,
    )


def validate_edition_parameters(edition: SeasonalEdition) -> list[str]:
    """Validate domain constraints of a seasonal policy edition before commit."""
    errors: list[str] = []
    if not edition.edition_id.strip():
        errors.append("edition_id must be non-empty")
    if not edition.solar_term.strip():
        errors.append("solar_term must be non-empty")
    if edition.menu_size < 1 or edition.menu_size > 100:
        errors.append("menu_size must be within [1, 100]")
    if edition.cuisine_min_gap < 0 or edition.cuisine_min_gap > 10:
        errors.append("cuisine_min_gap must be within [0, 10]")
    if not (0.05 <= edition.off_season_floor <= 1.0):
        errors.append("off_season_floor must be within [0.05, 1.0]")
    if not (0.05 <= edition.temperature <= 10.0):
        errors.append("temperature must be within [0.05, 10.0]")
    if not edition.cuisine_weights or sum(edition.cuisine_weights.values()) <= 0.0:
        errors.append("cuisine_weights must contain at least one positive weight")
    return errors
