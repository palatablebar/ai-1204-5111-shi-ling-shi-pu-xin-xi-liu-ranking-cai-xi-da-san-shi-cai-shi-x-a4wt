"""Deterministic multi-rule priority conflict arbiter for pantry exposure fatigue."""

from __future__ import annotations

import math
from typing import Sequence

from cookbook_feed_rank.menu_quota_planner.contracts import SeasonalEdition
from cookbook_feed_rank.recipe_signal_prep.contracts import PreparedRecipeSignal
from cookbook_feed_rank.season_fresh_decay.contracts import SeasonalDecayAssessment

from .contracts import (
    ConflictResolutionTrace,
    ExposureRecord,
    FatigueDecision,
    RuleEvaluation,
)


RULE_PRIORITY_ALLERGEN = 100
RULE_PRIORITY_EXPIRED = 90
RULE_PRIORITY_SEASONAL_EXEMPT = 70
RULE_PRIORITY_EXPOSURE_CAP = 50
RULE_PRIORITY_COOLDOWN = 30
RULE_PRIORITY_DEFAULT = 10


def summarize_ingredient_window(
    primary_ingredient: str,
    exposures: Sequence[ExposureRecord],
    window_hours: float,
) -> tuple[int, float | None]:
    """Count impressions of the primary ingredient inside the sliding exposure window."""
    total_count = 0
    nearest_hours: float | None = None
    target = primary_ingredient.strip()
    if not target:
        return 0, None

    for record in exposures:
        if not record.ingredient or record.hours_ago > window_hours:
            continue
        if record.ingredient == target or target in record.ingredient or record.ingredient in target:
            total_count += max(1, record.impression_count)
            if nearest_hours is None or record.hours_ago < nearest_hours:
                nearest_hours = record.hours_ago
    return total_count, nearest_hours


def _find_allergen_hits(
    signal: PreparedRecipeSignal,
    allergens: set[str],
) -> list[str]:
    if not allergens:
        return []
    hits: list[str] = []
    candidate_terms = [signal.primary_ingredient] + [ing.name for ing in signal.ingredients]
    for allergen in sorted(allergens):
        if not allergen:
            continue
        if any(allergen in term or term in allergen for term in candidate_terms if term):
            hits.append(allergen)
    return hits


def arbitrate_rules(triggered: Sequence[RuleEvaluation]) -> ConflictResolutionTrace:
    """Resolve conflicting rules strictly by descending priority then rule_code.

    Rule order in input has zero effect on the winner. Safety hard-blocks (priority >= 90)
    always beat editorial exemptions (priority 70), which in turn beat soft fatigue caps
    (priority 50) and recency cooldown penalties (priority 30).
    """
    if not triggered:
        fallback = RuleEvaluation(
            rule_code="DEFAULT_PASS",
            priority=RULE_PRIORITY_DEFAULT,
            action="ALLOW",
            multiplier=1.0,
            hard_block=False,
            reason="no_fatigue_or_safety_restriction",
        )
        return ConflictResolutionTrace(
            triggered_rules=(fallback,),
            winning_rule=fallback.rule_code,
            winning_priority=fallback.priority,
            overridden_rules=(),
            conflict_detected=False,
        )

    ordered = sorted(triggered, key=lambda r: (-r.priority, r.rule_code))
    winner = ordered[0]
    overridden = tuple(r.rule_code for r in ordered[1:])
    distinct_actions = {r.action for r in ordered}
    conflict_detected = len(ordered) > 1 and (
        len(distinct_actions) > 1 or any(r.hard_block for r in ordered)
    )
    return ConflictResolutionTrace(
        triggered_rules=tuple(ordered),
        winning_rule=winner.rule_code,
        winning_priority=winner.priority,
        overridden_rules=overridden,
        conflict_detected=conflict_detected,
    )


def evaluate_recipe_fatigue(
    signal: PreparedRecipeSignal,
    edition: SeasonalEdition,
    exposures: Sequence[ExposureRecord],
    allergens: set[str],
    seasonal_assessment: SeasonalDecayAssessment | None = None,
) -> FatigueDecision:
    """Evaluate all safety, editorial exemption, and pantry fatigue rules for one recipe."""
    exp_count, min_hours = summarize_ingredient_window(
        primary_ingredient=signal.primary_ingredient,
        exposures=exposures,
        window_hours=edition.pantry_window_hours,
    )
    triggered: list[RuleEvaluation] = []

    allergen_hits = _find_allergen_hits(signal, allergens)
    if allergen_hits:
        triggered.append(
            RuleEvaluation(
                rule_code="ALLERGEN_HARD_BLOCK",
                priority=RULE_PRIORITY_ALLERGEN,
                action="SUPPRESS",
                multiplier=0.0,
                hard_block=True,
                reason=f"matched_allergens:{','.join(allergen_hits)}",
            )
        )

    if seasonal_assessment is not None and seasonal_assessment.has_expired_ingredient:
        expired_list = ",".join(seasonal_assessment.expired_ingredients)
        triggered.append(
            RuleEvaluation(
                rule_code="EXPIRED_INGREDIENT_BLOCK",
                priority=RULE_PRIORITY_EXPIRED,
                action="SUPPRESS",
                multiplier=0.0,
                hard_block=True,
                reason=f"expired_ingredients:{expired_list}",
            )
        )

    in_season_match = (
        seasonal_assessment is not None and seasonal_assessment.in_season_weight_ratio >= 0.25
    )
    if signal.editorial_seasonal_pin and in_season_match:
        triggered.append(
            RuleEvaluation(
                rule_code="SEASONAL_FEATURE_EXEMPT",
                priority=RULE_PRIORITY_SEASONAL_EXEMPT,
                action="ALLOW",
                multiplier=0.96,
                hard_block=False,
                reason=f"solar_term_pin_exempt({edition.solar_term})",
            )
        )

    if exp_count >= edition.pantry_exposure_limit:
        excess = exp_count - edition.pantry_exposure_limit + 1
        cap_mult = max(0.28, 0.55 / (1.0 + 0.45 * excess))
        triggered.append(
            RuleEvaluation(
                rule_code="PANTRY_EXPOSURE_CAP",
                priority=RULE_PRIORITY_EXPOSURE_CAP,
                action="PENALIZE",
                multiplier=cap_mult,
                hard_block=False,
                reason=(
                    f"primary_ingredient={signal.primary_ingredient} "
                    f"exposures={exp_count}>=limit={edition.pantry_exposure_limit}"
                ),
            )
        )
    elif exp_count > 0 and min_hours is not None:
        recency_ratio = max(0.0, 1.0 - (min_hours / max(1.0, edition.pantry_window_hours)))
        cooldown_mult = max(0.62, 1.0 - 0.30 * math.sqrt(recency_ratio))
        triggered.append(
            RuleEvaluation(
                rule_code="COOLDOWN_PENALTY",
                priority=RULE_PRIORITY_COOLDOWN,
                action="PENALIZE",
                multiplier=cooldown_mult,
                hard_block=False,
                reason=(
                    f"recent_exposure({signal.primary_ingredient}, "
                    f"hours_ago={min_hours:.1f}, count={exp_count})"
                ),
            )
        )

    trace = arbitrate_rules(triggered)
    winner = trace.triggered_rules[0]
    return FatigueDecision(
        recipe_id=signal.recipe_id,
        primary_ingredient=signal.primary_ingredient,
        edition_id=edition.edition_id,
        policy_version=edition.version,
        window_exposure_count=exp_count,
        min_hours_since_exposure=min_hours,
        final_action=winner.action,
        fatigue_multiplier=winner.multiplier,
        hard_blocked=winner.hard_block,
        conflict_trace=trace,
    )
