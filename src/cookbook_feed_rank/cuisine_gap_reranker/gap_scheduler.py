"""Multi-channel score calibration and sliding-window cuisine min-gap scheduler."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

from cookbook_feed_rank.cook_intent_model.contracts import CookIntentBatchResult
from cookbook_feed_rank.menu_quota_planner.contracts import QuotaAllocationPlan, SeasonalEdition
from cookbook_feed_rank.pantry_fatigue_cap.contracts import FatigueBatchResult
from cookbook_feed_rank.recipe_signal_prep.contracts import PreparedRecipeSignal, SignalBatch
from cookbook_feed_rank.season_fresh_decay.contracts import SeasonalDecayBatchResult

from .contracts import (
    ChannelCalibrationStats,
    DishSeatMergeRecord,
    GapRelaxationEvent,
    RankedMenuItem,
    RankedMenuResult,
)


@dataclass(frozen=True)
class _ScoredCandidate:
    recipe_id: str
    title: str
    cuisine: str
    primary_ingredient: str
    recall_channel: str
    channel_raw_score: float
    calibrated_channel_score: float
    intent_score: float
    seasonal_multiplier: float
    fatigue_multiplier: float
    fused_score: float
    abstained: bool
    fatigue_rule: str
    dish_key: str = ""
    cookability: float = 0.0

    @property
    def seat_quality_key(self) -> tuple[float, float, str, str]:
        """Representative choice = fusion quality first, cookability second.

        Arrival order and recipe numbering never decide the kept copy; only a fully tied
        quality+cookability pair falls through to the content title, and then recipe_id as a
        pure deterministic last resort. Lower tuple is better.
        """
        return (-self.fused_score, -self.cookability, self.title, self.recipe_id)


def _cookability(sig: PreparedRecipeSignal) -> float:
    """Doability score from the per-item feature vector (prep speed, ease, finish, pantry)."""
    feat = sig.feature_vector
    if len(feat) < 7:
        return 0.0
    prep_speed, ease_score, step_compactness = feat[4], feat[5], feat[6]
    finish_rate, pantry_overlap = feat[2], feat[3]
    return (
        0.40 * prep_speed
        + 0.30 * ease_score
        + 0.15 * step_compactness
        + 0.10 * finish_rate
        + 0.05 * pantry_overlap
    )


def _channel_dish_leaders(
    signals: Sequence[PreparedRecipeSignal],
) -> dict[tuple[str, str], float]:
    """Collapse same-dish recall copies to one raw score per (channel, dish).

    Picking the max raw score per dish keeps a duplicate hit from inventing an extra rank
    position in that channel, so it cannot shift the calibrated score of any other dish.
    """
    leaders: dict[tuple[str, str], float] = {}
    for sig in signals:
        key = (sig.recall_channel, sig.dish_key or sig.recipe_id)
        current = leaders.get(key)
        if current is None or sig.channel_raw_score > current:
            leaders[key] = sig.channel_raw_score
    return leaders


def calibrate_channel_scores(
    signals: Sequence[PreparedRecipeSignal],
    channel_weights: Mapping[str, float],
) -> tuple[dict[str, float], tuple[ChannelCalibrationStats, ...]]:
    """Normalize heterogeneous recall channel scores into [0, 1] per dish per channel.

    Prevents a high-magnitude channel (e.g. raw trending score 0..100000) from dominating
    probabilistic channels (e.g. collaborative score 0..1). Uses rank-blended min-max
    scaling for multi-dish channels and smooth bounded logistic mapping for singleton channels.

    Calibration is performed on a **deduplicated dish set**: repeated recall copies of the
    same dish contribute one point, so duplicate hits do not distort the ranking of other
    dishes in the same channel. The resulting score is shared by all copies of that dish.
    """
    dish_leaders = _channel_dish_leaders(signals)
    grouped: dict[str, list[tuple[str, float]]] = {}
    for (channel, dish_key), raw_val in dish_leaders.items():
        grouped.setdefault(channel, []).append((dish_key, raw_val))

    calibrated_by_dish: dict[tuple[str, str], float] = {}
    stats: list[ChannelCalibrationStats] = []
    for channel in sorted(grouped.keys()):
        items = grouped[channel]
        raw_vals = [raw for _dish, raw in items]
        lo = min(raw_vals)
        hi = max(raw_vals)
        span = hi - lo
        ch_weight = float(channel_weights.get(channel, 0.25))

        if len(items) == 1:
            val = raw_vals[0]
            # Smooth monotone compression into (0.25, 0.90) without scale explosion
            if 0.0 <= val <= 1.0:
                norm_score = 0.25 + 0.65 * val
            else:
                signed_log = math.copysign(math.log1p(abs(val)), val)
                sigmoid = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, signed_log / 4.0))))
                norm_score = 0.20 + 0.70 * sigmoid
            calibrated_by_dish[(channel, items[0][0])] = norm_score
        elif span <= 1e-12:
            for dish_key, _raw in items:
                calibrated_by_dish[(channel, dish_key)] = 0.55
        else:
            sorted_dishes = [
                x
                for x in sorted(items, key=lambda pair: (pair[1], pair[0]))
            ]
            rank_pos = {dish_key: idx for idx, (dish_key, _raw) in enumerate(sorted_dishes)}
            denom = max(1, len(items) - 1)
            for dish_key, raw_val in items:
                minmax = (raw_val - lo) / span
                percentile = rank_pos[dish_key] / denom
                # Blend value distance and rank percentile to stay robust against single outliers
                calibrated_by_dish[(channel, dish_key)] = 0.60 * minmax + 0.40 * percentile

        stats.append(
            ChannelCalibrationStats(
                channel=channel,
                item_count=len(items),
                raw_min=lo,
                raw_max=hi,
                channel_weight=ch_weight,
            )
        )

    calibrated: dict[str, float] = {}
    for sig in signals:
        calibrated[sig.recipe_id] = calibrated_by_dish[
            (sig.recall_channel, sig.dish_key or sig.recipe_id)
        ]
    return calibrated, tuple(stats)


def _dish_level_suppressed(
    batch: SignalBatch,
    fatigue_batch: FatigueBatchResult,
) -> set[str]:
    """Propagate a safety suppression to the whole dish and return every dropped copy id.

    If any recall copy of a dish is hard-blocked or suppressed, the dish itself is unsafe,
    so every copy of it is dropped. This also guarantees dish-level safety is not bypassed by
    nominating a cleaner-looking duplicate.
    """
    suppressed_dishes: set[str] = set()
    for sig in batch.signals:
        dec = fatigue_batch.decision_by_id.get(sig.recipe_id)
        if dec is not None and (dec.final_action == "SUPPRESS" or dec.hard_blocked):
            suppressed_dishes.add(sig.dish_key or sig.recipe_id)

    dropped_ids: set[str] = set()
    for sig in batch.signals:
        dec = fatigue_batch.decision_by_id.get(sig.recipe_id)
        dish = sig.dish_key or sig.recipe_id
        if dish in suppressed_dishes or (
            dec is not None and (dec.final_action == "SUPPRESS" or dec.hard_blocked)
        ):
            dropped_ids.add(sig.recipe_id)
    return dropped_ids


def fuse_candidate_scores(
    batch: SignalBatch,
    intent_batch: CookIntentBatchResult,
    seasonal_batch: SeasonalDecayBatchResult,
    fatigue_batch: FatigueBatchResult,
    edition: SeasonalEdition,
) -> tuple[list[_ScoredCandidate], list[str], tuple[ChannelCalibrationStats, ...]]:
    """Combine calibrated channel score, cook intent, seasonal freshness, and fatigue penalty."""
    dropped_ids = _dish_level_suppressed(batch, fatigue_batch)


    eligible_signals = [sig for sig in batch.signals if sig.recipe_id not in dropped_ids]
    suppressed_ids = [sig.recipe_id for sig in batch.signals if sig.recipe_id in dropped_ids]

    calibrated_map, channel_stats = calibrate_channel_scores(
        eligible_signals,
        edition.channel_fusion_weights,
    )
    max_ch_weight = max(edition.channel_fusion_weights.values(), default=0.35) or 0.35

    candidates: list[_ScoredCandidate] = []
    for sig in eligible_signals:
        intent = intent_batch.score_by_id[sig.recipe_id]
        seasonal = seasonal_batch.assessment_by_id[sig.recipe_id]
        fatigue = fatigue_batch.decision_by_id[sig.recipe_id]

        ch_score = calibrated_map.get(sig.recipe_id, 0.50)
        ch_rel_weight = edition.channel_fusion_weights.get(sig.recall_channel, 0.20) / max_ch_weight
        channel_term = ch_score * (0.75 + 0.25 * ch_rel_weight)
        base_blend = 0.56 * intent.intent_score + 0.44 * channel_term
        fused = base_blend * seasonal.seasonal_multiplier * fatigue.fatigue_multiplier
        if intent.abstained:
            # Keep abstained items strictly below confident items as last-resort backup only
            fused *= 0.25

        candidates.append(
            _ScoredCandidate(
                recipe_id=sig.recipe_id,
                title=sig.title,
                cuisine=sig.cuisine,
                primary_ingredient=sig.primary_ingredient,
                recall_channel=sig.recall_channel,
                channel_raw_score=sig.channel_raw_score,
                calibrated_channel_score=ch_score,
                intent_score=intent.intent_score,
                seasonal_multiplier=seasonal.seasonal_multiplier,
                fatigue_multiplier=fatigue.fatigue_multiplier,
                fused_score=fused,
                abstained=intent.abstained,
                fatigue_rule=fatigue.conflict_trace.winning_rule,
                dish_key=sig.dish_key or sig.recipe_id,
                cookability=_cookability(sig),
            )
        )

    candidates.sort(key=lambda c: (1 if c.abstained else 0, -c.fused_score, c.recipe_id))
    return candidates, suppressed_ids, channel_stats


def _select_dish_representatives(
    candidates: Sequence[_ScoredCandidate],
) -> tuple[list[_ScoredCandidate], dict[str, list[_ScoredCandidate]]]:
    """Pick exactly one kept copy per dish: best fusion quality, then best cookability."""
    by_dish: dict[str, list[_ScoredCandidate]] = {}
    for cand in candidates:
        by_dish.setdefault(cand.dish_key, []).append(cand)

    representatives: list[_ScoredCandidate] = []
    for dish_key, members in by_dish.items():
        ordered = sorted(members, key=lambda c: c.seat_quality_key)
        representatives.append(ordered[0])

    # Preserve the global score order for the scheduler; dish identity resolved above.
    representatives.sort(key=lambda c: (1 if c.abstained else 0, -c.fused_score, c.recipe_id))
    return representatives, by_dish


def _distance_since_cuisine(placed_cuisines: Sequence[str], cuisine: str) -> int | None:
    for offset, prev in enumerate(reversed(placed_cuisines), start=1):
        if prev == cuisine:
            return offset
    return None


def schedule_cuisine_gap_menu(
    batch: SignalBatch,
    intent_batch: CookIntentBatchResult,
    seasonal_batch: SeasonalDecayBatchResult,
    fatigue_batch: FatigueBatchResult,
    edition: SeasonalEdition,
    quota_plan: QuotaAllocationPlan,
) -> RankedMenuResult:
    """Rerank eligible recipes honoring cuisine min-gap sliding window and conserved quotas.

    One dish occupies exactly one slot: recall copies of the same dish are evaluated once
    (their kept copy is chosen by fusion performance and doability), and every merged source
    is written into the audit reconciliation list.
    """
    candidates, suppressed_ids, channel_stats = fuse_candidate_scores(
        batch=batch,
        intent_batch=intent_batch,
        seasonal_batch=seasonal_batch,
        fatigue_batch=fatigue_batch,
        edition=edition,
    )

    representatives, by_dish = _select_dish_representatives(candidates)

    target_size = min(quota_plan.total_slots, len(representatives))
    min_gap = max(0, int(edition.cuisine_min_gap))
    remaining_pool = list(representatives)
    placed_items: list[RankedMenuItem] = []
    placed_cuisines: list[str] = []
    served_counts: dict[str, int] = {}
    relaxations: list[GapRelaxationEvent] = []

    for slot_idx in range(target_size):
        recent_window = set(placed_cuisines[-min_gap:]) if min_gap > 0 else set()

        # Tier 1: non-abstained, respects min_gap, still has remaining planned cuisine quota
        tier_1 = [
            c
            for c in remaining_pool
            if not c.abstained
            and c.cuisine not in recent_window
            and served_counts.get(c.cuisine, 0) < quota_plan.allocations.get(c.cuisine, 0)
        ]
        # Tier 2: non-abstained, respects min_gap (quota already met or unconfigured cuisine)
        tier_2 = [
            c
            for c in remaining_pool
            if not c.abstained and c.cuisine not in recent_window
        ]
        # Tier 3: abstained backup that still respects min_gap
        tier_3 = [
            c
            for c in remaining_pool
            if c.abstained and c.cuisine not in recent_window
        ]
        # Tier 4: unavoidable relaxation when pool diversity cannot satisfy strict min_gap
        tier_4 = remaining_pool

        chosen: _ScoredCandidate
        gap_relaxed = False
        quota_matched = False

        if tier_1:
            chosen = tier_1[0]
            quota_matched = True
        elif tier_2:
            chosen = tier_2[0]
            quota_matched = (
                served_counts.get(chosen.cuisine, 0) < quota_plan.allocations.get(chosen.cuisine, 0)
            )
        elif tier_3:
            chosen = tier_3[0]
            quota_matched = (
                served_counts.get(chosen.cuisine, 0) < quota_plan.allocations.get(chosen.cuisine, 0)
            )
        else:
            # Among pool that violates gap, prefer the cuisine furthest back in recent window
            chosen = max(
                tier_4,
                key=lambda c: (
                    0 if not c.abstained else -1,
                    _distance_since_cuisine(placed_cuisines, c.cuisine) or 999,
                    c.fused_score,
                ),
            )
            gap_relaxed = True
            actual_dist = _distance_since_cuisine(placed_cuisines, chosen.cuisine) or 0
            relaxations.append(
                GapRelaxationEvent(
                    slot_index=slot_idx + 1,
                    recipe_id=chosen.recipe_id,
                    cuisine=chosen.cuisine,
                    required_min_gap=min_gap,
                    actual_distance=actual_dist,
                    reason="candidate_pool_cuisine_scarcity",
                )
            )
            quota_matched = (
                served_counts.get(chosen.cuisine, 0) < quota_plan.allocations.get(chosen.cuisine, 0)
            )

        remaining_pool.remove(chosen)
        placed_cuisines.append(chosen.cuisine)
        served_counts[chosen.cuisine] = served_counts.get(chosen.cuisine, 0) + 1

        placed_items.append(
            RankedMenuItem(
                rank=slot_idx + 1,
                recipe_id=chosen.recipe_id,
                title=chosen.title,
                cuisine=chosen.cuisine,
                primary_ingredient=chosen.primary_ingredient,
                recall_channel=chosen.recall_channel,
                channel_raw_score=chosen.channel_raw_score,
                calibrated_channel_score=chosen.calibrated_channel_score,
                intent_score=chosen.intent_score,
                seasonal_multiplier=chosen.seasonal_multiplier,
                fatigue_multiplier=chosen.fatigue_multiplier,
                fused_score=chosen.fused_score,
                abstained_backup=chosen.abstained,
                quota_matched=quota_matched,
                gap_relaxed=gap_relaxed,
                fatigue_rule=chosen.fatigue_rule,
                dish_key=chosen.dish_key,
                cookability=chosen.cookability,
            )
        )

    placed_ids = {item.recipe_id for item in placed_items}
    overflow_ids = tuple(c.recipe_id for c in remaining_pool)

    # Reconcile every merged recall copy into an explicit audit record.
    dish_merges: list[DishSeatMergeRecord] = []
    merged_variant_ids: set[str] = set()
    for dish_key, members in by_dish.items():
        if len(members) < 2:
            continue
        ordered = sorted(members, key=lambda c: c.seat_quality_key)
        representative, extras = ordered[0], ordered[1:]
        merged_sources = [c.recipe_id for c in extras]
        merged_variant_ids.update(merged_sources)
        placed = representative.recipe_id in placed_ids
        keep_reason = (
            "highest_fused_score"
            if representative.fused_score > max(c.fused_score for c in extras)
            else "tie_broken_by_cookability_then_content"
        )
        dish_merges.append(
            DishSeatMergeRecord(
                dish_key=dish_key,
                canonical_title=representative.title,
                keep_recipe_id=representative.recipe_id,
                keep_reason=keep_reason,
                merged_source_ids=tuple(merged_sources),
                merged_source_titles=tuple(c.title for c in extras),
                merged_source_channels=tuple(c.recall_channel for c in extras),
                representative_placed=placed,
            )
        )
    dish_merges.sort(key=lambda r: r.dish_key)

    return RankedMenuResult(
        request_id=batch.request_id,
        edition_id=edition.edition_id,
        policy_version=edition.version,
        solar_term=edition.solar_term,
        target_menu_size=quota_plan.total_slots,
        cuisine_min_gap=min_gap,
        items=tuple(placed_items),
        dropped_suppressed_ids=tuple(sorted(suppressed_ids)),
        dropped_overflow_ids=overflow_ids,
        channel_stats=channel_stats,
        planned_quotas=dict(quota_plan.allocations),
        served_cuisine_counts=served_counts,
        relaxations=tuple(relaxations),
        dish_merges=tuple(dish_merges),
        merged_variant_ids=tuple(sorted(merged_variant_ids)),
    )
