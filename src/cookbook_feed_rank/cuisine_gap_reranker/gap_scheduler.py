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


def calibrate_channel_scores(
    signals: Sequence[PreparedRecipeSignal],
    channel_weights: Mapping[str, float],
) -> tuple[dict[str, float], tuple[ChannelCalibrationStats, ...]]:
    """Normalize heterogeneous recall channel scores into [0, 1] per channel.

    Prevents a high-magnitude channel (e.g. raw trending score 0..100000) from dominating
    probabilistic channels (e.g. collaborative score 0..1). Uses rank-blended min-max
    scaling for multi-item channels and smooth bounded logistic mapping for singleton channels.
    """
    grouped: dict[str, list[PreparedRecipeSignal]] = {}
    for sig in signals:
        grouped.setdefault(sig.recall_channel, []).append(sig)

    calibrated: dict[str, float] = {}
    stats: list[ChannelCalibrationStats] = []
    for channel in sorted(grouped.keys()):
        items = grouped[channel]
        raw_vals = [item.channel_raw_score for item in items]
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
            calibrated[items[0].recipe_id] = norm_score
        elif span <= 1e-12:
            for item in items:
                calibrated[item.recipe_id] = 0.55
        else:
            sorted_ids = [
                x.recipe_id
                for x in sorted(items, key=lambda s: (s.channel_raw_score, s.recipe_id))
            ]
            rank_pos = {rid: idx for idx, rid in enumerate(sorted_ids)}
            denom = max(1, len(items) - 1)
            for item in items:
                minmax = (item.channel_raw_score - lo) / span
                percentile = rank_pos[item.recipe_id] / denom
                # Blend value distance and rank percentile to stay robust against single outliers
                calibrated[item.recipe_id] = 0.60 * minmax + 0.40 * percentile

        stats.append(
            ChannelCalibrationStats(
                channel=channel,
                item_count=len(items),
                raw_min=lo,
                raw_max=hi,
                channel_weight=ch_weight,
            )
        )
    return calibrated, tuple(stats)


def fuse_candidate_scores(
    batch: SignalBatch,
    intent_batch: CookIntentBatchResult,
    seasonal_batch: SeasonalDecayBatchResult,
    fatigue_batch: FatigueBatchResult,
    edition: SeasonalEdition,
) -> tuple[list[_ScoredCandidate], list[str], tuple[ChannelCalibrationStats, ...]]:
    """Combine calibrated channel score, cook intent, seasonal freshness, and fatigue penalty."""
    eligible_signals: list[PreparedRecipeSignal] = []
    suppressed_ids: list[str] = []

    for sig in batch.signals:
        f_dec = fatigue_batch.decision_by_id.get(sig.recipe_id)
        if f_dec is not None and (f_dec.final_action == "SUPPRESS" or f_dec.hard_blocked):
            suppressed_ids.append(sig.recipe_id)
            continue
        eligible_signals.append(sig)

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
            )
        )

    candidates.sort(key=lambda c: (1 if c.abstained else 0, -c.fused_score, c.recipe_id))
    return candidates, suppressed_ids, channel_stats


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
    """Rerank eligible recipes honoring cuisine min-gap sliding window and conserved quotas."""
    candidates, suppressed_ids, channel_stats = fuse_candidate_scores(
        batch=batch,
        intent_batch=intent_batch,
        seasonal_batch=seasonal_batch,
        fatigue_batch=fatigue_batch,
        edition=edition,
    )

    target_size = min(quota_plan.total_slots, len(candidates))
    min_gap = max(0, int(edition.cuisine_min_gap))
    remaining_pool = list(candidates)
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
            )
        )

    overflow_ids = tuple(c.recipe_id for c in remaining_pool)
    return RankedMenuResult(
        request_id=batch.request_id,
        edition_id=edition.edition_id,
        policy_version=edition.version,
        solar_term=edition.solar_term,
        target_menu_size=quota_plan.total_slots,
        cuisine_min_gap=min_gap,
        items=tuple(placed_items),
        dropped_suppressed_ids=tuple(suppressed_ids),
        dropped_overflow_ids=overflow_ids,
        channel_stats=channel_stats,
        planned_quotas=dict(quota_plan.allocations),
        served_cuisine_counts=served_counts,
        relaxations=tuple(relaxations),
    )
