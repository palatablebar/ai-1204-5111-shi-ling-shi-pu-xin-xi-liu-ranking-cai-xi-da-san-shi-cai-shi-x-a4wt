"""Service facade for M5 pantry ingredient exposure fatigue capping and rule arbitration."""

from __future__ import annotations

from typing import Any, Sequence

from cookbook_feed_rank.menu_quota_planner.contracts import SeasonalEdition
from cookbook_feed_rank.recipe_signal_prep.contracts import SignalBatch
from cookbook_feed_rank.season_fresh_decay.contracts import SeasonalDecayBatchResult

from .contracts import ExposureRecord, FatigueBatchResult, FatigueDecision
from .fatigue_arbiter import evaluate_recipe_fatigue


class PantryFatigueCapService:
    """Evaluates household pantry exposure windows and resolves safety vs editorial conflicts."""

    @staticmethod
    def parse_exposures(raw_exposures: Sequence[dict[str, Any]] | None) -> tuple[ExposureRecord, ...]:
        if not raw_exposures:
            return ()
        return tuple(
            ExposureRecord.from_dict(item)
            for item in raw_exposures
            if isinstance(item, dict)
        )

    def evaluate_batch(
        self,
        batch: SignalBatch,
        edition: SeasonalEdition,
        exposures: Sequence[ExposureRecord] = (),
        allergens: Sequence[str] = (),
        seasonal_batch: SeasonalDecayBatchResult | None = None,
    ) -> FatigueBatchResult:
        allergen_set = {str(a).strip() for a in allergens if str(a).strip()}
        decisions: list[FatigueDecision] = []
        by_id: dict[str, FatigueDecision] = {}
        suppressed = 0
        conflicts = 0

        for sig in batch.signals:
            seasonal_item = (
                seasonal_batch.assessment_by_id.get(sig.recipe_id)
                if seasonal_batch is not None
                else None
            )
            decision = evaluate_recipe_fatigue(
                signal=sig,
                edition=edition,
                exposures=exposures,
                allergens=allergen_set,
                seasonal_assessment=seasonal_item,
            )
            decisions.append(decision)
            by_id[decision.recipe_id] = decision
            if decision.final_action == "SUPPRESS":
                suppressed += 1
            if decision.conflict_trace.conflict_detected:
                conflicts += 1

        return FatigueBatchResult(
            request_id=batch.request_id,
            edition_id=edition.edition_id,
            policy_version=edition.version,
            decisions=tuple(decisions),
            decision_by_id=by_id,
            suppressed_count=suppressed,
            conflict_count=conflicts,
        )
