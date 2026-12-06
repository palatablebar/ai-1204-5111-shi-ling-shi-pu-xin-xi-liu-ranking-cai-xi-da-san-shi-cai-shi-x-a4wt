"""Service facade for M4 multi-channel calibrated fusion and cuisine min-gap reranking."""

from __future__ import annotations

from cookbook_feed_rank.cook_intent_model.contracts import CookIntentBatchResult
from cookbook_feed_rank.menu_quota_planner.contracts import QuotaAllocationPlan, SeasonalEdition
from cookbook_feed_rank.pantry_fatigue_cap.contracts import FatigueBatchResult
from cookbook_feed_rank.recipe_signal_prep.contracts import SignalBatch
from cookbook_feed_rank.season_fresh_decay.contracts import SeasonalDecayBatchResult

from .contracts import RankedMenuResult
from .gap_scheduler import calibrate_channel_scores, schedule_cuisine_gap_menu


class CuisineGapRerankerService:
    """Produces final reranked menus honoring multi-channel calibration, cuisine gap, and quotas."""

    def rerank(
        self,
        batch: SignalBatch,
        intent_batch: CookIntentBatchResult,
        seasonal_batch: SeasonalDecayBatchResult,
        fatigue_batch: FatigueBatchResult,
        edition: SeasonalEdition,
        quota_plan: QuotaAllocationPlan,
    ) -> RankedMenuResult:
        return schedule_cuisine_gap_menu(
            batch=batch,
            intent_batch=intent_batch,
            seasonal_batch=seasonal_batch,
            fatigue_batch=fatigue_batch,
            edition=edition,
            quota_plan=quota_plan,
        )

    @staticmethod
    def inspect_channel_calibration(
        batch: SignalBatch,
        edition: SeasonalEdition,
    ) -> dict[str, object]:
        calibrated, stats = calibrate_channel_scores(
            batch.signals,
            edition.channel_fusion_weights,
        )
        return {
            "request_id": batch.request_id,
            "calibrated_scores": {k: round(v, 6) for k, v in calibrated.items()},
            "channel_stats": [s.to_dict() for s in stats],
        }
