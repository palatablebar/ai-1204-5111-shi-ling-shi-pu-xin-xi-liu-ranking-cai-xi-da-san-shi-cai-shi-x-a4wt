"""Service facade for M3 solar-term freshness decay and off-season demotion."""

from __future__ import annotations

from cookbook_feed_rank.menu_quota_planner.contracts import SeasonalEdition
from cookbook_feed_rank.recipe_signal_prep.contracts import PreparedRecipeSignal, SignalBatch

from .contracts import SeasonalDecayAssessment, SeasonalDecayBatchResult
from .freshness_curve import assess_recipe_seasonality, compute_half_life_decay


class SeasonFreshDecayService:
    """Applies edition-scoped solar-term half-life freshness curves across a candidate batch."""

    def evaluate_batch(
        self,
        batch: SignalBatch,
        edition: SeasonalEdition,
    ) -> SeasonalDecayBatchResult:
        assessments: list[SeasonalDecayAssessment] = []
        by_id: dict[str, SeasonalDecayAssessment] = {}
        for sig in batch.signals:
            item = assess_recipe_seasonality(signal=sig, edition=edition)
            assessments.append(item)
            by_id[item.recipe_id] = item
        return SeasonalDecayBatchResult(
            request_id=batch.request_id,
            edition_id=edition.edition_id,
            policy_version=edition.version,
            solar_term=edition.solar_term,
            assessments=tuple(assessments),
            assessment_by_id=by_id,
        )

    def evaluate_single(
        self,
        signal: PreparedRecipeSignal,
        edition: SeasonalEdition,
    ) -> SeasonalDecayAssessment:
        return assess_recipe_seasonality(signal=signal, edition=edition)

    @staticmethod
    def decay_factor(
        age_hours: float,
        half_life_hours: float,
        decay_multiplier: float = 1.0,
    ) -> float:
        return compute_half_life_decay(
            age_hours=age_hours,
            half_life_hours=half_life_hours,
            decay_multiplier=decay_multiplier,
        )
