"""Service facade for M2 household cook/save intent ranking and calibration."""

from __future__ import annotations

from typing import Sequence

from cookbook_feed_rank.menu_quota_planner.contracts import SeasonalEdition
from cookbook_feed_rank.recipe_signal_prep.contracts import PreparedRecipeSignal, SignalBatch

from .contracts import CookIntentBatchResult, CookIntentScore, IntentModelWeights
from .intent_scorer import (
    compute_expected_calibration_error,
    score_single_recipe,
    stable_log_sum_exp,
    stable_softmax,
    summarize_calibration,
)


class CookIntentModelService:
    """Scores prepared recipe batches with temperature-calibrated multi-head intent probabilities."""

    def __init__(self, weights: IntentModelWeights | None = None) -> None:
        self.weights = weights or IntentModelWeights()

    def score_batch(
        self,
        batch: SignalBatch,
        edition: SeasonalEdition | None = None,
        temperature: float | None = None,
        abstention_min_prob: float | None = None,
        abstention_min_margin: float | None = None,
    ) -> CookIntentBatchResult:
        eff_temp = (
            temperature
            if temperature is not None
            else (edition.temperature if edition is not None else 1.15)
        )
        eff_min_prob = (
            abstention_min_prob
            if abstention_min_prob is not None
            else (edition.abstention_min_prob if edition is not None else 0.28)
        )
        eff_min_margin = (
            abstention_min_margin
            if abstention_min_margin is not None
            else (edition.abstention_min_margin if edition is not None else 0.08)
        )

        scored: list[CookIntentScore] = []
        by_id: dict[str, CookIntentScore] = {}
        for sig in batch.signals:
            item = score_single_recipe(
                signal=sig,
                weights=self.weights,
                temperature=eff_temp,
                abstention_min_prob=eff_min_prob,
                abstention_min_margin=eff_min_margin,
            )
            scored.append(item)
            by_id[item.recipe_id] = item

        metrics = summarize_calibration(
            scores=scored,
            temperature=eff_temp,
            abstention_min_prob=eff_min_prob,
            abstention_min_margin=eff_min_margin,
        )
        return CookIntentBatchResult(
            request_id=batch.request_id,
            scores=tuple(scored),
            metrics=metrics,
            score_by_id=by_id,
        )

    def score_with_custom_logits(
        self,
        signal: PreparedRecipeSignal,
        raw_logits: tuple[float, float, float],
        temperature: float = 1.0,
        abstention_min_prob: float = 0.28,
        abstention_min_margin: float = 0.08,
    ) -> CookIntentScore:
        return score_single_recipe(
            signal=signal,
            weights=self.weights,
            temperature=temperature,
            abstention_min_prob=abstention_min_prob,
            abstention_min_margin=abstention_min_margin,
            logit_override=raw_logits,
        )

    @staticmethod
    def stable_softmax(logits: Sequence[float], temperature: float = 1.0) -> tuple[float, ...]:
        return stable_softmax(logits, temperature=temperature)

    @staticmethod
    def stable_log_sum_exp(logits: Sequence[float]) -> float:
        return stable_log_sum_exp(logits)

    @staticmethod
    def evaluate_ece(
        confidences: Sequence[float],
        outcomes: Sequence[int],
        num_bins: int = 10,
    ) -> float:
        return compute_expected_calibration_error(confidences, outcomes, num_bins=num_bins)
