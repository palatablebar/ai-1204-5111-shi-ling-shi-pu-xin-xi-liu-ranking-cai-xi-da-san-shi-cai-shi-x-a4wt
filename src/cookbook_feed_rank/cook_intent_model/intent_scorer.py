"""Numerically stable Softmax/LogSumExp and temperature-scaled intent scoring engine."""

from __future__ import annotations

import math
from typing import Sequence

from cookbook_feed_rank.recipe_signal_prep.contracts import PreparedRecipeSignal

from .contracts import CalibrationMetrics, CookIntentScore, IntentModelWeights


def stable_log_sum_exp(logits: Sequence[float]) -> float:
    """Compute log(sum(exp(x_i))) safely via max-shift trick."""
    if not logits:
        return float("-inf")
    cleaned = [float(x) for x in logits]
    if any(not math.isfinite(x) for x in cleaned):
        raise ValueError("Logits must be finite real numbers")
    max_val = max(cleaned)
    shifted_sum = sum(math.exp(x - max_val) for x in cleaned)
    return max_val + math.log(shifted_sum)


def stable_softmax(logits: Sequence[float], temperature: float = 1.0) -> tuple[float, ...]:
    """Compute temperature-scaled softmax probabilities without overflow or NaN."""
    if not logits:
        return ()
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"Temperature must be finite and positive, got {temperature}")
    scaled = [float(x) / temperature for x in logits]
    lse = stable_log_sum_exp(scaled)
    probs = [math.exp(x - lse) for x in scaled]
    total = sum(probs)
    if total <= 0.0 or not math.isfinite(total):
        uniform = 1.0 / len(probs)
        return tuple(uniform for _ in probs)
    return tuple(p / total for p in probs)


def shannon_entropy(probs: Sequence[float]) -> float:
    """Compute natural-log Shannon entropy for a discrete probability distribution."""
    entropy = 0.0
    for p in probs:
        if p > 1e-15:
            entropy -= p * math.log(p)
    return max(0.0, entropy)


def compute_expected_calibration_error(
    confidences: Sequence[float],
    outcomes: Sequence[int],
    num_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width probability bins."""
    n = min(len(confidences), len(outcomes))
    if n == 0 or num_bins < 1:
        return 0.0
    bin_conf: list[list[float]] = [[] for _ in range(num_bins)]
    bin_acc: list[list[float]] = [[] for _ in range(num_bins)]
    for conf, y in zip(confidences[:n], outcomes[:n]):
        c = min(1.0, max(0.0, float(conf)))
        idx = min(num_bins - 1, int(c * num_bins))
        bin_conf[idx].append(c)
        bin_acc[idx].append(1.0 if int(y) > 0 else 0.0)

    ece = 0.0
    for idx in range(num_bins):
        count = len(bin_conf[idx])
        if count == 0:
            continue
        avg_conf = sum(bin_conf[idx]) / count
        avg_acc = sum(bin_acc[idx]) / count
        ece += (count / n) * abs(avg_acc - avg_conf)
    return ece


def _dot(weights: Sequence[float], features: Sequence[float]) -> float:
    return sum(w * x for w, x in zip(weights, features))


def score_single_recipe(
    signal: PreparedRecipeSignal,
    weights: IntentModelWeights,
    temperature: float,
    abstention_min_prob: float,
    abstention_min_margin: float,
    logit_override: tuple[float, float, float] | None = None,
) -> CookIntentScore:
    """Predict save/cook/skip probabilities and apply calibrated abstention gate."""
    if logit_override is not None:
        raw_logits = logit_override
    else:
        feat = signal.feature_vector
        save_logit = _dot(weights.save_weights, feat) + weights.save_bias
        cook_logit = _dot(weights.cook_weights, feat) + weights.cook_bias
        skip_logit = _dot(weights.skip_weights, feat) + weights.skip_bias
        if signal.editorial_seasonal_pin:
            save_logit += 0.18
            cook_logit += 0.14
        raw_logits = (save_logit, cook_logit, skip_logit)

    scaled_logits = tuple(x / temperature for x in raw_logits)
    log_part = stable_log_sum_exp(scaled_logits)
    probs = stable_softmax(raw_logits, temperature=temperature)
    save_p, cook_p, skip_p = probs[0], probs[1], probs[2]

    actionable_prob = save_p + cook_p
    ranked_probs = sorted(probs, reverse=True)
    top_conf = ranked_probs[0]
    margin = ranked_probs[0] - ranked_probs[1]

    # Composite fine-ranking intent score weighs active follow-cook higher than bookmark-save
    intent_score = 0.42 * save_p + 0.58 * cook_p

    abstained = False
    reason = ""
    if signal.degraded and len(signal.ingredients) == 0:
        abstained = True
        reason = "degraded_empty_ingredients"
    elif actionable_prob < abstention_min_prob:
        abstained = True
        reason = f"low_actionable_prob({actionable_prob:.3f}<{abstention_min_prob:.3f})"
    elif skip_p > max(save_p, cook_p) and margin >= abstention_min_margin:
        abstained = True
        reason = f"dominant_skip_intent(skip={skip_p:.3f})"
    elif margin < abstention_min_margin and top_conf < 0.55:
        abstained = True
        reason = f"ambiguous_margin({margin:.3f}<{abstention_min_margin:.3f})"

    return CookIntentScore(
        recipe_id=signal.recipe_id,
        raw_logits=raw_logits,
        calibrated_probs=probs,
        save_prob=save_p,
        cook_prob=cook_p,
        skip_prob=skip_p,
        intent_score=intent_score,
        confidence=top_conf,
        margin=margin,
        log_partition=log_part,
        abstained=abstained,
        abstention_reason=reason,
        degraded_input=signal.degraded,
    )


def summarize_calibration(
    scores: Sequence[CookIntentScore],
    temperature: float,
    abstention_min_prob: float,
    abstention_min_margin: float,
) -> CalibrationMetrics:
    """Compute batchwide confidence, entropy, abstention count, and surrogate ECE."""
    if not scores:
        return CalibrationMetrics(
            temperature=temperature,
            abstention_min_prob=abstention_min_prob,
            abstention_min_margin=abstention_min_margin,
            mean_confidence=0.0,
            mean_entropy=0.0,
            abstained_count=0,
            total_count=0,
            ece_estimate=0.0,
        )

    mean_conf = sum(s.confidence for s in scores) / len(scores)
    mean_ent = sum(shannon_entropy(s.calibrated_probs) for s in scores) / len(scores)
    abstained = sum(1 for s in scores if s.abstained)
    surrogate_outcomes = [0 if s.abstained else 1 for s in scores]
    action_confs = [s.save_prob + s.cook_prob for s in scores]
    ece = compute_expected_calibration_error(action_confs, surrogate_outcomes, num_bins=5)

    return CalibrationMetrics(
        temperature=temperature,
        abstention_min_prob=abstention_min_prob,
        abstention_min_margin=abstention_min_margin,
        mean_confidence=mean_conf,
        mean_entropy=mean_ent,
        abstained_count=abstained,
        total_count=len(scores),
        ece_estimate=ece,
    )
