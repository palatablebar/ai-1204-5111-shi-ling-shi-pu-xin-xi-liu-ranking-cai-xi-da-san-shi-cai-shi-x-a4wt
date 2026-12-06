"""Unit tests for M2 cook_intent_model."""

from __future__ import annotations

import math
import unittest

from cookbook_feed_rank.cook_intent_model.service import CookIntentModelService
from cookbook_feed_rank.recipe_signal_prep.service import RecipeSignalPrepService


class TestCookIntentModel(unittest.TestCase):
    def setUp(self) -> None:
        self.prep = RecipeSignalPrepService()
        self.model = CookIntentModelService()

    def _sample_signal(
        self,
        recipe_id: str = "rcp-intent-1",
        save_rate: float = 0.45,
        cook_rate: float = 0.42,
        finish_rate: float = 0.90,
        overlap: float = 0.85,
        ingredients: list[dict] | None = None,
    ):
        ings = (
            ingredients
            if ingredients is not None
            else [
                {
                    "name": "春笋",
                    "category": "spring_shoot",
                    "age_hours": 6.0,
                    "shelf_life_hours": 72.0,
                    "grams": 240.0,
                    "weight": 1.0,
                }
            ]
        )
        return self.prep.prepare_single(
            "req-intent",
            {
                "recipe_id": recipe_id,
                "title": "测试菜谱",
                "cuisine": "粤菜",
                "recall_channel": "editorial_solar",
                "channel_raw_score": 88.0,
                "prep_minutes": 15,
                "difficulty": 1,
                "hist_save_rate": save_rate,
                "hist_cook_rate": cook_rate,
                "hist_finish_rate": finish_rate,
                "pantry_overlap": overlap,
                "editorial_seasonal_pin": False,
                "primary_ingredient": "春笋",
                "ingredients": ings,
                "step_tokens": ["备料", "快炒"],
            },
        )

    def test_extreme_positive_and_negative_logits_do_not_overflow(self) -> None:
        """Stable Softmax and LogSumExp remain finite at +/-900 logits."""
        high_logits = (920.0, 918.5, -900.0)
        lse_high = self.model.stable_log_sum_exp(high_logits)
        self.assertTrue(math.isfinite(lse_high))
        self.assertAlmostEqual(lse_high, 920.0 + math.log(1.0 + math.exp(-1.5)), places=6)

        probs_high = self.model.stable_softmax(high_logits, temperature=1.0)
        self.assertTrue(all(math.isfinite(p) for p in probs_high))
        self.assertAlmostEqual(sum(probs_high), 1.0, places=12)
        self.assertGreater(probs_high[0], probs_high[1])

        low_logits = (-950.0, -948.0, -955.0)
        probs_low = self.model.stable_softmax(low_logits, temperature=1.0)
        self.assertTrue(all(math.isfinite(p) for p in probs_low))
        self.assertAlmostEqual(sum(probs_low), 1.0, places=12)
        self.assertGreater(probs_low[1], probs_low[0])

    def test_temperature_scaling_flattens_overconfident_probabilities(self) -> None:
        """Higher temperature smooths overconfident logits and increases entropy."""
        sig = self._sample_signal()
        sharp = self.model.score_with_custom_logits(sig, (2.4, 0.8, -0.5), temperature=0.6)
        calibrated = self.model.score_with_custom_logits(sig, (2.4, 0.8, -0.5), temperature=1.8)
        self.assertGreater(sharp.confidence, calibrated.confidence)
        self.assertAlmostEqual(sum(calibrated.calibrated_probs), 1.0, places=12)

    def test_low_confidence_or_skip_dominant_triggers_abstention(self) -> None:
        """Low actionable probability or dominant skip class triggers abstention."""
        sig = self._sample_signal("rcp-weak", save_rate=0.03, cook_rate=0.02, finish_rate=0.20, overlap=0.10)
        weak_score = self.model.score_with_custom_logits(
            sig,
            raw_logits=(-1.8, -2.0, 1.5),
            temperature=1.0,
            abstention_min_prob=0.28,
            abstention_min_margin=0.08,
        )
        self.assertTrue(weak_score.abstained)
        self.assertIn("low_actionable_prob", weak_score.abstention_reason)

        ambiguous = self.model.score_with_custom_logits(
            sig,
            raw_logits=(0.02, 0.01, 0.0),
            temperature=1.0,
            abstention_min_prob=0.28,
            abstention_min_margin=0.12,
        )
        self.assertTrue(ambiguous.abstained)
        self.assertIn("ambiguous_margin", ambiguous.abstention_reason)

    def test_degraded_empty_ingredient_signal_is_abstained(self) -> None:
        sig = self._sample_signal("rcp-no-ing", ingredients=[])
        result = self.model.score_with_custom_logits(sig, (2.0, 1.8, -1.0))
        self.assertTrue(result.abstained)
        self.assertEqual(result.abstention_reason, "degraded_empty_ingredients")

    def test_high_cook_rate_ranks_above_low_cook_rate_in_batch(self) -> None:
        batch = self.prep.prepare_from_dicts(
            "req-rank",
            [
                {
                    "recipe_id": "rcp-high",
                    "title": "高跟做菜谱",
                    "cuisine": "粤菜",
                    "recall_channel": "editorial_solar",
                    "channel_raw_score": 85.0,
                    "prep_minutes": 12,
                    "difficulty": 1,
                    "hist_save_rate": 0.48,
                    "hist_cook_rate": 0.50,
                    "hist_finish_rate": 0.94,
                    "pantry_overlap": 0.92,
                    "editorial_seasonal_pin": True,
                    "primary_ingredient": "芦笋",
                    "ingredients": [{"name": "芦笋", "category": "spring_shoot", "age_hours": 5.0, "shelf_life_hours": 60.0, "grams": 220.0, "weight": 1.0}],
                    "step_tokens": ["焯水", "淋汁"],
                },
                {
                    "recipe_id": "rcp-low",
                    "title": "低跟做菜谱",
                    "cuisine": "鲁菜",
                    "recall_channel": "pantry_match",
                    "channel_raw_score": 3.0,
                    "prep_minutes": 80,
                    "difficulty": 5,
                    "hist_save_rate": 0.06,
                    "hist_cook_rate": 0.04,
                    "hist_finish_rate": 0.30,
                    "pantry_overlap": 0.15,
                    "editorial_seasonal_pin": False,
                    "primary_ingredient": "板栗",
                    "ingredients": [{"name": "板栗", "category": "root_veg", "age_hours": 100.0, "shelf_life_hours": 240.0, "grams": 200.0, "weight": 1.0}],
                    "step_tokens": ["慢炖"],
                },
            ],
        )
        res = self.model.score_batch(batch)
        self.assertGreater(res.score_by_id["rcp-high"].intent_score, res.score_by_id["rcp-low"].intent_score)
        self.assertFalse(res.score_by_id["rcp-high"].abstained)
        self.assertTrue(res.score_by_id["rcp-low"].abstained)

    def test_expected_calibration_error_and_invalid_temperature(self) -> None:
        perfect_ece = self.model.evaluate_ece([0.9, 0.9, 0.1, 0.1], [1, 1, 0, 0], num_bins=5)
        self.assertAlmostEqual(perfect_ece, 0.1, places=6)
        with self.assertRaises(ValueError):
            self.model.stable_softmax((1.0, 2.0), temperature=0.0)


if __name__ == "__main__":
    unittest.main()
