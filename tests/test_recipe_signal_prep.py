"""Unit tests for M1 recipe_signal_prep."""

from __future__ import annotations

import unittest

from cookbook_feed_rank.recipe_signal_prep.service import RecipeSignalPrepService


def _make_recipe(
    recipe_id: str,
    ingredients: list[dict],
    channel_score: float = 0.85,
    steps: list[str] | None = None,
) -> dict:
    return {
        "recipe_id": recipe_id,
        "title": f"食谱-{recipe_id}",
        "cuisine": "淮扬菜",
        "recall_channel": "editorial_solar",
        "channel_raw_score": channel_score,
        "prep_minutes": 20,
        "difficulty": 2,
        "hist_save_rate": 0.42,
        "hist_cook_rate": 0.36,
        "hist_finish_rate": 0.88,
        "pantry_overlap": 0.80,
        "editorial_seasonal_pin": False,
        "primary_ingredient": ingredients[0]["name"] if ingredients else "春笋",
        "ingredients": ingredients,
        "step_tokens": steps if steps is not None else ["备料", "翻炒", "收汁"],
    }


class TestRecipeSignalPrep(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = RecipeSignalPrepService()

    def test_single_vs_mixed_length_batch_invariance(self) -> None:
        """Single-item and mixed-length batched feature vectors must match within 1e-12."""
        short_recipe = _make_recipe(
            "rcp-short",
            [{"name": "芦笋", "category": "spring_shoot", "age_hours": 6.0, "shelf_life_hours": 60.0, "grams": 220.0, "weight": 1.0}],
        )
        long_recipe = _make_recipe(
            "rcp-long",
            [
                {"name": "春笋", "category": "spring_shoot", "age_hours": 8.0, "shelf_life_hours": 72.0, "grams": 250.0, "weight": 0.30},
                {"name": "河虾", "category": "seafood", "age_hours": 4.0, "shelf_life_hours": 24.0, "grams": 180.0, "weight": 0.25},
                {"name": "荠菜", "category": "leafy_green", "age_hours": 5.0, "shelf_life_hours": 30.0, "grams": 120.0, "weight": 0.20},
                {"name": "鲜百合", "category": "root_veg", "age_hours": 20.0, "shelf_life_hours": 120.0, "grams": 90.0, "weight": 0.15},
                {"name": "生抽", "category": "dry_pantry", "age_hours": 100.0, "shelf_life_hours": 2000.0, "grams": 15.0, "weight": 0.10},
            ],
        )

        solo_short = self.svc.prepare_single("req-solo", short_recipe)
        batch = self.svc.prepare_from_dicts("req-mixed", [short_recipe, long_recipe])
        self.assertEqual(batch.max_ingredient_len, 5)
        batched_short = next(s for s in batch.signals if s.recipe_id == "rcp-short")
        self.assertEqual(batched_short.ing_valid_mask, (1, 0, 0, 0, 0))

        for a, b in zip(solo_short.feature_vector, batched_short.feature_vector):
            self.assertAlmostEqual(a, b, delta=1e-12)

        invariance = self.svc.verify_batch_invariance("req-inv", [short_recipe, long_recipe])
        self.assertTrue(invariance["invariant"])
        self.assertLessEqual(invariance["max_abs_diff"], 1e-12)

    def test_empty_candidates_safe_fallback(self) -> None:
        """Empty or None candidate list returns deterministic empty fallback batch."""
        batch_empty = self.svc.prepare_from_dicts("req-empty", [])
        self.assertEqual(len(batch_empty.signals), 0)
        self.assertTrue(batch_empty.empty_fallback_used)
        self.assertEqual(batch_empty.max_ingredient_len, 0)

        batch_none = self.svc.prepare_from_dicts("req-none", None)
        self.assertTrue(batch_none.empty_fallback_used)

    def test_dirty_nan_inf_and_empty_ingredients_sanitized(self) -> None:
        """NaN/Inf/non-numeric fields and empty ingredient lists degrade safely without NaN."""
        dirty = {
            "recipe_id": "rcp-dirty",
            "title": "缺损菜谱",
            "cuisine": "粤菜",
            "recall_channel": "pantry_match",
            "channel_raw_score": "NaN",
            "prep_minutes": -12,
            "difficulty": 99,
            "hist_save_rate": "Infinity",
            "hist_cook_rate": None,
            "hist_finish_rate": -0.5,
            "pantry_overlap": "corrupt",
            "editorial_seasonal_pin": False,
            "primary_ingredient": "",
            "ingredients": [],
            "step_tokens": [],
        }
        batch = self.svc.prepare_from_dicts("req-dirty", [dirty])
        self.assertEqual(len(batch.signals), 1)
        self.assertEqual(batch.degraded_count, 1)
        sig = batch.signals[0]
        self.assertTrue(sig.degraded)
        self.assertEqual(sig.ing_valid_mask, (0,))
        self.assertEqual(sig.primary_ingredient, "通用食材")
        self.assertTrue(all(x == x and abs(x) < 1e9 for x in sig.feature_vector))

    def test_duplicate_recipe_ids_are_deduplicated_keeping_first(self) -> None:
        first = _make_recipe(
            "rcp-dup",
            [{"name": "春笋", "category": "spring_shoot", "age_hours": 6.0, "shelf_life_hours": 72.0, "grams": 200.0, "weight": 1.0}],
            channel_score=91.0,
        )
        second = _make_recipe(
            "rcp-dup",
            [{"name": "春笋", "category": "spring_shoot", "age_hours": 6.0, "shelf_life_hours": 72.0, "grams": 200.0, "weight": 1.0}],
            channel_score=10.0,
        )
        batch = self.svc.prepare_from_dicts("req-dup", [first, second])
        self.assertEqual(len(batch.signals), 1)
        self.assertEqual(batch.duplicate_ids_dropped, ("rcp-dup",))
        self.assertAlmostEqual(batch.signals[0].channel_raw_score, 91.0)

    def test_ingredient_weights_normalized_and_unknown_category_flagged(self) -> None:
        recipe = _make_recipe(
            "rcp-cat",
            [
                {"name": "鲜笋", "category": "unknown_kind", "age_hours": 5.0, "shelf_life_hours": 48.0, "grams": 150.0, "weight": 3.0},
                {"name": "河虾", "category": "seafood", "age_hours": 3.0, "shelf_life_hours": 24.0, "grams": 150.0, "weight": 1.0},
            ],
        )
        sig = self.svc.prepare_single("req-cat", recipe)
        self.assertEqual(sig.ingredients[0].category, "root_veg")
        self.assertAlmostEqual(sum(i.weight for i in sig.ingredients), 1.0, places=9)
        self.assertIn("ing[0]:unknown_category", sig.sanitized_flags)

    def test_missing_recipe_id_synthesizes_deterministic_identifier(self) -> None:
        raw = _make_recipe("", [])
        batch = self.svc.prepare_from_dicts("req-anon", [raw])
        self.assertEqual(batch.signals[0].recipe_id, "anon-recipe-1")
        self.assertIn("recipe_id:synthesized", batch.signals[0].sanitized_flags)


if __name__ == "__main__":
    unittest.main()
