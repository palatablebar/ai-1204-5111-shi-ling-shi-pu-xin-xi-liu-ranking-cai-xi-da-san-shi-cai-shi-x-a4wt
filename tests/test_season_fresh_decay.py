"""Unit tests for M3 season_fresh_decay."""

from __future__ import annotations

import unittest

from cookbook_feed_rank.menu_quota_planner.contracts import SeasonalEdition
from cookbook_feed_rank.recipe_signal_prep.service import RecipeSignalPrepService
from cookbook_feed_rank.season_fresh_decay.service import SeasonFreshDecayService


def _edition(
    solar_term: str = "谷雨",
    version: int = 1,
    in_season: tuple[str, ...] = ("春笋", "河虾", "香椿"),
    off_season_floor: float = 0.42,
    decay_multiplier: float = 1.0,
) -> SeasonalEdition:
    return SeasonalEdition(
        edition_id=f"solar-{solar_term}-v{version}",
        solar_term=solar_term,
        version=version,
        menu_size=8,
        cuisine_min_gap=2,
        off_season_floor=off_season_floor,
        decay_multiplier=decay_multiplier,
        pantry_exposure_limit=2,
        pantry_window_hours=48.0,
        temperature=1.1,
        abstention_min_prob=0.28,
        abstention_min_margin=0.08,
        in_season_ingredients=in_season,
        cuisine_weights={"川菜": 0.5, "粤菜": 0.5},
        channel_fusion_weights={"editorial_solar": 1.0},
        ingredient_half_life_hours={"seafood": 12.0, "spring_shoot": 28.0, "root_veg": 96.0},
    )


class TestSeasonFreshDecay(unittest.TestCase):
    def setUp(self) -> None:
        self.prep = RecipeSignalPrepService()
        self.decay = SeasonFreshDecayService()

    def test_half_life_decay_is_exact_at_one_half_life_and_monotone(self) -> None:
        at_zero = self.decay.decay_factor(0.0, 12.0)
        at_hl = self.decay.decay_factor(12.0, 12.0)
        at_2hl = self.decay.decay_factor(24.0, 12.0)
        self.assertAlmostEqual(at_zero, 1.0, places=9)
        self.assertAlmostEqual(at_hl, 0.5, places=9)
        self.assertAlmostEqual(at_2hl, 0.25, places=9)

    def test_in_season_fresh_recipe_outscores_off_season_recipe(self) -> None:
        ed = _edition()
        fresh_in = self.prep.prepare_single(
            "req-s1",
            {
                "recipe_id": "rcp-in",
                "title": "春笋河虾",
                "cuisine": "淮扬菜",
                "recall_channel": "editorial_solar",
                "channel_raw_score": 80.0,
                "primary_ingredient": "春笋",
                "ingredients": [
                    {"name": "春笋", "category": "spring_shoot", "age_hours": 4.0, "shelf_life_hours": 72.0, "grams": 250.0, "weight": 0.6},
                    {"name": "河虾", "category": "seafood", "age_hours": 3.0, "shelf_life_hours": 24.0, "grams": 180.0, "weight": 0.4},
                ],
            },
        )
        off_out = self.prep.prepare_single(
            "req-s2",
            {
                "recipe_id": "rcp-out",
                "title": "冬瓜老萝卜煲",
                "cuisine": "鲁菜",
                "recall_channel": "editorial_solar",
                "channel_raw_score": 80.0,
                "primary_ingredient": "白萝卜",
                "ingredients": [
                    {"name": "白萝卜", "category": "root_veg", "age_hours": 96.0, "shelf_life_hours": 240.0, "grams": 300.0, "weight": 1.0}
                ],
            },
        )
        a_in = self.decay.evaluate_single(fresh_in, ed)
        a_out = self.decay.evaluate_single(off_out, ed)
        self.assertFalse(a_in.off_season_demoted)
        self.assertTrue(a_out.off_season_demoted)
        self.assertGreater(a_in.seasonal_multiplier, 1.0)
        self.assertGreater(a_in.seasonal_multiplier, a_out.seasonal_multiplier)
        self.assertGreaterEqual(a_out.seasonal_multiplier, ed.off_season_floor)

    def test_expired_ingredient_triggers_severe_demotion_and_flag(self) -> None:
        ed = _edition()
        expired_sig = self.prep.prepare_single(
            "req-exp",
            {
                "recipe_id": "rcp-exp",
                "title": "过期鲜虾",
                "cuisine": "粤菜",
                "recall_channel": "editorial_solar",
                "channel_raw_score": 90.0,
                "primary_ingredient": "河虾",
                "ingredients": [
                    {"name": "河虾", "category": "seafood", "age_hours": 40.0, "shelf_life_hours": 24.0, "grams": 300.0, "weight": 1.0}
                ],
            },
        )
        assessment = self.decay.evaluate_single(expired_sig, ed)
        self.assertTrue(assessment.has_expired_ingredient)
        self.assertEqual(assessment.expired_ingredients, ("河虾",))
        self.assertLessEqual(assessment.seasonal_multiplier, 0.15)

    def test_policy_edition_update_changes_seasonal_classification(self) -> None:
        sig = self.prep.prepare_single(
            "req-ver",
            {
                "recipe_id": "rcp-lotus",
                "title": "清炒莲藕",
                "cuisine": "淮扬菜",
                "recall_channel": "editorial_solar",
                "channel_raw_score": 75.0,
                "primary_ingredient": "莲藕",
                "ingredients": [
                    {"name": "莲藕", "category": "root_veg", "age_hours": 10.0, "shelf_life_hours": 120.0, "grams": 260.0, "weight": 1.0}
                ],
            },
        )
        spring_res = self.decay.evaluate_single(sig, _edition("谷雨", version=1, in_season=("春笋", "香椿")))
        autumn_res = self.decay.evaluate_single(sig, _edition("霜降", version=2, in_season=("莲藕", "板栗")))
        self.assertTrue(spring_res.off_season_demoted)
        self.assertFalse(autumn_res.off_season_demoted)
        self.assertEqual(autumn_res.policy_version, 2)
        self.assertGreater(autumn_res.seasonal_multiplier, spring_res.seasonal_multiplier)

    def test_decay_multiplier_accelerates_freshness_loss(self) -> None:
        sig = self.prep.prepare_single(
            "req-mult",
            {
                "recipe_id": "rcp-shrimp",
                "title": "白灼河虾",
                "cuisine": "粤菜",
                "recall_channel": "editorial_solar",
                "channel_raw_score": 82.0,
                "primary_ingredient": "河虾",
                "ingredients": [
                    {"name": "河虾", "category": "seafood", "age_hours": 12.0, "shelf_life_hours": 24.0, "grams": 280.0, "weight": 1.0}
                ],
            },
        )
        normal = self.decay.evaluate_single(sig, _edition(decay_multiplier=1.0))
        strict = self.decay.evaluate_single(sig, _edition(decay_multiplier=2.0))
        self.assertGreater(normal.raw_freshness_index, strict.raw_freshness_index)

    def test_empty_ingredient_list_uses_primary_ingredient_fallback(self) -> None:
        ed = _edition(in_season=("春笋",))
        batch = self.prep.prepare_from_dicts(
            "req-empty-ing",
            [
                {
                    "recipe_id": "rcp-bare",
                    "title": "简略春笋",
                    "cuisine": "川菜",
                    "recall_channel": "pantry_match",
                    "channel_raw_score": 5.0,
                    "primary_ingredient": "春笋",
                    "ingredients": [],
                }
            ],
        )
        res = self.decay.evaluate_batch(batch, ed)
        self.assertEqual(res.edition_id, ed.edition_id)
        self.assertFalse(res.assessment_by_id["rcp-bare"].off_season_demoted)
        self.assertGreaterEqual(res.assessment_by_id["rcp-bare"].seasonal_multiplier, ed.off_season_floor)


if __name__ == "__main__":
    unittest.main()
