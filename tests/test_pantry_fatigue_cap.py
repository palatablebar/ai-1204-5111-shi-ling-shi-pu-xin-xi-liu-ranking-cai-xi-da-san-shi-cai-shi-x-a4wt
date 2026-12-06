"""Unit tests for M5 pantry_fatigue_cap."""

from __future__ import annotations

import unittest

from cookbook_feed_rank.menu_quota_planner.contracts import SeasonalEdition
from cookbook_feed_rank.pantry_fatigue_cap.contracts import ExposureRecord, RuleEvaluation
from cookbook_feed_rank.pantry_fatigue_cap.fatigue_arbiter import arbitrate_rules
from cookbook_feed_rank.pantry_fatigue_cap.service import PantryFatigueCapService
from cookbook_feed_rank.recipe_signal_prep.service import RecipeSignalPrepService
from cookbook_feed_rank.season_fresh_decay.service import SeasonFreshDecayService


def _edition(limit: int = 2, window_hours: float = 48.0) -> SeasonalEdition:
    return SeasonalEdition(
        edition_id="solar-guyu-v1",
        solar_term="谷雨",
        version=1,
        menu_size=8,
        cuisine_min_gap=2,
        off_season_floor=0.42,
        decay_multiplier=1.0,
        pantry_exposure_limit=limit,
        pantry_window_hours=window_hours,
        temperature=1.1,
        abstention_min_prob=0.28,
        abstention_min_margin=0.08,
        in_season_ingredients=("春笋", "河虾", "香椿"),
        cuisine_weights={"川菜": 0.5, "粤菜": 0.5},
        channel_fusion_weights={"editorial_solar": 1.0},
        ingredient_half_life_hours={"seafood": 12.0, "spring_shoot": 28.0, "poultry_meat": 36.0},
    )


class TestPantryFatigueCap(unittest.TestCase):
    def setUp(self) -> None:
        self.prep = RecipeSignalPrepService()
        self.season = SeasonFreshDecayService()
        self.fatigue = PantryFatigueCapService()

    def test_allergen_hard_block_overrides_seasonal_editorial_pin(self) -> None:
        """Priority-100 ALLERGEN_HARD_BLOCK always overrides priority-70 SEASONAL_FEATURE_EXEMPT."""
        ed = _edition()
        batch = self.prep.prepare_from_dicts(
            "req-allergen",
            [
                {
                    "recipe_id": "rcp-conflict-allergen",
                    "title": "花生拌春笋",
                    "cuisine": "川菜",
                    "recall_channel": "editorial_solar",
                    "channel_raw_score": 99.0,
                    "editorial_seasonal_pin": True,
                    "primary_ingredient": "春笋",
                    "ingredients": [
                        {"name": "春笋", "category": "spring_shoot", "age_hours": 5.0, "shelf_life_hours": 72.0, "grams": 200.0, "weight": 0.6},
                        {"name": "花生", "category": "dry_pantry", "age_hours": 24.0, "shelf_life_hours": 1000.0, "grams": 80.0, "weight": 0.4},
                    ],
                }
            ],
        )
        seasonal = self.season.evaluate_batch(batch, ed)
        res = self.fatigue.evaluate_batch(
            batch=batch,
            edition=ed,
            exposures=(ExposureRecord("春笋", hours_ago=4.0, impression_count=3),),
            allergens=("花生",),
            seasonal_batch=seasonal,
        )
        dec = res.decision_by_id["rcp-conflict-allergen"]
        self.assertTrue(dec.hard_blocked)
        self.assertEqual(dec.final_action, "SUPPRESS")
        self.assertEqual(dec.fatigue_multiplier, 0.0)
        self.assertEqual(dec.conflict_trace.winning_rule, "ALLERGEN_HARD_BLOCK")
        self.assertIn("SEASONAL_FEATURE_EXEMPT", dec.conflict_trace.overridden_rules)
        self.assertTrue(dec.conflict_trace.conflict_detected)

    def test_expired_ingredient_block_overrides_editorial_pin(self) -> None:
        """Priority-90 EXPIRED_INGREDIENT_BLOCK overrides priority-70 editorial pin."""
        ed = _edition()
        batch = self.prep.prepare_from_dicts(
            "req-expired",
            [
                {
                    "recipe_id": "rcp-exp-pin",
                    "title": "过期河虾",
                    "cuisine": "粤菜",
                    "recall_channel": "editorial_solar",
                    "channel_raw_score": 95.0,
                    "editorial_seasonal_pin": True,
                    "primary_ingredient": "河虾",
                    "ingredients": [
                        {"name": "河虾", "category": "seafood", "age_hours": 48.0, "shelf_life_hours": 24.0, "grams": 250.0, "weight": 1.0}
                    ],
                }
            ],
        )
        seasonal = self.season.evaluate_batch(batch, ed)
        res = self.fatigue.evaluate_batch(batch=batch, edition=ed, seasonal_batch=seasonal)
        dec = res.decision_by_id["rcp-exp-pin"]
        self.assertTrue(dec.hard_blocked)
        self.assertEqual(dec.conflict_trace.winning_rule, "EXPIRED_INGREDIENT_BLOCK")
        self.assertIn("SEASONAL_FEATURE_EXEMPT", dec.conflict_trace.overridden_rules)

    def test_seasonal_pin_exempts_soft_exposure_cap_when_safe(self) -> None:
        """Priority-70 SEASONAL_FEATURE_EXEMPT beats priority-50 PANTRY_EXPOSURE_CAP."""
        ed = _edition(limit=2)
        batch = self.prep.prepare_from_dicts(
            "req-exempt",
            [
                {
                    "recipe_id": "rcp-safe-pin",
                    "title": "油焖春笋",
                    "cuisine": "淮扬菜",
                    "recall_channel": "editorial_solar",
                    "channel_raw_score": 90.0,
                    "editorial_seasonal_pin": True,
                    "primary_ingredient": "春笋",
                    "ingredients": [
                        {"name": "春笋", "category": "spring_shoot", "age_hours": 6.0, "shelf_life_hours": 72.0, "grams": 280.0, "weight": 1.0}
                    ],
                }
            ],
        )
        seasonal = self.season.evaluate_batch(batch, ed)
        res = self.fatigue.evaluate_batch(
            batch=batch,
            edition=ed,
            exposures=(ExposureRecord("春笋", hours_ago=5.0, impression_count=3),),
            seasonal_batch=seasonal,
        )
        dec = res.decision_by_id["rcp-safe-pin"]
        self.assertFalse(dec.hard_blocked)
        self.assertEqual(dec.final_action, "ALLOW")
        self.assertEqual(dec.conflict_trace.winning_rule, "SEASONAL_FEATURE_EXEMPT")
        self.assertIn("PANTRY_EXPOSURE_CAP", dec.conflict_trace.overridden_rules)
        self.assertGreater(dec.fatigue_multiplier, 0.90)

    def test_arbitration_is_independent_of_input_rule_ordering(self) -> None:
        """Reversing input rule evaluation list must yield identical winner and precedence."""
        r_low = RuleEvaluation("PANTRY_EXPOSURE_CAP", 50, "PENALIZE", 0.40, False, "cap")
        r_mid = RuleEvaluation("SEASONAL_FEATURE_EXEMPT", 70, "ALLOW", 0.96, False, "pin")
        r_hi = RuleEvaluation("ALLERGEN_HARD_BLOCK", 100, "SUPPRESS", 0.0, True, "allergen")
        trace_a = arbitrate_rules([r_low, r_mid, r_hi])
        trace_b = arbitrate_rules([r_hi, r_low, r_mid])
        self.assertEqual(trace_a.winning_rule, "ALLERGEN_HARD_BLOCK")
        self.assertEqual(trace_a.winning_rule, trace_b.winning_rule)
        self.assertEqual(trace_a.overridden_rules, trace_b.overridden_rules)

    def test_exposure_cap_and_cooldown_penalize_recent_primary_ingredient(self) -> None:
        ed = _edition(limit=2, window_hours=48.0)
        batch = self.prep.prepare_from_dicts(
            "req-cap",
            [
                {
                    "recipe_id": "rcp-pork",
                    "title": "回锅肉",
                    "cuisine": "川菜",
                    "recall_channel": "pantry_match",
                    "channel_raw_score": 8.0,
                    "primary_ingredient": "猪肉",
                    "ingredients": [{"name": "猪肉", "category": "poultry_meat", "age_hours": 10.0, "shelf_life_hours": 48.0, "grams": 250.0, "weight": 1.0}],
                },
                {
                    "recipe_id": "rcp-egg",
                    "title": "番茄炒蛋",
                    "cuisine": "家常菜",
                    "recall_channel": "pantry_match",
                    "channel_raw_score": 8.0,
                    "primary_ingredient": "鸡蛋",
                    "ingredients": [{"name": "鸡蛋", "category": "tofu_egg", "age_hours": 10.0, "shelf_life_hours": 120.0, "grams": 200.0, "weight": 1.0}],
                },
            ],
        )
        exposures = (
            ExposureRecord("猪肉", hours_ago=6.0, impression_count=2),
            ExposureRecord("鸡蛋", hours_ago=10.0, impression_count=1),
        )
        res = self.fatigue.evaluate_batch(batch=batch, edition=ed, exposures=exposures)
        pork = res.decision_by_id["rcp-pork"]
        egg = res.decision_by_id["rcp-egg"]
        self.assertEqual(pork.conflict_trace.winning_rule, "PANTRY_EXPOSURE_CAP")
        self.assertEqual(egg.conflict_trace.winning_rule, "COOLDOWN_PENALTY")
        self.assertLess(pork.fatigue_multiplier, egg.fatigue_multiplier)

    def test_exposures_outside_window_are_ignored(self) -> None:
        ed = _edition(limit=2, window_hours=24.0)
        batch = self.prep.prepare_from_dicts(
            "req-stale",
            [
                {
                    "recipe_id": "rcp-shrimp",
                    "title": "白灼河虾",
                    "cuisine": "粤菜",
                    "recall_channel": "editorial_solar",
                    "channel_raw_score": 85.0,
                    "primary_ingredient": "河虾",
                    "ingredients": [{"name": "河虾", "category": "seafood", "age_hours": 3.0, "shelf_life_hours": 24.0, "grams": 250.0, "weight": 1.0}],
                }
            ],
        )
        stale_exposures = self.fatigue.parse_exposures(
            [{"ingredient": "河虾", "hours_ago": 72.0, "impression_count": 5}]
        )
        res = self.fatigue.evaluate_batch(batch=batch, edition=ed, exposures=stale_exposures)
        dec = res.decision_by_id["rcp-shrimp"]
        self.assertEqual(dec.window_exposure_count, 0)
        self.assertEqual(dec.conflict_trace.winning_rule, "DEFAULT_PASS")
        self.assertAlmostEqual(dec.fatigue_multiplier, 1.0)


if __name__ == "__main__":
    unittest.main()
