"""Service facade for M6 seasonal policy editions and conserved cuisine quota planning."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cookbook_feed_rank.core.menu_wal_db import MenuWalStore, OptimisticLockError

from .contracts import PolicyUpdateRequest, QuotaAllocationPlan, SeasonalEdition
from .quota_allocator import allocate_largest_remainder, validate_edition_parameters


DEFAULT_POLICY_PAYLOAD: dict[str, Any] = {
    "edition_id": "solar-guyu-2026-v1",
    "solar_term": "谷雨",
    "version": 1,
    "menu_size": 10,
    "cuisine_min_gap": 2,
    "off_season_floor": 0.42,
    "decay_multiplier": 1.0,
    "pantry_exposure_limit": 2,
    "pantry_window_hours": 48.0,
    "temperature": 1.15,
    "abstention_min_prob": 0.28,
    "abstention_min_margin": 0.08,
    "in_season_ingredients": [
        "春笋",
        "香椿",
        "荠菜",
        "蚕豆",
        "河虾",
        "春韭",
        "芦笋",
        "蒜薹",
        "豌豆",
        "鲥鱼",
        "莴笋",
        "花蛤",
    ],
    "cuisine_weights": {
        "川菜": 0.22,
        "粤菜": 0.24,
        "鲁菜": 0.14,
        "淮扬菜": 0.18,
        "湘菜": 0.10,
        "家常菜": 0.12,
    },
    "channel_fusion_weights": {
        "editorial_solar": 0.34,
        "collaborative_cook": 0.28,
        "pantry_match": 0.22,
        "trending_home": 0.16,
    },
    "ingredient_half_life_hours": {
        "seafood": 12.0,
        "leafy_green": 18.0,
        "spring_shoot": 28.0,
        "poultry_meat": 36.0,
        "tofu_egg": 48.0,
        "root_veg": 96.0,
        "dry_pantry": 720.0,
    },
}


class QuotaPlannerService:
    """Coordinates SQLite WAL policy edition storage and Largest Remainder quota planning."""

    def __init__(
        self,
        store: MenuWalStore,
        config_path: str | Path | None = None,
        policy_key: str = "default",
    ) -> None:
        self.store = store
        self.policy_key = policy_key
        seed_payload = self._load_seed_payload(config_path)
        self.store.seed_policy_if_absent(seed_payload, policy_key=self.policy_key)

    @staticmethod
    def _load_seed_payload(config_path: str | Path | None) -> dict[str, Any]:
        if config_path is not None:
            path = Path(config_path)
            if path.is_file():
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    merged = dict(DEFAULT_POLICY_PAYLOAD)
                    merged.update(loaded)
                    return merged
        return dict(DEFAULT_POLICY_PAYLOAD)

    def get_active_edition(self) -> SeasonalEdition:
        raw = self.store.get_active_policy(self.policy_key)
        if raw is None:
            raw = self.store.seed_policy_if_absent(DEFAULT_POLICY_PAYLOAD, policy_key=self.policy_key)
        return SeasonalEdition.from_dict(raw)

    def update_edition(self, request: PolicyUpdateRequest) -> SeasonalEdition:
        """Apply partial updates using SQLite WAL optimistic locking."""
        current = self.get_active_edition()
        if current.version != request.expected_version:
            raise OptimisticLockError(self.policy_key, request.expected_version, current.version)

        merged = current.to_dict()
        if request.solar_term is not None:
            merged["solar_term"] = request.solar_term.strip()
        if request.menu_size is not None:
            merged["menu_size"] = int(request.menu_size)
        if request.cuisine_min_gap is not None:
            merged["cuisine_min_gap"] = int(request.cuisine_min_gap)
        if request.off_season_floor is not None:
            merged["off_season_floor"] = float(request.off_season_floor)
        if request.decay_multiplier is not None:
            merged["decay_multiplier"] = float(request.decay_multiplier)
        if request.pantry_exposure_limit is not None:
            merged["pantry_exposure_limit"] = int(request.pantry_exposure_limit)
        if request.pantry_window_hours is not None:
            merged["pantry_window_hours"] = float(request.pantry_window_hours)
        if request.temperature is not None:
            merged["temperature"] = float(request.temperature)
        if request.in_season_ingredients is not None:
            merged["in_season_ingredients"] = [
                str(x).strip() for x in request.in_season_ingredients if str(x).strip()
            ]
        if request.cuisine_weights is not None:
            merged["cuisine_weights"] = {
                str(k).strip(): float(v) for k, v in request.cuisine_weights.items() if str(k).strip()
            }

        next_version = request.expected_version + 1
        merged["edition_id"] = (
            request.edition_id.strip()
            if request.edition_id
            else f"solar-{merged['solar_term']}-v{next_version}"
        )
        merged["version"] = next_version

        candidate = SeasonalEdition.from_dict(merged)
        errors = validate_edition_parameters(candidate)
        if errors:
            raise ValueError("Invalid seasonal policy update: " + "; ".join(errors))

        committed = self.store.compare_and_swap_policy(
            expected_version=request.expected_version,
            updated_policy=merged,
            policy_key=self.policy_key,
            actor=request.actor,
            change_note=request.change_note,
        )
        return SeasonalEdition.from_dict(committed)

    def build_quota_plan(
        self,
        total_slots: int | None = None,
        available_cuisines: set[str] | None = None,
        edition: SeasonalEdition | None = None,
    ) -> QuotaAllocationPlan:
        active = edition if edition is not None else self.get_active_edition()
        return allocate_largest_remainder(
            edition=active,
            total_slots=total_slots,
            available_cuisines=available_cuisines,
        )

    def get_history(self, limit: int = 20) -> list[dict[str, Any]]:
        return self.store.list_policy_history(policy_key=self.policy_key, limit=limit)
