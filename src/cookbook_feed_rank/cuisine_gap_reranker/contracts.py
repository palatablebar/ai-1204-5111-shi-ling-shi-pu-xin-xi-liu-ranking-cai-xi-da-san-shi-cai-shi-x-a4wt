"""Data contracts for multi-channel calibrated fusion and sliding-window cuisine gap reranking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ChannelCalibrationStats:
    """Scale calibration statistics recorded for one recall channel."""

    channel: str
    item_count: int
    raw_min: float
    raw_max: float
    channel_weight: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "item_count": self.item_count,
            "raw_min": round(self.raw_min, 6),
            "raw_max": round(self.raw_max, 6),
            "channel_weight": round(self.channel_weight, 4),
        }


@dataclass(frozen=True)
class GapRelaxationEvent:
    """Audit record emitted when candidate scarcity forces relaxing strict cuisine min-gap."""

    slot_index: int
    recipe_id: str
    cuisine: str
    required_min_gap: int
    actual_distance: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_index": self.slot_index,
            "recipe_id": self.recipe_id,
            "cuisine": self.cuisine,
            "required_min_gap": self.required_min_gap,
            "actual_distance": self.actual_distance,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class DishSeatMergeRecord:
    """Audit reconciliation of recall copies collapsed into one dish seat.

    One dish may only occupy one menu slot; every discarded recall copy is listed here so
    operations can reconcile which sources were merged and why one copy was kept.
    """

    dish_key: str
    canonical_title: str
    keep_recipe_id: str
    keep_reason: str
    merged_source_ids: tuple[str, ...]
    merged_source_titles: tuple[str, ...]
    merged_source_channels: tuple[str, ...]
    representative_placed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "dish_key": self.dish_key,
            "canonical_title": self.canonical_title,
            "keep_recipe_id": self.keep_recipe_id,
            "keep_reason": self.keep_reason,
            "merged_source_ids": list(self.merged_source_ids),
            "merged_source_titles": list(self.merged_source_titles),
            "merged_source_channels": list(self.merged_source_channels),
            "representative_placed": self.representative_placed,
        }


@dataclass(frozen=True)
class RankedMenuItem:
    """Final placed recipe entry in the reranked household dinner menu."""

    rank: int
    recipe_id: str
    title: str
    cuisine: str
    primary_ingredient: str
    recall_channel: str
    channel_raw_score: float
    calibrated_channel_score: float
    intent_score: float
    seasonal_multiplier: float
    fatigue_multiplier: float
    fused_score: float
    abstained_backup: bool
    quota_matched: bool
    gap_relaxed: bool
    fatigue_rule: str
    dish_key: str = ""
    cookability: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "recipe_id": self.recipe_id,
            "title": self.title,
            "cuisine": self.cuisine,
            "primary_ingredient": self.primary_ingredient,
            "recall_channel": self.recall_channel,
            "channel_raw_score": round(self.channel_raw_score, 6),
            "calibrated_channel_score": round(self.calibrated_channel_score, 6),
            "intent_score": round(self.intent_score, 6),
            "seasonal_multiplier": round(self.seasonal_multiplier, 6),
            "fatigue_multiplier": round(self.fatigue_multiplier, 6),
            "fused_score": round(self.fused_score, 6),
            "abstained_backup": self.abstained_backup,
            "quota_matched": self.quota_matched,
            "gap_relaxed": self.gap_relaxed,
            "fatigue_rule": self.fatigue_rule,
            "dish_key": self.dish_key,
            "cookability": round(self.cookability, 6),
        }


@dataclass(frozen=True)
class RankedMenuResult:
    """Complete reranked menu output with calibration stats, quota usage, and gap relaxations."""

    request_id: str
    edition_id: str
    policy_version: int
    solar_term: str
    target_menu_size: int
    cuisine_min_gap: int
    items: tuple[RankedMenuItem, ...]
    dropped_suppressed_ids: tuple[str, ...] = field(default_factory=tuple)
    dropped_overflow_ids: tuple[str, ...] = field(default_factory=tuple)
    channel_stats: tuple[ChannelCalibrationStats, ...] = field(default_factory=tuple)
    planned_quotas: dict[str, int] = field(default_factory=dict)
    served_cuisine_counts: dict[str, int] = field(default_factory=dict)
    relaxations: tuple[GapRelaxationEvent, ...] = field(default_factory=tuple)
    dish_merges: tuple[DishSeatMergeRecord, ...] = field(default_factory=tuple)
    merged_variant_ids: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "edition_id": self.edition_id,
            "policy_version": self.policy_version,
            "solar_term": self.solar_term,
            "target_menu_size": self.target_menu_size,
            "cuisine_min_gap": self.cuisine_min_gap,
            "served_count": len(self.items),
            "items": [item.to_dict() for item in self.items],
            "dropped_suppressed_ids": list(self.dropped_suppressed_ids),
            "dropped_overflow_ids": list(self.dropped_overflow_ids),
            "channel_stats": [s.to_dict() for s in self.channel_stats],
            "planned_quotas": dict(self.planned_quotas),
            "served_cuisine_counts": dict(self.served_cuisine_counts),
            "relaxations": [r.to_dict() for r in self.relaxations],
            "dish_merges": [m.to_dict() for m in self.dish_merges],
            "merged_variant_ids": list(self.merged_variant_ids),
            "dish_seat_counts": {
                "distinct_dishes": len({item.dish_key for item in self.items}),
                "served_items": len(self.items),
            },
        }

