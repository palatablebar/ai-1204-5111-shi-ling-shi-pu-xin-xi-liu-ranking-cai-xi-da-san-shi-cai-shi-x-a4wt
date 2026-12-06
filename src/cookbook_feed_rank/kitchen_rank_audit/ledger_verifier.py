"""Cross-module invariant verifier for cuisine gaps, quota conservation, and edition lineage."""

from __future__ import annotations

import hashlib
import math
from datetime import datetime, timezone

from cookbook_feed_rank.cuisine_gap_reranker.contracts import RankedMenuResult

from .contracts import InvariantCheckOutcome, MenuAuditRecord, PipelineAuditInputs


def count_unexplained_gap_violations(menu: RankedMenuResult) -> int:
    """Count sliding-window cuisine min-gap violations not covered by an explicit relaxation event."""
    min_gap = max(0, menu.cuisine_min_gap)
    if min_gap <= 0:
        return 0

    relaxed_ranks = {event.slot_index for event in menu.relaxations}
    violations = 0
    seen_cuisines: list[str] = []
    for item in menu.items:
        recent = seen_cuisines[-min_gap:]
        if item.cuisine in recent:
            if not (item.gap_relaxed and item.rank in relaxed_ranks):
                violations += 1
        seen_cuisines.append(item.cuisine)
    return violations


def count_strict_gap_breaches(menu: RankedMenuResult) -> int:
    """Count all sliding-window cuisine repeats regardless of relaxation status."""
    min_gap = max(0, menu.cuisine_min_gap)
    if min_gap <= 0:
        return 0
    breaches = 0
    seen_cuisines: list[str] = []
    for item in menu.items:
        if item.cuisine in seen_cuisines[-min_gap:]:
            breaches += 1
        seen_cuisines.append(item.cuisine)
    return breaches


def verify_pipeline_invariants(inputs: PipelineAuditInputs) -> MenuAuditRecord:
    """Reconcile edition propagation, cuisine gap, quota conservation, and safety invariants."""
    edition = inputs.edition
    quota = inputs.quota_plan
    seasonal = inputs.seasonal_batch
    fatigue = inputs.fatigue_batch
    menu = inputs.ranked_menu

    checks: list[InvariantCheckOutcome] = []

    # 1. Cross-module edition & version propagation check (M6 -> M3 -> M5 -> M4)
    versions = {
        "planner": (edition.edition_id, edition.version),
        "quota": (quota.edition_id, quota.policy_version),
        "seasonal": (seasonal.edition_id, seasonal.policy_version),
        "fatigue": (fatigue.edition_id, fatigue.policy_version),
        "reranker": (menu.edition_id, menu.policy_version),
    }
    expected_pair = (edition.edition_id, edition.version)
    edition_ok = all(pair == expected_pair for pair in versions.values())
    checks.append(
        InvariantCheckOutcome(
            code="edition_propagation",
            passed=edition_ok,
            detail=(
                "all downstream modules match committed SQLite WAL policy edition"
                if edition_ok
                else f"edition mismatch across modules: {versions}"
            ),
            observed_value={k: f"{v[0]}@v{v[1]}" for k, v in versions.items()},
            expected_value=f"{edition.edition_id}@v{edition.version}",
        )
    )

    # 2. Quota conservation check (M6 Largest Remainder sum == target slots)
    quota_sum = sum(quota.allocations.values())
    quota_drift = abs(quota_sum - quota.total_slots)
    quota_ok = quota_drift == 0 and quota.conservation_delta == 0
    checks.append(
        InvariantCheckOutcome(
            code="quota_conservation",
            passed=quota_ok,
            detail=(
                f"allocated slots sum={quota_sum} equals target_slots={quota.total_slots}"
                if quota_ok
                else f"quota conservation drift={quota_drift}"
            ),
            observed_value=quota_sum,
            expected_value=quota.total_slots,
        )
    )

    # 3. Cuisine sliding-window min-gap check
    unexplained_gap_violations = count_unexplained_gap_violations(menu)
    strict_breaches = count_strict_gap_breaches(menu)
    gap_ok = unexplained_gap_violations == 0
    checks.append(
        InvariantCheckOutcome(
            code="cuisine_min_gap",
            passed=gap_ok,
            detail=(
                f"zero unexplained gap violations (min_gap={menu.cuisine_min_gap}, "
                f"documented_relaxations={len(menu.relaxations)}, strict_breaches={strict_breaches})"
                if gap_ok
                else f"found {unexplained_gap_violations} unexplained cuisine min-gap violations"
            ),
            observed_value=unexplained_gap_violations,
            expected_value=0,
        )
    )

    # 4. Hard-block isolation check (allergen / expired items must never appear in final menu)
    hard_blocked_ids = {
        dec.recipe_id
        for dec in fatigue.decisions
        if dec.hard_blocked or dec.final_action == "SUPPRESS"
    }
    leaked_blocked = [item.recipe_id for item in menu.items if item.recipe_id in hard_blocked_ids]
    safety_ok = len(leaked_blocked) == 0
    checks.append(
        InvariantCheckOutcome(
            code="hard_block_isolation",
            passed=safety_ok,
            detail=(
                "no hard-blocked allergen or expired recipe leaked into final menu"
                if safety_ok
                else f"hard-blocked recipes leaked: {leaked_blocked}"
            ),
            observed_value=len(leaked_blocked),
            expected_value=0,
        )
    )

    # 5. Recipe deduplication check
    seen_ids: set[str] = set()
    dup_leaks = 0
    for item in menu.items:
        if item.recipe_id in seen_ids:
            dup_leaks += 1
        seen_ids.add(item.recipe_id)
    dedup_ok = dup_leaks == 0
    checks.append(
        InvariantCheckOutcome(
            code="recipe_deduplication",
            passed=dedup_ok,
            detail=(
                f"all {len(menu.items)} ranked recipes have unique recipe_id"
                if dedup_ok
                else f"found {dup_leaks} duplicate recipe_id entries"
            ),
            observed_value=dup_leaks,
            expected_value=0,
        )
    )

    # 6. Numeric finiteness check (no NaN/Inf in final scores)
    non_finite = 0
    for item in menu.items:
        vals = (
            item.calibrated_channel_score,
            item.intent_score,
            item.seasonal_multiplier,
            item.fatigue_multiplier,
            item.fused_score,
        )
        if any(not math.isfinite(v) for v in vals):
            non_finite += 1
    numeric_ok = non_finite == 0
    checks.append(
        InvariantCheckOutcome(
            code="numeric_finiteness",
            passed=numeric_ok,
            detail=(
                "all final menu scoring fields are finite real numbers"
                if numeric_ok
                else f"found {non_finite} menu items with non-finite scores"
            ),
            observed_value=non_finite,
            expected_value=0,
        )
    )

    overall_passed = all(c.passed for c in checks)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    fingerprint = hashlib.sha256(
        f"{menu.request_id}|{edition.edition_id}|{edition.version}|{now_iso}|{len(menu.items)}".encode(
            "utf-8"
        )
    ).hexdigest()[:12]
    audit_id = f"aud-{menu.request_id}-{fingerprint}"

    return MenuAuditRecord(
        audit_id=audit_id,
        request_id=menu.request_id,
        household_id=inputs.household_id,
        edition_id=edition.edition_id,
        policy_version=edition.version,
        solar_term=edition.solar_term,
        passed=overall_passed,
        served_count=len(menu.items),
        gap_violations=unexplained_gap_violations,
        documented_relaxations=len(menu.relaxations),
        quota_drift=quota_drift,
        hard_block_leaks=len(leaked_blocked),
        duplicate_recipe_leaks=dup_leaks,
        non_finite_scores=non_finite,
        checks=tuple(checks),
        report_path="",
        recorded_at=now_iso,
    )
