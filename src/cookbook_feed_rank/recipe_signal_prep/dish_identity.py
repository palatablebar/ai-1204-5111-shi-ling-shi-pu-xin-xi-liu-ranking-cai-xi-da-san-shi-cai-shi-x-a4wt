"""Conservative same-dish identity resolution across independent recall channels.

Why not title-only or primary-ingredient-only
---------------------------------------------
Upstream recalls are merged side by side, so one household dish can arrive several times
with different ``recipe_id`` values. Two naive identities both fail:

* **Title-only equality** misses the same dish when the upstream title drops a character
  (``油焖春笋`` vs ``油焖笋``) or adds a qualifier (``油焖春笋河虾仁``).
* **Primary-ingredient-only equality** collapses genuinely different preparations that
  happen to share a headline ingredient (``春笋炖鸡`` and ``油焖春笋`` are different dishes).

This resolver therefore requires evidence from **both** facets:

* a character-level title similarity (edit tolerant, so a single missing/extra character
  still matches), and
* an ingredient-set similarity (normalized tokens, so ``鲜百合`` and ``百合`` agree).

Deliberate trade-off
--------------------
The thresholds below bias toward *under-merging* (漏并) instead of *over-merging* (误并):
when the title diverges we refuse to merge even if the primary ingredient is identical;
when the title is a strict superstring we still require the smaller ingredient set to be
largely contained in the larger one.  This keeps two different spring-bamboo dishes apart
while still folding same-dish recall variants together.  Exact normalized titles merge
unconditionally (the identity is literal).  The chosen thresholds are reported alongside
every cluster so operations can audit the trade-off per request.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Iterable, Sequence

from .contracts import (
    DISH_EXACT_TITLE_INGREDIENT_CONFLICT,
    DISH_INGREDIENT_CONTAINMENT_EDIT_MATCH,
    DISH_INGREDIENT_CONTAINMENT_SUPERSTRING_MATCH,
    DISH_INGREDIENT_JACCARD_MATCH,
    DISH_INGREDIENT_ONE_CHAR_CONTAINMENT_MATCH,
    DISH_INGREDIENT_ONLY_JACCARD_MATCH,
    DISH_TITLE_CONTAINMENT_MATCH,
    DISH_TITLE_EDIT_MATCH,
    DISH_TITLE_LENGTH_RATIO_MATCH,
    DISH_TITLE_NEAR_IDENTICAL_EDIT,
)

# Edit-tolerant title match with supporting ingredient evidence.
TITLE_EDIT_MATCH = DISH_TITLE_EDIT_MATCH
TITLE_NEAR_IDENTICAL_EDIT = DISH_TITLE_NEAR_IDENTICAL_EDIT
TITLE_CONTAINMENT_MATCH = DISH_TITLE_CONTAINMENT_MATCH
TITLE_LENGTH_RATIO_MATCH = DISH_TITLE_LENGTH_RATIO_MATCH
# Ingredient-set evidence.
INGREDIENT_JACCARD_MATCH = DISH_INGREDIENT_JACCARD_MATCH
INGREDIENT_CONTAINMENT_EDIT_MATCH = DISH_INGREDIENT_CONTAINMENT_EDIT_MATCH
INGREDIENT_CONTAINMENT_SUPERSTRING_MATCH = DISH_INGREDIENT_CONTAINMENT_SUPERSTRING_MATCH
INGREDIENT_ONE_CHAR_CONTAINMENT_MATCH = DISH_INGREDIENT_ONE_CHAR_CONTAINMENT_MATCH
# Exact titles still split when ingredient sets are almost disjoint (e.g. 春笋炖鸡 vs its
# same-title variant that is mostly not the same dish).
EXACT_TITLE_INGREDIENT_CONFLICT = DISH_EXACT_TITLE_INGREDIENT_CONFLICT
# If a title is unavailable we only merge on near-identical ingredient sets.
INGREDIENT_ONLY_JACCARD_MATCH = DISH_INGREDIENT_ONLY_JACCARD_MATCH

_BRACKET_RE = re.compile(r"[（(【\[][^）)】\]]*[）)】\]]")
_INGREDIENT_QUALIFIERS = ("水发", "内酯", "鲜", "嫩", "老", "土", "干", "腌", "咸")


def _strip_qualifiers(text: str) -> str:
    for prefix in _INGREDIENT_QUALIFIERS:
        if text.startswith(prefix) and len(text) > len(prefix):
            return text[len(prefix) :]
    return text


def normalize_title(title: str) -> str:
    """Normalize a dish title into a comparison key.

    Drops bracketed qualifiers (e.g. ``（家常版）``), full-width/latin punctuation, spaces and
    case so that recall-side decorations do not split a dish identity.
    """
    stripped = _BRACKET_RE.sub("", str(title or ""))
    normalized = unicodedata.normalize("NFKC", stripped)
    kept = [
        ch
        for ch in normalized
        if unicodedata.category(ch)[0] in {"L", "N"}
    ]
    return "".join(kept).casefold()


def strip_digits(text: str) -> str:
    """Return the text without digits, used to detect separately numbered titles."""
    return "".join(ch for ch in text if not ch.isdigit())


def _single_non_digit_insertion_or_deletion(left: str, right: str) -> bool:
    """True when one title differs from the other by exactly one non-digit character.

    A dish re-published with a missing or extra character (``油焖春笋`` vs ``油焖笋``) is
    the same dish; a difference that touches digits is a numbering change and is handled
    separately as *distinct* numbering (never proof of identity on its own).
    """
    if not left or not right:
        return False
    if abs(len(left) - len(right)) != 1:
        return False
    matcher = SequenceMatcher(None, left, right, autojunk=False)
    changed_ops = [op for op in matcher.get_opcodes() if op[0] != "equal"]
    if len(changed_ops) != 1:
        return False
    tag, i1, i2, j1, j2 = changed_ops[0]
    if tag not in {"insert", "delete"}:
        return False
    if max(i2 - i1, j2 - j1) != 1:
        return False
    changed = left[i1:i2] + right[j1:j2]
    return not any(ch.isdigit() for ch in changed)


def normalize_ingredient(name: str) -> str:
    """Normalize an ingredient token, removing common freshness/preparation qualifiers."""
    stripped = _BRACKET_RE.sub("", str(name or ""))
    normalized = unicodedata.normalize("NFKC", stripped)
    kept = [
        ch
        for ch in normalized
        if unicodedata.category(ch)[0] in {"L", "N"}
    ]
    token = "".join(kept).casefold()
    return _strip_qualifiers(token)


def _title_bigrams(title: str) -> tuple[str, ...]:
    if not title:
        return ()
    if len(title) < 2:
        return (title,)
    return tuple(title[idx : idx + 2] for idx in range(len(title) - 1))


def _jaccard(left: Sequence[str] | frozenset[str], right: Sequence[str] | frozenset[str]) -> float:
    a, b = set(left), set(right)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _containment(left: Sequence[str] | frozenset[str], right: Sequence[str] | frozenset[str]) -> float:
    """How much of the smaller set is contained in the larger set."""
    a, b = set(left), set(right)
    if not a or not b:
        return 0.0
    smaller, larger = (a, b) if len(a) <= len(b) else (b, a)
    return len(smaller & larger) / len(smaller)


@dataclass(frozen=True)
class DishSignature:
    """Comparable identity evidence extracted from one prepared recipe signal."""

    normalized_title: str
    title_bigrams: tuple[str, ...]
    ingredient_tokens: tuple[str, ...]
    primary_token: str

    @classmethod
    def from_parts(
        cls,
        title: str,
        ingredient_names: Iterable[str],
        primary_ingredient: str,
    ) -> "DishSignature":
        normalized = normalize_title(title)
        tokens = tuple(sorted({normalize_ingredient(name) for name in ingredient_names if str(name).strip()}))
        return cls(
            normalized_title=normalized,
            title_bigrams=_title_bigrams(normalized),
            ingredient_tokens=tokens,
            primary_token=normalize_ingredient(primary_ingredient),
        )


@dataclass(frozen=True)
class DishMatch:
    """Outcome and evidence of comparing two dish signatures."""

    same_dish: bool
    score: float
    title_similarity: float
    ingredient_similarity: float
    reason: str


def _edit_ratio(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    return SequenceMatcher(None, left, right, autojunk=False).ratio()


def match_dish_signatures(left: DishSignature, right: DishSignature) -> DishMatch:
    """Decide whether two signatures denote the same dish.

    The primary ingredient is never sufficient on its own; a title-level signal must also
    agree.  The only exception is when both titles are absent (dirty upstream records), in
    which case near-identical normalized ingredient sets are required.

    Digit-only title differences (``菜单1 `` vs ``菜单2``) are never identity proof: they name
    different menu/recipe numbers, not a misspelled dish.
    """
    title_a, title_b = left.normalized_title, right.normalized_title
    ing_jaccard = _jaccard(left.ingredient_tokens, right.ingredient_tokens)
    ing_containment = _containment(left.ingredient_tokens, right.ingredient_tokens)

    if title_a and title_b:
        if title_a == title_b:
            if ing_jaccard < EXACT_TITLE_INGREDIENT_CONFLICT and left.ingredient_tokens and right.ingredient_tokens:
                return DishMatch(
                    same_dish=False,
                    score=0.0,
                    title_similarity=1.0,
                    ingredient_similarity=ing_jaccard,
                    reason="exact_title_but_ingredient_conflict",
                )
            return DishMatch(
                same_dish=True,
                score=1.0,
                title_similarity=1.0,
                ingredient_similarity=ing_jaccard,
                reason="normalized_title_exact",
            )

        if strip_digits(title_a) == strip_digits(title_b):
            # Titles that differ only by their menu/recipe number are treated as **distinct**
            # records, not recall copies: a number is an identifier change, not a misspelling,
            # so merging on it would risk 误并 of two separately composed dishes. This is a
            # deliberate under-merge (漏并 tolerated).
            return DishMatch(
                same_dish=False,
                score=0.0,
                title_similarity=_edit_ratio(title_a, title_b),
                ingredient_similarity=ing_jaccard,
                reason="numbered_title_variants_distinct",
            )

        edit_ratio = _edit_ratio(title_a, title_b)
        one_char_title_delta = _single_non_digit_insertion_or_deletion(title_a, title_b)

        if one_char_title_delta and ing_containment >= INGREDIENT_ONE_CHAR_CONTAINMENT_MATCH:
            # A missing/extra single character (``油焖春笋`` vs ``油焖笋``) plus overlapping
            # ingredient sets is accepted as the same dish, otherwise title-only matching would
            # miss these (漏并).
            return DishMatch(
                same_dish=True,
                score=0.50 * edit_ratio + 0.50 * ing_containment,
                title_similarity=edit_ratio,
                ingredient_similarity=ing_jaccard,
                reason="one_char_title_delta_with_ingredient_overlap",
            )

        if edit_ratio < TITLE_EDIT_MATCH:
            return DishMatch(
                same_dish=False,
                score=0.0,
                title_similarity=edit_ratio,
                ingredient_similarity=ing_jaccard,
                reason="title_divergence_guard",
            )

        title_containment = _containment(left.title_bigrams, right.title_bigrams)
        length_ratio = min(len(title_a), len(title_b)) / max(len(title_a), len(title_b))

        if edit_ratio >= TITLE_NEAR_IDENTICAL_EDIT or (
            ing_jaccard >= INGREDIENT_JACCARD_MATCH
            and ing_containment >= INGREDIENT_CONTAINMENT_EDIT_MATCH
        ):
            # Near-identical spelling or near-identical ingredient sets.
            return DishMatch(
                same_dish=True,
                score=0.70 * edit_ratio + 0.30 * max(ing_jaccard, ing_containment),
                title_similarity=edit_ratio,
                ingredient_similarity=ing_jaccard,
                reason="title_edit_with_ingredient_support",
            )

        if (
            title_containment >= TITLE_CONTAINMENT_MATCH
            and length_ratio >= TITLE_LENGTH_RATIO_MATCH
            and ing_containment >= INGREDIENT_CONTAINMENT_SUPERSTRING_MATCH
        ):
            return DishMatch(
                same_dish=True,
                score=0.60 * title_containment + 0.40 * ing_containment,
                title_similarity=edit_ratio,
                ingredient_similarity=ing_jaccard,
                reason="title_superstring_with_ingredient_containment",
            )

        return DishMatch(
            same_dish=False,
            score=0.0,
            title_similarity=edit_ratio,
            ingredient_similarity=ing_jaccard,
            reason="insufficient_combined_evidence",
        )

    # Titles unavailable: be conservative, require near-identical ingredient sets and a
    # compatible primary ingredient if either side declared one.
    primary_ok = (
        not left.primary_token
        or not right.primary_token
        or left.primary_token == right.primary_token
    )
    if left.ingredient_tokens and right.ingredient_tokens and primary_ok and ing_jaccard >= INGREDIENT_ONLY_JACCARD_MATCH:
        return DishMatch(
            same_dish=True,
            score=ing_jaccard,
            title_similarity=0.0,
            ingredient_similarity=ing_jaccard,
            reason="ingredient_identity_missing_title",
        )
    return DishMatch(
        same_dish=False,
        score=0.0,
        title_similarity=0.0,
        ingredient_similarity=ing_jaccard,
        reason="missing_title_insufficient_ingredients",
    )


@dataclass(frozen=True)
class DishClusterAssignment:
    """Deterministic cluster identity plus the full member list for audit reconciliation."""

    dish_key: str
    canonical_title: str
    member_recipe_ids: tuple[str, ...]
    member_titles: tuple[str, ...]
    match_reasons: tuple[str, ...]


def _anchor_sort_key(
    recipe_id: str,
    signature: DishSignature,
) -> tuple[int, int, str, str, str]:
    """Pick information-rich anchors first; content keys only, recipe_id is the final tie-break."""
    return (
        -len(signature.normalized_title),
        -len(signature.ingredient_tokens),
        signature.normalized_title,
        signature.primary_token,
        recipe_id,
    )


def assign_dish_clusters(
    entries: Sequence[tuple[str, str, DishSignature]],
) -> tuple[dict[str, str], tuple[DishClusterAssignment, ...]]:
    """Group recall entries into dish clusters using a deterministic star/anchor pass.

    ``entries`` is a sequence of ``(recipe_id, title, signature)``.  A candidate joins the
    single best-matching existing anchor; it never chains through intermediate members, which
    deliberately prevents transitive over-merging of loosely related titles.
    """
    ordered = sorted(entries, key=lambda item: _anchor_sort_key(item[0], item[2]))
    title_by_rid = {recipe_id: title for recipe_id, title, _signature in entries}

    clusters: list[dict[str, object]] = []
    dish_key_by_recipe: dict[str, str] = {}

    for recipe_id, title, signature in ordered:
        best_cluster: dict[str, object] | None = None
        best_match: DishMatch | None = None
        for cluster in clusters:
            anchor = cluster["anchor"]
            assert isinstance(anchor, DishSignature)
            candidate_match = match_dish_signatures(anchor, signature)
            if candidate_match.same_dish and (
                best_match is None or candidate_match.score > best_match.score
            ):
                best_cluster = cluster
                best_match = candidate_match

        if best_cluster is None:
            key = signature.normalized_title or "|".join(signature.ingredient_tokens) or recipe_id
            cluster = {
                "dish_key": key,
                "anchor": signature,
                "titles": [title],
                "members": [recipe_id],
                "reasons": ["cluster_anchor"],
            }
            clusters.append(cluster)
            dish_key_by_recipe[recipe_id] = key
        else:
            members = best_cluster["members"]
            titles = best_cluster["titles"]
            reasons = best_cluster["reasons"]
            assert isinstance(members, list) and isinstance(titles, list) and isinstance(reasons, list)
            members.append(recipe_id)
            titles.append(title)
            reasons.append(best_match.reason if best_match else "unknown")
            dish_key_by_recipe[recipe_id] = str(best_cluster["dish_key"])

    assignments: list[DishClusterAssignment] = []
    used_keys: set[str] = set()
    for cluster in clusters:
        members = cluster["members"]
        titles = cluster["titles"]
        reasons = cluster["reasons"]
        members_sorted = sorted(members)
        assert isinstance(members_sorted, list) and isinstance(titles, list) and isinstance(reasons, list)

        # Canonical key = shortest normalized member title (the least decorated form), with
        # a deterministic suffix only when two distinct clusters would collide.
        signatures_by_rid = {rid: sig for rid, _title, sig in ordered}
        candidate_keys = sorted(
            {
                signatures_by_rid[rid].normalized_title
                or "|".join(signatures_by_rid[rid].ingredient_tokens)
                or rid
                for rid in members_sorted
            },
            key=lambda key: (len(key), key),
        )
        base_key = candidate_keys[0]
        final_key = base_key
        suffix = 2
        while final_key in used_keys:
            final_key = f"{base_key}#{suffix}"
            suffix += 1
        used_keys.add(final_key)
        for rid in members_sorted:
            dish_key_by_recipe[rid] = final_key

        assignments.append(
            DishClusterAssignment(
                dish_key=final_key,
                canonical_title=(
                    title_by_rid.get(members_sorted[0], titles[0] if titles else "")
                ),
                member_recipe_ids=tuple(members_sorted),
                member_titles=tuple(titles),
                match_reasons=tuple(reasons),
            )
        )

    return dish_key_by_recipe, tuple(assignments)
