"""Merge repeated MT-Bench annotations and draw a stratified sample across the 8 categories."""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass

from .pairs import PairSample

# MT-Bench question ids 81-160, 10 per category in this fixed order
CATEGORIES = ["writing", "roleplay", "reasoning", "math",
              "coding", "extraction", "stem", "humanities"]


def category_of(question_id: int) -> str:
    idx = (int(question_id) - 81) // 10
    if not 0 <= idx < len(CATEGORIES):
        raise ValueError(f"question_id {question_id} outside MT-Bench range 81-160")
    return CATEGORIES[idx]


@dataclass
class MergeStats:
    raw_votes: int = 0
    groups: int = 0
    multi_annotator_groups: int = 0
    unanimous_multi_groups: int = 0
    dropped_tie: int = 0
    dropped_contested: int = 0
    kept: int = 0

    @property
    def human_unanimity(self) -> float | None:
        if not self.multi_annotator_groups:
            return None
        return self.unanimous_multi_groups / self.multi_annotator_groups


def _winner_model(s: PairSample) -> str:
    if s.human_label == "A":
        return s.meta["model_a"]
    if s.human_label == "B":
        return s.meta["model_b"]
    return "tie"


def merge_votes(samples: list[PairSample]) -> tuple[list[PairSample], MergeStats]:
    """Group repeated votes on the same (question, turn, model pair) and keep strict majorities."""
    stats = MergeStats(raw_votes=len(samples))
    groups: dict[tuple, list[PairSample]] = defaultdict(list)
    for s in samples:
        # annotators sometimes saw the exact same pair with A/B swapped, so key on sorted model names
        first, second = sorted((s.meta["model_a"], s.meta["model_b"]))
        groups[(s.meta["question_id"], s.turn, first, second)].append(s)
    stats.groups = len(groups)

    merged: list[PairSample] = []
    for (qid, turn, first, second), votes in sorted(groups.items()):
        # map A/B back to winning model name before counting so swapped annotations agree
        counts = Counter(_winner_model(v) for v in votes)
        if len(votes) > 1:
            stats.multi_annotator_groups += 1
            if len(counts) == 1:
                stats.unanimous_multi_groups += 1
        (top, top_n) = counts.most_common(1)[0]
        # require strict majority (>50% of all votes), so e.g. a 2-1-1 split gets dropped as contested
        if top_n * 2 <= len(votes):
            stats.dropped_contested += 1
            continue
        if top == "tie":
            stats.dropped_tie += 1
            continue

        # fix canonical orientation: A is always the alphabetically first model name
        ref = votes[0]
        if ref.meta["model_a"] == first:
            conv_first, conv_second = ref.conversation_a, ref.conversation_b
        else:
            conv_first, conv_second = ref.conversation_b, ref.conversation_a
        merged.append(PairSample(
            sample_id=f"mtbench-{qid}-t{turn}-{first}-vs-{second}",
            conversation_a=conv_first,
            conversation_b=conv_second,
            human_label="A" if top == first else "B",
            turn=turn,
            source="mtbench_human_merged",
            meta={
                "question_id": qid,
                "category": category_of(qid),
                "model_a": first,
                "model_b": second,
                "n_votes": len(votes),
                "agreement": round(top_n / len(votes), 3),
                "judges": sorted({v.meta.get("judge") for v in votes if v.meta.get("judge")}),
            },
        ))
    stats.kept = len(merged)
    return merged, stats


def stratified_sample(samples: list[PairSample], n: int, seed: int = 42) -> list[PairSample]:
    rng = random.Random(seed)
    by_cat: dict[str, list[PairSample]] = defaultdict(list)
    for s in samples:
        by_cat[s.meta["category"]].append(s)
    cats = [c for c in CATEGORIES if by_cat[c]]
    if not cats:
        return []

    quota = {c: n // len(cats) for c in cats}
    for c in rng.sample(cats, n % len(cats)):
        quota[c] += 1
    # if a category ran short, pass its leftover slots to the other categories in order
    spare = 0
    for c in cats:
        if quota[c] > len(by_cat[c]):
            spare += quota[c] - len(by_cat[c])
            quota[c] = len(by_cat[c])
    for c in cats:
        take = min(spare, len(by_cat[c]) - quota[c])
        quota[c] += take
        spare -= take

    out: list[PairSample] = []
    for c in cats:
        out.extend(rng.sample(by_cat[c], quota[c]))
    return out
