"""PairSample format and loaders for MT-Bench / custom JSONL files."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterator

LABELS = ("A", "B", "tie")


@dataclass
class PairSample:
    sample_id: str
    conversation_a: list[dict]   # [{"role": "user"|"assistant", "content": str}, ...]
    conversation_b: list[dict]
    human_label: str             # "A", "B" or "tie"
    turn: int = 1                # target assistant turn (1-indexed)
    source: str = "custom"
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.human_label not in LABELS:
            raise ValueError(f"human_label must be one of {LABELS}, got {self.human_label!r}")

    def to_dict(self) -> dict:
        return asdict(self)


_MTBENCH_WINNER = {"model_a": "A", "model_b": "B", "tie": "tie", "tie (bothbad)": "tie"}


def from_mtbench_row(row: dict, index: int) -> PairSample:
    """Convert one row from lmsys/mt_bench_human_judgments into a PairSample."""
    winner = _MTBENCH_WINNER.get(row["winner"])
    if winner is None:
        raise ValueError(f"unknown MT-Bench winner value: {row['winner']!r}")
    return PairSample(
        sample_id=f"mtbench-{row['question_id']}-t{row['turn']}-{index}",
        conversation_a=list(row["conversation_a"]),
        conversation_b=list(row["conversation_b"]),
        human_label=winner,
        turn=int(row["turn"]),
        source="mtbench_human",
        meta={
            "question_id": row["question_id"],
            "model_a": row["model_a"],
            "model_b": row["model_b"],
            "judge": row.get("judge"),
        },
    )


def iter_jsonl(path: str | Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_mtbench_human(path: str | Path, limit: int | None = None) -> list[PairSample]:
    out = []
    for i, row in enumerate(iter_jsonl(path)):
        if limit is not None and i >= limit:
            break
        out.append(from_mtbench_row(row, i))
    return out


def load_jsonl(path: str | Path) -> list[PairSample]:
    return [PairSample(**row) for row in iter_jsonl(path)]


def question_of(sample: PairSample) -> str:
    # multiple model pairs often share one MT-Bench question_id; fall back to first prompt for custom sets
    question = sample.meta.get("question_id")
    return str(question) if question is not None else sample.conversation_a[0]["content"]
