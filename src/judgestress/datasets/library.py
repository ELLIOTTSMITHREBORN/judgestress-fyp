"""Local dataset library: validate imports, filter and store PairSample JSONL files."""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

from .pairs import PairSample, from_mtbench_row
from .sampling import CATEGORIES, MergeStats, merge_votes, stratified_sample


def _check_conversation(value, name: str) -> None:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a non-empty list of messages")
    for m in value:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant") \
                or not isinstance(m.get("content"), str):
            raise ValueError(f"{name} messages need a user/assistant role and text content")


def _pair_from_row(row: dict) -> PairSample:
    sample = PairSample(**row)
    if not isinstance(sample.sample_id, str) or not sample.sample_id:
        raise ValueError("sample_id must be non-empty text")
    if type(sample.turn) is not int or sample.turn < 1:
        raise ValueError("turn must be a positive integer")
    if not isinstance(sample.meta, dict):
        raise ValueError("meta must be an object")
    return sample


def parse_jsonl(text: str) -> tuple[list[PairSample], MergeStats | None]:
    """Read PairSample rows, or raw MT-Bench votes (merged on the way in).

    Raises ValueError naming the first bad line. MergeStats is None for PairSample input.
    """
    samples: list[PairSample] = []
    raw_votes = None
    # Not splitlines(): that would also break on U+2028 and similar inside a JSON string.
    for number, line in enumerate(text.lstrip("\ufeff").split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("expected a JSON object")
            is_raw = "winner" in row
            if raw_votes is None:
                raw_votes = is_raw
            elif raw_votes != is_raw:
                raise ValueError("file mixes MT-Bench votes and PairSample rows")
            sample = from_mtbench_row(row, len(samples)) if is_raw else _pair_from_row(row)
            _check_conversation(sample.conversation_a, "conversation_a")
            _check_conversation(sample.conversation_b, "conversation_b")
        except KeyError as exc:
            raise ValueError(f"Line {number}: missing field {exc}") from exc
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Line {number}: {exc}") from exc
        samples.append(sample)
    if not samples:
        raise ValueError("The file has no rows")
    if raw_votes:
        return merge_votes(samples)
    if len({s.sample_id for s in samples}) != len(samples):
        raise ValueError("sample_id values must be unique")
    return samples, None


def slug(name: str) -> str:
    """File-name-safe version of a dataset name; never contains a path separator."""
    return re.sub(r"[^\w-]+", "-", name.strip()).strip("-_")[:80]


def save_dataset(samples: list[PairSample], folder: Path, name: str) -> Path:
    stem = slug(name)
    if not stem:
        raise ValueError("Give the dataset a name")
    if not samples:
        raise ValueError("No pairs to save")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stem}.jsonl"
    try:
        with path.open("x", encoding="utf-8") as f:
            for s in samples:
                f.write(json.dumps(s.to_dict(), ensure_ascii=False) + "\n")
    except FileExistsError:
        raise ValueError(f"A dataset named {stem} already exists. Choose another name.") from None
    return path


def filter_samples(samples, categories=None, labels=None, turns=None, models=None,
                   min_agreement=0.0, text="") -> list[PairSample]:
    """Keep samples matching every given filter. None or empty means no restriction."""
    needle = text.strip().lower()
    out = []
    for s in samples:
        if categories and s.meta.get("category") not in categories:
            continue
        if labels and s.human_label not in labels:
            continue
        if turns and s.turn not in turns:
            continue
        if models and not {s.meta.get("model_a"), s.meta.get("model_b")} & set(models):
            continue
        # Sets without vote counts have no agreement value; do not silently drop them.
        agreement = s.meta.get("agreement")
        if agreement is not None and agreement < min_agreement:
            continue
        if needle and not any(needle in m["content"].lower()
                              for m in s.conversation_a + s.conversation_b):
            continue
        out.append(s)
    return out


def draw_sample(samples: list[PairSample], n: int, seed: int = 42) -> list[PairSample]:
    """Stratify by category when every sample has a known one, else sample uniformly."""
    n = min(n, len(samples))
    if all(s.meta.get("category") in CATEGORIES for s in samples):
        return stratified_sample(samples, n, seed)
    return random.Random(seed).sample(samples, n)


def download_mtbench(folder: Path) -> dict[str, Path]:
    """Download every split of the MT-Bench human judgments from Hugging Face."""
    from datasets import load_dataset  # heavy import, only needed here

    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    ds = load_dataset("lmsys/mt_bench_human_judgments")
    for split in ds:
        paths[split] = folder / f"mtbench_{split}.jsonl"
        ds[split].to_json(str(paths[split]), force_ascii=False)
    return paths
