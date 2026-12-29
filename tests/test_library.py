import json
from pathlib import Path

import pytest

from judgestress.datasets import load_jsonl
from judgestress.datasets.library import draw_sample, filter_samples, parse_jsonl, save_dataset
from judgestress.runner import unusable_reason

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples" / "demo_pairs.jsonl"


def test_parse_demo_and_roundtrip(tmp_path):
    text = DEMO.read_text(encoding="utf-8")
    samples, stats = parse_jsonl(text)
    assert stats is None and len(samples) == 16
    assert all(unusable_reason(s) is None for s in samples)
    assert load_jsonl(save_dataset(samples, tmp_path, "copy")) == samples


def test_parse_raw_mtbench_votes():
    raw = (ROOT / "tests/fixtures/mtbench_human_sample.jsonl").read_text(encoding="utf-8")
    samples, stats = parse_jsonl(raw)
    assert len(samples) == 1 and stats.dropped_tie == 1


def test_parse_bom_and_unicode_linesep():
    row = json.loads(DEMO.read_text(encoding="utf-8").split("\n")[0])
    row["conversation_a"][1]["content"] = "one\u2028two"
    samples, _ = parse_jsonl("\ufeff" + json.dumps(row, ensure_ascii=False) + "\r\n")
    assert samples[0].conversation_a[1]["content"] == "one\u2028two"


@pytest.mark.parametrize("change, message", [
    ({"human_label": "C"}, "human_label"),
    ({"turn": "1"}, "turn"),
    ({"extra": 1}, "extra"),
    ({"conversation_a": [{"role": "user"}]}, "conversation_a"),
    ({"sample_id": ""}, "sample_id"),
])
def test_malformed_row_reports_line_number(change, message):
    lines = DEMO.read_text(encoding="utf-8").splitlines()
    lines[1] = json.dumps({**json.loads(lines[1]), **change})
    with pytest.raises(ValueError, match=f"Line 2: .*{message}"):
        parse_jsonl("\n".join(lines))


def test_reject_empty_duplicate_or_mixed():
    line = DEMO.read_text(encoding="utf-8").splitlines()[0]
    for text in ("", "not json", line + "\n" + line, line + '\n{"winner": "tie"}'):
        with pytest.raises(ValueError):
            parse_jsonl(text)


def test_save_dataset_slug_and_no_overwrite(tmp_path):
    samples = load_jsonl(DEMO)
    path = save_dataset(samples, tmp_path / "data", "../../escape")
    assert path.parent == tmp_path / "data"
    with pytest.raises(ValueError, match="already exists"):
        save_dataset(samples[:1], tmp_path / "data", "../../escape")
    with pytest.raises(ValueError):
        save_dataset(samples, tmp_path, "../")


def test_filter_and_draw():
    samples = load_jsonl(DEMO)
    assert {s.meta["category"] for s in filter_samples(samples, ["math"], ["A"])} == {"math"}
    assert len(filter_samples(samples, text="PENANG")) == 1
    assert len(filter_samples(samples, min_agreement=0.9)) == 16
    assert len({s.meta["category"] for s in draw_sample(samples, 8)}) == 8
    samples[0].meta.pop("category")
    assert len(draw_sample(samples, 5)) == 5
