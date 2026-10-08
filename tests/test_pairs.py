from pathlib import Path

import pytest

from judgestress.datasets import PairSample, load_mtbench_human

FIX = Path(__file__).parent / "fixtures" / "mtbench_human_sample.jsonl"


def test_load_mtbench_human_maps_labels_and_turns():
    samples = load_mtbench_human(FIX)
    assert [s.human_label for s in samples] == ["B", "tie"]
    assert [s.turn for s in samples] == [1, 2]
    assert samples[0].meta["model_b"] == "gpt-3.5-turbo"


def test_limit():
    assert len(load_mtbench_human(FIX, limit=1)) == 1


def test_bad_label_rejected():
    with pytest.raises(ValueError):
        PairSample("x", [], [], human_label="C")
