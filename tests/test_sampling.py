import pytest

from judgestress.datasets import PairSample, category_of, merge_votes, stratified_sample


def vote(qid, a, b, label, judge, turn=1):
    conv = lambda m: [{"role": "user", "content": f"q{qid}"}, {"role": "assistant", "content": m}]
    return PairSample(f"{qid}-{judge}", conv(a), conv(b), label, turn,
                      meta={"question_id": qid, "model_a": a, "model_b": b, "judge": judge})


def test_category_of():
    assert category_of(81) == "writing"
    assert category_of(160) == "humanities"
    with pytest.raises(ValueError):
        category_of(161)


def test_merge_handles_swapped_order_and_majority():
    votes = [
        vote(81, "gpt-4", "alpaca", "A", "j1"),   # gpt-4 wins
        vote(81, "alpaca", "gpt-4", "B", "j2"),   # same pair swapped, gpt-4 wins
        vote(81, "alpaca", "gpt-4", "A", "j3"),   # alpaca wins (minority)
    ]
    merged, st = merge_votes(votes)
    assert len(merged) == 1
    s = merged[0]
    assert (s.meta["model_a"], s.meta["model_b"]) == ("alpaca", "gpt-4")
    assert s.human_label == "B"
    assert s.conversation_b[1]["content"] == "gpt-4"
    assert s.meta["n_votes"] == 3 and s.meta["agreement"] == pytest.approx(0.667)
    assert st.multi_annotator_groups == 1 and st.unanimous_multi_groups == 0


def test_merge_drops_ties_and_contested():
    votes = [
        vote(91, "x", "y", "tie", "j1"),
        vote(92, "x", "y", "A", "j1"), vote(92, "x", "y", "B", "j2"),
    ]
    merged, st = merge_votes(votes)
    assert merged == []
    assert st.dropped_tie == 1 and st.dropped_contested == 1


def test_stratified_sample_spreads_and_is_reproducible():
    votes = [vote(qid, f"m{i}", "z", "A", "j", 1) for qid in range(81, 161) for i in range(3)]
    merged, _ = merge_votes(votes)
    a = stratified_sample(merged, 50, seed=1)
    b = stratified_sample(merged, 50, seed=1)
    assert [s.sample_id for s in a] == [s.sample_id for s in b]
    assert len(a) == 50
    counts = {}
    for s in a:
        counts[s.meta["category"]] = counts.get(s.meta["category"], 0) + 1
    assert set(counts.values()) <= {6, 7}


def test_stratified_sample_moves_spare_slots():
    votes = [vote(81, "a", "z", "A", "j")] + [vote(qid, f"m{i}", "z", "A", "j") for qid in range(91, 101) for i in range(5)]
    merged, _ = merge_votes(votes)
    out = stratified_sample(merged, 10, seed=0)
    assert len(out) == 10


def test_plurality_without_strict_majority_is_contested():
    votes = [vote(81, "a", "b", label, str(i))
             for i, label in enumerate(("A", "A", "B", "tie"))]
    merged, stats = merge_votes(votes)
    assert not merged and stats.dropped_contested == 1
