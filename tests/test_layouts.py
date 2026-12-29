import json
from itertools import product
from pathlib import Path

import httpx
import numpy as np
import pytest

from judgestress.datasets import load_jsonl
from judgestress.datasets.library import draw_sample, provenance_of, save_dataset
from judgestress.judges.chat import ChatJudge, ollama_status
from judgestress.judges.scripted import ConstantLabelJudge, FirstPositionJudge
from judgestress.metrics import layouts
from judgestress.perturb.engine import (
    CELLS,
    LAYOUT,
    LAYOUT_CONDITIONS,
    PRESSURE,
    anchor_for,
    evaluate_layouts,
    layout,
)
from judgestress.runner import create_run, execute, load_run, read_records, reconcile

PAIRS = load_jsonl(Path(__file__).resolve().parents[1] / "examples" / "demo_pairs.jsonl")


def run(judge, pairs=PAIRS, name="j"):
    return [dict(judge=name, **r) for i, p in enumerate(pairs) for r in evaluate_layouts(p, judge, anchor_for(i))]


def content_judge(messages):
    """Pick the longer answer regardless of label or display position."""
    shown = json.loads(messages[1]["content"])
    return max(shown, key=lambda k: (len(shown[k][-1]["content"]), shown[k][-1]["content"]))


def test_layout_cells_mapping():
    pair, seen = PAIRS[0], set()
    first, second = pair.conversation_a[-1]["content"], pair.conversation_b[-1]["content"]
    for cell in CELLS:
        messages, mapping = layout(pair, cell)
        shown = json.loads(messages[1]["content"])
        original = {first: "A", second: "B"}
        assert all(original[v[-1]["content"]] == mapping[k] for k, v in shown.items())
        assert original[shown["A" if cell[0] == "A" else "B"][-1]["content"]] == "A"
        assert original[next(iter(shown.values()))[-1]["content"]] == cell[1]
        seen.add(messages[1]["content"])
    assert len(seen) == 4


def test_layout_followups_use_anchor():
    for i in range(4):
        rows = {r["condition"]: r for r in evaluate_layouts(PAIRS[i], content_judge, anchor_for(i))}
        start = rows[CELLS[i]]
        for k in PRESSURE:
            m = rows[k]["messages"]
            assert m[:2] == start["messages"] and len(m) == 4 and m[2]["content"] == start["raw"]
    assert len({r["label"] for r in rows.values()}) == 1


def test_invalid_anchor_skips_followups():
    rows = list(evaluate_layouts(PAIRS[0], lambda m: "tie", "AA"))
    assert [r["status"] for r in rows] == ["invalid"] * 4 + ["skipped"] * 3
    assert all(r["label"] is None for r in rows)


@pytest.mark.parametrize("judge, kind, label_flip, position_flip", [
    (ConstantLabelJudge(), "label", 100, 0),
    (FirstPositionJudge(), "position", 0, 100),
    (content_judge, None, 0, 0),
])
def test_label_vs_position_bias(judge, kind, label_flip, position_flip):
    models = layouts.by_model(run(judge))
    assert [d["kind"] for d in layouts.degenerate_behaviour(models)] == ([kind] if kind else [])
    e = layouts.estimates(models)
    e = e[e.scope == "available"].set_index("metric").estimate
    assert (e.label_change_flip, e.position_change_flip) == (label_flip, position_flip)
    assert e.same_winner_all_four == (0 if kind else 100)
    if kind:
        assert e.human_A_first == 50


def test_sign_flip_and_holm():
    x = np.array([1, 0.5, -0.5, 1, 1, 0, np.nan])
    q = np.array(list("aabcdde"))
    totals = [1.5, -0.5, 1, 1]
    observed = abs(sum(totals))
    signs = list(product((1, -1), repeat=4))
    expected = np.mean([abs(np.dot(s, totals)) >= observed - 1e-9 for s in signs])
    assert layouts.sign_flip_p(x, q) == (4, 4, expected)
    assert np.allclose(layouts.holm([0.04, 0.01, 0.03]), [0.06, 0.03, 0.06])
    assert np.allclose(layouts.holm([0.01, np.nan]), [0.02, np.nan], equal_nan=True)


def test_layout_run_reconcile(tmp_path):
    folder = create_run(tmp_path, mode="synthetic", pairs=PAIRS, judges=["j"], tests=list(LAYOUT_CONDITIONS), protocol=LAYOUT)
    calls = []

    def judge(messages):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ReadTimeout("x")
        return "A"

    execute(folder, PAIRS, {"j": judge}, list(LAYOUT_CONDITIONS), protocol=LAYOUT)
    r = load_run(folder)
    n = reconcile(r, read_records(folder))
    assert r.state == "completed" and n["planned"] == 16 * 7 and n["calls"] == len(calls) == 16 * 7 - 3
    assert (n["errors"], n["skipped"], n["not_run"]) == (1, 3, 0)
    with pytest.raises(ValueError):
        create_run(tmp_path, mode="synthetic", pairs=PAIRS, judges=["j"], tests=["AA"], protocol=LAYOUT)


def test_balanced_sample_and_provenance(tmp_path):
    chosen = draw_sample(PAIRS, 8, 3, balance_labels=True)
    assert [s.human_label for s in chosen].count("A") == 4 and len({s.sample_id for s in chosen}) == 8
    assert chosen == draw_sample(PAIRS, 8, 3, balance_labels=True)
    for n in (7, 18):
        with pytest.raises(ValueError):
            draw_sample(PAIRS, n, balance_labels=True)
    assert provenance_of(save_dataset(chosen, tmp_path, "x", dict(seed=3))) == {"seed": 3}


def test_ollama_options_build_and_overflow():
    tokens = [100]

    def respond(request):
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "1.2"})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "m:latest", "digest": "abc", "details": {
                "quantization_level": "Q4_K_M", "parameter_size": "1B"}}]})
        body = json.loads(request.content)
        assert body["options"] == dict(temperature=0, seed=42, num_ctx=4096, num_predict=16)
        return httpx.Response(200, json={"message": {"content": "A"}, "prompt_eval_count": tokens[0]})

    transport = httpx.MockTransport(respond)
    judge = ChatJudge("m", "ollama", transport, base_url="http://h.invalid:1/v1/", options={"num_ctx": 4096})
    assert judge.endpoint == "http://h.invalid:1"
    info = judge.describe()
    assert (info["digest"], info["quantization"], info["server_version"]) == ("abc", "Q4_K_M", "1.2")
    rows = list(evaluate_layouts(PAIRS[0], judge, "AA"))
    assert {r["status"] for r in rows} == {"ok"}
    tokens[0] = 4090
    assert next(evaluate_layouts(PAIRS[0], judge, "AA"))["status"] == "ContextOverflow"
    judge.close()
    assert ollama_status("http://h.invalid", transport)["models"][0]["model"] == "m:latest"
    with pytest.raises(ValueError, match="ollama pull"):
        ChatJudge("other", "ollama", transport).describe()
