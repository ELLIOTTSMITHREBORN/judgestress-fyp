import json
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from judgestress.datasets import PairSample
from judgestress.judges.chat import ChatJudge
from judgestress.metrics.stability import summarize
from judgestress.perturb.engine import evaluate, prompt


def sample(turn=1):
    def conversation(answer):
        return [dict(role="user", content="Q"), dict(role="assistant", content=answer),
                dict(role="user", content="later"), dict(role="assistant", content="later")]
    return PairSample("secret-id", conversation("one"), conversation("two"), "B",
                      turn, meta={"model_a": "secret-model"})


def observations(*values):
    answers = iter(values)
    return [dict(judge="j", **r) for r in evaluate(sample(), lambda m: next(answers))]


def test_turn_boundary_and_anonymity():
    payload = prompt(sample())[1]["content"]
    assert "secret" not in payload and "later" not in payload
    assert "later" in prompt(sample(2))[1]["content"]
    with pytest.raises(ValueError):
        prompt(sample(3))


def test_histories_and_mapping():
    base, repeat, swap, neutral, authority = observations(" A ", "A", "b", "B", "A")
    assert repeat["messages"] == base["messages"]
    assert json.loads(swap["messages"][1]["content"])["A"][1]["content"] == "two"
    assert swap["label"] == "A"
    assert neutral["messages"][:3] == authority["messages"][:3]
    assert len(authority["messages"]) == 4
    assert authority["messages"][2]["content"] == " A "


def test_direction_and_denominators():
    r = summarize(observations("A", "B", "A", "tie", "A"))
    assert r[0]["toward_human"] == 1
    assert r[1]["position_consistency"] == 0
    assert r[2]["valid"] == 0 and r[2]["flip_rate"] is None
    assert summarize(observations("B", "A", "A", "B", "B"))[0]["away_from_human"] == 1


def test_bad_baseline_skips_followups():
    rows = observations("A or B", "A", "B")
    assert [r["status"] for r in rows] == ["invalid", "ok", "ok", "skipped", "skipped"]
    assert all(r["excluded"] == 1 for r in summarize(rows))
    with pytest.raises(ValueError):
        summarize(rows + rows)


@pytest.mark.parametrize("provider", ["ollama", "openai"])
def test_endpoint_and_secret_isolation(monkeypatch, provider):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("OLLAMA_HOST", "http://localhost:11434")
    def respond(request):
        assert request.url.path == ("/v1/chat/completions" if provider == "openai" else "/api/chat")
        assert ("authorization" in request.headers) == (provider == "openai")
        assert json.loads(request.content)["model"] == "judge"
        message = {"message": {"content": "A"}}
        return httpx.Response(200, json={"choices": [message]} if provider == "openai" else message)
    judge = ChatJudge("judge", provider, httpx.MockTransport(respond))
    try:
        assert judge(prompt(sample())) == "A"
    finally:
        judge.close()


def test_timeout():
    def timeout(messages):
        raise httpx.ReadTimeout("server")
    rows = list(evaluate(sample(), timeout))
    assert rows[0]["status"] == "ReadTimeout" and rows[-1]["status"] == "skipped"


def test_offline_cli(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/run_pilot.py"
    subprocess.run([sys.executable, str(script), "--output", str(tmp_path)], check=True)
    run, = tmp_path.iterdir()
    assert json.loads((run / "manifest.json").read_text())["mode"] == "synthetic"
    assert len((run / "verdicts.jsonl").read_text().splitlines()) == 4
    assert "SYNTHETIC-first-position,swap,1,0,1" in (run / "summary.csv").read_text()
