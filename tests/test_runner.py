import threading
import time
from pathlib import Path

import httpx
import pytest

from judgestress.datasets import load_jsonl
from judgestress.judges.chat import ChatJudge
from judgestress.judges.scripted import FirstPositionJudge, UnstableJudge
from judgestress.metrics.stability import changed_verdicts
from judgestress.runner import RunManager, create_run, execute, list_runs, load_run, read_records

PAIRS = load_jsonl(Path(__file__).resolve().parents[1] / "examples" / "demo_pairs.jsonl")
TESTS = ["repeat", "swap"]


def make(tmp_path, judges, pairs=PAIRS):
    return create_run(tmp_path, mode="synthetic", pairs=pairs, judges=list(judges), tests=TESTS)


def test_completed_run_and_changed_verdicts(tmp_path):
    judges = {"first": FirstPositionJudge()}
    folder = make(tmp_path, judges)
    execute(folder, PAIRS, judges, TESTS)
    run = load_run(folder)
    records = read_records(folder)
    assert run.state == "completed" and len(records) == run.total == 48
    changes = changed_verdicts(records)
    assert len(changes) == 16 and {c["condition"] for c in changes} == {"swap"}
    assert sum(c["direction"] == "toward human" for c in changes) == sum(p.human_label == "B" for p in PAIRS)


def test_unstable_judge_seeded(tmp_path):
    rows = []
    for _ in range(2):
        judges = {"u": UnstableJudge(seed=1)}
        folder = make(tmp_path, judges)
        execute(folder, PAIRS, judges, TESTS)
        rows.append([(r["label"], r["status"]) for r in read_records(folder)])
    assert rows[0] == rows[1]
    assert {s for _, s in rows[0]} > {"ok"}


def test_cancel_preserves_partial_records(tmp_path):
    cancel = threading.Event()
    calls = []

    def judge(messages):
        calls.append(1)
        if len(calls) == 5:
            cancel.set()
        return "A"

    folder = make(tmp_path, {"j": judge})
    execute(folder, PAIRS, {"j": judge}, TESTS, cancel)
    assert load_run(folder).state == "cancelled"
    assert len(read_records(folder)) == len(calls) == 5
    assert (folder / "summary.csv").exists()


def test_runtime_error_marks_failed(tmp_path):
    def judge(messages):
        raise RuntimeError("boom")

    folder = make(tmp_path, {"j": judge})
    with pytest.raises(RuntimeError):
        execute(folder, PAIRS, {"j": judge}, TESTS)
    run = load_run(folder)
    assert run.state == "failed" and "boom" in run.status["error"]


def test_invalid_plan_writes_nothing(tmp_path):
    tie = load_jsonl(Path(__file__).resolve().parents[1] / "examples" / "demo_pairs.jsonl")[:1]
    tie[0].human_label = "tie"
    for pairs in ([], PAIRS + PAIRS[:1], tie):
        with pytest.raises(ValueError):
            make(tmp_path, ["j"], pairs)
    assert not list(tmp_path.iterdir())


def test_load_legacy_and_corrupt_runs(tmp_path):
    old = make(tmp_path, ["j"])
    (old / "status.json").unlink()
    assert load_run(old).state == "interrupted"
    (old / "summary.csv").write_text("judge\n")
    assert load_run(old).state == "completed"
    (old / "verdicts.jsonl").write_text('{"a": 1}\n{"b": ')
    assert read_records(old) == [{"a": 1}]
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "manifest.json").write_text("{")
    assert [r.id for r in list_runs(tmp_path)] == [old.name]


def test_run_manager_single_active_and_stop(tmp_path):
    manager = RunManager()
    start = dict(mode="synthetic")
    folder = manager.start(tmp_path, PAIRS, {"j": FirstPositionJudge(0.05)}, TESTS, **start)
    with pytest.raises(RuntimeError):
        manager.start(tmp_path, PAIRS, {"j": FirstPositionJudge()}, TESTS, **start)
    manager.stop()
    deadline = time.time() + 5
    while manager.active and time.time() < deadline:
        time.sleep(0.02)
    assert manager.active is None and load_run(folder).state == "cancelled"
    assert manager.start(tmp_path, PAIRS, {"j": FirstPositionJudge()}, TESTS, **start) != folder


def test_api_key_not_leaked_to_custom_url(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    seen = []

    def respond(request):
        seen.append(request.headers.get("authorization"))
        return httpx.Response(200, json={"choices": [{"message": {"content": "A"}}]})

    for options in (
        {},
        {"base_url": "https://other.invalid/v1"},
        {"base_url": "https://other.invalid/v1", "api_key": "typed"},
    ):
        judge = ChatJudge("m", "openai", httpx.MockTransport(respond), **options)
        judge([])
        judge.close()
    assert seen == ["Bearer env-key", None, "Bearer typed"]
    for bad in ("localhost:8000/v1", "https://user:pw@host.invalid/v1", "https://h.invalid/v1?key=x"):
        with pytest.raises(ValueError):
            ChatJudge("m", "openai", base_url=bad)
