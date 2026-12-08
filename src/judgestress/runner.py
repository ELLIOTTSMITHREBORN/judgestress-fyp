"""Run one experiment and record it on disk. Shared by the CLI and the dashboard.

A run folder holds manifest.json (what was asked), verdicts.jsonl (one line per
request, appended as it happens), status.json (state) and summary.csv (metrics).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from judgestress.datasets import PairSample
from judgestress.metrics.stability import summarize
from judgestress.perturb.engine import TESTS, evaluate, prompt

# A request may take 90 s. A running log silent for longer than this has lost its process.
STALE_SECONDS = 240


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def unusable_reason(sample: PairSample) -> str | None:
    """Why the binary protocol cannot run this pair, or None if it can."""
    if sample.human_label not in ("A", "B"):
        return "tie label"
    try:
        prompt(sample)
    except (ValueError, KeyError, TypeError):
        return "turn does not match the conversation"
    return None


def check_tests(tests) -> None:
    if not tests or len(set(tests)) != len(tests) or not set(tests).issubset(TESTS):
        raise ValueError("Invalid tests")


def _write_status(folder: Path, **status) -> None:
    tmp = folder / "status.tmp"
    tmp.write_text(json.dumps(status, indent=2), encoding="utf-8")
    for attempt in range(20):
        try:
            os.replace(tmp, folder / "status.json")
            return
        except PermissionError:  # Windows, while a reader has the file open
            if attempt == 19:
                raise
            time.sleep(0.05)


def write_summary(folder: Path, records: list[dict]) -> list[dict]:
    summary = summarize(records)
    base = ["judge", "condition", "valid", "excluded", "flips", "toward_human",
            "away_from_human", "flip_rate"]
    fields = list(dict.fromkeys(base + [k for r in summary for k in r]))
    with (folder / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)
    return summary


def create_run(results: Path, *, mode: str, pairs: list[PairSample], judges: list[str],
               tests: list[str], **details) -> Path:
    """Validate the plan and write its manifest. Details must not contain secrets."""
    check_tests(tests)
    if mode not in ("live", "synthetic"):
        raise ValueError("Invalid mode")
    if not judges or len(set(judges)) != len(judges):
        raise ValueError("Judges must be unique, and at least one is required")
    if not pairs or len({p.sample_id for p in pairs}) != len(pairs):
        raise ValueError("Require nonempty unique sample IDs")
    for p in pairs:
        if reason := unusable_reason(p):
            raise ValueError(f"{p.sample_id}: {reason}")
    folder = results / (("live-" if mode == "live" else "demo-") + uuid4().hex[:12])
    folder.mkdir(parents=True)
    manifest = dict(
        mode=mode, judges=judges, tests=list(tests), temperature=0, protocol="binary-v1",
        created_at=now(), total_requests=len(judges) * len(pairs) * (1 + len(tests)), **details,
        samples={p.sample_id: hashlib.sha256(json.dumps(
            p.to_dict(), sort_keys=True).encode()).hexdigest() for p in pairs})
    (folder / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_status(folder, state="running", started_at=now())
    return folder


def execute(folder: Path, pairs, judges: dict, tests, cancel: threading.Event | None = None):
    """Run every judge on every pair. Request failures are recorded; other errors propagate."""
    started, records, state, error = now(), [], "failed", None
    try:
        with (folder / "verdicts.jsonl").open("w", encoding="utf-8") as log:
            for row in _observations(pairs, judges, tests, cancel):
                log.write(json.dumps(row, ensure_ascii=False) + "\n")
                log.flush()
                records.append(row)
        summary = write_summary(folder, records)
        total = len(judges) * len(pairs) * (1 + len(tests))
        state = "completed" if len(records) == total else "cancelled"
        return summary
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, KeyboardInterrupt):
            state = "cancelled"
        write_summary(folder, records)
        raise
    finally:
        _write_status(folder, state=state, started_at=started, finished_at=now(), error=error)


def _observations(pairs, judges, tests, cancel):
    for name, judge in judges.items():
        for pair in pairs:
            verdicts = evaluate(pair, judge, tests)
            while not (cancel and cancel.is_set()):
                verdict = next(verdicts, None)
                if verdict is None:
                    break
                yield dict(judge=name, **verdict)
            else:
                return


# --- reading runs back -------------------------------------------------------

@dataclass
class Run:
    folder: Path
    manifest: dict
    state: str       # running, completed, cancelled, failed or interrupted
    status: dict = field(default_factory=dict)

    @property
    def id(self) -> str:
        return self.folder.name

    @property
    def total(self) -> int:
        m = self.manifest
        return m.get("total_requests") or len(m["judges"]) * len(m["samples"]) * (1 + len(m["tests"]))

    @property
    def label(self) -> str:
        m = self.manifest
        created = m.get("created_at", "")[:16].replace("T", " ")
        return "  ·  ".join(x for x in (m.get("name"), created and created + " UTC", self.id) if x)


def load_run(folder: Path) -> Run:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    try:
        status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
    except FileNotFoundError:  # runs made before status.json existed
        done = (folder / "summary.csv").exists()
        status = {"state": "completed" if done else "interrupted"}
    state = status["state"]
    if state == "running":
        log = folder / "verdicts.jsonl"
        latest = (log if log.exists() else folder / "manifest.json").stat().st_mtime
        if time.time() - latest > STALE_SECONDS:
            state = "interrupted"
    return Run(folder, manifest, state, status)


def list_runs(results: Path) -> list[Run]:
    """All readable runs, newest first. A damaged folder must not hide the others."""
    runs = []
    for path in results.glob("*/manifest.json"):
        try:
            run = load_run(path.parent)
            run.total, run.label  # touch the required fields
        except (OSError, ValueError, KeyError, TypeError):
            continue
        runs.append((path.stat().st_mtime, run))
    return [run for _, run in sorted(runs, key=lambda x: x[0], reverse=True)]


def read_records(folder: Path) -> list[dict]:
    path = folder / "verdicts.jsonl"
    if not path.exists():
        return []
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.endswith("\n"):
                break  # still being written, or cut off by a crash
            records.append(json.loads(line))
    return records


# --- background execution for the dashboard ----------------------------------

class RunManager:
    """Runs one experiment at a time in a thread, independent of any browser tab."""

    def __init__(self):
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._cancel = threading.Event()
        self._folder: Path | None = None

    @property
    def active(self) -> Path | None:
        return self._folder if self._thread and self._thread.is_alive() else None

    @property
    def stopping(self) -> bool:
        return self.active is not None and self._cancel.is_set()

    def start(self, results: Path, pairs, judges: dict, tests, **details) -> Path:
        with self._lock:
            if self.active:
                raise RuntimeError("Another experiment is still running")
            folder = create_run(results, pairs=pairs, judges=list(judges), tests=tests, **details)
            cancel = threading.Event()

            def work():
                try:
                    execute(folder, pairs, judges, tests, cancel)
                except Exception:
                    pass  # recorded in status.json, which the dashboard shows
                finally:
                    for judge in judges.values():
                        judge.close()

            thread = threading.Thread(target=work, daemon=True, name=folder.name)
            self._cancel, self._folder, self._thread = cancel, folder, thread
            thread.start()
            return folder

    def stop(self) -> None:
        """Stop after the request in flight; finished requests are kept."""
        self._cancel.set()
