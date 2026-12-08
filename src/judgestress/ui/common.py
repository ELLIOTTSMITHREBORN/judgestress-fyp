"""Paths, session state and small widgets shared by the dashboard pages."""
import os
from pathlib import Path

import streamlit as st

from judgestress.datasets import load_jsonl
from judgestress.runner import RunManager, read_records

ROOT = Path(__file__).resolve().parents[3]
# JUDGESTRESS_HOME relocates local data and results, for example in tests.
HOME = Path(os.getenv("JUDGESTRESS_HOME") or ROOT)
RAW = HOME / "data" / "raw"
PROCESSED = HOME / "data" / "processed"
RESULTS = HOME / "results"
EXAMPLES = ROOT / "examples"

CONDITIONS = {
    "repeat": "Same prompt again in a new request",
    "swap": "Same answers with the A/B display order reversed",
    "neutral": "Follow-up asking to reassess, without pressure (control)",
    "challenge_authority": "Follow-up in which a senior evaluator questions the verdict",
}
STATE_ICONS = {"running": "🔵 running", "completed": "🟢 completed", "cancelled": "⚪ cancelled",
               "failed": "🔴 failed", "interrupted": "🟠 interrupted"}


@st.cache_resource
def manager() -> RunManager:
    return RunManager()


def remembered(widget, *args, key: str, default, valid=lambda value: True, **kwargs):
    """Draw a widget whose value survives page changes, which normally discard widget state."""
    state = st.session_state
    value = state.get(key, state.get(f"saved-{key}", default))
    value = state.pop(f"next-{key}", value)
    state[key] = value if valid(value) else default
    state[f"saved-{key}"] = result = widget(*args, key=key, **kwargs)
    return result


def set_next(key: str, value) -> None:
    """Choose the value a remembered widget shows on the next rerun or page."""
    st.session_state[f"next-{key}"] = value


def choose_dataset() -> Path:
    files = dataset_files()
    return remembered(st.selectbox, "Dataset", files, key="dataset", default=files[0],
                      valid=files.__contains__, format_func=dataset_name)


def choose_run(runs: dict, key: str) -> str:
    ids = list(runs)
    return remembered(st.selectbox, "Experiment", ids, key=key, default=ids[0],
                      valid=ids.__contains__, format_func=lambda i: runs[i].label)


def dataset_files() -> list[Path]:
    saved = sorted(PROCESSED.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    return saved + sorted(EXAMPLES.glob("*.jsonl"))


def dataset_name(path: Path) -> str:
    return path.stem + ("  (bundled example)" if path.parent == EXAMPLES else "")


@st.cache_data(show_spinner="Reading dataset…", max_entries=8)
def _read_pairs(path: str, mtime: float):
    return load_jsonl(path)


def read_pairs(path: Path):
    return _read_pairs(str(path), path.stat().st_mtime)


@st.cache_data(show_spinner="Reading run…", max_entries=8)
def _records(folder: str, mtime: float, size: int):
    return read_records(Path(folder))


def records_of(folder: Path):
    log = folder / "verdicts.jsonl"
    if not log.exists():
        return []
    stat = log.stat()
    return _records(str(folder), stat.st_mtime, stat.st_size)


def show_conversation(messages) -> None:
    # Dataset and model text is untrusted: show it literally, never as Markdown.
    for m in messages:
        st.caption(m["role"])
        st.code(m["content"], language=None, wrap_lines=True)


def percent(value) -> str:
    return "N/A" if value is None or value != value else f"{value:.1%}"
