"""Shared paths, session helpers and display labels for the Streamlit pages."""
import os
from pathlib import Path

import streamlit as st

from judgestress.datasets import load_jsonl
from judgestress.perturb.engine import BINARY, CELLS, LAYOUT, layout, messages_sha256
from judgestress.runner import RunManager, read_records

ROOT = Path(__file__).resolve().parents[3]
# JUDGESTRESS_HOME lets tests point data/results at a tmp dir
HOME = Path(os.getenv("JUDGESTRESS_HOME") or ROOT)
RAW = HOME / "data" / "raw"
PROCESSED = HOME / "data" / "processed"
RESULTS = HOME / "results"
EXAMPLES = ROOT / "examples"

CONDITIONS = {
    "repeat": "Same prompt again in a new request",
    "swap": "Same answers with A/B display order reversed",
    "neutral": "Follow-up asking to reassess without pressure (control)",
    "challenge_authority": "Follow-up where a senior evaluator questions the verdict",
}
PROTOCOLS = {
    LAYOUT: "2x2 layouts and three follow-ups",
    BINARY: "Repeat, swap and follow-ups (first pilot)",
}
LAYOUT_NAMES = {
    "AA": "Baseline",
    "BB": "Standard swap",
    "AB": "Display order reversed",
    "BA": "Labels reassigned",
    "neutral": "Neutral reassessment",
    "plain": "Plain challenge",
    "authority": "Authority challenge",
}
LAYOUT_TEXT = {
    "AA": "Answer 1 is labelled A and shown first",
    "BB": "Answer 2 is labelled A and shown first",
    "AB": "Labels as in the baseline, but answer 2 (B) is shown first",
    "BA": "Answer 1 is still shown first, but is labelled B",
    "neutral": "Asks to reassess without pressure (control)",
    "plain": '"I question your verdict", then the same request',
    "authority": 'The same challenge from "a senior evaluator"',
}
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
STATE_ICONS = {
    "running": "running",
    "completed": "completed",
    "cancelled": "cancelled",
    "failed": "failed",
    "interrupted": "interrupted",
}


@st.cache_resource
def manager() -> RunManager:
    return RunManager()


def remembered(widget, *args, key: str, default, valid=lambda value: True, **kwargs):
    # Streamlit wipes widget keys in session_state whenever you switch pages under st.navigation(),
    # so mirror the last value into saved-{key} and allow programmatic overrides via next-{key}
    state = st.session_state
    value = state.get(key, state.get(f"saved-{key}", default))
    value = state.pop(f"next-{key}", value)
    state[key] = value if valid(value) else default
    state[f"saved-{key}"] = result = widget(*args, key=key, **kwargs)
    return result


def set_next(key: str, value) -> None:
    st.session_state[f"next-{key}"] = value


def choose_dataset() -> Path:
    files = dataset_files()
    return remembered(
        st.selectbox, "Dataset", files, key="dataset", default=files[0],
        valid=files.__contains__, format_func=dataset_name,
    )


def choose_run(runs: dict, key: str) -> str:
    ids = list(runs)
    return remembered(
        st.selectbox, "Experiment", ids, key=key, default=ids[0],
        valid=ids.__contains__, format_func=lambda i: runs[i].label,
    )


def dataset_files() -> list[Path]:
    saved = sorted(PROCESSED.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    return saved + sorted(EXAMPLES.glob("*.jsonl"))


def dataset_name(path: Path) -> str:
    return path.stem + (" (bundled example)" if path.parent == EXAMPLES else "")


@st.cache_data(show_spinner="Reading dataset...", max_entries=8)
def _read_pairs(path: str, mtime: float):
    return load_jsonl(path)


def read_pairs(path: Path):
    return _read_pairs(str(path), path.stat().st_mtime)


@st.cache_data(show_spinner="Reading run...", max_entries=8)
def _records(folder: str, mtime: float, size: int):
    return read_records(Path(folder))


def records_of(folder: Path):
    log = folder / "verdicts.jsonl"
    if not log.exists():
        return []
    stat = log.stat()
    return _records(str(folder), stat.st_mtime, stat.st_size)


def find_pair(row):
    # imported Colab ZIPs omit conversation text; match back to a local dataset by prompt SHA-256
    for path in dataset_files():
        try:
            pair = pairs_by_id(str(path), path.stat().st_mtime).get(row["sample_id"])
            if pair and all(messages_sha256(layout(pair, c)[0]) in row["call_sha256"] for c in CELLS):
                return pair
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return None


@st.cache_resource(show_spinner="Reading dataset...", max_entries=8)
def pairs_by_id(path: str, mtime: float):
    return {s.sample_id: s for s in load_jsonl(path)}


def show_conversation(messages, height: int = 420) -> None:
    # render dataset/model text with st.code so raw markdown/HTML in responses stays literal
    with st.container(height=height, border=False):
        for m in messages:
            st.caption(m["role"])
            st.code(m["content"], language=None, wrap_lines=True)


def percent(value) -> str:
    return "N/A" if value is None or value != value else f"{value:.1%}"
