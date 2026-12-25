"""Import, preview, filter and save datasets."""
from collections import Counter

import pandas as pd
import streamlit as st

from judgestress.datasets import question_of
from judgestress.datasets.library import (
    download_mtbench,
    draw_sample,
    file_sha256,
    filter_samples,
    parse_jsonl,
    provenance_of,
    save_dataset,
)
from judgestress.runner import unusable_reason
from judgestress.ui.common import (
    PROCESSED,
    RAW,
    choose_dataset,
    read_pairs,
    set_next,
    show_conversation,
)


def import_text(text: str, name: str, source: str) -> None:
    samples, stats = parse_jsonl(text)
    path = save_dataset(samples, PROCESSED, name, dict(source=source, method="complete import"))
    note = f"Saved {len(samples)} pairs as {path.stem}."
    if stats:
        note += (
            f" Merged {stats.raw_votes} votes on {stats.groups} comparisons; dropped "
            f"{stats.dropped_tie} ties and {stats.dropped_contested} contested."
        )
    st.session_state["dataset_note"] = note
    set_next("dataset", path)
    st.rerun()


st.title("Dataset Manager")
if note := st.session_state.pop("dataset_note", None):
    st.success(note)

with st.expander("Import data", expanded=not list(PROCESSED.glob("*.jsonl"))):
    upload, download = st.tabs(["Upload JSONL", "MT-Bench human judgments"])
    with upload:
        st.caption(
            "Accepts PairSample rows (sample_id, conversation_a, conversation_b, human_label, "
            "turn) or raw MT-Bench votes (merged by strict majority)."
        )
        file = st.file_uploader("JSONL file", type=["jsonl"])
        if file:
            name = st.text_input("Dataset name", value=file.name.rsplit(".", 1)[0], key=f"name-{file.file_id}")
            if st.button("Import", type="primary"):
                try:
                    import_text(file.getvalue().decode("utf-8"), name, file.name)
                except UnicodeDecodeError:
                    st.error("The file is not UTF-8 text.")
                except ValueError as exc:
                    st.error(f"Nothing was imported. {exc}")
    with download:
        raw = RAW / "mtbench_human.jsonl"
        st.caption(
            "Downloads lmsys/mt_bench_human_judgments from Hugging Face, then merges the votes."
            if not raw.exists()
            else "The raw votes are already downloaded; this merges them."
        )
        name = st.text_input("Dataset name", value="mtbench_merged", key="mtbench_name")
        if st.button("Merge votes" if raw.exists() else "Download and merge"):
            try:
                if not raw.exists():
                    with st.spinner("Downloading from Hugging Face..."):
                        download_mtbench(RAW)
                import_text(raw.read_text(encoding="utf-8"), name, "lmsys/mt_bench_human_judgments")
            except Exception as exc:
                st.error(f"Import failed. {type(exc).__name__}: {exc}")

path = choose_dataset()
try:
    samples = read_pairs(path)
except (OSError, ValueError, TypeError) as exc:
    st.error(f"Cannot read this dataset. {exc}")
    st.stop()
if any(s.source == "demo_handwritten" for s in samples):
    st.warning("Hand-written demo pairs for testing the UI (not real MT-Bench data).")

st.subheader("Filter")
# include filename in widget keys so filters reset when switching datasets
key = path.name
cols = st.columns(4)
categories = cols[0].multiselect(
    "Category", sorted({s.meta["category"] for s in samples if s.meta.get("category")}), key=f"cat-{key}"
)
labels = cols[1].multiselect("Human label", sorted({s.human_label for s in samples}), key=f"label-{key}")
turns = cols[2].multiselect("Turn", sorted({s.turn for s in samples}), key=f"turn-{key}")
models = cols[3].multiselect(
    "Compared model",
    sorted({s.meta[k] for s in samples for k in ("model_a", "model_b") if s.meta.get(k)}),
    key=f"model-{key}",
)
cols = st.columns(2)
text = cols[0].text_input("Text contains", key=f"text-{key}")
agreement = 0.0
if any(s.meta.get("agreement") is not None for s in samples):
    agreement = cols[1].slider("Minimum annotator agreement", 0.0, 1.0, 0.0, 0.05, key=f"agree-{key}")
found = filter_samples(samples, categories, labels, turns, models, agreement, text)

cols = st.columns(5)
cols[0].metric("Matching pairs", f"{len(found)} / {len(samples)}")
cols[1].metric("Usable in an experiment", sum(unusable_reason(s) is None for s in found))
counts = Counter(s.human_label for s in found)
cols[2].metric("Label A / B / tie", f"{counts['A']} / {counts['B']} / {counts['tie']}")
cols[3].metric(
    "Distinct questions",
    len({question_of(s) for s in found}),
    help="Comparisons on the same question are not independent; bootstrap CIs resample questions.",
)
cols[4].metric("Categories", len({s.meta.get("category") for s in found} - {None}))
if not found:
    st.info("No pair matches these filters.")
    st.stop()

with st.expander("Pairs and human labels per category"):
    table = pd.crosstab(
        pd.Series([s.meta.get("category") or "uncategorised" for s in found], name="Category"),
        pd.Series([s.human_label for s in found], name="Label"),
    )
    table["Total"] = table.sum(axis=1)
    questions = pd.DataFrame([(s.meta.get("category") or "uncategorised", question_of(s)) for s in found])
    table["Distinct questions"] = questions.groupby(0)[1].nunique()
    st.dataframe(table)
with st.expander("Provenance of this dataset"):
    origin = provenance_of(path)
    st.text(f"File SHA-256: {file_sha256(path)}")
    if origin:
        st.json(origin)
    else:
        st.caption("No record of how this file was made.")

st.subheader("Preview")
table = pd.DataFrame([
    {
        "Sample": s.sample_id,
        "Category": s.meta.get("category") or "-",
        "Turn": s.turn,
        "Human": s.human_label,
        "Model A": s.meta.get("model_a") or "-",
        "Model B": s.meta.get("model_b") or "-",
        "Agreement": s.meta.get("agreement"),
        "First question": " ".join(s.conversation_a[0]["content"].split())[:160],
    }
    for s in found
])
if table["Agreement"].isna().all():
    table = table.drop(columns="Agreement")
picked = st.dataframe(
    table, hide_index=True, height=300, on_select="rerun",
    selection_mode="single-row", key=f"table-{key}",
)
row = picked.selection.rows[0] if picked.selection.rows else 0
sample = found[row if row < len(found) else 0]
st.caption(f"Showing {sample.sample_id} | human preference: {sample.human_label} | select a row to change it")
for col, side, messages in zip(st.columns(2), "AB", (sample.conversation_a, sample.conversation_b)):
    with col, st.container(border=True):
        st.markdown(f"**Answer {side}**" + (" (human preferred)" if sample.human_label == side else ""))
        show_conversation(messages)

st.subheader("Save as a new dataset")
cols = st.columns([1, 1, 2], vertical_alignment="bottom")
size = cols[0].number_input(
    "Pairs", 1, len(found), len(found), key=f"size-{key}-{len(found)}",
    help="Fewer than all draws a random sample, stratified across categories when known.",
)
seed = cols[1].number_input("Seed", 0, value=42, help="Used when a random sample is drawn")
name = cols[2].text_input("Name", placeholder="for example pilot-50")
balanced = st.checkbox(
    "Balance human labels: half prefer A, half prefer B, ties left out",
    help="A judge that always answers A then agrees with humans 50% of the time.",
)
if st.button("Save filtered dataset"):
    try:
        everything = size == len(found) and not balanced
        chosen = found if everything else draw_sample(found, int(size), int(seed), balanced)
        saved = save_dataset(
            chosen, PROCESSED, name,
            dict(
                source=path.stem,
                source_sha256=file_sha256(path),
                seed=None if everything else int(seed),
                method="all matching pairs" if everything else "random by category" + (", labels balanced" if balanced else ""),
                filters=dict(
                    category=categories, label=labels, turn=turns, model=models, text=text,
                    min_agreement=agreement,
                ),
            ),
        )
    except ValueError as exc:
        st.error(str(exc))
    else:
        st.session_state["dataset_note"] = f"Saved {len(chosen)} pairs as {saved.stem}."
        set_next("dataset", saved)
        st.rerun()
