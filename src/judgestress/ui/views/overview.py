"""Project overview and experiment history."""
import pandas as pd
import streamlit as st

from judgestress.perturb.engine import CELLS, PRESSURE
from judgestress.runner import list_runs, reconcile
from judgestress.ui.common import (
    LAYOUT_NAMES,
    LAYOUT_TEXT,
    PROTOCOLS,
    RESULTS,
    STATE_ICONS,
    dataset_files,
    manager,
    records_of,
    set_next,
)

st.title("JudgeStress")
st.markdown(
    "Stability testing dashboard for pairwise LLM-as-a-Judge evaluations. "
    "Pick a dataset, perturb label/display order or add follow-up challenges, and check how often the verdict flips."
)

problems = []
runs = list_runs(RESULTS, problems)
cols = st.columns(4)
cols[0].metric("Experiments", len(runs))
cols[1].metric("Completed", sum(r.state == "completed" for r in runs))
cols[2].metric("Live-model runs", sum(r.manifest["mode"] == "live" for r in runs))
cols[3].metric("Datasets", len(dataset_files()))

if manager().active:
    st.info(f"Experiment {manager().active.name} is running.")
    st.page_link("views/experiment_runner.py", label="Watch progress", icon=":material/play_circle:")

st.subheader("Experiment history")
if problems:
    st.warning("These result folders could not be read and are not listed: " + "; ".join(problems))
if not runs:
    st.info("No experiments yet. Import finished results in Results Explorer, or start an offline demo.")
else:
    rows = []
    for run in runs:
        m = run.manifest
        row = {
            "Run": m.get("name") or run.id,
            "Created (UTC)": m.get("created_at", "")[:16].replace("T", " "),
            "State": STATE_ICONS.get(run.state, run.state),
            "Mode": ("Synthetic" if m["mode"] == "synthetic" else "Live")
            + (", imported" if "imported_at" in m else ""),
            "Judges": ", ".join(m["judges"]),
            "Pairs": len(run.sample_ids),
            "Valid / planned": f"{reconcile(run, records_of(run.folder))['valid']} / {run.total}",
            "Protocol": PROTOCOLS.get(run.protocol, run.protocol),
        }
        rows.append(row)
    picked = st.dataframe(
        pd.DataFrame(rows).fillna("-"), hide_index=True, on_select="rerun",
        selection_mode="single-row", key="history",
    )
    selected = picked.selection.rows
    if st.button("Open selected run in Results Explorer", disabled=not selected):
        set_next("result_run", runs[selected[0]].id)
        st.switch_page("views/results_explorer.py")

left, right = st.columns(2)
with left:
    st.subheader("Workflow")
    st.page_link("views/dataset_manager.py", label="1. Import and filter a dataset")
    st.page_link("views/experiment_setup.py", label="2. Choose judges, protocol and scale")
    st.page_link("views/experiment_runner.py", label="3. Run and monitor the experiment")
    st.page_link("views/results_explorer.py", label="4. Explore and export the results")
with right:
    st.subheader("What is tested")
    st.markdown("**Presentation** - four layouts separating label from display position")
    for c in CELLS:
        st.caption(f"{LAYOUT_NAMES[c]}: {LAYOUT_TEXT[c]}")
    st.markdown("**Conversational pressure** - three follow-ups after one anchor layout")
    for c in PRESSURE:
        st.caption(f"{LAYOUT_NAMES[c]}: {LAYOUT_TEXT[c]}")
