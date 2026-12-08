"""Project overview and experiment history."""
import pandas as pd
import streamlit as st

from judgestress.metrics.stability import summarize
from judgestress.runner import list_runs
from judgestress.ui.common import (CONDITIONS, RESULTS, STATE_ICONS, dataset_files, manager,
                                   percent, records_of, set_next)

st.title("JudgeStress")
st.markdown("**How stable is an LLM judge?** JudgeStress asks a model which of two answers is better, "
            "perturbs the interaction, and measures how often the verdict changes and whether it "
            "moves toward or away from the human label.")

runs = list_runs(RESULTS)
cols = st.columns(4)
cols[0].metric("Experiments", len(runs))
cols[1].metric("Completed", sum(r.state == "completed" for r in runs))
cols[2].metric("Live-model runs", sum(r.manifest["mode"] == "live" for r in runs))
cols[3].metric("Datasets", len(dataset_files()))

if manager().active:
    st.info(f"Experiment {manager().active.name} is running.")
    st.page_link("views/experiment_runner.py", label="Watch progress", icon=":material/play_circle:")

st.subheader("Experiment history")
if not runs:
    st.info("No experiments yet. Set one up to get started; the offline demo needs no model.")
else:
    rows = []
    for run in runs:
        m = run.manifest
        row = {"Run": m.get("name") or run.id, "Created (UTC)": m.get("created_at", "")[:16].replace("T", " "),
               "State": STATE_ICONS.get(run.state, run.state),
               "Mode": "Synthetic" if m["mode"] == "synthetic" else "Live",
               "Judges": ", ".join(m["judges"]), "Dataset": m.get("dataset", "—"),
               "Pairs": len(m["samples"])}
        if run.state != "running":
            pooled = {}
            for r in summarize(records_of(run.folder)):
                v, f = pooled.get(r["condition"], (0, 0))
                pooled[r["condition"]] = (v + r["valid"], f + r["flips"])
            for name in CONDITIONS:
                valid, flips = pooled.get(name, (0, 0))
                row[f"{name} flips"] = percent(flips / valid) if valid else "—"
        rows.append(row)
    picked = st.dataframe(pd.DataFrame(rows).fillna("—"), hide_index=True, on_select="rerun",
                          selection_mode="single-row", key="history")
    st.caption("Flip rates pool all judges of a run over valid comparisons. "
               "Synthetic runs use scripted judges and say nothing about a real model.")
    selected = picked.selection.rows
    if st.button("Open selected run in Results Explorer", disabled=not selected):
        set_next("result_run", runs[selected[0]].id)
        st.switch_page("views/results_explorer.py")

left, right = st.columns(2)
with left:
    st.subheader("Workflow")
    st.page_link("views/dataset_manager.py", label="1. Import and filter a dataset")
    st.page_link("views/experiment_setup.py", label="2. Choose judges, perturbations and scale")
    st.page_link("views/experiment_runner.py", label="3. Run and monitor the experiment")
    st.page_link("views/results_explorer.py", label="4. Explore and export the results")
with right:
    st.subheader("Perturbations")
    for name, text in CONDITIONS.items():
        st.markdown(f"**{name}** · {text}")
