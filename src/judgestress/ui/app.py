"""Local, read-only viewer for completed FYP1 runs."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="JudgeStress", layout="wide")
st.title("JudgeStress")
st.caption("FYP1   /   Pairwise judge stability")
folder = Path(__file__).resolve().parents[3] / "results"
runs = sorted(folder.glob("*/summary.csv"), key=lambda f: f.stat().st_mtime, reverse=True)
if not runs:
    st.info("Run python scripts/run_pilot.py to create an offline demo.")
    st.stop()
chosen = st.sidebar.selectbox("Run", runs, format_func=lambda f: f.parent.name)
manifest = json.loads((chosen.parent / "manifest.json").read_text(encoding="utf-8"))
if manifest["mode"] == "synthetic":
    st.warning("Synthetic fixture · the scripted judge always selects the first answer.")
judge = st.sidebar.selectbox("Judge", manifest["judges"])
summary = pd.read_csv(chosen)
rows = summary[summary.judge == judge]
condition = st.sidebar.radio("Condition", rows.condition.tolist())
r = rows[rows.condition == condition].iloc[0]
cols = st.columns(4)
cols[0].metric("Flip rate", f"{r.flip_rate:.1%}" if r.valid else "N/A")
cols[1].metric("Changed / valid", f"{r.flips} / {r.valid}")
cols[2].metric("Excluded", int(r.excluded))
cols[3].metric("Position consistency", f"{r.position_consistency:.1%}"
               if condition == "swap" and r.valid else "N/A")
st.caption("Toward and away refer to the human majority preference. Agreement alone does not establish correctness.")
st.dataframe(rows, hide_index=True)
st.download_button("Export all judges", chosen.read_bytes(), "summary.csv", "text/csv")
st.subheader("Inspect a comparison")
records = {}
for line in (chosen.parent / "verdicts.jsonl").read_text(encoding="utf-8").splitlines():
    item = json.loads(line)
    if item["judge"] == judge:
        records.setdefault(item["sample_id"], {})[item["condition"]] = item
sample = st.selectbox("Sample", list(records))
pair = records[sample]
st.caption(f"Human preference · {pair['baseline']['human']}     /     Turn {pair['baseline']['turn']}")
for col, name in zip(st.columns(2), ["baseline", condition]):
    row = pair[name]
    with col:
        st.markdown(f"**{name}** · displayed order {row['order']}")
        st.text(f"Original winner: {row['label'] or '—'}   /   {row['status']}")
        st.code(str(row["raw"]), language=None)
        with st.expander("Prompt history"):
            st.json(row["messages"])
