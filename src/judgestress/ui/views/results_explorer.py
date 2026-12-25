"""Metrics, charts, changed verdicts and export for a finished run."""
import io
import json
import zipfile

import altair as alt
import pandas as pd
import streamlit as st

from judgestress.metrics.stability import changed_verdicts, summarize
from judgestress.importer import import_zip
from judgestress.perturb.engine import LAYOUT
from judgestress.runner import list_runs, reconcile
from judgestress.ui import layout_results
from judgestress.ui.common import (
    CONDITIONS,
    RESULTS,
    SERIES,
    choose_run,
    percent,
    records_of,
    set_next,
    show_conversation,
)

DIRECTIONS = ["Toward human", "Away from human"]
BAR = dict(size=16, cornerRadiusEnd=4)


def by_category(records) -> pd.DataFrame:
    rows = []
    for category in sorted({r.get("category") or "uncategorised" for r in records}):
        subset = [r for r in records if (r.get("category") or "uncategorised") == category]
        rows += [dict(r, category=category) for r in summarize(subset)]
    return pd.DataFrame(rows)


st.title("Results Explorer")
runs = {r.id: r for r in list_runs(RESULTS) if r.state != "running"}
if note := st.session_state.pop("import_note", None):
    st.success(note)
with st.expander("Import completed results", expanded=not runs):
    st.caption(
        "Accepts the results ZIP from the 3-model Colab notebook, or any run ZIP with manifest.json and verdicts.jsonl."
    )
    file = st.file_uploader("Results ZIP", type=["zip"])
    label = st.text_input("Name", max_chars=80, placeholder="for example Three-model experiment")
    if st.button("Import results", type="primary", disabled=file is None):
        try:
            folder = import_zip(file.getvalue(), RESULTS, label)
        except ValueError as exc:
            st.error(f"Nothing was imported. {exc}")
        else:
            set_next("result_run", folder.name)
            st.session_state["import_note"] = "Results imported."
            st.rerun()
if not runs:
    st.info("No finished experiments yet.")
    st.page_link("views/experiment_setup.py", label="Set up an experiment", icon=":material/tune:")
    st.stop()
chosen = choose_run(runs, "result_run")
run = runs[chosen]
if run.manifest["mode"] == "synthetic":
    st.warning("Synthetic run using scripted judges.")
if run.state != "completed":
    st.warning(f"This run is {run.state}. Figures cover only the finished requests.")
records = records_of(run.folder)
n = reconcile(run, records)
st.caption(
    f"{n['planned']:,} planned | {n['calls']:,} calls | {n['valid']:,} valid | {n['invalid']:,} invalid | "
    f"{n['errors']:,} errors | {n['skipped']:,} skipped | {n['not_run']:,} not run"
)
if run.protocol == LAYOUT:
    layout_results.render(run, records)
    st.stop()
summary = pd.DataFrame(summarize(records))
if summary.empty:
    st.info("This run has no comparisons to show.")
    st.stop()

st.subheader("Metrics")
judge = st.selectbox("Judge", [j for j in run.manifest["judges"] if j in set(summary.judge)])
mine = summary[summary.judge == judge].set_index("condition")
for col, (condition, r) in zip(st.columns(len(mine)), mine.iterrows()):
    with col, st.container(border=True):
        st.metric(f"{condition} flip rate", percent(r.flip_rate), help=CONDITIONS[condition])
        st.caption(f"{r.flips} of {r.valid} valid changed | {r.excluded} excluded")
if "swap" in mine.index:
    st.caption(f"Position consistency (unchanged after swap): {percent(mine.loc['swap'].position_consistency)}")

st.subheader("Charts")
left, right = st.columns(2)
order = [c for c in CONDITIONS if c in set(summary.condition)]
with left:
    st.markdown("**Flip rate by perturbation, all judges**")
    judges = run.manifest["judges"]
    valid = summary[summary.valid > 0]
    if valid.empty:
        st.info("No valid comparisons.")
    elif len(judges) > len(SERIES):
        st.info("Too many judges for one chart. Use the metrics table below.")
    else:
        base = alt.Chart(valid).encode(
            y=alt.Y("condition:N", sort=order, title=None, axis=alt.Axis(labelLimit=200)),
            yOffset=alt.YOffset("judge:N", sort=judges),
            x=alt.X("flip_rate:Q", title="Flip rate", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        )
        bars = base.mark_bar(**BAR).encode(
            color=alt.Color(
                "judge:N",
                scale=alt.Scale(domain=judges, range=SERIES[:len(judges)]),
                legend=alt.Legend(title=None, orient="top", labelLimit=260) if len(judges) > 1 else None,
            ),
            tooltip=["judge", "condition", alt.Tooltip("flip_rate:Q", format=".1%"), "flips", "valid", "excluded"],
        )
        text = base.mark_text(align="left", dx=5, color="#666666").encode(text=alt.Text("flip_rate:Q", format=".0%"))
        st.altair_chart((bars + text).properties(height=alt.Step(22)))
with right:
    st.markdown("**Direction of changes, selected judge**")
    moves = pd.DataFrame([
        dict(condition=c, direction=d, count=int(n), signed=int(n) * s)
        for c, r in mine.iterrows()
        for d, n, s in ((DIRECTIONS[0], r.toward_human, 1), (DIRECTIONS[1], r.away_from_human, -1))
    ])
    if not moves["count"].sum():
        st.info("No verdict changed for this judge.")
    else:
        limit = int(moves["count"].max()) + 1
        st.altair_chart(
            alt.Chart(moves).mark_bar(**BAR).encode(
                y=alt.Y("condition:N", sort=order, title=None, axis=alt.Axis(labelLimit=200)),
                x=alt.X(
                    "signed:Q",
                    title="Changed pairs (<- away from human | toward human ->)",
                    scale=alt.Scale(domain=[-limit, limit]),
                    axis=alt.Axis(labelExpr="abs(datum.value)", tickMinStep=1),
                ),
                color=alt.Color(
                    "direction:N",
                    scale=alt.Scale(domain=DIRECTIONS, range=["#257de0", "#ec4647"]),
                    legend=alt.Legend(title=None, orient="top"),
                ),
                tooltip=["condition", "direction", "count"],
            ).properties(height=alt.Step(44))
        )
st.caption("Toward/away is measured against the human majority label.")

categories = by_category([r for r in records if r["judge"] == judge])
categories = categories[categories.valid > 0]
if categories.category.nunique() > 1:
    st.markdown("**Flip rate by category, selected judge**")
    cells = alt.Chart(categories).encode(
        x=alt.X("category:N", title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("condition:N", sort=order, title=None, axis=alt.Axis(labelLimit=200)),
    )
    st.altair_chart(
        (
            cells.mark_rect(stroke="white", strokeWidth=2).encode(
                color=alt.Color(
                    "flip_rate:Q",
                    title="Flip rate",
                    scale=alt.Scale(domain=[0, 1], range=["#e9f2fd", "#0e3d7e"]),
                    legend=alt.Legend(format="%"),
                ),
                tooltip=["category", "condition", alt.Tooltip("flip_rate:Q", format=".1%"), "flips", "valid"],
            )
            + cells.transform_calculate(label="datum.flips + ' / ' + datum.valid").mark_text().encode(
                text="label:N",
                color=alt.condition("datum.flip_rate > 0.45", alt.value("white"), alt.value("#191919")),
            )
        ).properties(height=alt.Step(36))
    )
    st.caption("Cells show changed / valid counts.")
with st.expander("Metrics table, all judges"):
    st.dataframe(summary, hide_index=True)

st.subheader("Changed verdicts")
changes = pd.DataFrame(changed_verdicts(records))
shown = changes
if changes.empty:
    st.info("No verdict changed in this run.")
else:
    cols = st.columns(3)
    tests = cols[0].multiselect("Perturbation", order, key=f"c-{chosen}")
    directions = cols[1].multiselect("Direction", ["toward human", "away from human"], key=f"d-{chosen}")
    wanted = cols[2].multiselect("Category", sorted(changes.category.dropna().unique()), key=f"k-{chosen}")
    shown = changes[changes.judge == judge]
    for column, values in (("condition", tests), ("direction", directions), ("category", wanted)):
        if values:
            shown = shown[shown[column].isin(values)]
    st.caption(
        f"{len(shown)} changed verdicts for {judge}. Labels refer to original answers. Select a row to inspect."
    )
    if not shown.empty:
        picked = st.dataframe(
            shown.drop(columns="judge"), hide_index=True, on_select="rerun",
            selection_mode="single-row", key=f"changes-{chosen}",
        )
        row = picked.selection.rows[0] if picked.selection.rows else 0
        case = shown.iloc[row if row < len(shown) else 0]
        pair = {r["condition"]: r for r in records if r["judge"] == judge and r["sample_id"] == case.sample_id}
        st.markdown(
            f"**{case.sample_id}** | {case.condition} | human preference {case.human} | "
            f"{case.baseline} -> {case.changed_to} ({case.direction})"
        )
        answers = json.loads(pair["baseline"]["messages"][1]["content"])
        for col, side in zip(st.columns(2), "AB"):
            with col, st.expander(f"Original answer {side}", expanded=True):
                show_conversation(answers[side])
        for col, name in zip(st.columns(2), ("baseline", case.condition)):
            r = pair[name]
            with col, st.container(border=True):
                st.markdown(f"**{name}** | displayed order {r['order']}")
                st.text(f"Chose original answer {r['label']}")
                st.code(str(r["raw"]), language=None, wrap_lines=True)
                with st.expander("Full prompt history"):
                    st.json(r["messages"])

st.subheader("Export")


def csv_bytes(frame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8-sig")  # BOM keeps UTF-8 readable in Excel


archive = io.BytesIO()
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
    for file in sorted(run.folder.iterdir()):
        if file.suffix != ".tmp":
            z.write(file, f"{run.id}/{file.name}")
cols = st.columns(3)
cols[0].download_button("Metrics (CSV)", csv_bytes(summary), f"{run.id}-metrics.csv", "text/csv")
cols[1].download_button(
    "Changed verdicts as filtered (CSV)", csv_bytes(shown), f"{run.id}-changed.csv", "text/csv",
    disabled=shown.empty,
)
cols[2].download_button("Complete run (ZIP)", archive.getvalue(), f"{run.id}.zip", "application/zip")
st.caption("Note: the ZIP includes full conversation text.")
