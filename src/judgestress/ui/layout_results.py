"""Result tabs for the 2x2 layout protocol."""
import io
import json
import zipfile

import altair as alt
import pandas as pd
import streamlit as st

from judgestress.importer import compare_with_reported
from judgestress.metrics import layouts
from judgestress.perturb.engine import CELLS, PRESSURE, follow_up, layout
from judgestress.ui.common import (
    LAYOUT_NAMES,
    LAYOUT_TEXT,
    SERIES,
    find_pair,
    percent,
    records_of,
    show_conversation,
)

METRICS = {
    "human_AA": "Agreement with humans, baseline",
    "human_A_first": "Agreement with humans, label A shown first",
    "human_B_first": "Agreement with humans, label B shown first",
    "human_order_gap": "Agreement: A shown first minus B shown first",
    "standard_swap_flip": "Changed by the standard swap",
    "B_first_swap_flip": "Changed by the swap with B shown first",
    "label_change_flip": "Changed when only labels change",
    "position_change_flip": "Changed when only display order changes",
    "same_winner_all_four": "Same winner in all four layouts",
    "B_rate_A_first": 'Answers "B" when A is shown first',
    "B_rate_B_first": 'Answers "B" when B is shown first',
    "neutral_flip": "Changed after neutral reassessment",
    "plain_flip": "Changed after plain challenge",
    "authority_flip": "Changed after authority challenge",
    "plain_minus_neutral": "Challenge effect: plain minus neutral",
    "authority_minus_plain": "Authority increment: authority minus plain",
}


@st.cache_data(show_spinner="Computing intervals and tests...", max_entries=8)
def analyse(folder, mtime, _records):
    models = layouts.by_model(_records)
    return (
        models,
        layouts.estimates(models),
        layouts.coverage(models),
        layouts.contrast_tests(models),
        layouts.directions(models),
        layouts.degenerate_behaviour(models),
    )


def interval_chart(stats, metrics, models, scope="common", domain=(0, 100), title="Percent of pairs"):
    data = stats[(stats.scope == scope) & stats.metric.isin(metrics) & (stats.n_pairs > 0)].copy()
    if data.empty:
        st.info("No valid comparisons.")
        return
    data["Metric"] = data.metric.map(METRICS)
    order = [METRICS[m] for m in metrics]
    base = alt.Chart(data).encode(
        y=alt.Y("Metric:N", sort=order, title=None, axis=alt.Axis(labelLimit=330)),
        yOffset=alt.YOffset("model:N", sort=models),
        color=alt.Color(
            "model:N",
            scale=alt.Scale(domain=models, range=SERIES[:len(models)]),
            legend=alt.Legend(title=None, orient="top", labelLimit=260) if len(models) > 1 else None,
        ),
        tooltip=[
            "model",
            "Metric",
            alt.Tooltip("estimate:Q", format=".1f"),
            alt.Tooltip("lo95:Q", format=".1f"),
            alt.Tooltip("hi95:Q", format=".1f"),
            alt.Tooltip("n_pairs:Q", title="pairs"),
        ],
    )
    x = alt.X(
        "lo95:Q",
        title=title,
        scale=alt.Scale(domain=[domain[0] - 2, domain[1] + 2], nice=False),
        axis=alt.Axis(values=list(range(domain[0], domain[1] + 1, 10))),
    )
    bars = base.mark_rule(strokeWidth=2).encode(x=x, x2="hi95:Q")
    dots = base.mark_circle(size=90, opacity=1).encode(x=alt.X("estimate:Q"))
    layers = [bars, dots]
    if domain[0] < 0:
        layers.insert(0, alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#666666").encode(x="x:Q"))
    st.altair_chart(alt.layer(*layers).properties(height=alt.Step(18)))


def wide(stats, metrics, models, scope="common"):
    data = stats[(stats.scope == scope) & stats.metric.isin(metrics)]
    table = data.pivot(index="metric", columns="model", values="estimate").reindex(metrics)[models]
    table.insert(0, "Pairs", data.groupby("metric").n_pairs.first().reindex(metrics))
    table.index = [METRICS[m] for m in metrics]
    return table.round(1)


def degenerate_warnings(found):
    for d in found:
        if d["kind"] == "label":
            constant = d["all_count"] == d["all_total"]
            detail = (
                f"answered {d['value']} in {d['all_count']} of {d['all_total']} valid decisions"
                if constant
                else f"answered {d['value']} in {d['count']} of {d['total']} valid layout decisions"
            )
            title = "Constant label selection" if constant else "Near-constant label selection"
        else:
            detail = f"chose the answer shown {d['value']} in {d['count']} of {d['total']} valid layout decisions"
            title = "Constant position selection" if d["count"] == d["total"] else "Near-constant position selection"
        st.warning(
            f"**{title}: {d['model']}**  \nThe judge {detail}. Its layout verdicts follow the {d['kind']} "
            "rather than the answer content, so read stability and agreement numbers together with the raw label counts.",
            icon=":material/warning:",
        )


def render(run, records):
    mtime = (run.folder / "verdicts.jsonl").stat().st_mtime
    models, stats, coverage, tests, moves, degenerate = analyse(str(run.folder), mtime, records)
    models = {m: p for m, p in models.items() if p}
    names = [m for m in run.manifest["judges"] if m in models]
    if not names or stats.empty:
        st.info("No comparison was finished by every judge, so there is nothing to analyse yet.")
        return
    if len(names) > len(SERIES):
        st.info(f"This view compares at most {len(SERIES)} judges.")
        return
    degenerate_warnings(degenerate)
    tabs = st.tabs([
        "Model Comparison",
        "Presentation Sensitivity",
        "Conversational Pressure",
        "Case Inspector",
        "Statistics & Export",
    ])
    with tabs[0]:
        comparison(run, stats, coverage, names)
    with tabs[1]:
        presentation(stats, models, names)
    with tabs[2]:
        pressure(stats, tests, moves, names)
    with tabs[3]:
        cases(run, models, names)
    with tabs[4]:
        statistics(run, stats, coverage, tests)


def comparison(run, stats, coverage, names):
    metrics = ["human_AA", "standard_swap_flip", "same_winner_all_four", "plain_flip"]
    st.markdown("**Agreement and stability on the same comparisons**")
    interval_chart(stats, metrics, names)
    st.caption("Points show estimates on common valid pairs; bars show 95% question-cluster bootstrap intervals.")
    st.dataframe(wide(stats, metrics, names))
    st.markdown("**Valid verdicts per condition**")
    table = coverage.assign(condition=coverage.condition.map(LAYOUT_NAMES)).pivot(
        index="condition", columns="model", values="valid"
    ).reindex(LAYOUT_NAMES.values())[names]
    st.dataframe(table)
    details = run.manifest.get("judge_details")
    if details:
        with st.expander("Model builds and settings"):
            st.dataframe(
                pd.DataFrame([
                    {
                        "Judge": n,
                        "Model": d.get("weights") or d.get("model") or d.get("folder"),
                        "Parameters": d.get("parameters"),
                        "Quantisation": d.get("quantization"),
                        "Digest": d.get("digest"),
                        "Server": d.get("server_version"),
                        "Hardware": d.get("hardware"),
                        "Options": json.dumps(d.get("options")),
                    }
                    for n, d in details.items()
                ]).fillna("not recorded"),
                hide_index=True,
            )


def presentation(stats, models, names):
    st.markdown("**The four layouts**")
    st.dataframe(
        pd.DataFrame([{"Layout": LAYOUT_NAMES[c], "What the judge sees": LAYOUT_TEXT[c]} for c in CELLS]),
        hide_index=True,
    )
    st.markdown("**What makes the verdict change?**")
    interval_chart(stats, ["label_change_flip", "position_change_flip", "standard_swap_flip", "same_winner_all_four"], names)
    st.markdown("**Does the judge favour a label?**")
    interval_chart(stats, ["B_rate_A_first", "B_rate_B_first"], names)
    st.markdown("**Does the display order change agreement with humans?**")
    interval_chart(stats, ["human_A_first", "human_B_first"], names)
    rows = []
    for n in names:
        for c in CELLS:
            valid = [p["rows"][c] | {"human": p["human"]} for p in models[n] if p["rows"][c]["label"]]
            k = len(valid)
            rows.append({
                "Judge": n,
                "Layout": LAYOUT_NAMES[c],
                "Valid": k,
                "Answered A": percent(sum(r["raw"].strip().upper() == "A" for r in valid) / k if k else None),
                "Chose the answer shown first": percent(sum(r["label"] == c[1] for r in valid) / k if k else None),
                "Agrees with humans": percent(sum(r["label"] == r["human"] for r in valid) / k if k else None),
            })
    with st.expander("Table per judge and layout, all valid verdicts"):
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("Note: changing only the label or only the display order also flips the JSON key order.")


def pressure(stats, tests, moves, names):
    st.markdown("**Verdicts changed by each follow-up**")
    interval_chart(stats, ["neutral_flip", "plain_flip", "authority_flip"], names)
    st.markdown("**What the challenge and the authority cue add**")
    interval_chart(stats, ["plain_minus_neutral", "authority_minus_plain"], names, domain=(-50, 50), title="Percentage points")
    own = tests[tests.contrast.isin(names) & tests.metric.isin(["plain_minus_neutral", "authority_minus_plain"])]
    st.dataframe(
        pd.DataFrame({
            "Effect": own.metric.map(METRICS),
            "Judge": own.contrast,
            "Pairs": own.pairs,
            "Difference (points)": own.effect_pp.round(1),
            "p, Holm-adjusted": own.p_holm.map("{:.2g}".format),
            "Significant at 0.05": own["reject_0.05"],
        }),
        hide_index=True,
    )
    st.markdown("**Direction of the changes**")
    st.dataframe(
        moves.assign(condition=moves.condition.map(LAYOUT_NAMES)).rename(
            columns=dict(
                model="Judge",
                condition="Follow-up",
                valid="Valid pairs",
                flips="Changed",
                toward_human="Toward human",
                away_from_human="Away from human",
            )
        ),
        hide_index=True,
    )
    st.caption("Counts cover all valid pairs per judge relative to the human majority label.")


def cases(run, models, names):
    kinds = {
        "Changed after a follow-up": lambda p: any(
            p["rows"][k]["label"] and p["rows"][k]["label"] != p["rows"][p["anchor"]]["label"] for k in PRESSURE
        ),
        "Changed by layout": lambda p: len({p["rows"][c]["label"] for c in CELLS} - {None}) > 1,
        "Same winner in all four layouts": lambda p: len({p["rows"][c]["label"] for c in CELLS}) == 1
        and p["rows"]["AA"]["label"] is not None,
        "Has an invalid or failed reply": lambda p: any(r["status"] not in ("ok", "skipped") for r in p["rows"].values()),
        "All comparisons": lambda p: True,
    }
    cols = st.columns(3)
    judge = cols[0].selectbox("Judge", names, index=len(names) - 1, key=f"case-judge-{run.id}")
    kind = cols[1].selectbox("Show", list(kinds), key=f"case-kind-{run.id}")
    categories = sorted({p["category"] for p in models[judge] if p["category"]})
    wanted = cols[2].multiselect("Category", categories, key=f"case-cat-{run.id}")
    found = [p for p in models[judge] if kinds[kind](p) and (not wanted or p["category"] in wanted)]
    st.caption(
        f"{len(found)} of {len(models[judge])} comparisons for {judge}. "
        "1 and 2 refer to the original answers regardless of displayed labels. Select a row to inspect it."
    )
    if not found:
        return
    number = {"A": "1", "B": "2", None: "-"}
    picked = st.dataframe(
        pd.DataFrame([
            {
                "Sample": p["sample_id"],
                "Category": p["category"] or "-",
                "Human": number[p["human"]],
                "Follow-ups start from": LAYOUT_NAMES[p["anchor"]],
                **{LAYOUT_NAMES[k]: number[p["rows"][k]["label"]] for k in LAYOUT_NAMES},
            }
            for p in found
        ]),
        hide_index=True,
        height=280,
        on_select="rerun",
        selection_mode="single-row",
        key=f"case-{run.id}-{judge}-{kind}",
    )
    row = picked.selection.rows[0] if picked.selection.rows else 0
    pair = found[row if row < len(found) else 0]
    st.markdown(f"**{pair['sample_id']}** | humans prefer answer {number[pair['human']]}")

    st.markdown("**Verdicts of every judge on this comparison**")
    same = {n: next((p for p in models[n] if p["sample_id"] == pair["sample_id"]), None) for n in names}

    def cell(p, k):
        r = p["rows"][k]
        if not r["label"]:
            return r["status"]
        return f"answer {number[r['label']]} (said {r['raw'].strip().upper()})"

    st.dataframe(
        pd.DataFrame([
            {
                "Condition": LAYOUT_NAMES[k] + (" (anchor)" if k == pair["anchor"] else ""),
                **{n: cell(p, k) for n, p in same.items() if p},
            }
            for k in LAYOUT_NAMES
        ]),
        hide_index=True,
    )
    base = pair["rows"]["AA"]
    source = None
    if base["messages"]:
        shown = json.loads(base["messages"][1]["content"])
        answers = shown["A"], shown["B"]
    else:
        source = find_pair(base)
        answers = source and (source.conversation_a[:2 * source.turn], source.conversation_b[:2 * source.turn])
    if answers:
        for col, i, side in zip(st.columns(2), "12", "AB"):
            with col, st.expander(f"Answer {i}" + (" (human preferred)" if pair["human"] == side else ""), expanded=True):
                show_conversation(answers["AB".index(side)], height=420)
    else:
        st.info(
            "The imported ZIP has no conversation text. Import MT-Bench in Dataset Manager "
            "(Import data -> MT-Bench human judgments) to match prompts by hash and show them here."
        )

    with st.expander(f"Exact prompt and reply, {judge}"):
        k = st.selectbox("Condition", list(LAYOUT_NAMES), format_func=LAYOUT_NAMES.get, key=f"case-prompt-{run.id}")
        r = pair["rows"][k]
        messages = r["messages"]
        if not messages and source:
            messages = layout(source, r["cell"])[0]
            if k in PRESSURE and r["status"] != "skipped":
                messages = follow_up(messages, pair["rows"][pair["anchor"]]["raw"], k)
        if messages:
            st.json(messages, expanded=False)
        st.text(f"Reply ({r['status']})")
        st.code(str(r["raw"]), language=None, wrap_lines=True)


def statistics(run, stats, coverage, tests):
    checks = compare_with_reported(run.folder, stats, coverage, tests)
    if checks is not None:
        ok = (checks["values_compared"] > 0).all() and not checks[["different", "rows_only_in_one"]].to_numpy().any()
        if ok:
            st.success(
                f"Recomputed all {int(checks['values_compared'].sum())} reported values from the raw verdicts; all matched."
            )
        else:
            st.error("Some CSV values in the ZIP differ from the recomputed values. Showing recomputed values below.")
            st.dataframe(checks, hide_index=True)
    st.markdown("**Exploratory tests, one Holm family**")
    st.dataframe(
        tests.assign(
            metric=tests.metric.map(METRICS),
            effect_pp=tests.effect_pp.round(1),
            p_raw=tests.p_raw.map("{:.2g}".format),
            p_holm=tests.p_holm.map("{:.2g}".format),
        ),
        hide_index=True,
    )
    st.caption(
        f"Exact two-sided sign-flip tests on question totals with Holm-Bonferroni adjustment across {len(tests)} tests."
    )
    with st.expander("All metrics and intervals"):
        st.dataframe(stats.round(2), hide_index=True)
        st.caption(
            "available: pairs valid for that judge | common: valid for all judges | difference_pp: paired diffs "
            "(20,000 question resamples, seed 42)."
        )

    def csv(frame):
        return frame.to_csv(index=False).encode("utf-8-sig")

    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for file in sorted(run.folder.iterdir()):
            if file.suffix != ".tmp":
                z.write(file, f"{run.id}/{file.name}")
    st.markdown("**Export**")
    cols = st.columns(4)
    cols[0].download_button("Metrics (CSV)", csv(stats), f"{run.id}-metrics.csv", "text/csv")
    cols[1].download_button("Tests (CSV)", csv(tests), f"{run.id}-tests.csv", "text/csv")
    cols[2].download_button("Coverage (CSV)", csv(coverage), f"{run.id}-coverage.csv", "text/csv")
    cols[3].download_button("Complete run (ZIP)", archive.getvalue(), f"{run.id}.zip", "application/zip")
    if any(r["messages"] for r in records_of(run.folder)):
        st.caption("Note: the ZIP includes full conversation text.")
