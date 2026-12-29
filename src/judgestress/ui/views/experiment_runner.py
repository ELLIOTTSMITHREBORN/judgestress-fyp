"""Start the prepared experiment, monitor progress and inspect failures."""
from collections import Counter
from datetime import datetime, timezone

import httpx
import pandas as pd
import streamlit as st

from judgestress.judges.chat import ChatJudge
from judgestress.judges.scripted import SCRIPTED
from judgestress.runner import list_runs, load_run, read_records, verdicts_per_pair
from judgestress.ui.common import PROTOCOLS, RESULTS, STATE_ICONS, choose_run, manager, set_next


def start(plan) -> None:
    judges, details = {}, {}
    try:
        if plan["mode"] == "live":
            for j in plan["judges"]:
                judge = ChatJudge(
                    j["model"], j["provider"], base_url=j["base_url"],
                    api_key=j["api_key"], options=j["options"],
                )
                judges[j["name"]] = judge
                details[j["name"]] = judge.describe()
        else:
            judges = {name: SCRIPTED[name](delay=plan["delay"]) for name in plan["judges"]}
        folder = manager().start(
            RESULTS, plan["pairs"], judges, plan["tests"], mode=plan["mode"], name=plan["name"],
            dataset=plan["dataset"], sampling=plan["sampling"], seed=plan["seed"],
            protocol=plan["protocol"], dataset_sha256=plan["dataset_sha256"], judge_details=details,
        )
    except Exception:
        for judge in judges.values():
            judge.close()
        raise
    set_next("watch_run", folder.name)
    del st.session_state["plan"]


def failures(records) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "Judge": r["judge"],
            "Sample": r["sample_id"],
            "Condition": r["condition"],
            "Status": r["status"],
            "Raw reply": "-" if r["raw"] is None else str(r["raw"])[:300],
            "ms": r["elapsed_ms"],
        }
        for r in records
        if r["status"] != "ok"
    ])


def show(folder, live: bool) -> None:
    run = load_run(folder)
    records = read_records(folder)
    if live and manager().active != folder:
        st.rerun()  # run ended: do one full redraw without the fragment timer
    counts = Counter(
        "ok" if r["status"] == "ok" else "skipped" if r["status"] == "skipped" else "failed"
        for r in records
    )
    state = "stopping after the current request" if live and manager().stopping else run.state
    st.markdown(f"**{STATE_ICONS.get(state, state)}**")
    st.progress(min(len(records) / run.total, 1.0), f"{len(records)} of {run.total} steps")
    cols = st.columns(4)
    cols[0].metric("Valid verdicts", counts["ok"])
    cols[1].metric("Failed", counts["failed"], help="HTTP/network errors and replies other than bare A or B")
    cols[2].metric("Skipped", counts["skipped"], help="Follow-ups whose anchor verdict was invalid")
    if run.status.get("started_at"):
        begin = datetime.fromisoformat(run.status["started_at"])
        end = (
            datetime.fromisoformat(run.status["finished_at"])
            if run.status.get("finished_at")
            else datetime.now(timezone.utc)
        )
        if run.state != "interrupted":
            cols[3].metric("Elapsed", f"{int((end - begin).total_seconds())} s")
    if run.status.get("error"):
        st.error(f"The run stopped on an error. {run.status['error']}")
    if run.state == "interrupted":
        st.warning("The process ended before the run finished. Completed verdicts were kept.")
    if live and records:
        last = records[-1]
        st.caption(f"Latest: {last['judge']} | {last['sample_id']} | {last['condition']} -> {last['label'] or last['status']}")
    st.subheader("Failure log")
    table = failures(records)
    if table.empty:
        st.caption("No failed or skipped requests" + (" so far." if live else "."))
    else:
        st.dataframe(table, hide_index=True, height=min(38 * len(table) + 40, 320))
        if not live:
            st.download_button(
                "Download failure log", table.to_csv(index=False).encode("utf-8-sig"),
                f"{run.id}-failures.csv", "text/csv",
            )


st.title("Experiment Runner")
active = manager().active
plan = st.session_state.get("plan")
if plan:
    with st.container(border=True):
        st.subheader("Ready to start")
        names = plan["judges"] if plan["mode"] == "synthetic" else [j["name"] for j in plan["judges"]]
        total = len(names) * len(plan["pairs"]) * verdicts_per_pair(plan["protocol"], plan["tests"])
        st.text(
            f"Dataset: {plan['dataset']} ({len(plan['pairs'])} pairs)\nJudges: {', '.join(names)}\n"
            f"Protocol: {PROTOCOLS[plan['protocol']]}\nConditions: {', '.join(plan['tests'])}\nRequests: up to {total}"
        )
        agreed = True
        if plan["mode"] == "live":
            targets = ", ".join(sorted({j["base_url"] for j in plan["judges"]}))
            agreed = st.checkbox(f"Send these conversations to {targets}.")
        if active:
            st.info("Another experiment is running. Wait for it or stop it first.")
        if st.button("Start experiment", type="primary", disabled=bool(active) or not agreed):
            try:
                start(plan)
            except (ValueError, RuntimeError, OSError, httpx.HTTPError, KeyError) as exc:
                st.error(f"Could not start. {exc}")
            else:
                st.rerun()
elif not active:
    st.info("No experiment is prepared. Choose the judges, perturbations and scale first.")
    st.page_link("views/experiment_setup.py", label="Open Experiment Setup", icon=":material/tune:")

if active:
    st.subheader(load_run(active).label)
    if st.button("Stop experiment", disabled=manager().stopping):
        manager().stop()
        st.rerun()
    st.fragment(show, run_every=1)(active, True)
else:
    runs = {r.id: r for r in list_runs(RESULTS)}
    if runs:
        st.divider()
        chosen = choose_run(runs, "watch_run")
        show(runs[chosen].folder, False)
        if st.button("Explore results", type="primary" if not plan else "secondary"):
            set_next("result_run", chosen)
            st.switch_page("views/results_explorer.py")
