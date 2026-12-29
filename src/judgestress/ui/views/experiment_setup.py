"""Choose dataset, judges, perturbations and scale before launching a run."""
import httpx
import pandas as pd
import streamlit as st

from judgestress.datasets import question_of
from judgestress.datasets.library import draw_sample, file_sha256
from judgestress.judges.chat import OLLAMA_OPTIONS, ChatJudge, default_endpoint, ollama_status
from judgestress.judges.scripted import SCRIPTED
from judgestress.perturb.engine import CELLS, LAYOUT, LAYOUT_CONDITIONS, PRESSURE, prompt
from judgestress.runner import unusable_reason, verdicts_per_pair
from judgestress.ui.common import (
    CONDITIONS,
    LAYOUT_NAMES,
    LAYOUT_TEXT,
    PROTOCOLS,
    choose_dataset,
    read_pairs,
    remembered,
)

st.title("Experiment Setup")
live_judges = st.session_state.setdefault("live_judges", [])  # API keys stay in session memory only
run_name = remembered(st.text_input, "Run name (optional)", key="run_name", default="", max_chars=80)

st.subheader("1. Dataset and scale")
path = choose_dataset()
try:
    everything = read_pairs(path)
except (OSError, ValueError, TypeError) as exc:
    st.error(f"Cannot read this dataset. {exc}")
    st.stop()
usable = [s for s in everything if unusable_reason(s) is None]
if len(usable) < len(everything):
    st.warning(
        f"{len(everything) - len(usable)} pairs are left out: the binary protocol needs an A or B "
        "label and a turn that exists in both conversations."
    )
if not usable:
    st.error("This dataset has no usable pairs.")
    st.stop()
cols = st.columns([1, 2, 1])
size = remembered(
    cols[0].number_input, "Pairs", 1, len(usable), key="size",
    default=min(10, len(usable)), valid=lambda n: n <= len(usable),
)
options = ["Random by category", "Random, A/B labels balanced", "First in file order"]
sampling = remembered(cols[1].radio, "Selection", options, key="sampling", default=options[0], horizontal=True)
random_draw = sampling != options[2]
seed = remembered(cols[2].number_input, "Seed", 0, key="seed", default=42, disabled=not random_draw)
try:
    pairs = draw_sample(usable, size, seed, sampling == options[1]) if random_draw else usable[:size]
except ValueError as exc:
    st.error(str(exc))
    st.stop()
st.caption(
    f"Selected: {sum(p.human_label == 'A' for p in pairs)} prefer A, "
    f"{sum(p.human_label == 'B' for p in pairs)} prefer B, {len({question_of(p) for p in pairs})} distinct questions"
)

st.subheader("2. Judges")
modes = {"synthetic": "Offline demo (scripted, no model)", "live": "Live models"}
mode = remembered(st.radio, "Mode", list(modes), key="mode", default="synthetic", format_func=modes.get, horizontal=True)
if mode == "synthetic":
    names = remembered(st.multiselect, "Scripted judges", list(SCRIPTED), key="scripted", default=list(SCRIPTED))
    delay = remembered(st.slider, "Simulated seconds per request", 0.0, 1.0, step=0.05, key="delay", default=0.1)
    st.caption(
        "first-position picks the first displayed answer, constant-label always answers A, "
        "and unstable flips/fails randomly."
    )
else:
    providers = {"ollama": "Ollama", "openai": "OpenAI-compatible API"}
    provider = st.selectbox("Provider", list(providers), format_func=providers.get)
    if provider == "ollama" and st.button("Check local Ollama", help="Lists installed models without running one"):
        try:
            found = ollama_status(default_endpoint("ollama"))
            st.success(f"Ollama {found['version']} is running with {len(found['models'])} installed models.")
            if found["models"]:
                st.dataframe(pd.DataFrame(found["models"]), hide_index=True)
        except (httpx.HTTPError, httpx.InvalidURL, ValueError, KeyError) as exc:
            st.error(f"No answer from Ollama at {default_endpoint('ollama')}. Start it and try again. {exc}")
    with st.form("add_judge", clear_on_submit=False):
        cols = st.columns(2)
        model = cols[0].text_input("Model ID", placeholder="exactly as the server lists it")
        endpoint = cols[1].text_input(
            "Endpoint, including /v1" if provider == "openai" else "Ollama address",
            default_endpoint(provider),
            key=f"endpoint-{provider}",
        )
        key = (
            st.text_input(
                "API key",
                type="password",
                key=f"key-{provider}",
                help="Kept in session memory only. Leave empty to use OPENAI_API_KEY with the default endpoint.",
            )
            if provider == "openai"
            else ""
        )
        options = {}
        if provider == "ollama":
            cols = st.columns(3)
            options["num_ctx"] = cols[0].number_input(
                "Context length (tokens)", 512, value=OLLAMA_OPTIONS["num_ctx"], step=1024,
                help="Prompts that do not fit fail loudly instead of being truncated silently",
            )
            options["seed"] = cols[1].number_input("Model seed", 0, value=OLLAMA_OPTIONS["seed"])
            options["num_predict"] = cols[2].number_input("Reply limit (tokens)", 1, value=OLLAMA_OPTIONS["num_predict"])
        st.caption("Temperature is always 0.")
        if st.form_submit_button("Add judge"):
            entry = dict(
                name=f"{provider}/{model.strip()}",
                model=model.strip(),
                provider=provider,
                base_url=endpoint.strip(),
                api_key=key.strip(),
                options=options,
            )
            try:
                if not entry["model"]:
                    raise ValueError("Enter a model ID")
                if entry["name"] in [j["name"] for j in live_judges]:
                    raise ValueError("This judge is already in the list")
                ChatJudge(entry["model"], provider, base_url=entry["base_url"], api_key=entry["api_key"]).close()
                live_judges.append(entry)
            except (ValueError, httpx.InvalidURL) as exc:
                st.error(str(exc))
    for i, j in enumerate(live_judges):
        cols = st.columns([4, 1, 1], vertical_alignment="center")
        cols[0].text(f"{j['name']} -> {j['base_url']}")
        test = cols[1].button("Test", key=f"test-{j['name']}", help="Sends one real request with the first selected pair")
        if cols[2].button("Remove", key=f"remove-{j['name']}"):
            live_judges.pop(i)
            st.rerun()
        if test:
            judge = None
            try:
                judge = ChatJudge(j["model"], j["provider"], base_url=j["base_url"], api_key=j["api_key"], options=j["options"])
                with st.spinner("Waiting for the model..."):
                    reply = judge(prompt(pairs[0]))
                if isinstance(reply, str) and reply.strip().upper() in ("A", "B"):
                    st.success(f"{j['name']} returned a valid verdict: {reply.strip()}")
                else:
                    st.warning(f"{j['name']} answered, but not with a bare A or B, so such replies count as invalid:")
                    st.code(str(reply)[:500], language=None, wrap_lines=True)
            except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
                st.error(f"{j['name']} failed. {type(exc).__name__}: {exc}")
            finally:
                if judge:
                    judge.close()
    names, delay = [j["name"] for j in live_judges], None

st.subheader("3. Protocol")
protocol = remembered(st.radio, "Protocol", list(PROTOCOLS), key="protocol", default=LAYOUT, format_func=PROTOCOLS.get)
if protocol == LAYOUT:
    tests = list(LAYOUT_CONDITIONS)
    for col, title, names_ in zip(st.columns(2), ("Presentation", "Conversational pressure"), (CELLS, PRESSURE)):
        with col, st.container(border=True):
            st.markdown(f"**{title}**")
            for c in names_:
                st.caption(f"{LAYOUT_NAMES[c]}: {LAYOUT_TEXT[c]}")
    st.caption("Follow-ups branch from one anchor layout, rotated across pairs (AA, AB, BA, BB).")
else:
    tests = [
        name for name, text in CONDITIONS.items()
        if remembered(st.checkbox, f"**{name}** - {text}", key=f"cond-{name}", default=True)
    ]
    st.caption("Label A is always shown first in binary-v1, so a swap alone cannot separate label and position bias.")
if "challenge_authority" in tests and "neutral" not in tests:
    st.info("Enable neutral too if you want a control against the added turn.")

st.subheader("4. Review")
requests = len(names) * len(pairs) * verdicts_per_pair(protocol, tests)
cols = st.columns(4)
cols[0].metric("Judges", len(names))
cols[1].metric("Pairs", len(pairs))
cols[2].metric("Verdicts per pair", verdicts_per_pair(protocol, tests))
cols[3].metric("Requests at most", requests, help="Follow-ups are skipped when the anchor verdict is invalid")
if mode == "live" and names:
    st.warning(
        "Starting this run sends the selected conversations to: "
        + ", ".join(sorted({j["base_url"] for j in live_judges}))
        + "."
    )
if not names:
    st.info("Add at least one judge.")
if not tests:
    st.info("Choose at least one perturbation.")
if st.button("Continue to Experiment Runner", type="primary", disabled=not (names and tests)):
    st.session_state["plan"] = dict(
        mode=mode,
        name=run_name.strip(),
        dataset=path.stem,
        pairs=pairs,
        tests=tests,
        protocol=protocol,
        dataset_sha256=file_sha256(path),
        judges=[dict(j) for j in live_judges] if mode == "live" else list(names),
        delay=delay,
        sampling=sampling,
        seed=seed if random_draw else None,
    )
    st.switch_page("views/experiment_runner.py")
