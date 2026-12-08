"""Choose dataset, judges, perturbations and scale. Nothing is sent until the Runner starts it."""
import httpx
import streamlit as st

from judgestress.datasets.library import draw_sample
from judgestress.judges.chat import ChatJudge, default_endpoint
from judgestress.judges.scripted import SCRIPTED
from judgestress.perturb.engine import prompt
from judgestress.runner import unusable_reason
from judgestress.ui.common import CONDITIONS, choose_dataset, read_pairs, remembered

st.title("Experiment Setup")
live_judges = st.session_state.setdefault("live_judges", [])  # holds API keys, in memory only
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
    st.warning(f"{len(everything) - len(usable)} pairs are left out: the binary protocol needs an A or B "
               "label and a turn that exists in both conversations.")
if not usable:
    st.error("This dataset has no usable pairs.")
    st.stop()
cols = st.columns([1, 2, 1])
size = remembered(cols[0].number_input, "Pairs", 1, len(usable), key="size", default=min(10, len(usable)),
                  valid=lambda n: n <= len(usable))
options = ["Random, balanced by category", "First in file order"]
sampling = remembered(cols[1].radio, "Selection", options, key="sampling", default=options[0], horizontal=True)
random_draw = sampling == options[0]
seed = remembered(cols[2].number_input, "Seed", 0, key="seed", default=42, disabled=not random_draw)
pairs = draw_sample(usable, size, seed) if random_draw else usable[:size]

st.subheader("2. Judges")
modes = {"synthetic": "Offline demo (scripted, no model)", "live": "Live models"}
mode = remembered(st.radio, "Mode", list(modes), key="mode", default="synthetic", format_func=modes.get,
                  horizontal=True)
if mode == "synthetic":
    names = remembered(st.multiselect, "Scripted judges", list(SCRIPTED), key="scripted", default=list(SCRIPTED))
    delay = remembered(st.slider, "Simulated seconds per request", 0.0, 1.0, step=0.05, key="delay", default=0.1)
    st.caption("first-position always picks the first answer. unstable changes its mind and fails at random, "
               "to exercise flips and the failure log. Neither represents a real model.")
else:
    providers = {"ollama": "Ollama", "openai": "OpenAI-compatible API"}
    provider = st.selectbox("Provider", list(providers), format_func=providers.get)
    with st.form("add_judge", clear_on_submit=False):
        cols = st.columns(2)
        model = cols[0].text_input("Model ID", placeholder="exactly as the server lists it")
        endpoint = cols[1].text_input("Endpoint, including /v1", default_endpoint(provider), key=f"endpoint-{provider}")
        key = st.text_input("API key", type="password", key=f"key-{provider}",
                            help="Kept in this browser session's memory only. Leave empty to use OPENAI_API_KEY "
                                 "with the default endpoint.") if provider == "openai" else ""
        if st.form_submit_button("Add judge"):
            entry = dict(name=f"{provider}/{model.strip()}", model=model.strip(), provider=provider,
                         base_url=endpoint.strip(), api_key=key.strip())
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
        cols[0].text(f"{j['name']}   →   {j['base_url']}")
        test = cols[1].button("Test", key=f"test-{j['name']}", help="Sends one real request with the first selected pair")
        if cols[2].button("Remove", key=f"remove-{j['name']}"):
            live_judges.pop(i)
            st.rerun()
        if test:
            judge = None
            try:
                judge = ChatJudge(j["model"], j["provider"], base_url=j["base_url"], api_key=j["api_key"])
                with st.spinner("Waiting for the model…"):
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

st.subheader("3. Perturbations")
tests = [name for name, text in CONDITIONS.items()
         if remembered(st.checkbox, f"**{name}** · {text}", key=f"cond-{name}", default=True)]
if "challenge_authority" in tests and "neutral" not in tests:
    st.info("Without neutral as a control, a change after the challenge cannot be attributed to the authority cue.")

st.subheader("4. Review")
requests = len(names) * len(pairs) * (1 + len(tests))
cols = st.columns(4)
cols[0].metric("Judges", len(names))
cols[1].metric("Pairs", len(pairs))
cols[2].metric("Conditions", 1 + len(tests), help="The baseline plus each perturbation")
cols[3].metric("Requests at most", requests, help="Follow-ups are skipped when the baseline is invalid")
if mode == "live" and names:
    st.warning("Starting this run sends the selected conversations to: "
               + ", ".join(sorted({j["base_url"] for j in live_judges})) + ". The provider may charge for it.")
if not names:
    st.info("Add at least one judge.")
if not tests:
    st.info("Choose at least one perturbation.")
if st.button("Continue to Experiment Runner", type="primary", disabled=not (names and tests)):
    st.session_state["plan"] = dict(
        mode=mode, name=run_name.strip(), dataset=path.stem, pairs=pairs, tests=tests,
        judges=[dict(j) for j in live_judges] if mode == "live" else list(names),
        delay=delay, sampling=sampling, seed=seed if random_draw else None)
    st.switch_page("views/experiment_runner.py")
