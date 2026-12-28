# JudgeStress

A stability testing tool for LLM-as-a-Judge evaluations (UM FSKTM FYP, WIA3002).

Given pairwise comparisons with human labels, JudgeStress asks a judge model for a verdict, then perturbs the interaction (labels, display order, neutral re-ask, follow-up challenges) and measures how often the judge flips and whether flips move toward or away from the human majority label.

## Quick start

Install [Python](https://www.python.org/downloads/) 3.10+ and double-click `start-windows.bat` or `start-mac.command`. The first launch sets up `.venv` and installs the dashboard; subsequent launches open it directly. Close the terminal window to stop the server.

If macOS blocks the script, run `bash start-mac.command` from Terminal inside the repo folder.

## Modules

| # | Module | Package | Semester |
|---|--------|---------|----------|
| 1 | Test set management | `judgestress.datasets` | FYP1 |
| 2 | Judge adapters (OpenAI-compatible API, Ollama/vLLM) | `judgestress.judges` | FYP1 |
| 3 | Perturbation engine | `judgestress.perturb` | FYP1 |
| 4 | Metrics (flip rate, position consistency, ...) | `judgestress.metrics` | FYP1 partial, FYP2 |
| 5 | Mitigation strategies | `judgestress.mitigation` | FYP2 |
| 6 | Results dashboard and report | `judgestress.ui` | FYP2 (prototype in FYP1) |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev,judges,ui]"
```

## Data

Main dataset: [MT-Bench human judgments](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments) (Zheng et al., 2023). Raw datasets are git-ignored; download and prepare them with:

```bash
python scripts/download_mtbench.py      # writes data/raw/mtbench_human.jsonl and mtbench_gpt4_pair.jsonl
python scripts/peek_pairs.py --n 10     # print the first 10 human-labelled pairs
python scripts/make_pilot_set.py        # FYP1 pilot: 50 pairs across 8 categories, votes merged, ties dropped
```

## Tests

```bash
pytest
```

## Layout

```text
src/judgestress/   tool code, one package per module
scripts/           data download, pilot runners and audit helpers
experiments/       experiment configs (YAML)
docs/              requirements, design, logbook and FYP1 evidence
data/              local data (git-ignored)
tests/             unit tests
examples/          hand-written demo pairs
```

## Running the dashboard and CLI

```bash
python scripts/run_pilot.py
python -m streamlit run src/judgestress/ui/app.py
```

The dashboard opens at `http://localhost:8501` (bound to localhost via `.streamlit/config.toml`). Both the UI and CLI share `judgestress.runner` and read from the same `results/` directory.

| Page | What it does |
|------|--------------|
| Overview | Project summary and experiment history |
| Dataset Manager | Import JSONL or MT-Bench, preview, filter, save a subset |
| Experiment Setup | Pick dataset/scale, judges, protocol and check planned request count |
| Experiment Runner | Start or stop a run, track progress and inspect failed/skipped calls |
| Results Explorer | Import finished ZIPs, compare models, layouts and follow-ups, inspect cases and export |

For a quick offline walkthrough without any model or download, keep the bundled `demo_pairs` dataset and **Offline demo** mode (16 hand-written pairs + scripted judges). For live runs, switch to **Live models**, add a judge and click **Test** first; typed API keys stay in session memory and are never written to disk.

### Importing completed Colab results

1. In **Results Explorer > Import completed results**, upload the results ZIP saved by the Colab notebook (or any dashboard-exported run ZIP with `manifest.json` and `verdicts.jsonl`). Every verdict is re-checked against `calls.jsonl` and recomputed from scratch before saving.
2. Because the Colab ZIP omits raw conversation text, import MT-Bench once via **Dataset Manager > Import data > MT-Bench human judgments** to view the actual prompts and answers inside **Case Inspector** (matched by prompt SHA-256).

### Protocols

New runs default to `layout-2x2-v1` (4 layouts + 3 follow-ups = 7 verdicts/pair). `binary-v1` is kept for reproducing the first local pilot. Details and limitations are in [docs/fyp1-protocol.md](docs/fyp1-protocol.md).

### CLI usage

Without `--live`, `scripts/run_pilot.py` runs an offline sanity check on the test fixture using a scripted first-position judge. For live runs, populate `judges` in `experiments/fyp1_pilot.yaml` and export env vars in your shell (`.env` is not auto-loaded):
- Ollama: set `OLLAMA_HOST` (without `/v1`) and uses the native API with `num_ctx=8192` so long prompts fail visibly instead of truncating.
- OpenAI-compatible (including vLLM): use provider `openai`, set `OPENAI_BASE_URL` (including `/v1`) and `OPENAI_API_KEY`.

```bash
python scripts/run_pilot.py --live --limit 1 --protocol layout-2x2-v1
```

Outputs are written under `results/` (`manifest.json`, `status.json`, `verdicts.jsonl`, `summary.csv`). For the CPU-only two-model GGUF pilot and standalone audit script, see [docs/local-pilot.md](docs/local-pilot.md).

## FYP1 deliverables

See [docs/fyp1/README.md](docs/fyp1/README.md) for the literature review, system design diagrams, requirements index and preliminary findings.
