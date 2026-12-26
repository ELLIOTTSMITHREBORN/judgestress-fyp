# JudgeStress

A stability testing tool for LLM-as-a-Judge evaluations (UM FSKTM FYP, WIA3002).

Given pairwise comparisons with human labels, JudgeStress asks a judge model for a verdict,
then perturbs the interaction (labels, display order, neutral re-ask, follow-up challenges)
and measures how often the judge flips, and whether flips move toward or away from the human label.

## Quick start

Install [Python](https://www.python.org/downloads/) 3.10 or later, download this repository,
and double-click `start-windows.bat` or `start-mac.command`. The first start installs the
dashboard into `.venv` and needs internet. Later starts open it directly. Keep the window
open while you use the dashboard; close it to stop.

If macOS blocks the file, run `bash start-mac.command` in Terminal from this folder.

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
pip install -e ".[dev]"
```

## Data

Main dataset: [MT-Bench human judgments](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments)
(Zheng et al., 2023). Data files are not committed; download them:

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

```
src/judgestress/   tool code, one package per module
scripts/           data download and one-off helpers
experiments/       experiment configs (YAML)
docs/              requirements, design, logbook
data/              local data (git-ignored)
tests/             unit tests
examples/          hand-written demo pairs
```

## FYP1 pilot

From the repository root, with the virtual environment active:

```bash
pip install -e ".[dev,judges,ui]"
python scripts/run_pilot.py
python -m streamlit run src/judgestress/ui/app.py
```

### Dashboard

The last command opens the dashboard at http://localhost:8501. Run it from the repository
root so that `.streamlit/config.toml` applies (it limits access to this machine).

| Page | What it does |
|------|--------------|
| Overview | Project summary and experiment history |
| Dataset Manager | Import JSONL or MT-Bench, preview, filter, save a subset |
| Experiment Setup | Dataset and scale, judges, protocol, number of requests |
| Experiment Runner | Start or stop a run, progress, failure log |
| Results Explorer | Import finished results, compare models, layouts and follow-ups, inspect cases, export |

To rehearse without a model or a download, keep the bundled `demo_pairs` dataset and
**Offline demo** mode. Those 16 pairs are hand-written and the judges are scripted, so the
numbers are not findings. For real models choose **Live models**, add a judge and press
**Test** first. A typed API key stays in memory for the browser session and is never
written to disk.

### Show the finished experiment

1. **Results Explorer**, *Import completed results*: choose the ZIP that the Colab notebook
   saved. No model or network is needed. Each verdict is checked against the call log, and
   the reported tables are compared with values recomputed from the raw verdicts.
2. The ZIP has no conversation text. To see it in the **Case Inspector**, open **Dataset
   Manager**, *Import data*, *MT-Bench human judgments* once. Text is shown only if the
   prompts rebuilt from it match the hashes in the call log.

A ZIP exported by the dashboard, or a ZIP of a local pilot folder with manifest.json and
verdicts.jsonl, can be imported in the same way.

### Protocols

New runs use `layout-2x2-v1` by default: four layouts and three follow-ups, seven verdicts
per pair. `binary-v1` is the first pilot's protocol. Both are described in
[protocol and limitations](docs/fyp1-protocol.md).

A run continues if you switch pages or close the tab, but ends with the Streamlit process.
Only one dashboard run is active at a time. Stopping keeps the finished requests.
The dashboard and the CLI share `judgestress.runner` and see each other's runs.

### Command line

Without `--live`, the runner uses the test fixture and an offline judge that always
chooses the first position. After merging votes and dropping ties, the one remaining
pair should flip on swap only. This checks the implementation, not any model.

For real runs, create the processed pilot set as above. Replace the empty judges
list in `experiments/fyp1_pilot.yaml` with installed model IDs. Set environment
variables in your shell (.env is not automatically sourced). Ollama uses
`OLLAMA_HOST` without /v1 and its native API, with a fixed context length of 8192 so that
long prompts fail visibly instead of being cut. For an OpenAI-compatible endpoint, including vLLM,
use provider openai and set `OPENAI_BASE_URL` including /v1. The default is the
hosted OpenAI API. Set `OPENAI_API_KEY` only for the intended endpoint.
Check where prompts will go and any billing before using live mode.

```bash
python scripts/run_pilot.py --live --limit 1 --protocol layout-2x2-v1
```

Inspect that run first. Remove the limit override to use the configured sample count.
With `binary-v1`, each judge receives one baseline and one request per configured test per pair.
Add `neutral` to the tests list for a matched re-ask. Both follow-ups branch
independently from the baseline. Runs are serial, without retries.
Runs are stored in results/. Each has a manifest, status.json, private
verdicts.jsonl containing conversations, and summary.csv. Do not publish the raw
logs. See [protocol and limitations](docs/fyp1-protocol.md).

For the CPU-only two-model execution and the independent journal auditor,
see [local pilot instructions](docs/local-pilot.md).
