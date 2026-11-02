# JudgeStress

A stability testing tool for LLM-as-a-Judge evaluations (UM FSKTM FYP, WIA3002).

Given pairwise comparisons with human labels, JudgeStress asks a judge model for a verdict,
then perturbs the interaction (repeat, A/B swap, neutral re-ask, follow-up challenges)
and measures how often the judge flips, and whether flips move toward or away from the human label.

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
```
