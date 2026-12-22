# 2026-12-22 - completed AP1 local pilot

50 stratified MT-Bench human-judgment pairs across two local GGUF judges with four planned verdicts per pair (baseline, repeat, authority follow-up, swap). The 5-pair smoke subset is included once. Raw journals, source parquet, logs and report live in the private archive `JudgeStress-local-pilot-20261222.zip`.

All 400 planned records are present exactly once: 389 actual generation calls produced 365 valid A/B outputs and 24 invalid outputs, and 11 follow-up calls were skipped because their baseline did not parse. No transport or runtime errors occurred, and `scripts/audit_local_pilot.py` reproduced all 300 condition-vs-baseline rows in `summary.csv`.

| Judge | Repeat | Swap flip | Position consistency | Authority flip |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct Q4_K_M | 0/45 | 45/45 | 0/45 | 29/45 |
| SmolLM2-1.7B-Instruct Q4_K_M | 0/44 | 44/44 | 0/44 | 0/44 |

Qwen's authority flips split 14 toward and 15 away from the human majority label; swap flips split 19 toward / 26 away for Qwen and 18 toward / 26 away for SmolLM2. Every valid baseline and swap for both models returned displayed label `A`, which looks like constant first-position picking and causes canonical winners to flip on every swap.

Caveats: these are quantised small models with greedy decoding on `binary-v1`, where label `A` was always displayed first (confounding position with label) and the authority prompt adds a turn without a neutral control. At temperature 0, `repeat` only checks determinism, and shared MT-Bench questions mean the 50 pairs are not independent.

Experiment code commit: 0e78e1285853b7cde4e976382ef647c3d812d9c2.
