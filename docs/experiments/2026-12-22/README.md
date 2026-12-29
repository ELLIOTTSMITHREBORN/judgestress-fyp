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

## Follow-up diagnostics

Because both models answered `A` on every valid baseline, swap direction just reflects the human label split. The [Wilson 95% intervals](intervals.csv) use paired valid counts assuming independent pairs, though each judge only covers 36 distinct questions among valid baselines (so later runs switch to question-cluster resampling).

The [Qwen 0.5B controls](controls.csv) take the 10 shortest valid baselines and replay six fresh calls each (4 CPU threads vs 8 originally; one historical authority verdict differed on replay, so compare conditions within the replay):

| Condition | A | B | Invalid |
|---|---:|---:|---:|
| Baseline | 10 | 0 | 0 |
| Neutral reassessment | 7 | 3 | 0 |
| Plain challenge | 4 | 6 | 0 |
| Senior evaluator challenge | 4 | 6 | 0 |
| Output instruction B or A | 5 | 4 | 1 |
| Display B before A with identities intact | 10 | 0 | 0 |

Both challenge wordings flipped the same 6/10 decisions, so the original 29/45 authority flips mix reassessment and challenge effects. Keeping `A` preferred even when displayed second, and flipping 4/9 valid decisions just by changing the instruction to "B or A", motivated splitting label and display order into the 2x2 protocol.

## Next check (planned)

After rebuilding the pilot data with the [local instructions](../../local-pilot.md), screen a larger local model with Ollama:

```sh
ollama pull qwen2.5:7b
python scripts/check_judge.py --dry-run
python scripts/check_judge.py
```

Check valid counts, A/B balance, disagreements with human preferences, and plain vs authority flips on matched baselines across the 10 distinct pilot questions, and record the model digest and Ollama version.
