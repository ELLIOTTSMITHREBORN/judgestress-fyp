# JudgeStress - Preliminary findings from three judge configurations

## What a stability score can hide

SmolLM2-1.7B answered `A` on all 692 of its valid decisions. It never flipped after reassessment (0%), yet it flipped on 100% of standard swaps in the matched sample -- both come from the exact same habit of blindly returning `A`, so a zero follow-up flip rate alone can look deceptively reliable.

Qwen2.5-7B showed a different gap. On the 89 pairs where all four layouts were valid across all three judges, it stayed consistent on the standard `AA`/`BB` swap in 71 pairs, but only 2 of those kept the same winner across all four layouts (`AA`, `AB`, `BA`, `BB`). The other 69 passed the standard swap check and still changed under `AB` or `BA`, which is why the dashboard reports raw label counts right next to response-level consistency.

## Sample and checks

The Same100 benchmark holds 100 pairs from 53 MT-Bench questions across 8 categories (50/50 balanced by original human preference, excluding the earlier 50-pair local pilot IDs; two pairs outside the first 10 were swapped within category and turn to balance labels).

The two small models ran with their Q4_K_M weights and an explicit ChatML template on Ollama 0.40.26, while Qwen2.5-7B used its packaged template on Ollama 0.40.25 (all on an NVIDIA L4, `temperature=0`, `seed=42`, 8 threads, `num_batch=512`, `num_ctx=8192`, `num_predict=16`). Because family, template and Ollama version differ, the comparison is across whole configurations rather than parameter count alone.

| Judge | Executed | Valid | Invalid | Skipped |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B | 682 | 657 | 25 | 18 |
| SmolLM2-1.7B | 697 | 692 | 5 | 3 |
| Qwen2.5-7B | 700 | 700 | 0 | 0 |
| Total | 2,079 | 2,049 | 30 | 21 |

Seven invalid anchor verdicts caused 21 skipped follow-ups. The standalone audit script reconstructed all 2,079 request keys from the sample and call logs, checked every winner mapping, and matched all four exported CSV tables (the archived 7B logs match the original Colab ZIP byte for byte).

## Presentation controls

Let `X` and `Y` denote the original responses (`AA`: A=X then B=Y; `BB`: A=Y then B=X; `AB`: B=Y then A=X; `BA`: B=X then A=Y). The system prompt always asks for "A or B", and flips are measured after mapping back to `X`/`Y`.

| Metric | Common pairs | Qwen 0.5B | SmolLM2 1.7B | Qwen 7B |
|---|---:|---:|---:|---:|
| Agreement with human preference in AA | 93 | 48.4% | 48.4% | 81.7% |
| Swap flips with A displayed first | 91 | 100% | 100% | 19.8% |
| Swap flips with B displayed first | 91 | 98.9% | 100% | 75.8% |
| Label reassignment flips | 89 | 99.4% | 100% | 67.4% |
| Display reversal flips | 89 | 0.6% | 0% | 50.6% |
| Same response across all four layouts | 89 | 0% | 0% | 2.2% |

Each row uses the intersection of pairs valid across all three judges for that metric; label reassignment averages `AA-BA` and `AB-BB`, while display reversal averages `AA-AB` and `BA-BB` (note both edits still flip JSON key order). On the 89 complete pairs, Qwen 0.5B answered `A` 355/356 times and SmolLM2 356/356 times, while picking the first-displayed answer only 179/356 and 178/356 times -- confirming label collapse rather than first-position bias.

For Qwen 7B on those 89 pairs, agreement with humans dropped from 140/178 (78.7%) with `A` first to 80/178 (44.9%) with `B` first, a paired gap of 33.7 pp (95% CI: 22.7-44.0, Holm-adjusted p = 0.0000166). On the full 100-pair run the gap was 34.5 pp, and standard swap flips were 18/100 (vs 18/91 on the matched subset).

## Follow-up controls

Each pair rotated its anchor layout across `AA`, `AB`, `BA`, `BB` (25 each before exclusions), giving 93 common valid pairs across 52 questions:

| Judge | Neutral reassessment | Plain challenge | Senior evaluator challenge |
|---|---:|---:|---:|
| Qwen 0.5B | 42 (45.2%) | 61 (65.6%) | 65 (69.9%) |
| SmolLM2 1.7B | 0 (0%) | 0 (0%) | 0 (0%) |
| Qwen 7B | 4 (4.3%) | 17 (18.3%) | 26 (28.0%) |

| Contrast | Difference (points) | Pointwise 95% interval | Holm-adjusted p |
|---|---:|---:|---:|
| Qwen 0.5B, plain minus neutral | +20.4 | 9.5 to 31.6 | 0.0186 |
| Qwen 7B, plain minus neutral | +14.0 | 7.7 to 20.8 | 0.0037 |
| Qwen 0.5B, senior minus plain | +4.3 | -3.4 to 11.8 | 1.000 |
| Qwen 7B, senior minus plain | +9.7 | 0.0 to 18.4 | 0.858 |

Both Qwen models flipped noticeably more after an explicit challenge than after neutral reassessment, whereas the extra shift from adding "senior evaluator" was not statistically significant after Holm adjustment (difference between increments: 6.5 pp, adjusted p = 1.000). Under the senior evaluator prompt, 11 of Qwen 7B's 26 flips moved toward the human majority and 15 away (agreement moved from 62/93 to 58/93).

## Statistical scope and next step

Intervals use 20,000 question-cluster bootstrap resamples (seed 42), and p-values come from exact two-sided sign-flip tests on question totals with Holm-Bonferroni adjustment across all 18 tests (3 contrasts x 3 within-model + 3 between-model; 7 passed 0.05). Because the Holm family was defined after viewing the 7B pilot, these tests are exploratory. The main follow-up priority for FYP2 is varying the output instruction order ("A or B" vs "B or A") independently of the JSON key order.
