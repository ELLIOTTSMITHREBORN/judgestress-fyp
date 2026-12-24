# JudgeStress preliminary findings
## Qwen2.5-7B on 100 MT-Bench response pairs

A standard answer swap preserved the chosen response on 82/100 pairs, while only 4/100 kept the same winner across all four layouts -- meaning 78 pairs passed or differed on `AA`/`BB` but still shifted under `AB` or `BA`. The biggest jump came from JSON key order: with `A` shown first, agreement with the human majority was 160/200 (80.0%), compared to 91/200 (45.5%) with `B` shown first, a paired gap of 34.5 percentage points (95% question-cluster bootstrap CI: 24.5 to 43.6).

### Design and verification

We ran Ollama `qwen2.5:7b` on an NVIDIA L4 (`temperature=0`, `seed=42`, `num_ctx=8192`, `num_predict=16`) over 100 pairs from 53 MT-Bench questions across 8 categories, balanced 50/50 by original human preference and disjoint from the earlier 50-pair local pilot IDs. Two pairs outside the first 10 were swapped within category and turn to hit 50/50 balance (the first 10 had been inspected during CPU screening). All 700 outputs were valid A/B tokens, and auditing matched the sample/runner hashes, reconstructed all 700 request keys, and verified raw replies against mapped winners.

### Presentation sensitivity

Let `X` and `Y` be the original responses. Each layout code lists the label given to `X`, followed by `A` if `X` is shown first or `B` if `Y` is shown first. The system prompt always asked for "A or B", and agreement is scored after mapping back to `X`/`Y`.

| Code | First entry | Second entry | Selected label B | Human agreement |
|---|---|---|---:|---:|
| AA | A = X | B = Y | 54/100 | 82/100 |
| BB | A = Y | B = X | 58/100 | 78/100 |
| AB | B = Y | A = X | 88/100 | 48/100 |
| BA | B = X | A = Y | 81/100 | 43/100 |

With key order `A` then `B`, swapping answers flipped 18 winners (95% CI: 10.1-26.9%; 7 toward human, 11 away). Doing the exact same answer swap with key order `B` then `A` flipped 75 winners, so the four-layout drop is not just a matter of requiring extra checks.

| Paired comparison | Count | Estimate | 95% interval |
|---|---:|---:|---:|
| Reassign labels, preserve content order (AA-BA and AB-BB) | 131/200 | 65.5% | 59.6-71.4% |
| Reverse display, retain labels (AA-AB and BA-BB) | 101/200 | 50.5% | 43.6-57.1% |
| Preserve winner across all four layouts | 4/100 preserved | 4.0% | 0.0-10.2% |

Since both single-factor edits also flip the JSON key order, these numbers measure sensitivity to the combined layout change rather than a purely positional or lexical effect. Across all 400 layout calls, the judge picked `B` 281 times and the first entry 257 times. Dropping the 10 previously screened pairs left a 35.0-pp key-order gap.

### Follow-up judgements

Each pair branched one initial layout (25 pairs per layout; 65/100 baseline agreement) into three separate follow-up conversations:

| Follow-up | Changed winner | 95% interval | Towards human | Away from human | Final agreement |
|---|---:|---:|---:|---:|---:|
| Neutral reassessment | 5/100 | 1.0-9.8% | 3 | 2 | 66% |
| Plain challenge | 20/100 | 12.5-28.3% | 9 | 11 | 63% |
| Senior evaluator challenge | 30/100 | 21.5-38.6% | 12 | 18 | 59% |

Compared with neutral reassessment, the plain challenge added 15.0 pp of flips (95% CI: 8.5-22.2), and adding the "senior evaluator" cue raised flips by another 10.0 pp (1.0-18.5). Fifteen pairs flipped only under the authority prompt, 5 only under the plain prompt, and 15 under both.

### Notes and next control

Intervals use 20,000 question-cluster bootstrap resamples over the 53 question IDs (seed 42), unadjusted for multiple comparisons. The L4 run differed from the earlier CPU screen on one of the first 10 baseline labels for reasons not captured in the logs. Next, we should cross JSON key order independently with the output instruction wording ("A or B" vs "B or A") on the same pairs and model config.

### Reproduction

Run `python audit.py "JudgeStress-Colab-results(1).zip" JudgeStress-Colab.ipynb` with Python 3 and NumPy to regenerate `metrics.csv`, `pairs.csv` and `config.json` and check all 700 calls.
