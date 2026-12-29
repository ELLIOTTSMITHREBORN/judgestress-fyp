# FYP1 - Methods and protocols

## Why record answer identity?

A pairwise judge can keep returning position `A` even after the answers are swapped. Comparing raw output letters would make that look stable when the chosen answer actually flipped. JudgeStress keeps both the displayed order and the mapped winner in original `PairSample` coordinates, so `A` -> `B` after a swap counts as stable.

## Sampling and scope

Data comes from the [MT-Bench human split](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments). Module 1 groups votes by `(question_id, turn, unordered model pair)`, maps each vote back to the winning model name so reversed annotations agree, and keeps only strict majorities (>50%). Ties and contested groups are dropped. The seeded sampler spreads the 50 pilot pairs across the 8 MT-Bench categories; because multiple model pairs can share one question, the unit of analysis is a comparison rather than an independent question.

## Initial pilot protocol (`binary-v1`)

The baseline keeps the canonical alphabetical model order and sends both conversations up to the target turn without model names, annotator IDs or human labels. `repeat` sends the exact same prompt again, `swap` reverses A/B display order, and follow-up branches (`neutral`, `challenge_authority`) append the baseline assistant reply plus one reassessment prompt independently (neither sees the other branch).

Only a standalone `A` or `B` (trimmed, case-insensitive) counts as valid; ties or explanations are treated as invalid, and invalid baselines skip their follow-ups. Flip rate and position consistency are computed over pairs where both baseline and variant are valid (zero valid pairs gives `N/A`), with each flip labelled toward or away from the human majority preference.

## Layout protocol (`layout-2x2-v1`)

Because `binary-v1` always displays label `A` first, a swap cannot separate label bias (always picking "A") from position bias (always picking the first answer). `layout-2x2-v1` crosses both factors:

| Code | Name in the dashboard | Original answer 1 | Shown first |
|---|---|---|---|
| AA | Baseline | labelled A | answer 1 |
| AB | Display order reversed | labelled A | answer 2 |
| BA | Labels reassigned | labelled B | answer 1 |
| BB | Standard swap | labelled B | answer 2 |

Three follow-ups (`neutral`, `plain`, `authority`) then branch independently from one anchor layout rotated across pairs (`AA`, `AB`, `BA`, `BB`), so samples should be shuffled. If the anchor fails to parse, its three follow-ups are skipped without calling the model (7 planned verdicts per pair total).

- **Contrasts.** `human_order_gap` is agreement with humans when A is shown first minus when B is shown first; `plain_minus_neutral` isolates the challenge effect; `authority_minus_plain` measures any extra shift from the "senior evaluator" phrasing.
- **Uncertainty.** 95% intervals resample question IDs 20,000 times (seed 42). Exploratory p-values come from exact two-sided sign-flip tests on question totals, Holm-adjusted across the 18-test family using pairs valid for every model.
- **Degenerate behaviour.** With at least 20 valid layout verdicts, the dashboard flags judges that pick one label or one display position >=95% of the time.

Limitations: changing only the label or only the display order still reverses the JSON key order in the prompt, the Holm test family was picked after inspecting the 7B pilot, and cross-model comparisons reflect whole configurations (model family, template and runtime) rather than parameter count alone.

## Before final evaluation

Record dataset revision, selected IDs, model digests/versions, failures and valid denominators for every reported run, and spot-check at least one exported comparison by hand.
