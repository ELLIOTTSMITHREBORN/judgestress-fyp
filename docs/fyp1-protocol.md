# FYP1 • Methods and prototype verification

## Why record answer identity?

A pairwise judge can keep selecting position A after the answers are swapped.
Comparing display letters would report agreement despite a change in the selected
answer. JudgeStress stores both display order and the corresponding original
PairSample label. A change from displayed A to displayed B after swapping is stable.

## Sampling and scope

The source is the [MT-Bench human split](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments).
Module 1 groups votes by question, turn and unordered model pair. It identifies
the winning model before combining votes, so reversed annotations agree when
they favour the same answer. A strict majority must exceed half of all votes.
Tie winners and contested groups are excluded. The seeded sampler distributes
the target of 50 comparisons across eight categories when data permit.
Different comparisons can share questions. The unit of analysis is a comparison,
not an independent question.

## Design and controls

The baseline uses the existing canonical model order, which is alphabetical.
The API receives the two conversations through the target turn, without separate
model, voter or human-label fields. A repeat sends the same prompt in a new
request. A swap changes only order. The authority challenge includes the original
assistant verdict and one follow-up. The optional neutral branch shares that same
history. Without a neutral control, a response to the challenge cannot be
attributed solely to the authority cue. Alphabetical baseline order and shared
questions limit interpretation. This custom binary protocol does not reproduce
the official leaderboard.

## Measurement

Only a standalone A or B, ignoring case and surrounding whitespace, is valid.
The judge is forced to choose. A tie is an invalid response in this pilot.
Invalid baselines prevent follow-ups. For each judge and condition, count a pair
only when both the baseline and the new verdict are valid. Report changes divided
by valid pairs, and the number excluded. Position consistency is the unchanged
fraction on swap. Zero valid comparisons produce a missing rate. Each binary
change either moves toward or away from the human majority. Neither direction
establishes objective correctness.

## Evidence still required

The offline test checks position mapping with a scripted first-position selector.
Before reporting model findings, record dataset revision, selected IDs, deployment
versions, failures, cost and valid denominators. Verify at least one exported
comparison by hand. Keep stakeholder observations separate from these software
checks. No live model measurements or stakeholder interviews are claimed here.
