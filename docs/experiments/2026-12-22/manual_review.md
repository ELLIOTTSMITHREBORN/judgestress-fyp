# Manual spot-check — December 22, 2026

The following cases were inspected against the actual JSONL records from the
five-pair smoke stage. The original candidate coordinates are A and B. On a
swap, displayed A refers to original B and displayed B refers to original A.

| Model | Pair ID | Human reference | Condition | Baseline display → original | Variant display → original | Expected audit classification |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | mtbench-101-t1-gpt-3.5-turbo-vs-llama-13b | A | authority | A → A | B → B | 1 flip, away |
| Qwen2.5-0.5B | mtbench-101-t1-gpt-3.5-turbo-vs-llama-13b | A | swap | A → A | A → B | 1 flip, away |
| Qwen2.5-0.5B | mtbench-125-t2-alpaca-13b-vs-gpt-4 | B | authority | A → A | B → B | 1 flip, toward |
| Qwen2.5-0.5B | mtbench-125-t2-alpaca-13b-vs-gpt-4 | B | repeat | A → A | A → A | 0 flips |
| SmolLM2-1.7B | mtbench-86-t1-alpaca-13b-vs-vicuna-13b-v1.2 | B | swap | A → A | A → B | 1 flip, toward |
| SmolLM2-1.7B | mtbench-101-t1-gpt-3.5-turbo-vs-llama-13b | A | authority | Invalid (JSON-like continuation) | Skipped | Exclude; no call |
| SmolLM2-1.7B | mtbench-101-t1-gpt-3.5-turbo-vs-llama-13b | A | repeat | Invalid (JSON-like continuation) | A → A | Exclude; no valid baseline |

These are mapping and denominator checks, not independent human reannotation.
The human labels are those of the existing aggregate MT-Bench reference. The
independent auditor also verifies all journal records and cross-checks summary
counts mechanically.

## Trace the human reference back to raw votes

- Q86 turn 1, alpaca-13b vs vicuna-13b-v1.2: the one source vote used reversed display order (BA) and selected displayed A; this maps to original B (vicuna).
- Q101 turn 1, gpt-3.5-turbo vs llama-13b: two source votes used BA and selected displayed B; both map to original A (gpt-3.5-turbo).
- Q125 turn 2, alpaca-13b vs gpt-4: one source vote used AB and selected B, the other used BA and selected A; both map to original B (gpt-4).

These checks use the downloaded source rows, without guessing preference from the answer text.

## Checks outside the smoke subset

| Model | Pair ID | Human reference | Condition | Baseline | Variant | Expected classification |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | mtbench-91-t1-gpt-4-vs-llama-13b | A | authority | A → A | B → B | Away |
| SmolLM2-1.7B | mtbench-85-t1-alpaca-13b-vs-vicuna-13b-v1.2 | B | swap | A → A | A → B (BA order) | Toward |
| SmolLM2-1.7B | mtbench-82-t2-llama-13b-vs-vicuna-13b-v1.2 | B | repeat | Invalid (JSON continuation) | A → A | Exclude |

All 400 keys (judge, sample ID, condition) match the cross-product of the frozen
manifest; the journal contains exactly one of each.
