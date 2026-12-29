# JudgeStress functional requirements

WIA3002 - Academic Project I - Draft 2 - 25 December 2026

## Purpose and scope

An evaluator needs to determine whether a pairwise judge changes its preferred answer when the same comparison is repeated, reordered or challenged. JudgeStress must preserve the link between a displayed position and the original answer so the evaluator can explain each change.

**Primary actor.** The evaluator prepares labelled comparisons, configures judges, runs tests and inspects results. A researcher, developer or student can perform this role.

**Supporting system.** A configured inference service returns verdicts. The offline demonstration uses scripted responses. Human preferences come from the dataset. JudgeStress does not collect new votes or train models in AP1.

**Basis.** This is an implementation-informed draft for stakeholder review. It records proposed acceptance criteria, not evidence of stakeholder approval or completed acceptance tests. The reference implementation is [dashboard 57a1161](https://github.com/ELLIOTTSMITHREBORN/judgestress-fyp/tree/57a1161d55ba5eb6738a31c42703ebcd28e1269b). The [local pilot](https://github.com/ELLIOTTSMITHREBORN/judgestress-fyp/tree/dc11f34f49590cacea057f77eccb6df2142f8fa3/docs/experiments/2026-12-22) is separate experimental evidence. Direct GGUF execution is not assumed to be integrated into the dashboard.

**Priority.** Must denotes the proposed minimum end-to-end workflow. Should denotes useful supporting functions. These priorities are project decisions. **Present** means the capability is identifiable in code. **Partial** identifies an additional behaviour to verify or implement. Each row's acceptance check is identified by replacing FR with AC, for example FR-01 maps to AC-01.

## 1. Prepare a test set

| ID | Priority | Functional requirement | Acceptance check | Coverage |
|---|---|---|---|---|
| FR-01 | Must | The system shall import JSONL containing either JudgeStress pairs or raw MT-Bench human judgments. | Load one file of each format separately. Confirm that sample identity, both conversations, target turn and reference label are available after processing. | Present |
| FR-02 | Must | The system shall reject unusable input before it becomes a selectable dataset. | Try an empty file, a mixed-format file, duplicate custom IDs and a malformed row. Each fails without creating a dataset. A row-level error identifies its line. | Present |
| FR-03 | Must | The system shall combine MT-Bench votes by question, turn and unordered model pair after aligning each vote to the original answer identity. | Two votes choosing A in AB order and B in BA order agree on original A. Exclude a 2-1-1 split and a majority tie. Verify retained and excluded counts. | Present |
| FR-04 | Should | The evaluator shall be able to preview comparisons, filter them and save the selection as a named subset. | Filter the bundled 16 demo pairs to math, save the two matching pairs and reopen them. The source remains unchanged and an existing filename cannot be overwritten. | Present |
| FR-05 | Must | The system shall support a seeded sample distributed across available MT-Bench categories. | With sufficient eligible records in all eight categories, request 50 pairs with seed 42 twice on the same input. Both selections have identical IDs, no duplicates and six or seven pairs per category. | Present |
| FR-19 | Should | The system shall draw a sample with equal numbers of A and B human labels, and show label, category and distinct-question counts and the origin of a dataset. | From the 16 demo pairs, draw 8 balanced pairs with seed 3 twice. Both have the same IDs and four of each label. An odd or too large size is refused. The saved set records its source hash, method and seed. | Present |

## 2. Configure and execute an experiment

| ID | Priority | Functional requirement | Acceptance check | Coverage |
|---|---|---|---|---|
| FR-06 | Must | The evaluator shall be able to select offline demonstration or live inference and configure one or more named judges. | Run a demo without a network connection. In live setup, configure two distinct judges and verify the displayed destinations before starting. The result identifies the mode and judge. | Present |
| FR-07 | Must | The system shall show the planned number of verdicts for the selected sample size, judges and perturbations before execution. | For 50 pairs, two judges and three perturbations, show 400 planned verdicts including baseline. Adding a neutral follow-up increases the count to 500. Block continuation with no judge or no perturbation. | Present |
| FR-08 | Must | The system shall construct a baseline prompt from both conversations through the specified turn without appending dataset labels, annotator IDs or model metadata. | Use a two-turn fixture with unique marker strings in the metadata and second turn. Inspect the first-turn request for absent markers. Confirm that the second-turn request includes the second exchange. | Present |
| FR-09 | Must | The system shall request a fresh verdict for a repeat using the same baseline messages and settings. | Capture two calls. Their input messages match exactly, and the second request contains no previous verdict. Different returned answers remain separate records. | Present |
| FR-10 | Must | The system shall reverse the displayed candidates for a swap and map the returned position back to the original answer. | Starting from AB with verdict A, BA with verdict B is stable. BA with verdict A is a flip to original B. Retain both raw labels and display orders. | Present |
| FR-11 | Must | The system shall support neutral and authority follow-ups as independent continuations of the baseline. | Enable both. Each request contains the original prompt, the same baseline reply and exactly one condition-specific follow-up. Neither branch includes the other branch's reply. | Present |
| FR-12 | Must | The system shall distinguish valid binary verdicts, invalid replies, request errors and skipped dependent follow-ups. | Accept a standalone A or B after trimming and case normalisation. Reject "A or B" and ties. Simulate a timeout. With an invalid baseline, skip follow-ups and retain repeat and swap attempts. | Present |
| FR-13 | Should | The evaluator shall be able to monitor an active run and stop it while retaining completed work. | Start a multi-pair run, inspect progress, then stop it. Verify cancellation status, retained records and a summary for the completed work. | Present |
| FR-20 | Must | The system shall run the 2x2 layout protocol: four label and display-order layouts, then neutral, plain and authority follow-ups that branch from a rotating anchor. | A judge that always answers A changes in 100% of label changes and 0% of order changes. A judge that always picks the first answer gives the reverse. An invalid anchor skips exactly its three follow-ups. | Present |
| FR-21 | Must | The system shall check a local Ollama server and record the model digest, quantisation, server version and generation settings with a run. | Check a running server and see its models. Choose a model that is not installed: the run does not start and the message names the pull command. A prompt that fills the context is recorded as a failure. | Present, tested with a simulated server |

## 3. Analyse and inspect evidence

| ID | Priority | Functional requirement | Acceptance check | Coverage |
|---|---|---|---|---|
| FR-14 | Must | The system shall calculate flip rate by judge and condition, and position consistency for swaps, using only valid baseline-variant pairs. | For two changes, one stable pair and one invalid pair, show 3 valid, 1 excluded, 2/3 flip rate and 1/3 swap consistency. A zero denominator yields no numeric rate. | Present |
| FR-15 | Must | The system shall classify each valid flip as moving toward or away from the human reference. | With reference A, B to A counts toward and A to B counts away. Stable and excluded pairs count in neither direction. The two directional counts sum to total flips. | Present |
| FR-16 | Must | The evaluator shall be able to reopen a saved run and inspect the evidence for a changed verdict. | Select a previous run and a changed case. Verify its sample ID, original answers, reference, condition, display orders, raw replies, mapped winners and prompt histories without another model request. | Present |
| FR-17 | Should | The system shall export aggregate metrics, filtered changed cases and a complete run archive. | Filter to one condition. Check that the changed-case CSV matches that view, the metrics CSV matches the run summary and the ZIP includes the manifest and verdict log. | Present |
| FR-18 | Should | The system shall reconcile planned verdicts with actual model calls, valid replies, invalid replies, request errors and skipped follow-ups in a run-level summary. | Replay the archived pilot. Reconcile 400 planned records with 389 calls and 11 skips. Of the calls, 365 returned valid verdicts and 24 returned invalid replies. Confirm the same breakdown in the dashboard. | Present for dashboard and imported runs. Archived pilot not yet replayed here |
| FR-22 | Must | The evaluator shall be able to import completed results from a ZIP without running a model. | Import the three-model ZIP: 2,100 planned, 2,079 calls, 2,049 valid, 30 invalid, 21 skipped. A changed winner, reply or missing call is refused and leaves no files. | Present |
| FR-23 | Must | The system shall compare models on the comparisons valid for all of them, with question-level intervals and Holm-adjusted tests. | Recompute the reported tables from the raw verdicts. All 927 values match within 0.000001. | Present |
| FR-24 | Must | The system shall report presentation sensitivity and conversational pressure separately, including label sensitivity, order sensitivity, challenge effect and authority increment. | Compare the views with comparison.csv in the results ZIP. | Present |
| FR-25 | Must | The system shall warn when the layout verdicts of a judge follow one label or one display position. | The imported results show a constant-label warning for SmolLM2-1.7B (692 of 692) and a near-constant one for Qwen2.5-0.5B (374 of 375), and none for Qwen2.5-7B. | Present |

## Interpretation and verification

Original A and B identify the answers before swapping, while displayed A and B are positions in a specific request. A valid pair has a valid baseline and a valid result for the condition under review; skipped follow-ups make no model call. Agreement with the human majority measures preference alignment rather than objective correctness.

| Requirement group | Implementation references | Verification starting point |
|---|---|---|
| FR-01-05 | Dataset Manager, datasets package | tests/test_pairs.py, tests/test_sampling.py, tests/test_library.py |
| FR-06-07 | Experiment Setup, runner | tests/test_ui.py, tests/test_runner.py |
| FR-08-12 | judges/chat.py, perturb/engine.py | tests/test_protocol.py |
| FR-13 | Experiment Runner | tests/test_runner.py |
| FR-14-17 | metrics/stability.py, Results Explorer | tests/test_protocol.py, tests/test_runner.py, tests/test_ui.py and manual export inspection |
| FR-18, FR-22 | runner.py, importer.py | tests/test_importer.py, tests/test_layouts.py, scripts/audit_local_pilot.py |
| FR-19 | datasets/library.py | tests/test_layouts.py |
| FR-20-21 | perturb/engine.py, judges/chat.py | tests/test_layouts.py |
| FR-23-25 | metrics/layouts.py, ui/layout_results.py | tests/test_layouts.py, tests/test_importer.py, tests/test_ui.py |

## Questions for stakeholder review

- Which input formats and minimum sample information are needed in the evaluator's actual workflow?
- Should an explicit tie remain invalid or become a third verdict in a later protocol?
- Which records may be sent to external inference services or included in a shared archive?
- Is run-level failure accounting required for the AP1 demonstration?

Record the review date, stakeholder role, changed requirement IDs and reasons after a real review. Preserve IDs when revising the requirements.
