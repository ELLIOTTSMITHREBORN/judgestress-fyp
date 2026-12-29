# JudgeStress non-functional requirements

WIA3002 - Academic Project I - Draft 2 - 25 December 2026

## Scope and evidence

These requirements describe how reliably, safely and efficiently an evaluator should be able to use JudgeStress on a single-user local installation of the [dashboard at b20558c](https://github.com/ELLIOTTSMITHREBORN/judgestress-fyp/tree/b20558ceb5360b517bfec91713ab2f5e18f5238f). The [functional requirements](functional-requirements.md) define what the evaluator can do.

**Must** identifies a proposed release criterion. **Should** identifies a quality target to review with the supervisor and collaborator. Numerical thresholds below are engineering proposals for AP1 review. **Existing support** lists relevant code or tests; **Pending** lists evidence still to record against a specific build.

## Quality requirements

### NFR-01 - Measurement integrity - Must

The system shall preserve answer identity and compute all reported metrics consistently across the case view, summary and exports. No invalid pair may be counted as stable or changed.

- **Acceptance AC-NFR-01.** Use four swap cases with known outcomes. Start each with display order AB and baseline A. In order BA, use replies B, A, A and an invalid reply. Assign human references A, B, A and B respectively. Require three valid pairs, one exclusion, two flips, one toward and one away, and position consistency of 1/3. Repeat with all replies invalid and require an undefined rate. Counts must match exactly. Allow only rounding to the displayed precision.
- **Existing support.** The perturbation engine maps positions to identities. The metrics module aggregates paired verdicts. See tests/test_protocol.py.
- **Additional evidence, 25 December.** The dashboard recomputed all 927 values in the three-model tables from the raw verdicts and matched them within 0.000001.
- **Pending.** Compare an independent hand calculation with the dashboard and both CSV exports.
- **Traces to** FR-03, FR-10, FR-12, FR-14-17, FR-22-25.

### NFR-02 - Reproducibility and traceability - Must

A saved run shall provide enough information to identify the selected samples, reconstruct each comparison and recompute its metrics without another inference request.

- **Acceptance AC-NFR-02.** Repeat seeded sampling twice on the same ordered input. Require identical ordered IDs and content hashes. Disconnect the inference service, reopen the run and recompute all six judge-condition summaries for the two-judge, three-perturbation profile. Require exact agreement on counts and agreement within 0.000001 on unrounded rates. Verify that the dataset revision or digest, sampling seed, judge identifiers, generation settings, condition names, prompt histories and code revision are recoverable from the saved evidence.
- **Existing support.** The dashboard runner records sample hashes and verdict histories. The separate pilot has a detailed manifest and an audit script.
- **Additional evidence, 25 December.** Runs now record dataset hash, sampling method and seed, Ollama model digest and quantisation, and generation settings. Rebuilding all 2,079 prompts of the three-model experiment matched the logged call hashes.
- **Pending.** Record the code revision in the manifest and verify complete provenance in the dashboard export before sign-off.
- **Traces to** FR-05-11, FR-14-18.

### NFR-03 - Failure isolation - Must

An individual model error shall not terminate unrelated comparisons or create a fabricated verdict.

- **Acceptance AC-NFR-03.** In separate runs, inject a timeout, HTTP 429, malformed response and ambiguous text into the first baseline of a two-pair fixture. Require an explicit non-success status in all four runs, zero dependent follow-up calls for that baseline, retained repeat and swap attempts, and normal completion of the second pair. Check that planned records reconcile with attempted and skipped requests.
- **Existing support.** The judge adapter configures a timeout. The engine records request errors and skips dependent branches after invalid baselines.
- **Pending.** Exercise the full fault matrix through the dashboard runner and retain the request counters.
- **Traces to** FR-08-14, FR-18.

### NFR-04 - Recovery and record preservation - Must

Stopping a run or reopening an interrupted run shall preserve completed records without duplication or a false completion status.

- **Acceptance AC-NFR-04.** Cancel after five completed scripted requests. Reopen the run and verify that all five records remain readable exactly once. In a separate disposable run, interrupt the process after five flushed records and append one incomplete JSON line. Restart the dashboard. Require all five intact records to remain accessible, no invented sixth verdict and no completed status for the interrupted run.
- **Existing support.** tests/test_runner.py covers cancellation, damaged logs and unfinished runs.
- **Pending.** Record the process-restart check and confirm that unaffected historical runs still open.
- **Traces to** FR-13, FR-16-18.

### NFR-05 - Credential protection and data handling - Must

The default dashboard shall be accessible only from the local machine. Authentication credentials shall be confined to the intended service and excluded from persisted or exported evidence.

- **Acceptance AC-NFR-05.** Start with the repository configuration and verify loopback binding. Use a unique dummy key with two mock endpoints. Require zero occurrences of the key in requests to the other endpoint, displayed errors, application logs, run files and extracted ZIP contents. In offline mode require zero inference-network requests. Before live execution, confirm that the evaluator can see the destination. The complete ZIP contains conversations and must be identified as such before download.
- **Existing support.** .streamlit/config.toml specifies localhost. The chat adapter restricts environment-key reuse. Setup and export views display data-handling notices.
- **Pending.** Run the dummy-key check on successful and failed requests with synthetic inputs.
- **Traces to** FR-06-08, FR-16-17.

### NFR-06 - Local responsiveness - Should

The dashboard shall remain responsive during routine local analysis of a 50-pair pilot.

- **Acceptance AC-NFR-06.** After one warm-up, measure 20 interactions per operation on the reference machine. The 95th percentile shall be at most 3 seconds to preview 50 processed pairs, 2 seconds to switch a results condition and 5 seconds to prepare a metrics CSV for a 400-record run. Measure from user action to visible completion or download readiness (19th sorted observation). Exclude inference, model loading and initial startup.
- **Existing support.** The dashboard separates experiment execution from results inspection.
- **Pending.** Benchmark all three operations.
- **Traces to** FR-04, FR-13-14, FR-16-17.

### NFR-07 - Learnability - Should

A first-time evaluator shall be able to complete the core offline workflow and explain a swapped verdict without assistance.

- **Acceptance AC-NFR-07.** Give five first-time evaluators the same task sheet and offline fixture. At least four must independently select a dataset, run a swap test, locate a changed case, identify the original winner before and after swapping, and export the summary within ten minutes each. Record task time, outcome and errors under anonymous participant IDs.
- **Existing support.** The five dashboard views cover the workflow; tests/test_ui.py exercises navigation and an offline run.
- **Pending.** Conduct a consented walkthrough.
- **Traces to** FR-04, FR-06-07, FR-10, FR-13, FR-16-17.

### NFR-08 - Portability - Should

The documented offline workflow shall run in clean Python 3.10 and 3.12 environments without GPU hardware or an API key.

- **Acceptance AC-NFR-08.** Install the declared development, judge and UI extras in each environment. Launch from the repository root, run the bundled scripted demonstration, open the results and export the summary. Require identical valid counts, exclusions and flips across both versions (ignoring timestamps and run IDs). Excludes the separate GGUF runner (Python 3.11+).
- **Existing support.** pyproject.toml declares Python 3.10 or later and optional dependency groups.
- **Pending.** Record clean-install logs and both exported summaries.
- **Traces to** FR-01, FR-06, FR-13-17.

### NFR-09 - Testability and regression control - Must

Core experiment logic shall be verifiable without live inference so code changes can be checked without model fees or access credentials.

- **Acceptance AC-NFR-09.** With dependencies installed, disable external network access, unset service credentials and run the automated suite twice against the same revision. Require zero failures and identical deterministic fixture summaries.
- **Existing support.** The repository includes dataset, protocol, runner and UI tests with local fixtures.
- **Pending.** Record both test runs on the dashboard revision.
- **Traces to** FR-01-05, FR-08-18.

## Verification record

For each check, record the requirement ID, Git commit, date, tester role, OS, CPU, RAM, Python version, dependency versions, input digest, expected outcome, measured outcome, evidence path and status (Pass, Fail, Blocked or Not run).

For NFR-06, document the reference machine before collecting timings and use one local browser session and fixed input for every repetition. For NFR-07, agree on the participant group, permission and task sheet before recruiting.
