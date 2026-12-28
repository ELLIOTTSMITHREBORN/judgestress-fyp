# FYP1 deliverables — 28 December 2026

This folder collects proposal-stage materials alongside the working Dashboard. Start with the repository root README for setup and the files below for research evidence.

| Folder | Contents |
| --- | --- |
| literature | Chapter 2, revised literature review and comparison matrices (PDF and editable Word) |
| design | Architecture, use cases, sequence diagrams, ERD; editable and report-ready formats |
| requirements | Baseline requirements index and earlier elicitation/RTM drafts |
| planning | AP1 planning document and editable templates; templates are not completed submissions |
| experiments | Same100 findings, portable notebook copies, numerical tables and audit scripts |
| prototype | Earlier interactive demo |

## Requirements baseline
The authoritative working definitions for this snapshot are [functional requirements](../functional-requirements.md) (25 FR) and [non-functional requirements](../non-functional-requirements.md) (9 NFR). The supplemental dashboard-requirements-index.csv preserves these definitions and acceptance checks. It does not declare full acceptance tests passed. The previous Requirements Specification and RTM (25 FR and 3 NFR) are retained as earlier drafts. Several IDs and acceptance checks differ. Reconcile those drafts and the use-case mapping with the baseline before final report submission.

## Reproduce or inspect evidence
Use Results Explorer > Import completed results with the original JudgeStress-Same100-Holm-results (1).zip from the private FYP1 package (original-deliverables/JudgeStress/ or its original folder). The original results archives are kept out of the repository. Expected: 2,100 planned; 2,079 calls; 2,049 valid; 30 invalid; 21 skipped. The standalone audit requires the exact pairs.jsonl from the private package; the audit README identifies the data source, licence and command. See the experiment findings for the scope and exploratory limitations.

Notebook copies under experiments/notebooks externalize embedded dataset text and the earlier 7B result ZIP. Original self-contained notebooks and their inputs remain in the private FYP1 package. The earlier Same100-Colab version and diagnostic archive are also retained in the private package only. Do not commit secrets, local raw conversation logs, model weights, or downloaded datasets. The private package also retains historical files and earlier experimental archives.

## Status
The literature, design and preliminary findings are work products for integration into the AP1 report. They are not a completed final submission or evidence of supervisor sign-off, stakeholder interviews, or full acceptance testing.
