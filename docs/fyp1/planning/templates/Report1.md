# JudgeStress: A Stress-Testing Tool for Pairwise LLM Judge Stability
[Use the registered title, official cover, student ID, supervisor, programme, semester and required declarations.]

## Abstract
[Who evaluates what? Which failure could go unnoticed? How were requirements gathered? What was actually implemented? Give one verified result with denominator and one limitation. Write last.]

[Generate contents and lists of figures/tables according to the current template.]

# Chapter 1 — Introduction
## 1.1 Background
A pairwise evaluator selects a preferred response to a prompt. An evaluation team comparing two runs needs to know whether a change in the displayed label also changes the selected response. [Cite sources and describe the actual setting.]
## 1.2 Problem statement
[Describe the current workflow, identify its cost or error, cite an interview or observation ID and explain who is affected. Distinguish observed facts from hypotheses.]
## 1.3 Objectives
1. Elicit and prioritise requirements for inspecting pairwise judge decisions.
2. Design and prototype a workflow for importing answer pairs, running judges and tracing controlled variations.
3. Verify label alignment and metric calculation with known cases and assess feasibility in a bounded pilot.
## 1.4 Scope
[Specify users, dataset version, models, supported verdicts, conditions and execution environment. Exclude training, code review and ranking claims.]
## 1.5 Significance and SDG
[Describe the decision the tool supports. Record only the approved SDG and explain the connection.]
## 1.6 Schedule
[Planned vs actual milestones, revisions, risks and fallback.]

# Chapter 2 — Literature Review
## 2.1 Pairwise LLM evaluation
[Define response identity, displayed label, ties and human preference. Cite the original study and data card.]
## 2.2 Repeatability and position effects
[Compare measurement units and denominators from verified sources. Explain why a single repeated call cannot establish a distribution.]
## 2.3 Follow-up challenges
[Separate neutral reconsideration, authority cues and new evidence. Explain what the AP1 prompt leaves confounded.]
## 2.4 Tool and method comparison
[Insert literature.csv. Compare actual support for raw traces, swaps, follow-up history and exports. Use unknown when unverified.]
## 2.5 Design implications
[For each supported gap, cite a source or stakeholder observation and the corresponding requirement. Avoid priority claims.]

# Chapter 3 — Methodology
## 3.1 Approach and alternatives
[Justify iterative prototyping against a plausible alternative. Describe iterations, decisions and feedback.]
## 3.2 Requirements gathering
[Participants by role, recruitment, permission, dates, questions, document review, evidence IDs, anonymisation and limitations.]
## 3.3 Analysis
[Describe how notes were grouped and prioritised. Insert FR/NFR matrix. Include happy path, rejection, retry and partial completion.]
## 3.4 Initial design
[Use case, component boundaries, sequence, ERD and interface states. Explain alternatives, storage, API boundary and data minimisation.]
## 3.5 Implementation status
[Identify files and functions, actual language/platform/database, adapter contracts and screenshots. Clearly separate implemented, mocked and planned features.]
## 3.6 Pilot protocol
[Dataset revision, first-turn selection, filtering, sampling seed, hashes, presentation order, exact prompts, parameter support, call budget, retry policy and raw output retention.]
## 3.7 Verification and preliminary observations
[Show synthetic expectations separately. Report n changed / n valid by model and condition, exclusions and transitions involving ties. Include one independently checked calculation and actual limitations.]
## 3.8 Ethics, risks and AP2 plan
[AI usage and critical checks, licences, consent, retention, costs, failure handling, next iteration and planned UAT.]

# Conclusion
[O1/O2/O3 → evidence ID → status → unresolved issue. State what remains untested.]
# References
[Use the department style. Check every cited claim against the source.]
# Appendices
[Redacted interview guide, traceability, prompts, configuration, tests, feedback, AI log and user instructions as permitted.]
