# AP CSA Grader: final report and December workbench

Hassan Ahmed, Shiraaz Sayeed and Kavi Gandham · December 8, 2026

[Final report (PDF)](AP_CSA_Final_Report.pdf) · [Class-survey contribution (PDF)](AP_CSA_Class_Survey_Contribution.pdf) · [Editable survey (Word)](AP_CSA_Class_Survey_Contribution.docx)

The report has five main pages in NeurIPS format, followed by acknowledgements and references. Figure 1 replaces the earlier paired-results table; the question-level comparison is now Table 1. Fonts and margins are unchanged.

![Paired point decisions and response totals](AP_CSA_points_vs_totals_figure.png)

Figure 1 compares JEV alone (hollow) with JEV plus exam-specific rubric checks (filled). Synthetic labels are provisional and AI-created. The configured 2023 result is replay after official-score exposure, not a fresh holdout. The sets are reported separately, with every attempted point counted.

## Every result points to its metrics

| Report item | Exact saved metrics copy | Counts and interpretation |
| --- | --- | --- |
| Figure 1: synthetic JEV | [Baseline JSON](synthetic-baseline-metrics.json), thresholds["0.36"] | 526/576 point decisions; 52/64 correct totals |
| Figure 1: synthetic + checks | [Frozen v3 JSON](synthetic-v3-metrics.json) | 574/576 (99.65%); 62/64 totals; AI-created labels awaiting independent review |
| Figure 1 and Table 1: original 2023 | [Original trial JSON](original-2023-metrics.json) | 93/108 (86.11%); 3/12 totals; new question families before matching checks |
| Figure 1 and Table 1: configured 2023 | [Configured replay JSON](configured-2023-replay-metrics.json) | 107/108 (99.07%); 11/12 totals; fourteen fixes and zero regressions on known samples |

Table 1 groups the two 2023 JSON files' case records by question. The linked JSON files are byte-for-byte copies of the originals; their original paths and hashes are recorded in [the figure provenance](paired-figure-provenance.json). The workbench ZIP retains those full original paths.

## Download and inspect the project record

- [Full December workbench ZIP](AP_CSA_December_Workbench.zip?raw=true): the four December research directories, source PDFs, literal inputs, saved requests/responses, code, freezes, prediction seals, figures and report sources. It includes a SHA-256 manifest and no credentials or model weights.
- [Compact project record and editable LaTeX ZIP](AP_CSA_Project_Record.zip?raw=true): open report_source/main.tex; the figure PNG and NeurIPS style are beside it. Includes a standalone numeric audit and checker tests.
- [Reusable class-survey table (PDF)](AP_CSA_Reusable_Result_Table.pdf).
- [Version-history verification](version-history-check.json): checked against saved freezes and all 108 replay decisions.

After extracting the full workbench, run python3 audit_saved_results.py from its root to reproduce the 2023 counts without network, credentials or new model calls. Historical live-inference scripts may need their original workspace paths and a separately configured provider; the archive README explains this boundary.

## What changed from the proposal

The planned GPT-4o/Claude comparison was not completed. Work shifted to JEV plus explicit rubric checks; cross-model generality remains untested. The 2019 checkers v3 and v4 and the later 2023 checkers v1/v2 are distinct version histories. “Consumed” examples have already been inspected during development and are no longer an untouched test.

Codex recreated Figure 1 from saved counts using ReportLab. No additional grading run was made for this report revision. The 99.65% synthetic result and 99.07% known-sample replay do not establish 99% accuracy on new student answers. Independent scoring and a fresh test of the configured exam are the next evidence needed.
