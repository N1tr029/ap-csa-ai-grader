## December 8, 2026 final report

[Read the final report](deliverables/final-report-dec09/AP_CSA_Final_Report.pdf) · [Class-survey contribution](deliverables/final-report-dec09/AP_CSA_Class_Survey_Contribution.pdf) · [Complete project index and downloads](deliverables/final-report-dec09/README.md)

The final system combines JEV with selected exam-specific rubric checks. Figure 1 compares individual point decisions with complete response scores; Table 1 shows results by 2023 question.

| Report evidence | Saved metrics | Matching points | Correct totals |
| --- | --- | --- | --- |
| Figure 1: synthetic JEV | [Baseline JSON](deliverables/final-report-dec09/synthetic-baseline-metrics.json) | 526/576 (91.32%) | 52/64 |
| Figure 1: synthetic + frozen v3 checks | [Frozen v3 JSON](deliverables/final-report-dec09/synthetic-v3-metrics.json) | 574/576 (99.65%) | 62/64 |
| Figure 1 and Table 1: original 2023 trial | [Original JSON](deliverables/final-report-dec09/original-2023-metrics.json) | 93/108 (86.11%) | 3/12 |
| Figure 1 and Table 1: configured 2023 replay | [Replay JSON](deliverables/final-report-dec09/configured-2023-replay-metrics.json) | 107/108 (99.07%) | 11/12 |

Synthetic labels are AI-created and still need independent human review. The 2023 checks were developed after official scores were reviewed, so 99.07% is a known-sample replay result, not new-answer accuracy. Fourteen errors were corrected without regressions on these samples. Cross-model generality remains untested.

[Download the full December workbench](deliverables/final-report-dec09/AP_CSA_December_Workbench.zip?raw=true) or the [compact record and editable LaTeX](deliverables/final-report-dec09/AP_CSA_Project_Record.zip?raw=true). The full archive contains 738 files, including saved requests, outputs, source code, source PDFs, freezes and a SHA-256 manifest. Credentials and model weights are excluded.

### Historical October milestone record

The sections below preserve the October record. Their statements that the 2023 samples were unopened describe that earlier date; the December trial and configured replay above are the current results.

---

# AP CSA AI Grader

An automatic rubric-grading research prototype for CS 4824. It takes an official AP CSA question and literal Java, makes one decision per rubric point, and adds the awards in Python. Student code never executes.

## Latest measured result; current submission revision 3

The user-authorized hosted **JEV 1.14.0** integration is working. A frozen candidate scored **4/9 exact published totals**, **75/81 correct point decisions (92.6%)**, and zero invalid outputs on the separate 2019 Q2-Q4 check. All nine predictions were committed before opening reference labels. This does not establish reliable exam grading.

On ten already-known 2022 responses, three disclosed profiles scored 4/10, 5/10 and 5/10 exact. Fitting one shared probability threshold of **0.36** to the same known labels produced **7/10 exact, 83/90 points**. This is **training replay / same-data threshold fitting**, with two matching totals hiding cancelling point errors. It is not independent accuracy or fresh inference. No JEV weight training occurred.

- [Current poster, report, video, script and submission instructions](deliverables/v3-proposal-feedback-2026-10-30/README.md)
- [Frozen separate-check metrics](runs/jev-frozen-transfer-v1-2019/metrics.json)
- [All six remaining point disagreements](runs/jev-frozen-transfer-v1-2019/point-evidence.json)
- [Every threshold tried on the known cohort](research/jev-known-threshold-fit.json)
- [Frozen candidate and source identities](research/jev-frozen-transfer-candidate-v1.json)

Revision 3 adds the proposal connection and the professor's advice to preserve enough exams for evaluation. It includes a 2:03 captioned walkthrough, Contributions section, and updated individual discussion checklist. The model, thresholds and measured results are unchanged; previous submissions remain historical.

## Run the experimental hosted grader

`./grade-jev` uses only the official TypeSafe API. It sends the supplied Java to that provider. Store a key in `TYPESAFE_API_KEY` or the protected mode-0600 local credential file under `~/Library/Caches/csa-grader/credentials/typesafe-api-key`; never put a key in the repository or command history. The key used in this session is already stored outside Git.

```sh
./grade-jev --list-questions
./grade-jev --question 2019-q3 --response student.java --preview
./grade-jev --question 2019-q3 --response student.java --output /tmp/jev-new-grade
```

The new output folder preserves the exact request, transport attempts, raw response and `grade.json`. The frozen release and threshold are checked. Invalid/missing decisions have no guessed total. `rubric_total` excludes general deductions, which are not implemented. Input is prepared text; automated handwriting OCR is not implemented. The profile is an experimental automatic scorer, with the actual 4/9 separate result above; no teacher-signoff step is imposed.

## Local model and reserved data

The earlier measured 4/10 local point-only fallback stays available through `./grade-current`. The later BF16 Qwen continuation was found interrupted after a host reboot, with 340/432 updates recorded and all 18 saved adapter files finite. It produced no new accuracy result; the precise interruption cause is unconfirmed. No additional training loop or paid API experiment is queued by the deadline revision. See [research history and current state](research/README.md).

The 2019 nine-response references are now opened and consumed: later tuning must not call them an untouched project test. The registered 2023 student code/scores remain unopened, subject to the disclosed limited topic/policy excerpt incident. **All 2026 exam content stays sealed** for a separately requested final trial. Public model pretraining exposure is unknown.

## Historical original pilot

The original Qwen3 4B pilot and milestone files below are retained unchanged. They use local Ollama without an API key and had a different cohort/profile. Their review flags and teacher-review wording are historical, not requirements in the current automatic workflow. Both original prompt conditions matched 1/9 totals; AP policy improved point accuracy from 58.0% to 66.7%. [Original viewer](runs/evaluation-v1.3/index.html), [findings](reports/pilot_findings.txt).

## Run on this Mac

The official Ollama 0.40.12 CLI lives in `~/Library/Caches/csa-grader/ollama-0.40.12`; model files live in `~/Library/Application Support/CSA Grader/models`. Keeping these large runtime assets outside the school folder avoids syncing them with project documents. The default is Qwen3 4B, about 2.5 GB. Runtime binaries occupy about 633 MB. These historical Ollama commands use local inference; the separate JEV command above uses hosted inference.

For a fresh setup, run `python3 scripts/setup_local.py`. For the optional PDF and plotting tools, use `python3 scripts/setup_local.py --analysis`. It verifies the official runtime archive's pinned SHA-256 digest and macOS code signature and downloads the source PDFs. After starting the server, run `./scripts/pull_model.sh` to download the default model.

In one terminal:

```sh
cd ap-csa-ai-grader
./scripts/start_local.sh
```

In another terminal:

```sh
./csa-grader validate
python3 -m unittest discover -s tests -v
./csa-grader run --split development --output runs/development-v1.3
./csa-grader run --split evaluation --output runs/evaluation-v1.3
```

The CLI needs Python 3.10+ and uses only the standard library for inference, evaluation, and reporting. Successful predictions are reused only when model digest, runtime version, prompts, schema, settings, and seed match. Runs with changed dataset/settings require a new output directory. Failed model calls remain visible and may be retried by rerunning the same command.

Open a run's `index.html` to inspect scores and disagreements offline. Each run also contains `scores.csv`, `metrics.json`, `case_analysis.json`, a provenance manifest, saved blinded requests, and raw model outputs. Rebuild a report without inference:

```sh
./csa-grader report runs/evaluation-v1.3
```

## Grade a response

Put the full response, including all question parts, in a UTF-8 file. Choose the corresponding **2025** released question:

```sh
./csa-grader grade --question 2025-q1 --response student.java --output runs/manual/grade.json
```

Supported questions: Q1 DogWalker, Q2 SignedText, Q3 Round, and Q4 SumOrSameGame. The prototype does not grade unrelated assignments or issue official AP scores. Its purpose is to evaluate and inspect an LLM's rubric decisions, not assume those decisions are correct.

## Dataset and split

The corpus contains 12 publicly released, human-scored responses from the 2025 exam: three per question, each with nine point labels explicitly described in College Board's commentary. Official totals and extracted point-label sums are checked automatically.

- Development: all three Q1 responses.
- Evaluation: all nine Q2–Q4 responses; no question family crosses the boundary.
- Labels/commentary are stored separately from prediction inputs and are never included in model messages. Sample-letter headers are stripped from student code.
- `data/processed/manifest.json` records source URLs and SHA-256 digests. The original PDFs remain locally under `data/raw` and are ignored by Git.

To regenerate the processed corpus, install `pypdf>=6,<7` and Poppler (`pdftotext`), then run `python3 scripts/build_dataset.py`. If using `--analysis` setup, use `~/Library/Caches/csa-grader/python/bin/python scripts/build_dataset.py`. The script needs the six official PDFs listed in the manifest. Text extraction uses Poppler layout mode to preserve Java token order; a numbered criterion index is transcribed from the official scoring tables, and the full official decision rules are also supplied.

## Experimental comparison

Both conditions use the same model, student response, question, question-specific scoring rules, and strict JSON output schema.

1. `rubric_only`: the question-specific rubric.
2. `ap_policy`: the same inputs plus the general AP scoring and 2025 digital decision rules and an explicit reminder about non-penalized syntax issues.

This is a **prompt ablation**, not a comparison between two models. Human scoring is the reference standard. Parameters are fixed at temperature 0, seed 42, 12,288 context tokens, at most 3,200 output tokens, and `think=false`. The model digest, Ollama version, source hashes, prompts, and raw outputs are retained. Totals are calculated in Python from the model's point decisions rather than relying on model arithmetic.

Metrics: exact total-score agreement, within-one-point agreement, mean absolute error, signed error, quadratic weighted kappa, point accuracy/precision/recall, per-question breakdowns, and review coverage. The report highlights cases whose total score matches while their point decisions differ.

The fixed review heuristic triggers on any model review flag, minimum self-reported point confidence below 0.8, or disagreement between prompt conditions. It is not a calibrated confidence measure or validated deployment rule. Abstaining on every response produces 0% coverage and undefined accepted-case accuracy, not a perfect result.

## Limits and next work

- Nine evaluation responses are a small, selected, public sample clustered within three questions. No population-level reliability claim is supported.
- Public benchmark exposure cannot be excluded. Neither label separation nor a held-out study split establishes freedom from pretraining contamination.
- Point decisions within each response are dependent. Wilson score intervals are descriptive and do not account for question clustering.
- Negative and inconclusive results are valid findings; do not tune prompts on this evaluation set and then report it as untouched test data.
- Next: have teammates independently verify the extracted labels/code; expand to another year or new independently labeled responses; stratify syntax, algorithm, boundary, and unusual-valid-implementation errors; evaluate larger models and repeat stability with a fresh holdout.

## Sources

- [Official released question index](https://apcentral.collegeboard.org/courses/ap-computer-science-a/exam/past-exam-questions)
- [2025 questions](https://apcentral.collegeboard.org/media/pdf/ap25-frq-computer-science-a.pdf)
- [2025 scoring guidelines](https://apcentral.collegeboard.org/media/pdf/ap25-sg-computer-science-a.pdf)
- [Q1 samples](https://apcentral.collegeboard.org/media/pdf/ap25-apc-computer-science-a-q1.pdf), [Q2](https://apcentral.collegeboard.org/media/pdf/ap25-apc-computer-science-a-q2.pdf), [Q3](https://apcentral.collegeboard.org/media/pdf/ap25-apc-computer-science-a-q3.pdf), [Q4](https://apcentral.collegeboard.org/media/pdf/ap25-apc-computer-science-a-q4.pdf)
- [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs)
- [Qwen3 4B local model](https://ollama.com/library/qwen3:4b)

College Board material remains its authors' copyrighted work; this local corpus is for educational analysis. The prototype is not endorsed by College Board.

## AI-use disclosure draft

ChatGPT/Codex assisted with implementing the local inference adapter, source-data extraction, blinded prompts, output validation, evaluation metrics, tests, and results viewer. The team must inspect the source samples and labels, review the code, verify reported results, explain the experimental choices and limitations, and update this disclosure to reflect its actual use and members' contributions. No experimental result should be described as independently produced or reviewed by a team member unless that occurred.

## Development record

Earlier `runs/smoke`, `runs/development-v1.1`, and `runs/development-v1.2` are development diagnostics, not the final pilot. The initial PDF extractor reordered some Java tokens; Poppler fixed that. An older Qwen2.5-Coder 3B trial also produced poor grading and inconsistent reported totals. The final configuration uses Qwen3 4B, Python-calculated totals, bounded reason lengths, a larger token allowance, and raw-output preservation on truncation. Only development responses were used for these changes.

## Milestone status

The local grading prototype, source-data extraction, frozen prompt comparison, metrics, and review viewer are implemented. Automated tests cover the study contracts, output handling, sealed-exam checks, and inference reproducibility. The final saved pilot belongs under `runs/evaluation-v1.3`.

The Friday milestone materials are in [`deliverables`](deliverables/SUBMISSION_README.txt):

- [One-page poster PDF](deliverables/AP_CSA_Milestone_Poster.pdf), adapted from the class template with editable evidence.
- [NeurIPS report](deliverables/AP_CSA_Milestone_Report.pdf): three pages of content plus one references-only page.
- [Captioned video walkthrough](deliverables/AP_CSA_Milestone_Walkthrough.mp4), with disclosed synthetic narration, plus the script and subtitle file.
- [Team review and discussion notes](deliverables/Team_Review_and_Discussion.txt).
- [Editable Google Slides poster](https://docs.google.com/presentation/d/1UJaM1b0KQKJ-FzV53ssu5xV91lQ0xye81V9tuejnLkk/edit).

The local prototype and measured pilot are complete for this milestone. Independent team verification and the Canvas submission remain human steps. Hassan Ahmed coordinates implementation/evaluation, Shiraaz Sayeed owns source/rubric verification, and Kavi Ghandam owns error categorization and presentation review. These are assigned responsibilities, not a claim that independent checks have already happened.

The report also includes an explicitly post-hoc constant-score sanity check: the Q1 development median is 5. Predicting 5 for every evaluation response yields 1/9 exact, 3/9 within one, and MAE 1.78. It does not provide rubric feedback, but both prompts have greater MAE on this sample. Recalculate it with `python deliverables/source/repro/prepare_milestone.py . /tmp/csa-milestone-figures` (requires matplotlib).

Editable LaTeX source, compact figures, video source assets, and generation scripts are under `deliverables/source`. Compile `source/report/main.tex` with Tectonic or a standard LaTeX engine. Rebuild narration/video on macOS with `python deliverables/source/repro/build_walkthrough.py --assets deliverables/source/video-assets --output /tmp/csa-walkthrough` (requires Pillow, say, FFmpeg, and FFprobe).

To regenerate the figures, use `./scripts/figures.sh runs/evaluation-v1.3`. To regenerate the measured findings, use `python3 scripts/summarize_results.py runs/evaluation-v1.3`.
