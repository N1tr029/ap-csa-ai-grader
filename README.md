# AP CSA AI Grader

A local, reproducible research prototype for the CS 4824 capstone question:

**Can a small local language model reproduce official AP CSA rubric scores automatically?**

The current grading workflow makes nine rubric-point decisions and adds the score automatically. The original pilot below also produced justifications, self-reported confidence and a review flag; those historical outputs are preserved. It never executes submitted Java. Model inference is restricted to loopback; cloud models and redirects are rejected. No API key is needed.

## Measured pilot result

The frozen Qwen3 4B evaluation completed all 18 predictions: nine held-out responses under each of two prompt conditions. Both conditions matched **1 of 9 total scores**. Adding the AP scoring policy improved point accuracy from **58.0% to 66.7%** and reduced mean absolute score error from **3.78 to 3.00 points out of 9**. These selected public samples do not establish reliable automatic grading.

The confidence/review heuristic also failed: **5 of 6 unflagged AP-policy predictions had incorrect total scores**. A high self-reported confidence value is not a validated reason to trust the grade.

- [Interactive results viewer](runs/evaluation-v1.3/index.html)
- [Measured findings and draft thesis](reports/pilot_findings.txt)
- [Structured summary and class-survey entry](reports/pilot_summary.json)
- [Score comparison](reports/figures/score_comparison.png)
- [Rubric-point decisions](reports/figures/rubric_decisions.png)

## Current automatic-scoring work

The latest completed supervised Qwen run scored **3/10 exact totals**, below the user-accepted 7/10 target. Its matched base also scored 3/10. The prior 4/10 fallback stays selected. The [evidence findings](research/round-14b-findings.txt) and [full criterion/code audit](research/round-14b-point-evidence.txt) document the errors; further experiments wait for user direction.

The current selected profile is recorded in `research/current_grader.json`. The failed penalty experiment was rolled back at the user’s request. `./grade-current` runs the measured point-only base-model fallback; a direct official-rubric-only comparison is running on the same ten responses. Its inputs use the original question, scoring rules and student code. The user has now authorized training local Qwen on 342 official College Board point awards, with the same ten validation responses kept out of training. The grading procedure still has no independent penalty stage. Neither version has met the accuracy target.

The [current MLX experiments](research/README.md) target **fully automatic scoring with 90% exact agreement with College Board's published scores**. No teacher signoff is required by this workflow. The expanded development corpus contains 45 eligible official responses from 2021, 2022, 2024, and 2025, with three unresolved scan exclusions recorded separately before inference; the 2023 test responses and scores remain held out (a limited accidental topic excerpt is disclosed in the research protocol), and **2026 stays sealed** for the later trial. The target has not been reached yet.

The original pilot and milestone materials below preserve their historical results. The original Ollama commands reproduce that pilot; the new automatic binary grader and local training commands are documented in the research directory.

## Run on this Mac

The official Ollama 0.40.12 CLI lives in `~/Library/Caches/csa-grader/ollama-0.40.12`; model files live in `~/Library/Application Support/CSA Grader/models`. Keeping these large runtime assets outside the school folder avoids syncing them with project documents. The default is Qwen3 4B, about 2.5 GB. Runtime binaries occupy about 633 MB. No cloud service is enabled.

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
