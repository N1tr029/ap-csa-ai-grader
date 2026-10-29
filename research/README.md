# Automatic AP CSA grading experiments

The goal is **fully automatic free-response scoring with at least 90% exact agreement with College Board's published scores**. Teacher signoff is not part of this grading workflow. Current results have not met that goal. A failed inference is recorded as a failure, not sent to a required human-review queue or silently counted as correct.

`benchmark_protocol.json` fixes the scoring target and data boundary. The 2023 published-score test keeps its student responses and reference scores held out: all four questions, samples A/B/C, 12 responses total; at least 11 exact matches are needed. The separate latest 2026 exam also stays sealed. The 2026 exam remains fully unopened. An off-target older-source search returned a brief 2023 Q3 topic summary and shared general-policy text before a candidate was frozen. No 2023 student code or reference scores were displayed or opened. This limited exposure is recorded in `protocol-incidents/2026-10-29-search-excerpt.json`; the eventual benchmark must disclose it and must not claim complete content blinding. The registered 12-response test is preserved. The excerpt is not used in training, contracts, prompts, or candidate selection. Prompt, training, and source-collection checks reject reserved years. No model or prompt should be tuned on the final test and then reported as untouched.

All 2025 material is now development data. The original `runs/evaluation-v1.3` and Friday poster/report/video preserve their historical results. Public model pretraining exposure cannot be ruled out by the project's split.

## Data and active experiments

The historical snapshot `data/development-multiyear-v2` contains **27 official responses and 243 point labels** from 2022, 2024, and 2025. Question-number 1-3 families supply **189 training points**; Q4 families supply **54 validation points**. The earlier 24-response snapshot is preserved unchanged for reproducing completed comparisons. Three 2022 Q2 samples were recovered from an accessible public classroom copy of the original College Board PDF. All three handwritten pages were inspected, and its explicit official point labels reproduce the published totals. The full original 2022 question PDF remains unavailable at the attempted links; this addition uses verified compact requirements from the official scoring overview and rubric and records that limitation. The 2024 student responses are handwritten: all student-image pages were inspected and transcribed, with source pages, hashes, and ambiguity notes preserved. Label sums match the explicit published scores. The input code is not repaired based on its score. Labels and commentary are never model inputs.

A new immutable `data/development-multiyear-v3` snapshot contains **34 eligible responses and 306 official point labels**. Exact-path Internet Archive metadata recovered the original 2022 full question PDF and Q1/Q3/Q4 scored-sample PDFs. All 15 new handwritten pages were visually inspected and saved as transcriptions before consulting their commentary. Q2 retains its original inspected classroom PDF; its full question is now recovered. The original files, source URLs, and hashes are preserved locally. Two samples, 2022 Q1 B and Q4 C, have unresolved algorithmically material scan/prose conflicts in a loop initializer and arithmetic operator. They were quarantined before any model inference under a documented source-quality rule, with literal code and all official labels retained in `data/development-2022-archived/excluded_before_inference.json`. No code was repaired to fit a score. These development exclusions do not change the registered 12-response 2023 test.

Some 2019/2021/2022 official asset links now redirect, and attempted older mirrors returned HTTP 403. `source_catalog.json` and `mirrored_source_catalog.json` record those failures. These unavailable sources are not counted as ingested training data. Do not bypass access controls or replace unavailable examples with invented student work.

`question_contracts_v4.json` contains faithful problem requirements plus independently recovered rubric cells. `extract_rubric_tables.py` separates table columns by their PDF coordinates, preserving mixed-font code terms and continuation pages. Criterion exceptions no longer get interleaved with neighboring table columns. Static helpers observe Java declarations, casts, limited random-expression bounds, and narrowly supported AP syntax assumptions. They never execute Java or independently award points.

The original `round-4-config.json` registered these bounded, sequential experiments:

1. Original local Qwen3.5 4B with constrained binary point output.
2. A 160-step QLoRA run on 162 binary training examples, followed by the same validation profile.
3. The larger local Qwen3.5 9B binary classifier once its verified download completes.
4. A bounded reasoning-plus-binary-answer variant if needed.

The 4B binary baseline completed with **0/6 exact scores and 23/54 point decisions correct**; all decisions were false. First-token diagnostics and independent arithmetic sanity prompts confirmed that the token mask can emit both labels and matches the unconstrained model decisions. This is a model/prompt failure, not an output-parser success being counted as accuracy. See `binary-diagnostic-summary.json` and `binary-sanity-diagnostic.json`. The earlier `binary-generation-diagnostic.json` records the last callback logits; use the per-step sanity diagnostic when inspecting first-token choices.

The 160-step run was interrupted after the host restarted. Its recorded processes are absent and no adapter checkpoint was saved. The reason for the restart is unconfirmed. Its manifest and log are preserved under `training-evidence/round-4-*`; the run is not reported as completed training. `round-5-config.json` resumed the larger 9B base and bounded-reasoning comparisons sequentially, without restarting the interrupted training automatically. The 9B base completed with **0/6 exact totals and 31/54 correct point decisions**. The reasoning variant was stopped with its raw outputs preserved once the first response could no longer match its reference score even if every remaining point were awarded. Its maximum possible exact agreement was then 5/6, below 90%; it is an incomplete run, not a complete accuracy estimate. See `round-5-summary.json` and the run's `aborted.json`.

Round 6 completed its 80-step continuation on 189 training points. Its identical-input binary comparison improved point decisions from **25/54 to 39/54**, while exact total-score agreement remained **0/6**. The updated model awarded all 31 earned points, plus 15 points that should not have been awarded. The original adapter remains unchanged. `round-6-comparison.json` records the matching inputs, full metrics, and each point error; training evidence records the completed run and its starting adapter hash. Lower completion-format loss did not establish correct rubric decisions.

Round 7 first evaluated the larger model with a literal evidence quote and short reasoning before its award decision. It then ran a bounded 200-step continuation using a class-balanced loss on **only the true/false answer token**, followed by the same six-response binary validation. The custom loss excludes fixed thinking tags, EOS, and padding, and uses class weights computed from training labels only. Full validation loss covers all 54 points. Its tests verify the answer offset and that later padding receives no gradient; a real-tokenizer preflight verified all 243 training/validation prefixes against inference. This is a new training objective, not a claim that the prior trainer skipped the decision token or that the new model is accurate. The completed 9B evidence-first run matched **2/6 totals**, with **34/54 point decisions correct**. Both matching totals contain two point errors that cancel, so the result is not a reliable rubric scorer. `round-7-evidence-first-results.json` audits every error. The 200-step continuation completed with **0/6 exact totals and 37/54 correct point decisions**, with MAE 1.5. This did not improve exact agreement or point accuracy over its starting adapter. `round-7-decision-results.json` preserves the matched-input comparison and complete training evidence. No 2023 or 2026 response or score enters these experiments.

The current `round-8-config.json` addresses a missing input context: earlier per-point prompts isolated the criterion but discarded the official rubric's part/method heading. `question_contracts_v6_scoped.json` recovers those headings directly from the original scoring-table PDF coordinates for every existing development question, including continuation pages. A whole-class rubric remains whole-class. These scopes do not come from response scores. The full student response remains available.

Optional parsed source facts show direct statements in each block in order, together with local-variable/parameter binding evidence. For a recognized official method heading, the extra block facts are limited to that owner. They do not execute code or assert reachability, and parse errors do not independently deny credit. This targets observed hallucinations about missing assignments or return order without hard-coding awards for particular samples.

The next sequential comparisons are: 9B evidence-first with scope/block facts; the same model with one deterministic automatic source/rubric audit of its draft; the r4 adapter on the new binary inputs; a bounded 160-step continuation on the matching 189 training points; and the new adapter on the same six Q4 validation responses. The two-pass profile preserves both draft and final output; every response remains in the denominator. No teacher review is required. The new training snapshot has at most 3,562 tokens, below the 4,096-token training guard. The scope/facts-only 9B run completed with **1/6 exact totals and 37/54 correct point decisions**; the matching total contains cancelling errors. `round-8-scoped-flow-results.json` audits those errors. Automatic review completed with exactly the same 54 decisions: **1/6 exact totals, 37/54 correct points**, zero corrections, and roughly twice the elapsed inference time. Its first drafts match the single-pass run on all 54 points. The matched 160-step r4-to-r5 continuation also completed: exact agreement rose from **1/6 to 2/6** and point decisions from **33/54 to 34/54**, with MAE 1.667. One matching total still contains four cancelling point errors; the other matches all nine points. This small exploratory improvement remains far below target. `round-8-review-comparison.json` and `round-8-training-comparison.json` retain complete audits and training evidence. Both starting and completed adapters are preserved.

The pinned Qwen2.5-Coder 7B model is fully downloaded and independently reverified. `code-model-candidates.json` records exact asset sizes and revisions. To restore a disk reserve, only the unused rejected Qwen3.5 4B weight file was evicted after checking active jobs and future configs; its verified manifest, tokenizer, and eviction audit remain. The original MLX 4B, 9B, all trained adapters, original Ollama weights, Lightroom/Adobe/Pictures, and unrelated files are preserved. No grading-quality result exists for the code-specialized model yet. [Model source](https://huggingface.co/mlx-community/Qwen2.5-Coder-7B-Instruct-4bit).

`round-9-10-config.json` runs the prepared successors sequentially after round 8 releases its locks. Round 9 compares code-model evidence-first and automatic-review profiles on the same six historical Q4 development responses. If still below target, round 10 uses the prospectively registered `development-split-2026-10-29.json`: all **24 responses / 216 points from 2024 and 2025** train a fresh model across all four question types; the **ten eligible 2022 responses / 90 points** validate across all four types. This addresses the earlier fine-tuning split, which withheld every 2D-array question. The 2022 Q2 examples were previously inspected and trained on by other Qwen3 candidates; this new-model fine-tuning split is development selection, not an untouched project-level test. The prepared three-case split was superseded before any training or evaluation. Historical results and the fixed final test remain unchanged.

The new model gets a complete binary baseline and, if needed, a bounded fresh 432-step QLoRA run with two final layers, rank 8, learning rate 1e-5, class-balanced answer-token-only loss, and full 90-point validation loss. The adapted model then receives the identical saved evaluation inputs/settings. Every attempted failure remains in the denominator. Do not compare this ten-response development score with the previous six-response score as a matched improvement, or call development success the final benchmark result. The unchanged 2023 test still requires 11/12 exact scores after a candidate freeze.
The runner stops additional development experiments if a candidate meets 90% on the complete registered development set for that stage (six Q4 responses or ten eligible 2022 responses). That is a signal to freeze the candidate and run the registered 2023 test, not a claim that the published-score test has passed. Its target checker rejects cherry-picked subsets, counts incomplete responses as incorrect, and never substitutes point accuracy or within-one accuracy for exact total-score agreement.

`research/active_round.json` and local logs show live progress and are excluded from Git. The hourly project heartbeat continues the work, checks process/GPU locks, and reports meaningful results or blockers. It must follow the user's automatic-scoring objective rather than reintroduce mandatory teacher review.

## Completed evidence

- Round 1 actually trained 1.835 million parameters with local QLoRA: four final layers, rank 8, 80 steps, batch 1, learning rate 5e-5, prompt masking, gradient checkpointing. On three 2025 Q4 development responses, the base matched 0/3 totals and the adapter matched 1/3; point accuracy rose from 55.6% to 63.0%. The matching adapted total contains two point errors that cancel. See `results-round-1.json` and `training-evidence/`.
- Round 2 added 2024 Q1 and continued training for 80 steps at 3e-5. The verified identical-input comparison matched 0/3 totals for both base and adapter; both got 20/27 points correct. The adapter put all three scores within one. See `round-2-comparison.json`. Within-one accuracy does not satisfy the current target.
- The newer Qwen3.5 4B JSON-output baseline matched 0/3 totals, with one failed point output. Its reasoning diagnostics also failed. The unrestricted and bounded JSON-reasoning runs were stopped with their partial evidence retained after the target became unattainable; they are not complete benchmark results.

Rejected experimental July Instruct 4B and original 8B weight caches were evicted, with verified manifests retained. Original Ollama weights, the original MLX 4B weights, and trained adapters remain available. Do not treat a newer model, lower loss, or a changed prompt as an accuracy improvement without measured evidence.

## Reproduce locally

- Python: `~/Library/Caches/csa-grader/training-python/bin/python`
- Models: `~/Library/Caches/csa-grader/training-models`
- Adapters: `~/Library/Caches/csa-grader/adapters`

Use `requirements-training.lock` in an isolated environment. Training and inference load local weights offline, without API keys or remote custom model code. Public downloads use pinned revisions, SHA-256 checks, and resumable transfers. Both single-file and sharded models are supported.

```sh
python scripts/run_research_round.py --project . --config research/round-9-10-config.json
```

Do not start a second round while the current one holds `research/round.lock`. Training, evaluation, and automatic grading also share a GPU lock. `./csa-grader` remains the original Ollama pilot for historical reproduction; current MLX experiments use the scripts documented here.

The binary output mode restricts the answer token to `true` or `false` for one rubric criterion and computes the total in Python. It does not invent a generated rationale or code quotation. An optional reasoning pass has an explicit token budget, followed by a separate deterministic binary answer; budget endings are recorded. Every candidate must be evaluated under its actual profile.

Automatic grading of a supported response, using a measured profile:

```sh
python scripts/grade_pointwise.py --question 2024-q2 --response student.java \
  --data data/development-multiyear --model /path/to/local/model \
  --profile runs/chosen-run/manifest.json --contracts data/question_contracts_v4.json \
  --output /tmp/new-grade.json
```

Add `--adapter` only for an adapter profile. The result contains point decisions, an automatically computed rubric total, status, and raw inputs/outputs. There is no forced teacher-review flag. The pointwise pipeline does not yet assess general penalties; those remain an automatic-scoring feature to implement and validate before claiming support for arbitrary penalty-bearing responses. Existing development references have zero penalties. This limitation does not turn into a teacher signoff requirement.

## Frozen published-score test

Use `scripts/freeze_candidate.py` to record the model/adapter hashes, every inference source hash, validated input identity, settings, metrics, and protocol. The saved validation inputs must still match current inputs. The frozen-test inference path is implemented and tested; the development path still rejects 2023 and 2026. The narrow benchmark authorization accepts only the registered 2023 question identities after verifying the frozen protocol, inference source hashes, model files, and adapter. Validation now records source hashes and an explicit generation policy, so a changed scoring implementation cannot silently reuse an older accuracy result.

After a candidate is frozen, faithfully extract the new question/rubric inputs. Use a separate input folder with `questions.json`, `responses.jsonl`, `question_contracts.json`, and `source_manifest.json`. The source manifest records the SHA-256 of those first three input files, original PDF URLs and hashes, and a list of transcription uncertainties. Reference labels belong in a separate evaluation-only file. Do not repair a response based on its published score or change the frozen scoring method.

```sh
python scripts/predict_published_test.py --project . --candidate research/candidates/chosen.json \
  --inputs data/published-test-2023-inputs --model /path/to/frozen/model \
  --output runs/published-test-2023-first
python scripts/score_published_test.py --project . --run runs/published-test-2023-first \
  --labels /path/to/separate/reference_labels.jsonl
```

Add the frozen `--adapter` when applicable. The predictor opens no reference-label file, requires all 12 responses, saves every point output, and seals prediction and input hashes before scoring. The separate scorer verifies the seal, opens official labels, retains incomplete responses in the denominator, and writes the exact-score target assessment. Penalty-bearing responses also remain in the denominator; the current point-only scorer has no general-penalty model. The workflow was implemented and tested with synthetic fixtures before the incidental search excerpt described above. No 2023 student response or reference score, and no 2026 exam content, was used.

Do not claim 90% until the target checker passes the full 12-response published-score test. If the test is later used for tuning, disclose that it became development data and retain the first frozen result. Keep 2026 sealed for the separate later trial. Avoid broad content-returning source searches; use exact-year links or metadata-only discovery filtered by allowed year before displaying content.

Sources: [Official past-exam index](https://apcentral.collegeboard.org/courses/ap-computer-science-a/exam/past-exam-questions), [MLX LoRA guide](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md), [Qwen3.5 9B MLX model](https://huggingface.co/mlx-community/Qwen3.5-9B-4bit).
