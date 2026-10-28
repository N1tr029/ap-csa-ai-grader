# AP grading improvement experiments

The **2026 AP CSA exam stays sealed for the final trial**. Its questions, solutions, scoring guides, and responses have not been downloaded for development. `data/reserved/2026.json` records this boundary, and prompt/training checks reject 2026 or newer development inputs. Freeze the chosen model and inference procedure before the user requests that trial.

All 2025 samples, including the original nine-response evaluation, are now development material. The original `runs/evaluation-v1.3` and Friday poster/report/video remain unchanged historical results. Public model pretraining exposure cannot be ruled out by this project split.

## Completed local evidence

Every row below uses three 2025 Q4 responses, with 27 rubric-point decisions. These are exploratory development results, far too small to establish exam reliability. The first two rows use the same pointwise inputs/settings; other rows also change the model or prompt procedure and are not isolated training comparisons.

| Run | Exact totals | Within one | Point accuracy, attempted | Failed points | MAE on complete responses |
| --- | --- | --- | --- | --- | --- |
| Original 4B base, v2 prompt | 0/3 | 0/3 | 55.6% | 0/27 | 2.67 |
| Same 4B + round-1 QLoRA | 1/3 | 2/3 | 63.0% | 0/27 | 1.33 |
| July Instruct 4B base, v2 prompt | 0/3 | 0/3 | 59.3% | 0/27 | 3.00 |
| 8B base + policy/facts/AP view | 1/3 | 1/3 | 66.7% | 1/27 | 1.50, only 2 complete |
| 4B base + primary AP view | 1/3 | 1/3 | 66.7% | 1/27 | 1.00, only 2 complete |

Round 1 actually trained 1.835 million parameters with local QLoRA: four final transformer layers, rank 8, batch 1, 80 steps, learning rate 5e-5, prompt masking, and gradient checkpointing. Training used 81 point examples from 2025 Q1-Q3; validation used Q4. See `training-evidence/` for the manifest and log, and `results-round-1.json` for per-point errors. The matching Q4A total after training contains two incorrect point decisions that cancel each other. Total agreement alone is insufficient.

The rejected July Instruct and 8B experimental weight caches were evicted to recover disk space; verified manifests remain under `model-manifests/`. The original 4B model, original Ollama weights, and trained adapters remain available locally.

## Current bounded round

`round-2-config.json` records the next comparison and 80-step continuation from round 1, with learning rate 3e-5. It adds 2024 Q1: **108 training points, 27 validation points**, retaining question-family separation. Handwritten 2024 code was visually transcribed and remains pending second-reader verification. It is development material, not an independent reliability benchmark.

This round uses compact question requirements, the full question-specific AP policy, bounded static Java facts, and an auditable AP scoring view. The static tools never execute submitted Java. They identify literal casts and restricted random-expression bounds, recover declaration scope, and apply only supported AP syntax assumptions. They do not award rubric points themselves. Unsupported expressions remain unanalyzed; facts do not prove uniformity, whole-program behavior, or correct grading.

An earlier compact-contract baseline predates a declaration-line-number correction. **Do not attribute a difference to training until the exact saved `input_hashes` match.** After the active round finishes, rerun the config: it runs a fresh stable baseline and skips already completed training/adapted evaluation. If any other inputs/settings differ, use fresh run directories for both sides. `research/active_round.json` and the logs are local live state, excluded from Git.

The hourly project heartbeat checks active processes and the GPU lock, assesses completed results, and continues bounded local work. It should stay quiet while nothing actionable changes. If the data cannot support further progress, it should request the specific human-scored responses needed rather than repeatedly fit this tiny corpus. A lower training/validation loss is not grading accuracy.

## Local tooling

- Python: `~/Library/Caches/csa-grader/training-python/bin/python`
- Models: `~/Library/Caches/csa-grader/training-models`
- Adapters/checkpoints: `~/Library/Caches/csa-grader/adapters`

Install `requirements-training.lock` in an isolated virtual environment. Inference/training use local model files, offline loading, and no remote custom model code. Public model downloads are revision-pinned and verified with SHA-256.

```sh
python scripts/run_research_round.py --project . --config research/round-2-config.json
```

Do not start another round while the active one holds `research/round.lock`. Training, evaluation, and teacher-review commands also share a GPU lock. MLX commands are separate from the original `./csa-grader` Ollama pilot; the original command has not been silently promoted to a new candidate.

To prepare another older development dataset, use `scripts/prepare_training.py` and preserve its complete manifest. No question family may cross training and validation. To evaluate a candidate, use `scripts/evaluate_pointwise.py` with a fresh run directory and explicit profile flags. Raw outputs, failures, model/adapter identities, saved inputs, and metrics must remain auditable. Two-point probes are diagnostics, not full-response accuracy measurements.

Teacher-review inference can reproduce a measured run's settings:

```sh
python scripts/grade_pointwise.py --question 2025-q4 --response student.java \
  --model /path/to/local/mlx-model --adapter /path/to/adapter \
  --profile runs/chosen-adapted-run/manifest.json \
  --contracts data/question_contracts.json --output /tmp/new-grade.json
```

Use `--contracts` only if the profile used them; omit `--adapter` for a base-model profile. The resulting score is provisional. Every point and applicable penalty require a teacher decision. Penalty assessment has not been validated by these zero-penalty reference samples. Self-reported confidence is not calibrated.

## Before opening the 2026 trial

The provisional targets are 95% exact and 99% within one on broader, independently scored validation, with strong point agreement. Meeting them on three selected public responses would not establish classroom reliability.

Use `scripts/freeze_candidate.py` to record model/adapter hashes, all inference source hashes, validated input identity, metrics, and the final-trial protocol. It checks current prompt inputs against the saved evaluation, rejects changed data, and never opens the reserved exam. A freeze records a candidate; it is not a readiness certification. Obtain independently human-scored trial responses, record every attempted case and failure, and do not tune on the 2026 answers while continuing to call that exam untouched. The current development CLI intentionally rejects 2026 until the explicitly requested final-trial workflow is prepared.

Sources: [MLX LoRA guide](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md), [Qwen3 4B model card](https://huggingface.co/Qwen/Qwen3-4B), [official AP sources](https://apcentral.collegeboard.org/courses/ap-computer-science-a/exam/past-exam-questions).
