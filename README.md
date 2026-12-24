# FSG-RL

Code and reproducibility records for **Function-Structured Reinforcement Learning with Executable Verifiers for Mathematical Reasoning**.

FSG-RL represents a math problem as a directed graph of subquestions. Executable nodes have public Python interfaces. A policy writes one tagged implementation per node and a final answer. Execution, unit and property tests, dependency checks, program–answer agreement, and final-answer equivalence provide distinct training and evaluation signals.

## What the paper actually evaluates

The reported experiments use **offline, dataset-annotated function graphs** (`decomposition.backend=dataset`). The policy sees the problem and public graph; gold answers, target calls, and private tests are not included in its generation prompt. Main GRPO starts from executable SFT. Two separate 60-problem continuations use feedback-conditioned teacher guidance and reward-only teacher judging. Evaluation is teacher-free and does not retrieve memory. Online policy decomposition, memory retrieval, and other repository features are optional framework components, not results claimed for the reported Eval400 comparison.

The released benchmark includes the paper's SFT and GRPO training records and a custom graph-conditioned evaluation split. It is **not** an official GSM8K, MathQA, MATH, or Omni-MATH test score. Its 400 evaluation problems comprise 97 GSM8K, 95 MathQA, 128 MATH, and 80 Omni-MATH items. See [`DATA.md`](DATA.md) for provenance and the public/private boundary.

## Repository map

| Paper stage | Code | Training template or evaluation record | Released adapter |
| --- | --- | --- | --- |
| Graph-construction SFT | `scripts/train_sft.py`, `fsg_rl/sft_data.py` | `config/sft_terra_bs4_e3_config.json` | Stage-1 weights are not in this backup |
| Executable-solving SFT | `scripts/train_sft.py`, `fsg_rl/code_sft.py` | `config/stage2_code_sft.json` | `stage2_sft` |
| Main FSG-RL | `main.py`, `fsg_rl/grpo.py`, `fsg_rl/reward.py` | `config/grpo_medium_omni_v1_2gpu.json` | `main_grpo` |
| Feedback-conditioned GRPO | `fsg_rl/repair.py`, `fsg_rl/teacher.py` | `config/grpo_teacher_hard60.json` | `feedback_grpo` |
| Teacher-scored GRPO | `fsg_rl/teacher.py`, `fsg_rl/reward.py` | `config/grpo_teacher_judge_hard60.json` | `teacher_judge` |
| Locked evaluation | `scripts/evaluate_executable_sft.py`, `scripts/compare_locked_eval.py` | `reproducibility/protocol_manifest.json` | — |

Use `scripts/prepare_*.py` to build datasets. The hidden-verifier pipeline uses `scripts/generate_hidden_verifiers.py` followed by `scripts/validate_hidden_verifiers.py`. Run scripts from the repository root with `python -m scripts.<name>` so Python can import `fsg_rl`.

## Setup and checks

The LoRA releases require [Qwen/Qwen3.5-9B-Base](https://huggingface.co/Qwen/Qwen3.5-9B-Base) separately. The original runs used Linux and A100 GPUs. Install compatible versions of PyTorch, Transformers 5 and PEFT in a Python environment.

```bash
python -m pip install -r requirements.txt
PYTHONPATH=. python -m unittest discover -s tests -p 'test_*.py'
```

## Training

The templates in `config/` resolve data, output and explicit local model paths relative to the JSON file. Place the training files and adapters at the listed paths or edit the templates to point to your copies. Use a fresh output directory for each run. GRPO checks for existing trajectories and summaries, including per-rank files, before loading the model.

For SFT, use `python -m scripts.train_sft --config config/sft_terra_bs4_e3_config.json` for the first stage. The second stage uses `config/stage2_code_sft.json` and requires a first-stage checkpoint. To start GRPO directly, set both adapter paths to the released executable-solving SFT adapter.

Use the same two-GPU command for all three GRPO stages. Substitute the corresponding config from the table above.

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc_per_node=2 \
  main.py --mode train --config config/grpo_medium_omni_v1_2gpu.json
```

For the two teacher continuations, set `teacher.api.base_url` to a trusted endpoint, review `teacher.api.model` and supply `TEACHER_API_KEY` through the environment. The endpoint is blank by default. The optional `scripts/check_teacher_api.py` diagnostic sends a live request. Training no longer runs this probe automatically.

## Evaluation

The GRPO templates and executable evaluator default to Docker. Have Docker running and the `python:3.11-slim` image available before executing model code. The evaluator's `--backend local_limited` option executes Python on the host. Use it only with trusted code on isolated infrastructure. Resuming requires the same backend. Results without a backend field use the historical `local_limited` setting.

The public Eval400 inputs omit gold answers and private verifier tests. `scripts/export_public_eval.py` checks this boundary. The following example requires a private scoring JSONL file with both graphs and gold answers. Set `SCORING_JSONL` and `ADAPTER_DIR` to your own paths.

```bash
python -m scripts.evaluate_executable_sft --data "$SCORING_JSONL" \
  --adapter "stage2=$ADAPTER_DIR" --output-dir outputs/eval --resume
```

Use `scripts/compare_locked_eval.py` for paired comparisons on the locked set. For sampled training trajectories, `scripts/compare_sampled_grpo.py` checks that both runs have the same problem IDs and number of samples per problem.

## Reproducibility notes

The [original release](https://github.com/ZihanLiummyycc/FSG-RL/tree/b4ee4f57cee3529dcb6cb622d021f0b6681c64ac) contains the evaluator, rollout and comparison files matching the three individual code hashes in [the frozen manifest](reproducibility/protocol_manifest.json). The archived launcher in `reproducibility/` assumes the original server layout and host execution. Current templates use relative paths and Docker, so new runs should record their own settings and hashes. The main run uses `beta_kl=0.03` and both teacher continuations use `beta_kl=0.05`. See the [reported stage comparison](reproducibility/statistical_report.md).

## Released artifacts

| Artifact | Hugging Face repository |
| --- | --- |
| Training data and public evaluation inputs | [FSG-RL-Benchmark](https://huggingface.co/datasets/ZihanLiummyycc/FSG-RL-Benchmark) |
| Executable-solving SFT adapter | [FSG-RL-Stage2-SFT](https://huggingface.co/ZihanLiummyycc/FSG-RL-Stage2-SFT) |
| Main GRPO adapter | [FSG-RL-Main-GRPO](https://huggingface.co/ZihanLiummyycc/FSG-RL-Main-GRPO) |
| Feedback-conditioned GRPO adapter | [FSG-RL-Feedback-GRPO](https://huggingface.co/ZihanLiummyycc/FSG-RL-Feedback-GRPO) |
| Teacher-judge GRPO adapter | [FSG-RL-Teacher-Judge-GRPO](https://huggingface.co/ZihanLiummyycc/FSG-RL-Teacher-Judge-GRPO) |

The adapter repositories contain LoRA weights, not the Qwen base model. The public evaluation split omits gold answers and private verifier tests.
