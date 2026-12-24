# Data guide

Download the [FSG-RL Benchmark files](https://huggingface.co/datasets/ZihanLiummyycc/FSG-RL-Benchmark/tree/main/data) into `data/` using the [training instructions](README.md#train). The released training files are ready to use. The preparation scripts are for rebuilding datasets from source annotations.

| Files under `data/` | Rows | Purpose |
| --- | ---: | --- |
| `sft_stage1_{graph,solve}_train.jsonl` | 798 each | Two targets for the same Omni-MATH questions |
| `sft_stage1_{graph,solve}_validation.jsonl` | 42 each | Stage 1 validation |
| `sft_stage2_mixed_train.jsonl` | 632 | Executable solutions and replay |
| `sft_stage2_validation.jsonl` | 17 | Stage 2 validation |
| `grpo_main_train.jsonl` | 866 | 708 medium and 158 Omni-MATH questions |
| `grpo_main_validation.jsonl` | 96 | GRPO validation |
| `grpo_teacher_hard60.jsonl` | 60 | Subset of the main training set for both teacher runs |
| `test.jsonl` | 400 | Public Eval400 inputs for generation |

## What the model sees

The public file provides `id`, `text` and a top-level `function_graph`. Each graph describes the subquestions, dependencies and interfaces. Keep these questions out of training and checkpoint selection.

Private scoring rows use `id`, `text`, `gold_answer`, `metadata.function_graph` and `metadata.verification_graph`. The last field contains target calls and hidden tests. The evaluator supplies only the question and public graph to the policy. [The export script](scripts/export_public_eval.py) checks for private fields before publishing the public inputs.

GRPO training requires gold answers and verification graphs to calculate rewards. Rebuilding the executable SFT data also requires teacher annotations and reference implementations. These extra preparation inputs are unnecessary for training on the released files.

## Eval400 sources

This custom split contains 97 [GSM8K](https://huggingface.co/datasets/openai/gsm8k), 95 [MathQA](https://huggingface.co/datasets/allenai/math_qa), 128 [MATH](https://huggingface.co/datasets/EleutherAI/hendrycks_math) and 80 [Omni-MATH](https://huggingface.co/datasets/KbsdJames/Omni-MATH) questions. Eval400 scores apply only to this graph-conditioned split. Each source retains its own license and attribution requirements.

Selection excluded matches by problem ID and normalized question text against the supplied training and development records. This check cannot establish what appeared in base-model pretraining. The [original experiment records](https://github.com/ZihanLiummyycc/FSG-RL/tree/273d633a0dee6db432086962d36c4e725f8b3abf/reproducibility) remain available for comparison.
