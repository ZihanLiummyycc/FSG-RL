# FSG-RL

**Function-Structured Reinforcement Learning with Executable Verifiers for Mathematical Reasoning**

[Dataset](https://huggingface.co/datasets/ZihanLiummyycc/FSG-RL-Benchmark) · [Base model](https://huggingface.co/Qwen/Qwen3.5-9B-Base) · [LoRA adapters](#results-on-eval400) · [Data guide](DATA.md)

FSG-RL represents a math problem as a graph of smaller tasks. The model writes a Python function for each executable node and gives a final answer. A verifier runs the functions against hidden tests, checks how their outputs fit together, and compares the answer with the reference.

## Results on Eval400

**Table 3 · Unified frozen Eval400 (Protocol B).** The evaluated models received the same 400 questions and pre-annotated public function graphs. Evaluation used no teacher or memory retrieval. Each percentage is the share of problems that met the criterion.

| Model | Exec. | Tests | Back. | Ans. | Full |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen Base](https://huggingface.co/Qwen/Qwen3.5-9B-Base) | 23.75% | 20.00% | 1.25% | 2.50% | 1.00% |
| [Stage-2 SFT](https://huggingface.co/ZihanLiummyycc/FSG-RL-Stage2-SFT) | 86.00% | 61.75% | 41.50% | 43.25% | 32.25% |
| [Main GRPO](https://huggingface.co/ZihanLiummyycc/FSG-RL-Main-GRPO) | 90.25% | 65.75% | 63.75% | 67.50% | 52.25% |
| [+ Feedback GRPO](https://huggingface.co/ZihanLiummyycc/FSG-RL-Feedback-GRPO) | 90.75% | 67.00% | 63.75% | 69.00% | 53.50% |
| GPT-5.6 Sol (API, pending) | — | — | — | — | — |

- **Exec.** All required Python functions run.
- **Tests** All hidden tests pass.
- **Back.** The program’s output on the private target call agrees with the model’s answer.
- **Ans.** The answer matches the gold answer.
- **Full** All four checks pass, the tags and signatures match exactly, and the code is complete.

Main GRPO improved answer accuracy by **24.25 percentage points** over Stage-2 SFT (173 to 270 correct) and full success by **20.00 points** (129 to 209).

The Qwen Base row comes from Table 3 and uses no adapter. The [archived evaluation summaries](https://github.com/ZihanLiummyycc/FSG-RL/blob/273d633a0dee6db432086962d36c4e725f8b3abf/reproducibility/comparison.json) cover the four adapters only. The paper lists the API result as pending.

**Teacher continuations (§3.3).** [Judge-v2](https://huggingface.co/ZihanLiummyycc/FSG-RL-Teacher-Judge-GRPO) reached 68.25% answer accuracy and 52.75% full success. Its execution, hidden-test and backward consistency rates were 91.00%, 66.50% and 63.25%. Feedback and Judge-v2 improved answer accuracy over Main GRPO by 1.50 and 0.75 percentage points, respectively. Neither gain was statistically significant in the [paired comparisons](https://github.com/ZihanLiummyycc/FSG-RL/blob/273d633a0dee6db432086962d36c4e725f8b3abf/reproducibility/statistical_report.md).

## Try a public question

Run from the repository root in a Python environment. Model inference uses a CUDA GPU, 4-bit weights and the Qwen base model. The first run downloads the model and adapter. The example prints generated code without executing it.

```bash
python -m pip install -r requirements.txt
hf download ZihanLiummyycc/FSG-RL-Benchmark data/test.jsonl --repo-type dataset --local-dir .
```

```python
from pathlib import Path
from fsg_rl.datasets import read_jsonl
from fsg_rl.evaluation_io import evaluation_config
from fsg_rl.rollout import TransformersPolicy
from fsg_rl.schemas import FunctionGraph, MemoryContext, Problem

row = read_jsonl(Path("data/test.jsonl"))[0]
problem = Problem(id=row["id"], text=row["text"], split="test")
graph = FunctionGraph.from_dict(row["function_graph"])
config = evaluation_config("Qwen/Qwen3.5-9B-Base", "ZihanLiummyycc/FSG-RL-Main-GRPO",
                           max_new_tokens=2048, seed=42)
policy = TransformersPolicy(config)
print(policy.rollout(problem, graph, MemoryContext()).raw_text)
```

## Train

The [released data](DATA.md) matches the paths in [config/](config/). The templates resolve local paths relative to their JSON file. Use a fresh output directory for each run.

```bash
hf download ZihanLiummyycc/FSG-RL-Benchmark --repo-type dataset --include 'data/*.jsonl' --local-dir .
python -m scripts.train_sft --config config/sft_terra_bs4_e3_config.json
python -m scripts.train_sft --config config/stage2_code_sft.json
```

Stage 1 trains graph construction and solving for three epochs. Stage 2 starts from the Stage 1 `epoch-2` checkpoint and trains for two epochs. Stage 1 weights are not published. To **start directly with GRPO**, skip both SFT commands and set `policy.adapter_name_or_path` and `policy.reference_adapter_name_or_path` in the GRPO config to `ZihanLiummyycc/FSG-RL-Stage2-SFT`.

GRPO and private scoring run generated Python in Docker by default. Start Docker and make the image available locally before running either workflow.

```bash
docker pull python:3.11-slim
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc_per_node=2 \
  main.py --mode train --config config/grpo_medium_omni_v1_2gpu.json
```

The main run uses 866 training problems and two GPUs (433 updates with four samples per problem). For optional teacher runs, substitute [feedback](config/grpo_teacher_hard60.json) or [scoring](config/grpo_teacher_judge_hard60.json) in the command above. Each uses the Main GRPO adapter and a 60-question subset. Set `teacher.api.base_url` to a trusted endpoint, review the model name and supply `TEACHER_API_KEY` through the environment.

## Reproducing the evaluation

You can [generate a solution](#try-a-public-question) using the public questions. Reproducing the paper’s scores requires the same 400 private records with `gold_answer`, `metadata.function_graph` and `metadata.verification_graph`. The [public release](DATA.md) omits the gold answers, target calls and hidden tests.

### Paper protocol and current defaults

Both the [original Protocol B run](https://github.com/ZihanLiummyycc/FSG-RL/blob/273d633a0dee6db432086962d36c4e725f8b3abf/reproducibility/protocol_manifest.json) and the [current evaluator](scripts/evaluate_executable_sft.py) use greedy decoding with thinking disabled, a 2,048-token limit, seed 42 and a five-second timeout per node. The Python execution environments differ.

| Setting | Paper run | Current scoring default |
| --- | --- | --- |
| Execution backend | `local_limited` on the host | Docker with `python:3.11-slim` |
| Memory limit | 40% of available memory, capped at 8 GiB | 512 MiB per container |

Resource limits can affect execution and test outcomes. Keep Docker for untrusted code. The historical `local_limited` backend runs Python directly on the host and should only be used with trusted code on an isolated machine.

### Score the released adapters

Set `SCORING_JSONL` to your private scoring file and start Docker. The CLI requires at least one adapter. It cannot score the unadapted Qwen Base row directly.

```bash
docker pull python:3.11-slim
python -m scripts.evaluate_executable_sft --data "$SCORING_JSONL" \
  --adapter stage2=ZihanLiummyycc/FSG-RL-Stage2-SFT \
  --adapter main_grpo=ZihanLiummyycc/FSG-RL-Main-GRPO \
  --adapter feedback_grpo=ZihanLiummyycc/FSG-RL-Feedback-GRPO \
  --adapter teacher_judge=ZihanLiummyycc/FSG-RL-Teacher-Judge-GRPO \
  --backend docker --max-new-tokens 2048 --seed 42 --output-dir outputs/eval
```

Check `outputs/eval/comparison.json` for aggregate rates and `outputs/eval/<label>_results.jsonl` for per-question outcomes. For a complete run, each adapter should have 400 rows. Multiply the rates by 100 to compare them with the table. Use `--resume` only with unchanged inputs and settings. Start a fresh directory after changing code or replacing weights in place.

### Run unit tests

The tests run without downloading model weights.

```bash
python -m unittest discover -s tests -p 'test_*.py'
```
