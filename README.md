# FSG-RL

**Function-Structured Reinforcement Learning with Executable Verifiers for Mathematical Reasoning**

[Dataset](https://huggingface.co/datasets/ZihanLiummyycc/FSG-RL-Benchmark) · [Base model](https://huggingface.co/Qwen/Qwen3.5-9B-Base) · [LoRA adapters](#results-on-eval400) · [Data guide](DATA.md)

FSG-RL breaks a math problem into a graph of smaller tasks. The model writes a Python function for each executable node and gives a final answer. A verifier runs the functions against hidden tests, checks how their outputs fit together, and compares the answer with the reference.

## Results on Eval400

The reported runs used **pre-annotated graphs**. Each model saw the same 400 questions and public interfaces, with no teacher or memory retrieval at evaluation time. Select a model name to download its LoRA adapter.

| Model | Python runs | All hidden tests pass | Correct answer | Full success |
| --- | ---: | ---: | ---: | ---: |
| [Stage 2 SFT](https://huggingface.co/ZihanLiummyycc/FSG-RL-Stage2-SFT) | 86.0% | 61.8% | 43.2% | 32.2% |
| [Main GRPO](https://huggingface.co/ZihanLiummyycc/FSG-RL-Main-GRPO) | 90.2% | 65.8% | 67.5% | 52.2% |
| [GRPO with teacher feedback](https://huggingface.co/ZihanLiummyycc/FSG-RL-Feedback-GRPO) | 90.8% | 67.0% | 69.0% | 53.5% |
| [GRPO with teacher scoring](https://huggingface.co/ZihanLiummyycc/FSG-RL-Teacher-Judge-GRPO) | 91.0% | 66.5% | 68.2% | 52.8% |

Full success requires valid tags, complete code, matching signatures, execution, all hidden tests, agreement with the target call and a correct final answer. Both teacher variants continued from Main GRPO. Neither reached the study’s two-point threshold for an accuracy gain over Main GRPO. See the [original paired comparisons](https://github.com/ZihanLiummyycc/FSG-RL/blob/273d633a0dee6db432086962d36c4e725f8b3abf/reproducibility/statistical_report.md).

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

Stage 1 trains graph construction and solving for three epochs. Stage 2 starts from its `epoch-2` checkpoint. Stage 1 weights are not published. To **start directly with GRPO**, skip both SFT commands and set `policy.adapter_name_or_path` and `policy.reference_adapter_name_or_path` in the GRPO config to `ZihanLiummyycc/FSG-RL-Stage2-SFT`.

GRPO and private scoring run generated Python in Docker. Start Docker and make the image available locally before running either workflow.

```bash
docker pull python:3.11-slim
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc_per_node=2 \
  main.py --mode train --config config/grpo_medium_omni_v1_2gpu.json
```

For optional teacher runs, substitute [feedback](config/grpo_teacher_hard60.json) or [scoring](config/grpo_teacher_judge_hard60.json) in the command above. Each uses the Main GRPO adapter and a 60-question subset. Set `teacher.api.base_url` to a trusted endpoint, review the model name and supply `TEACHER_API_KEY` through the environment.

## Score and test

**Public Eval400 supports generation only.** Scoring requires a private JSONL with gold answers and both graphs as described in [DATA.md](DATA.md). Set `SCORING_JSONL` to that file.

```bash
python -m scripts.evaluate_executable_sft --data "$SCORING_JSONL" \
  --adapter stage2=ZihanLiummyycc/FSG-RL-Stage2-SFT \
  --adapter main=ZihanLiummyycc/FSG-RL-Main-GRPO --output-dir outputs/eval
```

Use `--resume` only for an interrupted run with unchanged inputs and settings. Use a fresh directory after changing code, replacing weights in place or migrating from older results. The `local_limited` backend executes code on the host. Use it only with trusted code on an isolated machine.

Run the unit tests without downloading model weights.

```bash
python -m unittest discover -s tests -p 'test_*.py'
```
