
from __future__ import annotations

import json
from pathlib import Path
import re
import time
from typing import Any

from .answer_equivalence import check_answer_equivalence
from .grpo import GRPOTrainer
from .rollout import build_policy
from .schemas import PolicyRollout, Problem, RewardRecord

PROTOCOL = 'question_only_v1'
SYSTEM_PROMPT = (
    'Solve the mathematical problem. Explain your reasoning normally, then give '
    'your final answer in \\boxed{...}.'
)


def question_messages(text: str) -> list[dict[str, str]]:
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Question text must be nonempty')
    return [{'role': 'system', 'content': SYSTEM_PROMPT}, {'role': 'user', 'content': text}]


def extract_final_answer(text: str) -> tuple[str | None, str]:





    boxes = list(re.finditer(r'\\boxed\s*\{', text))
    if boxes:
        start = boxes[-1].end(); depth = 1; cursor = start
        while cursor < len(text) and depth:
            if text[cursor] == '{': depth += 1
            elif text[cursor] == '}': depth -= 1
            cursor += 1
        if depth:
            return None, 'incomplete_last_box'
        answer = text[start:cursor-1].strip()
        return (answer or None), 'last_box'
    explicit = list(re.finditer(
        r'^\s*(?:\*\*)?(?:(?:the\s+)?(?:final\s+)?answer\s*(?::|is\b)|####)\s*(.*)$',
        text, flags=re.IGNORECASE | re.MULTILINE))
    if explicit:
        answer = explicit[-1].group(1).strip().strip('*').strip()
        return (answer or None), 'explicit_answer_line'
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) == 1:
        return lines[0], 'single_line'
    return None, 'missing_final_answer'


def score_answer(text: str, gold: str | None) -> dict[str, Any]:
    if gold is None or not str(gold).strip():
        raise ValueError('A gold final answer is required for scoring')
    predicted, extraction = extract_final_answer(text)
    if predicted is None:
        return {'reward': 0.0, 'predicted_answer': None, 'extraction': extraction,
                'equivalence_method': 'not_scored_missing_answer'}
    equivalent = check_answer_equivalence(predicted, str(gold))
    return {'reward': float(equivalent.equivalent), 'predicted_answer': predicted,
            'extraction': extraction, 'equivalence_method': equivalent.method}


def question_rollout(policy: Any, problem: Problem, rollout_index: int = 0) -> PolicyRollout:
    settings = policy.rollout_config
    generation = policy.generate_messages(
        question_messages(problem.text), temperature=float(settings.get('temperature', 0.8)),
        max_new_tokens=int(settings.get('max_new_tokens', 1536)), seed_offset=rollout_index,
    )
    return PolicyRollout(problem_id=problem.id, raw_text=generation.text,
        prompt_text=generation.prompt_text, backend=generation.backend,
        generation_seconds=generation.generation_seconds,
        prompt_token_ids=generation.prompt_token_ids,
        completion_token_ids=generation.completion_token_ids,
        parsed_spans=[], span_token_ranges={})


def run_question_only(config, mode, indexed_problems, dropped_problems, distributed, total_rows):
    if config['experiment']['input_protocol'] != PROTOCOL:
        raise ValueError('Question-only protocol required')
    started = time.monotonic()
    policy = build_policy(config, trainable=mode == 'train')
    trainer = GRPOTrainer(config, policy) if mode == 'train' else None
    trajectory = Path(config['output']['trajectory_path'])
    trajectory.parent.mkdir(parents=True, exist_ok=True)
    with trajectory.open('x'):
        pass
    k = int(config['rollout']['num_rollouts'])
    summaries = []; correct = generated = 0
    for local_index, (problem_index, source) in enumerate(indexed_problems):

        problem = Problem(id=source.id, text=source.text, gold_answer=source.gold_answer, split=source.split)
        problem_started = time.monotonic(); rollouts = []; rewards = []; records = []
        print(f'rank={distributed.rank} local_problem={local_index+1}/{len(indexed_problems)} '
              f'global_index={problem_index+1} id={problem.id} protocol={PROTOCOL} rollout_group={k}', flush=True)
        for index in range(k):
            rollout = question_rollout(policy, problem, index)
            if mode == 'train' and not rollout.completion_token_ids:
                raise RuntimeError('Question-only training requires completion token IDs')
            if mode != 'train' and not rollout.raw_text.strip():
                raise RuntimeError('Empty completion from question-only policy')
            scoring = score_answer(rollout.raw_text, problem.gold_answer)
            reward = RewardRecord(total_reward=scoring['reward'], final_reward=scoring['reward'], span_rewards={})
            rollouts.append(rollout); rewards.append(reward)
            records.append({'rollout': rollout.to_dict(), 'reward': reward.to_dict(), 'answer_scoring': scoring})
            correct += scoring['reward']; generated += 1
            print(f'problem={problem.id} rollout={index+1}/{k} reward={scoring["reward"]:.6f} '
                  f'completion_tokens={len(rollout.completion_token_ids)} protocol={PROTOCOL}', flush=True)
        update = trainer.update(rollouts, rewards) if trainer else None
        if update:
            print(f'problem={problem.id} update={update["update_count"]} loss={update["loss"]:.6f} '
                  f'kl={update["approx_kl"]:.6f} grad_norm={update["grad_norm"]:.6f}', flush=True)
        row = {'problem': problem.to_dict(), 'problem_index': problem_index, 'protocol': PROTOCOL,
               'wall_time_seconds': time.monotonic()-problem_started, 'grpo_update': update,
               'rollout_records': records}
        with trajectory.open('a') as stream:
            stream.write(json.dumps(row, ensure_ascii=False)+'\n')
        summaries.append({'problem_id': problem.id, 'problem_index': problem_index,
                          'num_rollouts': k, 'grpo_update': update})
    checkpoint = str(trainer.save_final()) if trainer else None
    return {'mode': mode, 'input_protocol': PROTOCOL, 'num_problems': len(indexed_problems),
            'wall_time_seconds': time.monotonic()-started, 'problems': summaries,
            'metrics': {'rollout_accuracy': correct/generated if generated else 0}, 'memory_sizes': {},
            'final_checkpoint': checkpoint, 'reference_policy': getattr(policy, 'reference_policy_description', None),
            'distributed_rank': distributed.rank, 'distributed_world_size': distributed.world_size,
            'global_dataset_rows': total_rows, 'dropped_problem_ids': [p.id for p in dropped_problems]}
