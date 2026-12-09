

from __future__ import annotations
import argparse
import gc
import hashlib
import importlib.util
import json
import random
from pathlib import Path
from fsg_rl.question_only import PROTOCOL, question_rollout, score_answer
from fsg_rl.evaluation_provenance import artifact_identity, code_hashes, pinned_policy
from fsg_rl.rollout import TransformersPolicy
from fsg_rl.schemas import Problem


def write_json(path, value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')
    temporary.replace(path)


def write_rows(path, rows):
    temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w') as stream:
        for row in rows: stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    temporary.replace(path)


def select_eval_records(records, seed=42, count=200):
    if count < 1 or len(records) < count:
        raise ValueError(f'Need at least {count} records and a positive sample size')
    ids=[str(r['id']) for r in records]
    if len(ids)!=len(set(ids)): raise ValueError('Eval400 data contains duplicate IDs')
    return random.Random(seed).sample(records,count)


def evaluate_one(source, label, policy, index):
    result={'id':str(source['id']),'adapter':label,'protocol':PROTOCOL,'status':'error','final_answer_correct':False}
    try:
        problem=Problem(id=str(source['id']),text=source['text'],gold_answer=source['gold_answer'],split='test')
        rollout=question_rollout(policy,problem,index)
        scored=score_answer(rollout.raw_text,problem.gold_answer)
        result.update(status='completed',final_answer_correct=bool(scored['reward']),
                      answer_scoring=scored,rollout=rollout.to_dict())
    except Exception as exc:
        result['error']=f'{type(exc).__name__}: {exc}'
    return result


def evaluate_adapter(records, label, adapter, base_model, output, max_new_tokens=2048, seed=42,
                     resume=False, retry_errors=False, base_revision=None, adapter_revision=None):
    if not label or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in label):
        raise ValueError('Unsafe adapter label')
    ids=[str(r['id']) for r in records]
    if not ids or len(ids)!=len(set(ids)): raise ValueError('Empty data or duplicate IDs')
    if max_new_tokens < 1:
        raise ValueError('max_new_tokens must be positive')
    for row in records:
        if not isinstance(row.get('text'), str) or not row['text'].strip():
            raise ValueError(f'Missing question text: {row["id"]}')
        if row.get('gold_answer') is None or not str(row['gold_answer']).strip():
            raise ValueError(f'Private gold_answer is required for scoring: {row["id"]}')
    if importlib.util.find_spec('sympy') is None:
        raise RuntimeError('Install requirements.txt (including sympy) before scoring')
    base_identity = artifact_identity(str(base_model), base_revision)
    adapter_identity = artifact_identity(str(adapter), adapter_revision)
    config={'policy':pinned_policy({'backend':'transformers',
                    'dtype':'bfloat16','device_map':'auto','quantization':'4bit','trust_remote_code':False},
                    base_identity, adapter_identity),
            'rollout':{'max_new_tokens':max_new_tokens,'temperature':0.0,'top_p':0.95,'do_sample':False,
                       'enable_thinking':False,'repetition_penalty':1.0,'seed':seed}}
    result_path=output/f'{label}_results.jsonl'
    manifest_path=output/f'{label}_protocol.json'
    manifest={'protocol':PROTOCOL,'label':label,'adapter':str(adapter),'base_model':str(base_model),
              'max_new_tokens':max_new_tokens,'seed':seed,'temperature':0.0,'do_sample':False,
              'data_sha256':hashlib.sha256(json.dumps(records,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
              'base_identity':base_identity,'adapter_identity':adapter_identity,
              'code_sha256':code_hashes(Path(__file__)),'config':config}
    output.mkdir(parents=True,exist_ok=True)
    if manifest_path.exists():
        if json.loads(manifest_path.read_text())!=manifest: raise ValueError('Evaluation identity changed')
    else:
        if result_path.exists(): raise ValueError('Existing results have no protocol identity')
        write_json(manifest_path,manifest)
    saved={}
    if result_path.exists():
        if not resume: raise FileExistsError('Use explicit --resume for existing evaluation results')
        for line in result_path.read_text().splitlines():
            row=json.loads(line); key=str(row['id'])
            if key in saved or key not in ids or row.get('protocol')!=PROTOCOL or row.get('adapter')!=label:
                raise ValueError('Invalid saved evaluation identity')
            saved[key]=row
        if retry_errors: saved={key:row for key,row in saved.items() if row.get('status')=='completed'}
    if len(saved)<len(ids):
        policy=TransformersPolicy(config,trainable=False)
        try:
            for i,source in enumerate(records):
                key=str(source['id'])
                if key in saved: continue
                saved[key]=evaluate_one(source,label,policy,i)
                write_rows(result_path,[saved[key] for key in ids if key in saved])
                print(f'{label} protocol={PROTOCOL} evaluated={len(saved)}/{len(ids)}',flush=True)
        finally:
            del policy
            gc.collect()
    results=[saved[key] for key in ids]
    summary={'protocol':PROTOCOL,'records':len(results),
             'final_answer_accuracy':sum(r['final_answer_correct'] for r in results)/len(results),
             'errors':sum(r['status']!='completed' for r in results),
             'graph_metrics':'not applicable; no graph is requested, constructed or scored'}
    write_json(output/f'{label}_summary.json',summary)
    return results,summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True,help='Private scoring JSONL; sample without replacement')
    p.add_argument('--base-model',required=True)
    p.add_argument('--base-revision',help='Fixed Hub commit; not needed for a local model directory')
    p.add_argument('--adapter',required=True,help='LABEL=PATH');p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--adapter-revision',help='Fixed Hub commit; not needed for a local adapter directory')
    p.add_argument('--max-new-tokens',type=int,default=2048)
    p.add_argument('--seed',type=int,default=42,help='Seed for evaluation sampling and model generation')
    p.add_argument('--limit',type=int,default=200,help='Number of questions to sample without replacement')
    p.add_argument('--resume',action='store_true');p.add_argument('--retry-errors',action='store_true')
    a=p.parse_args()
    if a.retry_errors and not a.resume: p.error('--retry-errors requires --resume')
    if '=' not in a.adapter: p.error('--adapter must be LABEL=PATH')
    if a.max_new_tokens < 1: p.error('--max-new-tokens must be positive')
    label,adapter=a.adapter.split('=',1)
    records=[json.loads(line) for line in a.data.read_text().splitlines() if line.strip()]
    try:
        records=select_eval_records(records,a.seed,a.limit)
    except ValueError as exc:
        p.error(str(exc))
    _,summary=evaluate_adapter(records,label,adapter,a.base_model,a.output_dir,a.max_new_tokens,a.seed,
                              a.resume,a.retry_errors,a.base_revision,a.adapter_revision)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
