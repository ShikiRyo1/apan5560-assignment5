"""Freeze hashes for the completed, reviewable training/evaluation artifacts."""
import hashlib,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(relative):return json.loads((ROOT/relative).read_text(encoding='utf-8'))
def main():
    evaluation=read('evidence/evaluation/heldout_comparison.json')
    assert set(evaluation['stages'])=={'sft','rl'} and 'delta' in evaluation
    files=[]
    for directory in ['data','models/qa_base','models/rl_format','evidence/sft','evidence/rl','evidence/evaluation','helper_lib']:
        files.extend(p for p in (ROOT/directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    files.extend(ROOT/p for p in ['base_model_manifest.json','evidence/LINEAGE.md','TRAINING_REPORT.md',
      'scripts/prepare_nectar.py','scripts/train_policy.py','scripts/evaluate_policy.py',
      'scripts/verify_policy_gradient.py','scripts/verify_training_evidence.py','scripts/build_training_manifest.py'])
    hashes={p.relative_to(ROOT).as_posix():{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(set(files))}
    data=read('data/dataset_manifest.json');sft=read('evidence/sft/summary.json');rl=read('evidence/rl/summary.json')
    manifest={'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
      'course_lineage':'Module9 original GPT-2 + real Nectar QA LoRA reconstruction -> on-policy REINFORCE format post-training',
      'base':read('base_model_manifest.json'), 'data_split_counts':data['split_counts'],
      'sft':sft,'rl':rl,'selected_rl_step':read('models/rl_format/training_metadata.json')['selected_step'],
      'heldout_greedy_format_rates':{s:evaluation['stages'][s]['greedy']['format_rate'] for s in ['sft','rl']},
      'heldout_sampled_format_rates':{s:evaluation['stages'][s]['sampled']['format_rate'] for s in ['sft','rl']},
      'limitations':'Small GPT-2 QA subset; format scores and word overlap do not establish factual accuracy. Read full raw outputs and content review.',
      'immutable_artifact_files':hashes,
      'replay_outputs':'Verification reports and later CPU/HTTP replays are excluded from immutable hashes so rerunning checks does not invalidate the training record.'}
    (ROOT/'TRAINING_EVIDENCE.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8',newline='\n')
    print(f'Wrote TRAINING_EVIDENCE.json with {len(hashes)} artifact hashes')
if __name__=='__main__': main()
