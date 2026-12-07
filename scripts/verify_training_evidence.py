"""Check the delivered data, real training records, and both adapter tensors.

No external course folder or GPU is needed. --base optionally checks the public
GPT-2 checkpoint's SHA as well. This verifies evidence consistency, not a claim
that arbitrary model answers are factually correct.
"""
import argparse,ast,hashlib,json,sys
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1]

def read(path):return json.loads((ROOT/path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--base');p.add_argument('--output',default=str(ROOT/'evidence/training_verification.json'));args=p.parse_args()
    torch.set_num_threads(2);checks={};details={}
    manifest=read('data/dataset_manifest.json')
    groups={}
    for split in ['train','validation','test']:
        file=ROOT/'data'/f'nectar_{split}.jsonl'
        rows=[json.loads(x) for x in file.read_text(encoding='utf-8').splitlines()]
        groups[split]={r['question_sha256'] for r in rows}
        checks[f'{split}_file_hash']=sha(file)==manifest['file_sha256'][file.name]
        checks[f'{split}_count']=len(rows)==manifest['split_counts'][split]
        checks[f'{split}_no_duplicate_questions']=len(groups[split])==len(rows)
        checks[f'{split}_real_rank1_answers']=all(r['answer_rank']==1 and r['id']==f'nectar-{r["row_index"]}' and len(r['answer'])>=30 for r in rows)
        checks[f'{split}_question_hashes']=all(hashlib.sha256(r['question'].lower().encode()).hexdigest()==r['question_sha256'] for r in rows)
        checks[f'{split}_manual_exclusions_absent']=not ({r['row_index'] for r in rows}&set(manifest['manual_exclusion_row_indices']))
    checks['train_validation_disjoint']=not(groups['train']&groups['validation'])
    checks['train_test_disjoint']=not(groups['train']&groups['test'])
    checks['validation_test_disjoint']=not(groups['validation']&groups['test'])
    tensors={}
    for stage,folder in [('sft','qa_base'),('rl','rl_format')]:
        config=read(f'evidence/{stage}/config.json');history=read(f'evidence/{stage}/history.json');summary=read(f'evidence/{stage}/summary.json')
        model=ROOT/'models'/folder/'adapter_model.safetensors';tensors[stage]=load_file(str(model),device='cpu')
        checks[f'{stage}_adapter_sha']=sha(model)==summary['adapter_sha256']
        checks[f'{stage}_history_sha']=sha(ROOT/f'evidence/{stage}/history.json')==summary['history_sha256']
        checks[f'{stage}_dataset_manifest_sha']=sha(ROOT/'data/dataset_manifest.json')==config['dataset_manifest_sha256']
        checks[f'{stage}_tensors_finite']=all(torch.isfinite(t).all().item() for t in tensors[stage].values())
        checks[f'{stage}_lora_B_nonzero']=any(t.abs().sum().item()>0 for k,t in tensors[stage].items() if 'lora_B' in k)
        checks[f'{stage}_only_lora_parameters']=all('lora_' in k for k in tensors[stage])
        checks[f'{stage}_all_history_finite']=all(all(not isinstance(v,float) or torch.isfinite(torch.tensor(v)).item() for v in r.values()) for r in history)
        details[stage]={'adapter_sha256':sha(model),'tensor_count':len(tensors[stage]),'parameter_count':sum(t.numel() for t in tensors[stage].values()),'history_entries':len(history)}
        if stage=='sft':
            checks['sft_epochs_completed']=len(history)==config['epochs_requested']==summary['epochs_completed']
            checks['sft_validation_nll_improved']=summary['best_validation_nll']<summary['initial_validation_nll']
            checks['sft_source_snapshot_sha']=sha(ROOT/'evidence/sft/train_policy_executed.py')==config['script_sha256']
        else:
            checks['rl_steps_completed']=len(history)==config['steps_requested']==summary['steps_completed']
            checks['rl_step_numbers_contiguous']=[r['step'] for r in history]==list(range(1,len(history)+1))
            checks['rl_nonzero_gradients']=all(r['gradient_norm']>0 for r in history)
            checks['rl_started_from_exact_sft']=sha(ROOT/'models/qa_base/adapter_model.safetensors')==config['initial_adapter_sha256']
            checks['rl_training_source_sha']=sha(ROOT/'scripts/train_policy.py')==config['script_sha256']
            rolloutfile=ROOT/'evidence/rl/rollouts.jsonl'
            rollouts=[json.loads(x) for x in rolloutfile.read_text(encoding='utf-8').splitlines()]
            train_ids={json.loads(x)['id'] for x in (ROOT/'data/nectar_train.jsonl').read_text(encoding='utf-8').splitlines()}
            checks['rl_rollouts_hash']=sha(rolloutfile)==summary['rollouts_sha256']
            checks['rl_rollouts_count']=len(rollouts)==summary['rollouts']==summary['steps_completed']*config['rollout_batch_size']
            checks['rl_only_training_questions']=all(r['id'] in train_ids for r in rollouts)
            checks['rl_valid_action_count']=all(1<=r['valid_generated_tokens']<=64 for r in rollouts)
    checks['sft_rl_tensor_keys_equal']=set(tensors['sft'])==set(tensors['rl'])
    checks['rl_changed_trained_weights']=any(not torch.equal(tensors['sft'][k],tensors['rl'][k]) for k in tensors['sft'])
    checks['policy_gradient_regression_passed']=read('evidence/policy_gradient_verification.json')['passed']
    def sft_ast(path):
        module=ast.parse(Path(path).read_text(encoding='utf-8'))
        return ast.dump(next(node for node in module.body if isinstance(node,ast.FunctionDef) and node.name=='train_sft'),include_attributes=False)
    checks['source_refactor_preserved_sft_branch']=sft_ast(ROOT/'evidence/sft/train_policy_executed.py')==sft_ast(ROOT/'scripts/train_policy.py')
    if args.base:
        checks['optional_public_base_sha']=sha(Path(args.base)/'model.safetensors')==read('evidence/sft/config.json')['base_model_sha256']
    if (ROOT/'TRAINING_EVIDENCE.json').exists():
        final_manifest=read('TRAINING_EVIDENCE.json')
        mismatches=[name for name,entry in final_manifest['immutable_artifact_files'].items()
                    if not (ROOT/name).exists() or sha(ROOT/name)!=entry['sha256'] or (ROOT/name).stat().st_size!=entry['bytes']]
        checks['final_manifest_all_artifact_hashes']=not mismatches
        details['manifest_mismatches']=mismatches
    report={'passed':all(checks.values()),'count':len(checks),'checks':checks,'details':details,
      'scope':'Data isolation, recorded source/checkpoint hashes, finite changed adapter tensors, real step/rollout consistency; no factuality guarantee.'}
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    Path(args.output).write_text(json.dumps(report,indent=2),encoding='utf-8',newline='\n')
    print(json.dumps(report,indent=2));return 0 if report['passed'] else 1
if __name__=='__main__':sys.exit(main())
