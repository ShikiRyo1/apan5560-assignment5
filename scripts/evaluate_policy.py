"""Compare the frozen pre-RL and selected RL policies on untouched questions.

JSON contains every raw answer, not just selected successful examples. Lexical
F1 is a weak reference-overlap measure, explicitly not a factuality score.
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from helper_lib.rl_model import load_policy,generate_response
from train_policy import read_rows,eval_rows,QADataset,collate,response_nll,save_json,sha

def content_diagnostics(outputs):
    import re
    normalized=[' '.join(x['completion'].lower().split()) for x in outputs]
    copied=[]
    for row in outputs:
        q=row['question'].lower();a=row['completion'].lower()
        if ('bee' not in q and 'bee' in a and 'honey' in a) or ('triangle' not in q and 'triangle' in a and 'three sides' in a):
            copied.append(row['id'])
    return {'unique_completions':len(set(normalized)),'total_completions':len(outputs),
      'duplicate_completion_rate':1-len(set(normalized))/len(outputs),
      'possible_prompt_example_copy_ids':copied,
      'interpretation':'Different outputs demonstrate prompt sensitivity but do not prove factual correctness; example-copy flags need content review.'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--base',default='E:/A5_model_cache/gpt2');p.add_argument('--device',default='cuda')
    p.add_argument('--output',default=str(ROOT/'evidence/evaluation/heldout_comparison.json'));args=p.parse_args()
    torch.set_num_threads(4)
    rows=read_rows('test');train=read_rows('train');validation=read_rows('validation')
    assert not(set(x['question_sha256'] for x in rows)&set(x['question_sha256'] for x in train+validation))
    report={'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
      'evaluation_policy':'fixed 32 held-out Nectar questions; not used for training, reward tuning, or checkpoint selection',
      'seed':20261203,'max_new_tokens':64,'prompt':'identical build_prompt() for both checkpoints',
      'note':'Lexical F1 measures content-word overlap, not factual accuracy. Full answers must be inspected.',
      'test_data_sha256':sha(ROOT/'data/nectar_test.jsonl'),'base_sha256':sha(Path(args.base)/'model.safetensors'),
      'device':args.device,'stages':{}}
    for stage,folder in [('sft','qa_base'),('rl','rl_format')]:
        model,tokenizer=load_policy(args.base,ROOT/'models'/folder,args.device)
        greedy=eval_rows(model,tokenizer,rows,20261203)
        sample_outputs=[]
        for i,row in enumerate(rows):
            result=generate_response(model,tokenizer,row['question'],max_new_tokens=64,seed=20261203+i,do_sample=True,temperature=.8)
            sample_outputs.append({'id':row['id'],'question':row['question'],**result})
        nll=response_nll(model,DataLoader(QADataset(rows,tokenizer),batch_size=4,collate_fn=collate),args.device)
        repeated=[generate_response(model,tokenizer,rows[0]['question'],seed=97,do_sample=True) for _ in range(2)]
        report['stages'][stage]={'adapter_sha256':sha(ROOT/'models'/folder/'adapter_model.safetensors'),
          'greedy':greedy,'sampled':{'format_rate':float(np.mean([x['format']['compliant'] for x in sample_outputs])),
                                    'outputs':sample_outputs},
          'heldout_answer_token_nll':nll,'same_seed_token_ids_equal':repeated[0]['generated_token_ids']==repeated[1]['generated_token_ids'],
          'content_diagnostics':content_diagnostics(greedy['outputs'])}
        save_json(args.output,report)
        print(json.dumps({'stage':stage,'greedy_format_rate':greedy['format_rate'],'lexical_f1':greedy['mean_lexical_f1'],
          'sampled_format_rate':report['stages'][stage]['sampled']['format_rate'],'answer_token_nll':nll}),flush=True)
        del model
        if args.device=='cuda':torch.cuda.empty_cache()
    report['delta']={
      'greedy_format_rate':report['stages']['rl']['greedy']['format_rate']-report['stages']['sft']['greedy']['format_rate'],
      'sampled_format_rate':report['stages']['rl']['sampled']['format_rate']-report['stages']['sft']['sampled']['format_rate'],
      'lexical_f1':report['stages']['rl']['greedy']['mean_lexical_f1']-report['stages']['sft']['greedy']['mean_lexical_f1'],
      'heldout_answer_token_nll':report['stages']['rl']['heldout_answer_token_nll']-report['stages']['sft']['heldout_answer_token_nll']}
    save_json(args.output,report)
    print(json.dumps(report['delta']),flush=True)
if __name__=='__main__':main()
