"""Real GPT-2/Nectar SFT followed by on-policy Monte Carlo policy gradients.

Both checkpoints are small LoRA adapters over the same frozen public GPT-2.
RL samples *every* output token from its policy, scores the actual completion,
and differentiates the sum of that trajectory's valid action log probabilities.
No formatted target answer is used as an RL training label.
"""
import argparse, copy, hashlib, importlib.metadata, json, math, random, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, TaskType, get_peft_model

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from helper_lib.rl_model import build_prompt,sft_prompt,evaluate_format,load_policy,generate_response

def read_rows(split):
    return [json.loads(x) for x in (ROOT/'data'/f'nectar_{split}.jsonl').read_text(encoding='utf-8').splitlines()]

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save_json(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8',newline='\n')
def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False

class QADataset(Dataset):
    def __init__(self,rows,tokenizer,max_length=256):
        self.items=[]
        for row in rows:
            prefix=tokenizer.encode(sft_prompt(row['question']))
            answer=tokenizer.encode(' '+row['answer'])+[tokenizer.eos_token_id]
            ids=(prefix+answer)[:max_length]
            labels=([-100]*len(prefix)+answer)[:max_length]
            self.items.append((ids,labels))
    def __len__(self): return len(self.items)
    def __getitem__(self,i): return self.items[i]

def collate(batch):
    length=max(len(x[0]) for x in batch)
    return {'input_ids':torch.tensor([x+[50256]*(length-len(x)) for x,y in batch]),
            'attention_mask':torch.tensor([[1]*len(x)+[0]*(length-len(x)) for x,y in batch]),
            'labels':torch.tensor([y+[-100]*(length-len(y)) for x,y in batch])}

@torch.no_grad()
def response_nll(model,loader,device):
    model.eval(); total=0.; count=0
    for batch in loader:
        batch={k:v.to(device) for k,v in batch.items()}
        with torch.autocast(device_type=device,dtype=torch.float16,enabled=device=='cuda'):
            loss=model(**batch,use_cache=False).loss
        n=(batch['labels'][:,1:]!=-100).sum().item(); total+=loss.item()*n; count+=n
    return total/count

def common_config(args):
    return {'seed':args.seed,'base_model':'openai-community/gpt2',
      'base_model_sha256':sha(Path(args.base)/'model.safetensors'),
      'dataset_manifest_sha256':sha(ROOT/'data/dataset_manifest.json'),
      'script_sha256':sha(__file__),'runtime':{x:importlib.metadata.version(x) for x in ['torch','transformers','peft','tokenizers','safetensors']},
      'device':torch.cuda.get_device_name(0) if args.device=='cuda' else 'cpu',
      'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}

def train_sft(args):
    seed_everything(args.seed)
    evidence=ROOT/'evidence/sft'; evidence.mkdir(parents=True,exist_ok=True)
    output=ROOT/'models/qa_base'
    tokenizer=AutoTokenizer.from_pretrained(args.base,local_files_only=True)
    tokenizer.pad_token=tokenizer.eos_token
    model=AutoModelForCausalLM.from_pretrained(args.base,local_files_only=True,dtype=torch.float32,attn_implementation='sdpa')
    config=LoraConfig(task_type=TaskType.CAUSAL_LM,r=16,lora_alpha=32,lora_dropout=0.05,
                     target_modules=['c_attn','c_proj','c_fc'],fan_in_fan_out=True,bias='none')
    model=get_peft_model(model,config).to(args.device)
    train=read_rows('train'); valid=read_rows('validation')
    loader=DataLoader(QADataset(train,tokenizer),batch_size=4,shuffle=True,collate_fn=collate,
                      generator=torch.Generator().manual_seed(args.seed))
    validloader=DataLoader(QADataset(valid,tokenizer),batch_size=4,collate_fn=collate)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.lr,weight_decay=0.01)
    scaler=torch.amp.GradScaler('cuda',enabled=args.device=='cuda')
    config={**common_config(args),'stage':'Module9 QA SFT reconstruction','reason':'No prior Module9 activity checkpoint was found locally.',
      'train_examples':len(train),'validation_examples':len(valid),'epochs_requested':args.epochs,
      'batch_size':4,'gradient_accumulation':4,'max_sequence_length':256,'learning_rate':args.lr,
      'lora':{'r':16,'alpha':32,'dropout':0.05,'target_modules':['c_attn','c_proj','c_fc']},
      'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
      'loss':'next-token cross entropy on answer tokens plus EOS only; prompt/pad labels=-100',
      'best_checkpoint_rule':'lowest validation answer token NLL'}
    save_json(evidence/'config.json',config)
    before=response_nll(model,validloader,args.device)
    history=[]; best=before; step=0; started=time.time()
    print(json.dumps({'stage':'sft','initial_validation_nll':before,'config':config}),flush=True)
    for epoch in range(1,args.epochs+1):
        model.train(); optimizer.zero_grad(set_to_none=True); losses=[]
        for batch_i,batch in enumerate(loader):
            batch={k:v.to(args.device) for k,v in batch.items()}
            with torch.autocast(device_type=args.device,dtype=torch.float16,enabled=args.device=='cuda'):
                loss=model(**batch,use_cache=False).loss
            losses.append(loss.item()); scaler.scale(loss/4).backward()
            if (batch_i+1)%4==0 or batch_i+1==len(loader):
                scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True); step+=1
        val=response_nll(model,validloader,args.device)
        row={'epoch':epoch,'optimizer_steps':step,'mean_training_batch_nll':float(np.mean(losses)),
             'validation_answer_nll':val,'elapsed_seconds':time.time()-started}
        history.append(row); print(json.dumps(row),flush=True); save_json(evidence/'history.json',history)
        if val<best:
            best=val; model.save_pretrained(output,safe_serialization=True)
            save_json(output/'training_metadata.json',{**config,'selected_epoch':epoch,'optimizer_steps':step,'validation_answer_nll':val})
    if not output.exists(): raise RuntimeError('SFT failed to improve validation NLL; no model exported')
    save_json(evidence/'summary.json',{'initial_validation_nll':before,'best_validation_nll':best,
      'epochs_completed':args.epochs,'optimizer_steps':step,'elapsed_seconds':time.time()-started,
      'adapter_sha256':sha(output/'adapter_model.safetensors'),'history_sha256':sha(evidence/'history.json')})

def lexical_f1(text,reference):
    import re
    stop={'the','a','an','is','are','of','to','and','in','for','it','that','this','with','be','as','on','you','can','answer'}
    a=set(re.findall(r"[a-z]+",text.lower()))-stop
    b=set(re.findall(r"[a-z]+",reference.lower()))-stop
    return 2*len(a&b)/max(1,len(a)+len(b))

def score_completion(text,reference):
    fmt=evaluate_format(text)
    # Partial prefix reward makes initial exploration less sparse; all rewards
    # still depend exclusively on tokens that were sampled by the current policy.
    prefix=2.0 if fmt['prefix'] else (0.6 if text.strip().startswith('Answer') else 0.)
    quality=lexical_f1(text,reference)
    reward=prefix+0.4*fmt['terminal_period']+0.3*fmt['single_paragraph']+0.3*fmt['body_length']+0.3*fmt['no_extra_turn']+2.*fmt['compliant']+quality
    words=text.lower().split(); repeated=1-len(set(words))/max(1,len(words))
    reward-=max(0.,repeated-0.35)*2
    return float(reward),fmt,quality

def action_log_probs(model,ids,attention,prompt_length,temperature):
    # Position ids must match left-padded generate(): pad positions do not shift
    # the actual question's positional embeddings during the gradient pass.
    positions=attention.long().cumsum(-1)-1; positions.masked_fill_(attention==0,0)
    logits=model(input_ids=ids,attention_mask=attention,position_ids=positions,use_cache=False).logits
    selected=logits[:,prompt_length-1:-1,:].float()/temperature
    actions=ids[:,prompt_length:]
    return -F.cross_entropy(selected.transpose(1,2),actions,reduction='none')

def valid_action_mask(actions,eos=50256):
    # Include the first EOS action (its probability was sampled), exclude all
    # padding tokens after it. Every non-terminated token receives the return.
    ended=actions.eq(eos)
    prior=ended.long().cumsum(-1)-ended.long()
    return prior.eq(0).float()

@torch.no_grad()
def eval_rows(model,tokenizer,rows,seed,max_tokens=64):
    model.eval(); outputs=[]
    for i,row in enumerate(rows):
        result=generate_response(model,tokenizer,row['question'],max_new_tokens=max_tokens,seed=seed+i,do_sample=False)
        reward,fmt,lexical=score_completion(result['completion'],row['answer'])
        outputs.append({'id':row['id'],'question':row['question'],'reference_answer':row['answer'],
             **result,'reward':reward,'lexical_f1':lexical})
    return {'n':len(outputs),'format_rate':float(np.mean([x['format']['compliant'] for x in outputs])),
            'mean_lexical_f1':float(np.mean([x['lexical_f1'] for x in outputs])),
            'mean_reward':float(np.mean([x['reward'] for x in outputs])),'outputs':outputs}

def train_rl(args):
    seed_everything(args.seed); started=time.time()
    evidence=ROOT/'evidence/rl'; evidence.mkdir(parents=True,exist_ok=True)
    output=ROOT/'models/rl_format'
    model,tokenizer=load_policy(args.base,ROOT/'models/qa_base',args.device,trainable=True)
    # Separate frozen SFT policy keeps a stable reference distribution.
    reference,_=load_policy(args.base,ROOT/'models/qa_base',args.device,trainable=False)
    for parameter in reference.parameters(): parameter.requires_grad_(False)
    train=read_rows('train'); valid=read_rows('validation')
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.lr,weight_decay=0.)
    scaler=torch.amp.GradScaler('cuda',enabled=args.device=='cuda')
    config={**common_config(args),'stage':'on-policy REINFORCE from the saved Module9 SFT adapter',
      'initial_adapter_sha256':sha(ROOT/'models/qa_base/adapter_model.safetensors'),
      'steps_requested':args.steps,'rollout_batch_size':8,'microbatch_size':2,'max_new_tokens':64,
      'temperature':0.8,'top_k':0,'top_p':1.0,'learning_rate':args.lr,'reference_kl_coefficient':0.02,
      'baseline':'leave-one-out batch mean of regularized sequence returns; detached',
      'loss':'-mean((return-baseline)*sum(valid action log probabilities))/64',
      'reference_penalty':'0.02 * sum(log pi_sampled - log pi_SFT) on sampled actions',
      'training_mode':'eval() disables dropout during both rollout and differentiable replay; autograd remains enabled',
      'format':'Answer: <5-60 words in a single paragraph ending with a period>',
      'checkpoint_selection':'highest validation format rate, then validation lexical F1; held-out test not used'}
    save_json(evidence/'config.json',config)
    baseline=eval_rows(model,tokenizer,valid,args.seed)
    save_json(evidence/'validation_before.json',baseline)
    print(json.dumps({'stage':'rl','validation_before':{k:v for k,v in baseline.items() if k!='outputs'}}),flush=True)
    best=(-1.,-1.); history=[]
    logfile=(evidence/'rollouts.jsonl').open('w',encoding='utf-8',newline='\n')
    rng=random.Random(args.seed)
    for step in range(1,args.steps+1):
        batch=rng.sample(train,8); model.eval()
        inputs=tokenizer([build_prompt(r['question']) for r in batch],return_tensors='pt',padding=True).to(args.device)
        plen=inputs.input_ids.shape[1]
        with torch.no_grad(),torch.autocast(device_type=args.device,dtype=torch.float16,enabled=args.device=='cuda'):
            ids=model.generate(**inputs,max_new_tokens=64,do_sample=True,temperature=.8,top_k=0,top_p=1.,
                pad_token_id=50256,eos_token_id=50256,use_cache=True)
        actions=ids[:,plen:]; mask=valid_action_mask(actions)
        attention=torch.cat([inputs.attention_mask,mask.long()],dim=1)
        texts=tokenizer.batch_decode(actions,skip_special_tokens=True)
        scores=[score_completion(t,r['answer']) for t,r in zip(texts,batch)]
        rewards=torch.tensor([x[0] for x in scores],device=args.device)
        old=[]; ref=[]
        with torch.no_grad(),torch.autocast(device_type=args.device,dtype=torch.float16,enabled=args.device=='cuda'):
            for start in range(0,8,2):
                old.append(action_log_probs(model,ids[start:start+2],attention[start:start+2],plen,.8))
                ref.append(action_log_probs(reference,ids[start:start+2],attention[start:start+2],plen,.8))
        old=torch.cat(old); ref=torch.cat(ref)
        sampled_kl=((old-ref)*mask).sum(1)
        returns=rewards-.02*sampled_kl
        baseline_values=(returns.sum()-returns)/(len(returns)-1)
        advantages=(returns-baseline_values).detach()
        optimizer.zero_grad(set_to_none=True); losses=[]
        for start in range(0,8,2):
            with torch.autocast(device_type=args.device,dtype=torch.float16,enabled=args.device=='cuda'):
                logp=action_log_probs(model,ids[start:start+2],attention[start:start+2],plen,.8)
                sequence_logp=(logp*mask[start:start+2]).sum(1)
                loss=-(sequence_logp*advantages[start:start+2]).sum()/8/64
            scaler.scale(loss).backward(); losses.append(loss.item())
        scaler.unscale_(optimizer)
        gradnorm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.).item()
        if not math.isfinite(gradnorm): raise RuntimeError('Nonfinite policy gradient')
        scaler.step(optimizer); scaler.update()
        row={'step':step,'mean_reward':rewards.mean().item(),'format_rate':float(np.mean([x[1]['compliant'] for x in scores])),
          'mean_lexical_f1':float(np.mean([x[2] for x in scores])), 'mean_sampled_sequence_kl':sampled_kl.mean().item(),
          'mean_regularized_return':returns.mean().item(),'policy_loss':sum(losses),'gradient_norm':gradnorm,'elapsed_seconds':time.time()-started}
        history.append(row)
        for i,(r,text,score) in enumerate(zip(batch,texts,scores)):
            logfile.write(json.dumps({'step':step,'id':r['id'],'completion':text,'reward':score[0],'format':score[1],
              'lexical_f1':score[2],'sampled_sequence_kl':sampled_kl[i].item(),'regularized_return':returns[i].item(),
              'advantage':advantages[i].item(),'valid_generated_tokens':int(mask[i].sum())},ensure_ascii=False)+'\n')
        logfile.flush()
        if step%10==0 or step==1:
            print(json.dumps(row),flush=True); save_json(evidence/'history.json',history)
        if step%20==0 or step==args.steps:
            validation=eval_rows(model,tokenizer,valid,args.seed)
            save_json(evidence/f'validation_step_{step:04d}.json',validation)
            key=(validation['format_rate'],validation['mean_lexical_f1'])
            print(json.dumps({'step':step,'validation':{k:v for k,v in validation.items() if k!='outputs'}}),flush=True)
            if key>best:
                best=key; model.save_pretrained(output,safe_serialization=True)
                save_json(output/'training_metadata.json',{**config,'selected_step':step,'validation_format_rate':key[0],'validation_lexical_f1':key[1]})
    logfile.close(); save_json(evidence/'history.json',history)
    save_json(evidence/'summary.json',{'steps_completed':args.steps,'rollouts':args.steps*8,'elapsed_seconds':time.time()-started,
      'best_validation_format_rate':best[0],'selected_validation_lexical_f1':best[1],
      'adapter_sha256':sha(output/'adapter_model.safetensors'),'history_sha256':sha(evidence/'history.json'),
      'rollouts_sha256':sha(evidence/'rollouts.jsonl')})

def main():
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['sft','rl']); p.add_argument('--base',default='E:/A5_model_cache/gpt2')
    p.add_argument('--device',default='cuda'); p.add_argument('--seed',type=int,default=20261202)
    p.add_argument('--epochs',type=int,default=6); p.add_argument('--steps',type=int,default=160); p.add_argument('--lr',type=float,default=None)
    args=p.parse_args(); args.lr=args.lr or (2e-4 if args.stage=='sft' else 6e-5)
    (train_sft if args.stage=='sft' else train_rl)(args)
if __name__=='__main__': main()
