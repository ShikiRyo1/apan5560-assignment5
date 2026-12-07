"""Token-aligned policy-gradient primitives, independent of Transformers."""
import torch
import torch.nn.functional as F

def action_log_probs(model,ids,attention,prompt_length,temperature):
    positions=attention.long().cumsum(-1)-1
    positions.masked_fill_(attention==0,0)
    logits=model(input_ids=ids,attention_mask=attention,position_ids=positions,use_cache=False).logits
    selected=logits[:,prompt_length-1:-1,:].float()/temperature
    return -F.cross_entropy(selected.transpose(1,2),ids[:,prompt_length:],reduction='none')

def valid_action_mask(actions,eos=50256):
    ended=actions.eq(eos)
    prior=ended.long().cumsum(-1)-ended.long()
    return prior.eq(0).float()
