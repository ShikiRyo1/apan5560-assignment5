"""Regression check for the Module11 last-log-probability broadcasting bug."""
import json,sys
from pathlib import Path
from types import SimpleNamespace
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from helper_lib.policy_gradient import action_log_probs,valid_action_mask

def main():
    torch.set_num_threads(2)
    class TinyPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.logits=torch.nn.Parameter(torch.zeros(2,6,5))
        def forward(self,**kw):
            self.positions=kw['position_ids'].clone()
            return SimpleNamespace(logits=self.logits)
    model=TinyPolicy()
    ids=torch.tensor([[4,2,1,3,0,0],[2,1,3,2,1,0]])
    attention=torch.tensor([[0,1,1,1,1,0],[1,1,1,1,1,1]])
    mask=valid_action_mask(ids[:,3:],eos=0)
    logp=action_log_probs(model,ids,attention,3,1.)
    advantages=torch.tensor([2.,-2.])
    loss=-((logp*mask).sum(1)*advantages).mean()
    loss.backward(); grad=model.logits.grad
    checks={
      'shape_each_generated_action':list(logp.shape)==[2,3],
      'first_eos_included_later_pad_excluded':mask.tolist()==[[1.,1.,0.],[1.,1.,1.]],
      'left_padding_position_ids_match_generation':model.positions[0].tolist()==[0,0,1,2,3,0],
      'positive_return_reinforces_first_action':grad[0,2,3].item()<0,
      'positive_return_reinforces_eos_action':grad[0,3,0].item()<0,
      'negative_return_penalizes_each_action':all(grad[1,2+j,int(ids[1,3+j])].item()>0 for j in range(3)),
      'after_eos_padding_gradient_zero':grad[0,4].abs().sum().item()==0,
      'prompt_token_gradients_zero':grad[:,:2].abs().sum().item()==0,
      'not_last_scalar_broadcast':grad[0,2].abs().sum().item()>0 and grad[1,2].abs().sum().item()>0,
    }
    # Enumerate an exact two-action one-step policy gradient, with an arbitrary
    # detached constant baseline. Gradient must equal -d E[reward]/d logits.
    z=torch.tensor([.2,-.1],requires_grad=True); p=z.softmax(0); rewards=torch.tensor([1.,4.])
    true_gradient=torch.autograd.grad(-(p*rewards).sum(),z,retain_graph=True)[0]
    reinforce=-(p.detach()*(rewards-2.)*z.log_softmax(0)).sum()
    enumerated_gradient=torch.autograd.grad(reinforce,z)[0]
    checks['enumerated_reinforce_equals_exact_expected_reward_gradient']=torch.allclose(true_gradient,enumerated_gradient,atol=1e-7)
    result={'checks':checks,'passed':all(checks.values()),'count':len(checks),
      'exact_gradient':true_gradient.tolist(),'enumerated_policy_gradient':enumerated_gradient.tolist()}
    out=ROOT/'evidence/policy_gradient_verification.json';out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2),encoding='utf-8',newline='\n')
    print(json.dumps(result,indent=2));assert result['passed']
if __name__=='__main__': main()
