"""CPU parity smoke: common weights/RNG and exact action/ACT-KL equivalence."""
import hashlib, json, torch
from .i_protocol import read_config
from .i_model import build_policy
from .i_bbox import attach_bbox, training_loss

torch.set_num_threads(4)
c=read_config('experiment.json')
torch.manual_seed(42)
p=build_policy(c,'cpu')
before={k: hashlib.sha256(v.detach().numpy().tobytes()).hexdigest() for k,v in p.state_dict().items()}
rng=torch.get_rng_state().clone()
batch={'observation.state':torch.zeros(1,14),'action':torch.zeros(1,8,14),'action_is_pad':torch.zeros(1,8,dtype=torch.bool)}
for camera in c['cameras']: batch['observation.images.'+camera]=torch.zeros(1,3,224,224)
p.eval()
with torch.no_grad(): a=p.predict_action_chunk(batch)
p.train(); training_rng=torch.get_rng_state().clone()
loss,values=p(batch)
del loss
torch.set_rng_state(rng); attach_bbox(p)
assert torch.equal(rng,torch.get_rng_state())
assert before=={k:hashlib.sha256(v.detach().numpy().tobytes()).hexdigest() for k,v in p.state_dict().items() if not k.startswith('bbox_head.')}
p.eval()
with torch.no_grad(): b=p.predict_action_chunk({k:v for k,v in batch.items() if k.startswith('observation.')})
torch.testing.assert_close(a,b,rtol=0,atol=0)
p.train(); torch.set_rng_state(training_rng)
loss,now=training_loss(p,batch,torch.zeros(1,3,4),torch.ones(1,3,dtype=torch.bool), diagnostics=True)
assert abs(values['l1_loss']-now['l1_loss'])<1e-8,(values,now)
assert abs(values['kld_loss']-now['kld_loss'])<1e-8,(values,now)
assert all(now['gradient_bbox_'+n]>0 for n in ('dino','projection','act'))
assert all(now['gradient_action_l1_'+n]>0 for n in ('dino','projection','act'))
print(json.dumps({'shared_init_preserved':True,'rng_preserved':True,'inference_exact_equal':True,'training_action_kl_equal':True,'metrics':now}))
