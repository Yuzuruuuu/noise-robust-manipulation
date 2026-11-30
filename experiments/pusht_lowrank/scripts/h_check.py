"""Real batch64 H preflight: gradients, shared B initialization, leakage and exact replay."""
import argparse
import copy
import os
import time
import torch
from .common import configure,seed_all,write_json,rng_state,restore_rng,IMAGE
from .h_model import GROUPS,SPATIAL_GROUPS,budget,h_config,make_h,training_loss,pose_forward,pose_objective,latent_zero_diagnostic
from .h_dataset import HDataset,preprocess
from .h_train import out_dir,manifest,save,restore,grad_norms,lr_at
from .model import build_model,loader,processors,optimizer_for,Predictor


def tensor_tree_equal(x,y):
    if isinstance(x,torch.Tensor):return torch.equal(x,y)
    if isinstance(x,dict):return x.keys()==y.keys() and all(tensor_tree_equal(x[k],y[k]) for k in x)
    if isinstance(x,(list,tuple)):return len(x)==len(y) and all(tensor_tree_equal(a,b) for a,b in zip(x,y))
    return x==y


def check(group):
    configure();out=out_dir(group);digest=manifest(group,create=True);cfg=h_config(group)
    dataset=HDataset(cfg,group);pre,post=processors(cfg,dataset)
    raw=next(iter(loader(dataset,cfg)));batch=preprocess(pre,raw)
    assert len(raw['index'])==64 and tuple(batch['action'].shape)==(64,4,2)
    model=make_h(cfg,group=group)
    bcfg=h_config(group,'cpu');reference=build_model(bcfg,'B_lowrank')
    for name,value in reference.state_dict().items():
        assert torch.equal(value,model.state_dict()[name].cpu()),name
    del reference
    if budget(group)['pose_weight']==0:
        from .model import training_loss as original_b_loss
        reference=build_model(cfg,'B_lowrank');reference.train();opt=optimizer_for(reference)
        seed_all(42)
        original_b_loss(reference,batch,'B_lowrank',0,1,torch.Generator().manual_seed(42))[0].backward()
        torch.nn.utils.clip_grad_norm_(reference.parameters(),10,error_if_nonfinite=True);opt.step()
        expected={k:v.detach().cpu().clone() for k,v in reference.state_dict().items()}
        del reference,opt
        opt=optimizer_for(model);model.train();seed_all(42)
        training_loss(model,batch,0)[0].backward()
        assert all(p.grad is None for p in model.pose_head.parameters())
        torch.nn.utils.clip_grad_norm_(model.parameters(),10,error_if_nonfinite=True);opt.step()
        for k,v in expected.items():assert torch.equal(v,model.state_dict()[k].cpu()),f'B control parity: {k}'
        del model,opt,expected
        model=make_h(cfg,group=group)
    assert set(cfg.policy.input_features)=={IMAGE,'observation.state'}
    assert all(p.requires_grad for p in model.parameters())
    optimizer=optimizer_for(model);seed_all(42);torch.cuda.reset_peak_memory_stats()
    # Isolate pose-only gradients, independently of the supervised action branch.
    model.train();optimizer.zero_grad(set_to_none=True)
    _,_,pose=pose_forward(model,batch)
    pose_objective(model,pose,batch['target.object_pose'])[0].backward()
    isolated=grad_norms(model)
    reached = ('dino', 'down', 'pose') if group in SPATIAL_GROUPS else ('dino', 'down', 'up', 'encoder', 'decoder', 'pose')
    for name,norm in isolated.items():
        assert (norm > 0 if name in reached else norm == 0),(name,isolated)
    # Restart the initial model so benchmark updates follow the actual training path.
    del optimizer,model,pose
    model=make_h(cfg,group=group);optimizer=optimizer_for(model);seed_all(42)
    def update(step):
        model.train();optimizer.zero_grad(set_to_none=True)
        for pg in optimizer.param_groups:pg['lr']=lr_at(step,budget(group)['steps'])
        torch.cuda.synchronize();start=time.monotonic()
        loss,values=training_loss(model,batch,budget(group)['pose_weight'])
        assert torch.isfinite(loss)
        assert abs(values['loss']-(values['l1']+values['weighted_kl']+values['weighted_pose']))<1e-4
        loss.backward();norms=grad_norms(model)
        for name in ('dino','down','up','encoder','decoder','action'):assert norms[name]>0
        torch.nn.utils.clip_grad_norm_(model.parameters(),10,error_if_nonfinite=True);optimizer.step()
        torch.cuda.synchronize()
        return dict(seconds=time.monotonic()-start,gradients=norms,**values)
    steps=[update(i) for i in range(4)]
    # Predictor whitelists image/agent state, never executes the auxiliary head.
    calls=[];hook=model.pose_head.register_forward_hook(lambda *args:calls.append(1))
    predictor=Predictor(model,pre,post)
    small={k:v[:2] if isinstance(v,torch.Tensor) else v for k,v in raw.items()}
    normal=predictor.batch(small)
    shuffled=predictor.batch({**small,'target.object_pose':torch.full((2,3),float('nan'))})
    removed=predictor.batch({k:v for k,v in small.items() if k!='target.object_pose'})
    assert torch.equal(normal,shuffled) and torch.equal(normal,removed) and not calls
    hook.remove()
    checkpoint=out/'preflight_checkpoint.pt'
    save(checkpoint,model,optimizer,dict(group=group,manifest_hash=digest,step=4,epoch=1,next_batch=4))
    expected_loss=update(4)['loss']
    expected_model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    expected_optimizer=copy.deepcopy(optimizer.state_dict())
    restore(checkpoint,model,optimizer,group,digest)
    actual_loss=update(4)['loss']
    assert expected_loss==actual_loss,(expected_loss,actual_loss)
    for k,v in model.state_dict().items():assert torch.equal(v.cpu(),expected_model[k]),k
    assert tensor_tree_equal(expected_optimizer,optimizer.state_dict())
    # Exportable policy has no auxiliary parameters or GT file dependency.
    deploy=build_model(bcfg,'B_lowrank',initialize=False)
    deploy.load_state_dict({k:v for k,v in model.state_dict().items() if not k.startswith('pose_head.')},strict=True)
    result=dict(passed=True,group=group,manifest_hash=digest,batch_size=64,updates=4,
                shared_initialization_equal=True,zero_weight_update_equals_B=(budget(group)['pose_weight']==0),
                pose_only_gradients=isolated,steps=steps,
                gt_deleted_shuffled_actions_exact=True,pose_head_calls_in_predictor=0,
                strict_deployment_state_load=True,next_update_exact_replay=True,optimizer_exact_replay=True,
                parameters=sum(p.numel() for p in model.parameters()),
                peak_cuda_bytes=torch.cuda.max_memory_allocated(),gpu=torch.cuda.get_device_name(),timestamp=time.time(),
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                estimated_training_minutes=sum(s['seconds'] for s in steps[1:])/3*budget(group)['steps']/60,
                **latent_zero_diagnostic(model,batch))
    write_json(out/'preflight.json',result);print(result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--group',required=True,choices=GROUPS)
    check(parser.parse_args().group)
