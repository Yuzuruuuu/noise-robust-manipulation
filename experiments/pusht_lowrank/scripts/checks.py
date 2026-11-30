"""Engineering gates using real data, gradients, saved recovery, and native physics."""
import copy
import importlib.util
import math
import tempfile
from pathlib import Path
import numpy as np
import torch
from .common import (ROOT, EXP, GROUPS, IMAGE, configure, seed_all, rng_state, restore_rng,
                     learning_rate, write_json, read_json, STEPS)
from .model import (config, datasets, processors, loader, build_model, optimizer_for,
                    training_loss, consistency_loss, deterministic_actions, sample_noise,
                    observation_batch)
from .train import save_checkpoint, restore_checkpoint

def environment_checks():
    from ..envs.adapter import PushTAdapter
    # Compare the observation adapter with the retained native environment.
    ref_path = EXP / 'envs/pusht.py'
    spec = importlib.util.spec_from_file_location('lowrank_reference_pusht',ref_path)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    initial = read_json(EXP / 'configs/initial_states.json')['seeds']
    identical = 0
    coverage_roundoff = 0.
    for seed in range(200000,200100):
        original = ref.PushTEnv(render_size=224,render_action=False)
        envs = [PushTAdapter(c,300000+seed) for c in ['original','color_native','texture_native']]
        original.seed(seed)
        original.reset()
        for env in envs:
            env.reset(seed, initial[str(seed)]['state'])
            assert abs(env.coverage()-initial[str(seed)]['coverage']) < 1e-10
        np.testing.assert_array_equal(original.render('rgb_array'),envs[0].observation()[0])
        for action in np.random.default_rng(seed).uniform(0,512,(8,2)):
            original.step(action)
            obs = [env.step(action) for env in envs]
            np.testing.assert_array_equal(original.render('rgb_array'),obs[0][0][0])
            for env in envs[1:]:
                np.testing.assert_array_equal(envs[0].state(),env.state())
                difference = abs(env.coverage()-envs[0].coverage())
                coverage_roundoff = max(coverage_roundoff,difference)
                # Shapely union of set-ordered shapes can differ at roundoff only.
                assert difference < 1e-12, difference
            identical += 1
        for env in envs:
            env.close()
        original.close()
    # Real rollout boundary logic with a controlled environment: stop within a chunk.
    from . import rollout
    real_adapter = rollout.PushTAdapter
    class FakeEnv:
        def __init__(self,*args): self.n=0
        def reset(self,*args): return np.zeros((224,224,3),np.uint8),np.zeros(2,np.float32)
        def state(self): return np.zeros(5)
        def coverage(self): return .1 if self.n == 0 else (.96 if self.n == 6 else .5)
        def step(self,action):
            self.n += 1
            return self.reset(),self.coverage(),self.n==6,False
        def close(self): pass
    class FakePredictor:
        def reset(self): self.forward_count=0
        def __call__(self,*args):
            self.forward_count+=1
            return np.tile([-1.,600.],(4,1))
    try:
        rollout.PushTAdapter=FakeEnv
        result=rollout.run_episode(FakePredictor(),200000,'original')
        assert result['executed_steps']==6 and result['model_forward_count']==2
        assert result['inference_steps']==[0,4] and result['success_reach']
        assert result['clip_count']==6
    finally:
        rollout.PushTAdapter=real_adapter
    return {'initial_states_verified':100,'pixel_identical_post_action_frames':identical,
            'maximum_coverage_roundoff':coverage_roundoff,
            'cross_background_physics_equal':True,'block_success_stop_and_clipping':True}

def model_checks():
    configure()
    cfg=config()
    cfg.num_workers=0
    train,_=datasets(cfg)
    pre,post=processors(cfg,train)
    batch=pre(next(iter(loader(train,cfg,indices=list(range(cfg.batch_size))))))
    results={}
    common=torch.load(EXP/'configs/common_initialization.pt',weights_only=True,map_location='cpu')
    for group,(low,cons) in GROUPS.items():
        model=build_model(cfg,group)
        optimizer=optimizer_for(model)
        noise=torch.Generator().manual_seed(42)
        expected=115200 if low else 197120
        assert sum(p.numel() for p in model.encoder_img_feat_input_proj.parameters())==expected
        for name,param in model.state_dict().items():
            if not name.startswith('encoder_img_feat_input_proj.'):
                assert torch.equal(param.cpu(),common[name]),name
        calls=[]
        handle=model.backbone.register_forward_hook(lambda *args: calls.append(1))
        model.train()
        loss,metrics=training_loss(model,batch,group,0,1,noise)
        loss.backward()
        assert len(calls)==1
        handle.remove()
        grad=sum(float(p.grad.square().sum()) for p in model.backbone.parameters() if p.grad is not None)**.5
        assert math.isfinite(grad) and grad>0
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),10,error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        raw,features=model.encode([batch[IMAGE]])
        assert raw[0].shape==(cfg.batch_size,384,14,14)
        assert model.encoder_img_feat_input_proj(features[0]).shape==(cfg.batch_size,512,14,14)
        modes=[m.training for m in model.modules()]
        zero=consistency_loss(model,features,batch,torch.zeros_like(features[0]),sigma=0)
        assert zero.item()==0 and modes==[m.training for m in model.modules()]
        del zero
        changed={**batch,'action':torch.full_like(batch['action'],1234)}
        with torch.no_grad():
            a=deterministic_actions(model,features,batch)
            b=deterministic_actions(model,features,changed)
        assert torch.equal(a,b)
        delta=sample_noise(features[0],batch['index'].tolist(),1,noise)
        same_delta=sample_noise(features[0],batch['index'].tolist(),1,torch.Generator())
        assert torch.equal(delta,same_delta)
        auxiliary=consistency_loss(model,features,batch,delta)
        auxiliary.backward()
        aux_grad=sum(float(p.grad.square().sum()) for p in model.backbone.parameters() if p.grad is not None)**.5
        assert math.isfinite(aux_grad) and aux_grad>0
        assert not any(p.grad is not None for p in model.vae_encoder.parameters())
        optimizer.zero_grad(set_to_none=True)
        del raw,features,auxiliary,a,b,delta,same_delta,loss
        # Full next-update equivalence after disk roundtrip (including stochastic backbone/VAE/dropout).
        with tempfile.TemporaryDirectory(dir=EXP/'logs') as directory:
            path=Path(directory)/'checkpoint.pt'
            save_checkpoint(path,model,optimizer,{'manifest_hash':'check','group':group,'step':1},noise)
            def update():
                optimizer.zero_grad(set_to_none=True)
                for pg in optimizer.param_groups: pg['lr']=learning_rate(1)
                loss,metrics=training_loss(model,batch,group,1,1,noise)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),10,error_if_nonfinite=True)
                optimizer.step()
                return metrics
            first=update()
            after={k:v.cpu().clone() for k,v in model.state_dict().items()}
            restore_checkpoint(path,model,optimizer,noise,'check',group)
            second=update()
            assert first==second,(first,second)
            max_error=max(float((v.cpu()-after[k]).abs().max()) for k,v in model.state_dict().items())
            assert max_error==0,max_error
        results[group]={'batch_size':cfg.batch_size,'metrics':metrics,'backbone_grad_norm':grad,'aux_backbone_grad_norm':aux_grad,
                        'projection_parameters':expected,'backbone_calls_per_batch':1,
                        'zero_noise_loss':0,'recovery_max_parameter_error':max_error,
                        'peak_cuda_bytes':torch.cuda.max_memory_allocated()}
        del model,optimizer,after
        torch.cuda.empty_cache()
    # lambda=0 must be identical to supervised baseline, including RNG progression.
    model=build_model(cfg,'A_full').train()
    noise=torch.Generator().manual_seed(42)
    state=rng_state()
    loss_a,_=training_loss(model,batch,'A_full',0,1,noise)
    loss_a.backward()
    grads={k:p.grad.cpu().clone() for k,p in model.named_parameters() if p.grad is not None}
    final_rng=rng_state()
    model.zero_grad(set_to_none=True)
    restore_rng(state)
    loss_c,_=training_loss(model,batch,'C_consistency',0,1,noise,weight_override=0)
    loss_c.backward()
    assert loss_a.item()==loss_c.item()
    assert all(torch.equal(p.grad.cpu(),grads[k]) for k,p in model.named_parameters() if p.grad is not None)
    assert torch.equal(final_rng['cuda'][0],rng_state()['cuda'][0])
    assert learning_rate(0)==1e-4 and learning_rate(STEPS-1)==1e-5
    results['lambda_zero_exact']=True
    return results

if __name__=='__main__':
    configure()
    result={'environment':environment_checks()}
    write_json(EXP/'logs/checks.json',result)
    result['models']=model_checks()
    result['passed']=True
    write_json(EXP/'logs/checks.json',result)
    print(result,flush=True)
