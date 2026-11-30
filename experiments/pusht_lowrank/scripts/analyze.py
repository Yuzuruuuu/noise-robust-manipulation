"""Post-training, label-free diagnostics fixed before results in configs/analysis.json."""
import argparse
from collections import defaultdict
import time
import numpy as np
import torch
from .common import EXP, IMAGE, GROUPS, configure, read_json, write_json, sha256, lock
from .evaluate import load_last
from .model import loader, observation_batch, deterministic_actions, sample_noise

class Spectrum:
    def __init__(self,channels):
        self.n=0
        self.sum=torch.zeros(channels,dtype=torch.float64)
        self.gram=torch.zeros((channels,channels),dtype=torch.float64)

    def add(self,feature):
        x=feature.detach().permute(0,2,3,1).reshape(-1,feature.shape[1]).cpu().double()
        self.n+=len(x)
        self.sum+=x.sum(0)
        self.gram+=x.T@x

    def result(self):
        cov=(self.gram-self.sum[:,None]*self.sum[None,:]/self.n)/(self.n-1)
        values=torch.linalg.eigvalsh(cov).flip(0).clamp_min(0)
        # Roundoff below the covariance eigensolver's numerical floor is zero.
        threshold=float(values.max())*1e-12
        values[values<threshold]=0
        collapsed=bool(values.sum()==0)
        p=values.sqrt()/values.sqrt().sum() if not collapsed else values
        return {'stacked_tokens':self.n,'covariance_eigenvalues':values.tolist(),
                'collapsed':collapsed,'numerical_zero_threshold':threshold,
                'effective_rank':None if collapsed else float(torch.exp(-(p[p>0]*p[p>0].log()).sum())),
                'top_k_energy':{str(k):None if collapsed else float(values[:k].sum()/values.sum())
                                for k in [8,16,32,64,128]}}

def trajectory_ci(errors,valid,episodes):
    ids=np.unique(episodes)
    sums=np.array([errors[episodes==i][valid[episodes==i]].sum() for i in ids])
    counts=np.array([valid[episodes==i].sum() for i in ids])
    samples=np.random.default_rng(42).integers(0,len(ids),(10000,len(ids)))
    boot=sums[samples].sum(1)/counts[samples].sum(1)
    return {'mae_pixels':float(sums.sum()/counts.sum()),'ci95':np.quantile(boot,[.025,.975]).tolist(),
            'trajectory_count':len(ids),'frames':len(episodes),'bootstrap_unit':'source trajectory'}

@torch.inference_mode()
def analyze(group):
    configure()
    model,pre,post,cfg,train,val,digest=load_last(group)
    out=EXP/'analysis'/group
    spec=read_json(EXP/'configs/analysis.json')
    write_json(out/'lock.json',{'checkpoint_sha256':digest,'config_sha256':sha256(EXP/'configs/analysis.json'),
                               'source_sha256':sha256(__file__)})
    started=time.monotonic()
    indices=np.random.default_rng(spec['spectra_seed']).choice(len(train),512,replace=False)
    raw_spectrum,projected_spectrum=Spectrum(384),Spectrum(512)
    for batch in loader(train,cfg,indices=indices.tolist()):
        batch=pre(batch)
        raw,features=model.encode([batch[IMAGE]])
        raw_spectrum.add(raw[0])
        projected_spectrum.add(model.encoder_img_feat_input_proj(features[0]))
    spectra={'source_indices':indices.tolist(),'F':raw_spectrum.result(),'H':projected_spectrum.result()}
    write_json(out/'spectra.json',spectra)
    # Validation features are cached only after training, never across optimizer steps.
    features_all=torch.empty((len(val),384,14,14),dtype=torch.float32)
    q_all=torch.empty((len(val),2))
    actions_all=np.empty((len(val),4,2),np.float32)
    preds_all=np.empty_like(actions_all)
    valid_all=np.empty((len(val),4,2),bool)
    episodes=np.empty(len(val),np.int64)
    offset=0
    for original in loader(val,cfg):
        batch=pre(original)
        _,features=model.encode([batch[IMAGE]])
        pred=post(deterministic_actions(model,features,batch)).cpu().numpy()
        n=len(pred)
        features_all[offset:offset+n]=features[0].cpu()
        q_all[offset:offset+n]=batch['observation.state'].cpu()
        actions_all[offset:offset+n]=original['action'].numpy()
        preds_all[offset:offset+n]=pred
        valid_all[offset:offset+n]=np.broadcast_to((~original['action_is_pad'].numpy())[...,None],(n,4,2))
        episodes[offset:offset+n]=original['episode_index'].numpy()
        offset+=n
    assert offset==2514 and len(np.unique(episodes))==21
    original_mae=trajectory_ci(np.abs(preds_all-actions_all),valid_all,episodes)
    permutation=np.random.default_rng(spec['shuffle_seed']).permutation(len(val))
    shuffled=np.empty_like(preds_all)
    # Dummy image tensors supply only batch size; no image is re-encoded here.
    def feature_batch(ids):
        n=len(ids)
        return {IMAGE:torch.empty((n,3,224,224),device='cuda'),
                'observation.state':q_all[ids].to('cuda'),
                'action_is_pad':torch.from_numpy(~valid_all[ids,:,0]).to('cuda')}
    for start in range(0,len(val),8):
        ids=np.arange(start,min(start+8,len(val)))
        x=features_all[permutation[ids]].to('cuda')
        shuffled[ids]=post(deterministic_actions(model,[x],feature_batch(ids))).cpu().numpy()
    shuffled_mae=trajectory_ci(np.abs(shuffled-actions_all),valid_all,episodes)
    sensitivity_ids=np.random.default_rng(spec['sensitivity_sample_seed']).choice(len(val),512,replace=False)
    sensitivity=[]
    for noise_seed in spec['noise_seeds']:
        num=den=0
        pixel_num=0.
        for start in range(0,len(sensitivity_ids),8):
            ids=sensitivity_ids[start:start+8]
            x=features_all[ids].to('cuda')
            batch=feature_batch(ids)
            a0=deterministic_actions(model,[x],batch)
            delta=sample_noise(x,ids,0,torch.Generator(),seed=noise_seed)
            plus=deterministic_actions(model,[x+delta],batch)
            minus=deterministic_actions(model,[x-delta],batch)
            mask=(~batch['action_is_pad']).unsqueeze(-1).expand_as(a0)
            num+=float(((plus-a0).square()+(minus-a0).square())[mask].sum())
            pixel_num+=float(((post(plus)-post(a0)).abs()+(post(minus)-post(a0)).abs())[mask.cpu()].sum())
            den+=int(mask.sum())
        sensitivity.append({'noise_seed':noise_seed,'normalized_consistency':num/(2*.05**2*den),
                            'action_mean_absolute_change_pixels':pixel_num/(2*den)})
    np.savez_compressed(out/'validation_predictions.npz',prediction=preds_all,target=actions_all,
                        shuffled_prediction=shuffled,valid=valid_all,episode_index=episodes,
                        shuffle_permutation=permutation,sensitivity_indices=sensitivity_ids)
    write_json(out/'validation.json',{'original':original_mae,'shuffled':shuffled_mae,
               'shuffled_action_change_pixels':float(np.abs(shuffled-preds_all)[valid_all].mean()),
               'noise_sensitivity':sensitivity})
    del features_all
    from ..envs.adapter import PushTAdapter
    background_rows=[]
    state_rows=[]
    def describe(env):
        rgb,q=env.observation()
        batch=pre({IMAGE:torch.from_numpy(rgb.copy()).permute(2,0,1).float()[None]/255,
                   'observation.state':torch.from_numpy(q.copy())[None]})
        raw,x=model.encode([batch[IMAGE]])
        h=model.encoder_img_feat_input_proj(x[0])
        a=post(deterministic_actions(model,x,batch))
        return raw[0],x[0],h,a
    for seed in spec['background_states']:
        env=PushTAdapter('original',300000+seed)
        env.reset(seed)
        base_state=env.state().copy()
        base=describe(env)
        for condition in ['color_native','texture_native']:
            other=PushTAdapter(condition,300000+seed)
            other.reset(seed,base_state)
            values=describe(other)
            row={'seed':seed,'condition':condition,'tokens_compared':196,
                 'action_change_pixels':float((values[-1]-base[-1]).abs().mean())}
            for key,a,b in zip(['F','X','H'],base[:3],values[:3]):
                row[key+'_mse']=float((a-b).square().mean())
                row[key+'_relative_l2']=float((a-b).norm()/a.norm().clamp_min(1e-12))
            background_rows.append(row)
            other.close()
        for dx,dy,angle in spec['block_perturbations']:
            # Diagnostic rendering only: explicitly hold pushing state fixed, no physics step.
            env.env.block.angle=base_state[4]+angle
            env.env.block.position=(base_state[2]+dx,base_state[3]+dy)
            env.env.space.reindex_shapes_for_body(env.env.block)
            np.testing.assert_array_equal(env.state()[:2],base_state[:2])
            changed=describe(env)
            state_rows.append({'seed':seed,'block_delta':[dx,dy,angle],
                               'pusher_state':base_state[:2].tolist(),
                               'action_change_pixels':float((changed[-1]-base[-1]).abs().mean()),
                               'original_action':base[-1].cpu().tolist(),
                               'changed_action':changed[-1].cpu().tolist()})
        env.close()
    write_json(out/'background_sensitivity.json',background_rows)
    write_json(out/'state_response.json',state_rows)
    write_json(out/'summary.json',{'complete':True,'checkpoint_sha256':digest,
               'validation':original_mae,'shuffled_validation':shuffled_mae,
               'noise_sensitivity':sensitivity,
               'raw_effective_rank':spectra['F']['effective_rank'],
               'projected_effective_rank':spectra['H']['effective_rank'],
               'background_action_change_pixels':{c:float(np.mean([r['action_change_pixels'] for r in background_rows if r['condition']==c]))
                                                  for c in ['color_native','texture_native']},
               'state_response_action_change_pixels':float(np.mean([r['action_change_pixels'] for r in state_rows])),
               'wall_seconds':time.monotonic()-started})

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group',required=True,choices=GROUPS)
    args=parser.parse_args()
    with lock(EXP/'analysis'/args.group/'analyze.lock'):
        analyze(args.group)
