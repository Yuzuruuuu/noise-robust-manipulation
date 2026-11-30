"""Audit all 180 H/B pairs, actual input pixels, command streams and fingerprints."""
import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from .audit_execution import verify_execution
from .audit_h_eval_sources import audit as source_audit
from .backend import assert_same_snapshot
from .corruptions import RGBCorruptor
from .evaluate_parallel import select_conditions,validate_outcome
from .h_statistics import paired_statistics
from .io_utils import sha256,write_json
from .observations import ObservationAdapter
from .protocol import read_config,digest


def audit(root,b_root):
    root,b_root=Path(root),Path(b_root); read=lambda p:json.loads(p.read_text())
    c=read_config('H_lowrank_augmentation.json'); plan=read_config('evaluation_v2.json'); noise=read_config('corruptions.json')
    selected=select_conditions(plan,noise); frozen=read(root/'initial_states.json'); scenes=frozen['scenes']
    assert [s['seed'] for s in scenes]==list(range(200000,200020))
    assert frozen['config_sha256']==digest(c)
    assert scenes==read(b_root/'initial_states.json')['scenes'][:20]
    source_audit(b_root)
    training=read(root/'training_final_audit.json')
    assert training['status']=='passed' and training['final'] and training['step']==42300 and training['completed_epochs']==50
    assert training['augmentation_exposures']==902200 and training['clean_exposures']==1804400
    checkpoint=root/'final.pt'; assert sha256(checkpoint)==training['sha256']
    payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert payload['config']==c and payload['step']==42300 and payload['completed_epochs']==50 and not payload['smoke']
    statistics=payload['statistics']; del payload
    assert statistics==read(b_root/'runs/B_lowrank_seed42/statistics.json')
    h_sig=read(root/'evaluation_20/evaluation_config.json'); b_sig=read(b_root/'evaluation_v2/evaluation_config.json')
    assert h_sig['config']==c and h_sig['checkpoint_sha256']==training['sha256']
    assert h_sig['scene_sha256']==sha256(root/'initial_states.json')
    assert b_sig['scene_sha256']==sha256(b_root/'initial_states.json')
    assert b_sig['checkpoint_sha256']==sha256(b_root/'runs/B_lowrank_seed42/final.pt')
    assert h_sig['conditions']==b_sig['conditions']==selected
    assert h_sig['corruption_sha256']==b_sig['corruption_sha256']==digest(noise)
    assert h_sig['evaluation_protocol']==plan
    for name,value in h_sig['code_sha256'].items(): assert sha256(Path(__file__).with_name(name))==value,name
    h_status=read(root/'evaluation_20/status.json'); b_status=read(b_root/'evaluation_v2/status.json')
    assert h_status['status']=='complete' and h_status['completed']==180 and h_status['reused_rollouts']==0
    assert b_status['status']=='complete' and b_status['completed']==900
    adapter=ObservationAdapter(c,statistics,'cpu')
    values={m:np.zeros((20,9)) for m in ('H','B')}; records=[]; mismatches=[]; infra={'H':0,'B':0}; failures={'H':0,'B':0}
    for i,scene in enumerate(scenes):
        for j,condition in enumerate(selected):
            pair={'seed':scene['seed'],'condition':condition['id']}; initial_raw={}
            for method,base,sig in [('H',root/'evaluation_20',h_sig),('B',b_root/'evaluation_v2',b_sig)]:
                folder=base/condition['id']/str(scene['seed']); outcome=read(folder/'outcome.json')
                validate_outcome(outcome,condition,scene['seed'],sig)
                assert outcome['method']==('H_lowrank_augmentation' if method=='H' else 'B_lowrank')
                assert outcome['training_seed']==42
                assert outcome['termination'] in ('success','time_limit','invalid_action')
                assert outcome['success']==(outcome['termination']=='success')
                assert 0<=outcome['commands']<=500
                if outcome['termination']=='time_limit': assert outcome['commands']==500
                attempt=folder/outcome['attempt']; assert_same_snapshot(read(attempt/'initial_state.json'),scene['initial_state'])
                execution=verify_execution(attempt,outcome)
                required=['attempt.json','initial_state.json','final_state.json','trajectory.npz']
                if outcome['queries']:
                    raw=cv2.cvtColor(cv2.imread(str(attempt/'initial_raw.png')),cv2.COLOR_BGR2RGB)
                    observed=cv2.cvtColor(cv2.imread(str(attempt/'initial_policy_input.png')),cv2.COLOR_BGR2RGB)
                    views={name:adapter.simulator_frame(frame) for name,frame in zip(c['cameras'],np.split(raw,3,axis=1))}
                    expected=np.concatenate(list(RGBCorruptor(condition,300000+scene['seed'],noise).apply_views(views,0).values()),axis=1)
                    np.testing.assert_array_equal(observed,expected)
                    initial_raw[method]=raw
                    required+=['initial_raw.png','initial_policy_input.png','raw.mp4','policy_input.mp4','predictions.jsonl']
                files={'outcome.json':sha256(folder/'outcome.json')}
                for name in required:
                    assert (attempt/name).stat().st_size>0
                    files[f"{outcome['attempt']}/{name}"]=sha256(attempt/name)
                for event in folder.glob('attempt_*/attempt.json'):
                    infra[method]+=read(event)['status']=='infrastructure_error'
                failures[method]+=outcome['termination']=='invalid_action'
                values[method][i,j]=outcome['success']
                pair[method]={'success':outcome['success'],'termination':outcome['termination'],'commands':outcome['commands'],
                              'folder':str(folder.resolve()),'files':files,'execution':execution}
            if set(initial_raw)=={'H','B'}:
                a,b=initial_raw['H'],initial_raw['B']; same=np.array_equal(a,b)
                delta=np.abs(a.astype(float)-b.astype(float)) if a.shape==b.shape else None
                pair['initial_rgb_comparison']={'identical':same,'mean_abs':float(delta.mean()) if delta is not None else None,
                                                'max_abs':float(delta.max()) if delta is not None else None}
                if not same: mismatches.append({'seed':scene['seed'],'condition':condition['id'],**pair['initial_rgb_comparison']})
            else: pair['initial_rgb_comparison']={'identical':None,'reason':'at least one policy had zero valid queries'}
            records.append(pair)
    stats=paired_statistics(values['H'],values['B'],[c['id'] for c in selected])
    return {'status':'passed','checked_unix':time.time(),'checkpoint_sha256':training['sha256'],
        'B_checkpoint_sha256':b_sig['checkpoint_sha256'],'scene_count':20,'H_rollouts':180,'B_paired_rollouts':180,
        'B_archived_rollouts':900,'complete_denominator':True,'actual_input_noise_pixels_verified':True,
        'execution_streams_verified':True,'policy_failures_in_denominator':failures,'infrastructure_error_attempts':infra,
        'initial_rgb_mismatches':mismatches,'values':{m:v.tolist() for m,v in values.items()},
        **stats,'records':records,'comparison_scope':'H new 180 vs B exact same first 20 scenes and nine conditions',
        'distribution_scope':'seen corruption distributions on new scenes; not unseen corruption OOD',
        'training_budget_scope':'50 epochs each; H 42300 vs B 28200 optimizer updates; single training seed'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--b-root',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(4);write_json(a.root/'H20_audit.json',audit(a.root,a.b_root))
