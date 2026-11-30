"""Audit G's complete new rollouts and exactly matched historical A evidence."""
import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np
from .audit_execution import verify_execution
from .backend import assert_same_snapshot
from .corruptions import RGBCorruptor
from .evaluate import summarize
from .evaluate_parallel import select_conditions, validate_outcome
from .g_statistics import paired_statistics
from .io_utils import sha256, write_json
from .observations import ObservationAdapter
from .protocol import digest, read_config


def audit(root,a_root):
    read=lambda path:json.loads(path.read_text())
    config=read_config('experiment.json');noise=read_config('corruptions.json');plan=read_config('evaluation_v2.json')
    assert config['method']=='G_full_dinov3_large'
    selected=select_conditions(plan,noise)
    assert len(selected)==9 and plan['scene_count']==20 and plan['rollout_count']==180
    run=read(root/'run/run.json');status=read(root/'run/status.json')
    assert run['config']==config and not run['smoke'] and not run['validation_enabled']
    assert status['status']=='complete' and status['step']==28200 and status['completed_epochs']==50
    assert run['budget']['total_updates']==28200 and run['budget']['updates_per_epoch']==564
    initial=read(root/'preflight/initialization_audit.json')
    assert initial['config_sha256']==digest(config)
    assert initial['status']=='passed' and initial['historical_A_matches'] and initial['strict_restore_inference_equal']
    assert initial['rng_update_replay'] and len(initial['batch64_updates'])==4
    final=read(root/'final_checkpoint_audit.json')
    assert final['status']=='passed' and final['step']==28200 and final['completed_epochs']==50
    assert final['config']==config and final['fingerprint']==run['fingerprint']
    final_hash=sha256(root/'run/final.pt');assert final_hash==final['sha256']
    epochs=[json.loads(line) for line in (root/'run/epochs.jsonl').read_text().splitlines()]
    assert [e['epoch'] for e in epochs]==list(range(1,51))
    assert [e['step'] for e in epochs]==[564*i for i in range(1,51)]
    assert all(e['samples']==36088 and all(np.isfinite(v) for v in e.values()) for e in epochs)
    a_run=read(a_root/'run/run.json');statistics=read(root/'run/statistics.json')
    assert run['fingerprint']['cache_sha256']==a_run['fingerprint']['cache_sha256']==config['cache_manifest_sha256']
    assert statistics==read(a_root/'run/statistics.json')
    historical=read(a_root/'noise900_audit.json')
    assert historical['status']=='passed' and historical['scene_count']==100 and historical['rollout_count']==900
    a_signature=read(a_root/'evaluation_v2/evaluation_config.json')
    assert a_signature['checkpoint_sha256']==historical['checkpoint_sha256']==sha256(a_root/'run/final.pt')
    assert a_signature['config']['method']=='A_full'
    a_records={(r['seed'],r['condition']):r for r in historical['records']}
    frozen=read(root/'initial_states.json');scenes=frozen['scenes']
    a_frozen=read(a_root/'initial_states.json')
    assert sha256(a_root/'initial_states.json')==a_signature['scene_sha256']
    assert scenes==a_frozen['scenes'][:20] and [s['seed'] for s in scenes]==list(range(200000,200020))
    assert frozen['config_sha256']==digest(config)
    evaluation=root/'evaluation_20';signature=read(evaluation/'evaluation_config.json')
    assert signature['config']==config and signature['evaluation_protocol']==plan
    assert signature['checkpoint_sha256']==final_hash and signature['scene_sha256']==sha256(root/'initial_states.json')
    assert signature['conditions']==a_signature['conditions']==selected
    assert signature['corruption_sha256']==a_signature['corruption_sha256']==digest(noise)
    for name in ('backend.py','corruptions.py','observations.py'):
        assert signature['code_sha256'][name]==a_signature['code_sha256'][name]
    for name,expected in signature['code_sha256'].items():assert sha256(Path(__file__).with_name(name))==expected
    assert read(root/'evaluation_source_audit.json')['status']=='passed'
    status=read(evaluation/'status.json')
    assert status['status']=='complete' and status['completed']==180 and status['scenes_completed']==20
    assert not (evaluation/'reuse_manifest.json').exists()
    computed=summarize(evaluation,scenes,selected,config)
    assert all(read(evaluation/'summary.json')[k]==v for k,v in computed.items())
    adapter=ObservationAdapter(config,statistics,'cpu')
    g,a=np.zeros((20,9)),np.zeros((20,9))
    records=[];execution=[];pixels=[];invalid=infra=queries=0
    for i,scene in enumerate(scenes):
        for j,condition in enumerate(selected):
            folder=evaluation/condition['id']/str(scene['seed'])
            assert not folder.is_symlink()
            outcome=read(folder/'outcome.json');validate_outcome(outcome,condition,scene['seed'],signature)
            assert outcome['method']=='G_full_dinov3_large' and outcome['training_seed']==42
            attempt=folder/outcome['attempt']
            assert_same_snapshot(read(attempt/'initial_state.json'),scene['initial_state'])
            assert outcome['termination'] in ('success','time_limit','invalid_action')
            assert outcome['success']==(outcome['termination']=='success')
            assert 0<=outcome['commands']<=500
            if outcome['termination']=='time_limit':assert outcome['commands']==500
            with np.load(attempt/'trajectory.npz') as tr:
                assert len(tr['action'])==outcome['commands'] and np.isfinite(tr['action']).all()
            execution.append(verify_execution(attempt,outcome))
            predictions=([json.loads(line) for line in (attempt/'predictions.jsonl').read_text().splitlines()]
                         if outcome['queries'] else [])
            assert len(predictions)==outcome['queries']
            paths=sorted(attempt.glob('query_*.npz'))
            assert len(paths)==outcome['queries']+int(outcome['termination']=='invalid_action')
            for index,path in enumerate(paths):
                assert path.name==f'query_{index:04d}.npz'
                with np.load(path) as q:
                    assert int(q['scene_seed'])==scene['seed'] and str(q['condition'])==condition['id']
                    assert int(q['observation_index'])==index and q['cameras'].tolist()==config['cameras']
                    assert q['policy_rgb'].shape==(3,224,224,3) and q['policy_rgb'].dtype==np.uint8
                    if index<len(predictions):
                        assert bool(q['valid_prediction'])
                        np.testing.assert_array_equal(q['state'],np.asarray(predictions[index]['state'],np.float32))
                        np.testing.assert_array_equal(q['actions'],predictions[index]['actions'])
                    else:assert not bool(q['valid_prediction'])
                    if index==0:
                        views={name:adapter.simulator_frame(q['raw_'+name]) for name in config['cameras']}
                        expected=RGBCorruptor(condition,300000+scene['seed'],noise).apply_views(views,0)
                        np.testing.assert_array_equal(q['policy_rgb'],np.stack(list(expected.values())))
            if outcome['queries']:
                for name in ('raw.mp4','policy_input.mp4'):
                    cap=cv2.VideoCapture(str(attempt/name));frames=0
                    while True:
                        ok,frame=cap.read()
                        if not ok:break
                        assert frame is not None;frames+=1
                    cap.release();assert frames==outcome['queries']
            a_folder=a_root/'evaluation_v2'/condition['id']/str(scene['seed'])
            old=a_records[(scene['seed'],condition['id'])]
            # Re-read every historical artifact against the completed 900-episode audit.
            for name,expected in old['files'].items():assert sha256(a_folder/name)==expected
            reference=read(a_folder/'outcome.json');validate_outcome(reference,condition,scene['seed'],a_signature)
            assert reference['success']==old['success']
            assert_same_snapshot(read(a_folder/reference['attempt']/'initial_state.json'),scene['initial_state'])
            if outcome['queries'] and reference['queries']:
                x=cv2.imread(str(attempt/'initial_raw.png'));y=cv2.imread(str(a_folder/reference['attempt']/'initial_raw.png'))
                assert x is not None and y is not None and x.shape==y.shape
                delta=np.abs(x.astype(np.int16)-y.astype(np.int16))
                pixels.append(dict(seed=scene['seed'],condition=condition['id'],exact=bool(np.array_equal(x,y)),
                                   mean_abs_difference=float(delta.mean()),max_abs_difference=int(delta.max())))
            g[i,j],a[i,j]=outcome['success'],reference['success']
            invalid+=outcome['termination']=='invalid_action'
            infra+=sum(read(p)['status']=='infrastructure_error' for p in folder.glob('attempt_*/attempt.json'))
            queries+=len(paths)
            files={str(p.relative_to(folder)):sha256(p) for p in sorted(folder.rglob('*')) if p.is_file()}
            records.append(dict(seed=scene['seed'],condition=condition['id'],G_success=bool(g[i,j]),A_success=bool(a[i,j]),
                                termination=outcome['termination'],commands=outcome['commands'],files=files))
    return dict(status='passed',checked_unix=time.time(),checkpoint_sha256=final_hash,
                A_checkpoint_sha256=historical['checkpoint_sha256'],training_epochs=50,training_updates=28200,
                scene_count=20,rollout_count=180,policy_exceptions_in_denominator=int(invalid),
                infrastructure_error_attempts=int(infra),query_logs_verified=queries,execution_records=execution,
                initial_RGB_vs_A=pixels,records=records,**paired_statistics(g,a,[c['id'] for c in selected]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--a-root',type=Path,required=True)
    args=p.parse_args();write_json(args.root/'G20_audit.json',audit(args.root,args.a_root))

if __name__=='__main__':main()
