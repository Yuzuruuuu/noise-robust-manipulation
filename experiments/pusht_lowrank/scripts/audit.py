"""Read-only artifact audit; completion is proved from full data, never from flags alone."""
import argparse
import ast
import gc
import math
from pathlib import Path
import time
import numpy as np
import torch
from .common import (ROOT, EXP, GROUPS, CONDITIONS, BATCH_SIZE, TRAIN_FRAMES, BATCHES, STEPS, read_json,
                     write_json, sha256, run_dir, learning_rate, consistency_weight)
from .prepare import verify_manifest

def close(actual,expected,atol=1e-8,rtol=1e-6):
    np.testing.assert_allclose(actual,expected,atol=atol,rtol=rtol)

def history_checks(history,epochs,group):
    assert len(history)==epochs
    for epoch,row in enumerate(history,1):
        assert row['epoch']==epoch and row['step']==epoch*BATCHES
        assert row['source_frames']==TRAIN_FRAMES and row['final_batch_source_frames']==TRAIN_FRAMES % BATCH_SIZE
        for key in ['l1','kl','loss','consistency','weighted_consistency','grad_norm',
                    'validation_mae_pixels','train_seconds','segment_wall_seconds','peak_cuda_bytes']:
            assert math.isfinite(row[key]) and row[key]>=0,(epoch,key,row[key])
        close(row['lr_start'],learning_rate((epoch-1)*BATCHES),atol=0,rtol=1e-12)
        close(row['lr_end'],learning_rate(epoch*BATCHES-1),atol=0,rtol=1e-12)
        close(row['loss'],row['l1']+10*row['kl']+row['weighted_consistency'],atol=1e-6)
        if GROUPS[group][1]:
            expected=np.mean([consistency_weight(s) for s in range((epoch-1)*BATCHES,epoch*BATCHES)])
            close(row['lambda'],expected,atol=1e-12,rtol=1e-12)
        else:
            assert row['lambda']==row['consistency']==row['weighted_consistency']==0

def checkpoint_checks(group,epoch,manifest):
    path=run_dir(group)/f'checkpoints/epoch_{epoch:03d}.pt'
    state=torch.load(path,map_location='cpu',weights_only=False)
    assert state['group']==group and state['manifest_hash']==manifest
    assert state['epoch']==epoch+1 and state['next_batch']==0 and state['step']==epoch*BATCHES
    assert {'python','numpy','torch','cuda'}<=set(state['rng'])
    assert isinstance(state['noise_rng'],torch.Tensor)
    history_checks(state['history'],epoch,group)
    model=state['model']
    assert all(torch.isfinite(v).all() for v in model.values() if v.is_floating_point())
    assert all(v.dtype==torch.float32 for v in model.values() if v.is_floating_point())
    prefix='encoder_img_feat_input_proj.'
    if GROUPS[group][0]:
        assert set(k for k in model if k.startswith(prefix))=={prefix+'0.weight',prefix+'1.weight',prefix+'1.bias'}
        assert model[prefix+'0.weight'].shape==(128,384,1,1)
        assert model[prefix+'1.weight'].shape==(512,128,1,1)
    else:
        assert set(k for k in model if k.startswith(prefix))=={prefix+'weight',prefix+'bias'}
        assert model[prefix+'weight'].shape==(512,384,1,1)
    assert model['action_head.weight'].shape==(2,512)
    assert model['decoder_pos_embed.weight'].shape==(4,512)
    for pg in state['optimizer']['param_groups']:
        close(pg['lr'],learning_rate(epoch*BATCHES-1),atol=0,rtol=1e-12)
        assert pg['weight_decay']==1e-4 and pg['eps']==1e-8 and tuple(pg['betas'])==(.9,.999)
    assert state['optimizer']['state']
    for item in state['optimizer']['state'].values():
        assert int(item['step'])==epoch*BATCHES
        assert torch.isfinite(item['exp_avg']).all() and torch.isfinite(item['exp_avg_sq']).all()
    result={'epoch':epoch,'updates':state['step'],'sha256':sha256(path),
            'fp32_finite_weights':True,'history':state['history'],
            'optimizer_and_rng_present':True}
    del state,model
    gc.collect()
    return result

def engineering():
    manifest=verify_manifest()
    checks=read_json(EXP/'logs/checks.json')
    assert checks['passed'] and checks['models']['lambda_zero_exact']
    for group in GROUPS:
        evidence=checks['models'][group]
        assert evidence['batch_size']==BATCH_SIZE
        assert evidence['backbone_calls_per_batch']==1
        assert evidence['recovery_max_parameter_error']==evidence['zero_noise_loss']==0
        assert evidence['backbone_grad_norm']>0 and evidence['aux_backbone_grad_norm']>0
    assert checks['environment']['initial_states_verified']==100
    assert checks['environment']['pixel_identical_post_action_frames']==800
    launch=read_json(EXP/'logs/launch.json')
    assert len({j['gpu_index'] for j in launch['jobs']})==4
    assert [j['group'] for j in launch['jobs']]==list(GROUPS)
    assert len({j['gpu_uuid'] for j in launch['jobs']})==4
    first={}
    for group in GROUPS:
        with (run_dir(group)/'train.log').open() as stream:
            for line in stream:
                if line.startswith("{'stage': 'training'"):
                    first[group]=ast.literal_eval(line)
                    break
        assert first[group]['step']==1 and first[group]['epoch']==1
    start_span=max(r['timestamp'] for r in first.values())-min(r['timestamp'] for r in first.values())
    assert start_span<1
    for a,b in [('A_full','C_consistency'),('B_lowrank','D_lowrank_consistency')]:
        assert first[a]['l1']==first[b]['l1'] and first[a]['kl']==first[b]['kl']
    groups={g:checkpoint_checks(g,2,manifest) for g in GROUPS}
    result={'complete':True,'scope':'two-epoch engineering only; not final experiment completion',
            'checked_at':time.time(),'manifest_hash':manifest,'first_update_finish_span_seconds':start_span,'groups':groups}
    write_json(EXP/'logs/engineering_acceptance.json',result)
    return result

def episode_checks(record,expected_state,checkpoint,with_video=False):
    s=record['summary'];steps=record['steps'];n=len(steps)
    assert 0<=n<=300 and s['executed_steps']==n and s['chunk_size']==4
    assert s['checkpoint_hash']==checkpoint
    if expected_state is not None:
        close(s['actual_initial_state'],expected_state,atol=1e-10,rtol=0)
    assert s['appearance_seed']==300000+s['initial_seed']
    assert s['policy_seed']==400000+s['initial_seed']
    prior=s['actual_initial_state']
    coverage=[]
    for i,row in enumerate(steps):
        assert row['env_step']==i+1 and row['inference_id']==i//4 and row['chunk_index']==i%4
        assert row['condition']==s['condition'] and row['initial_seed']==s['initial_seed']
        assert row['appearance_seed']==s['appearance_seed'] and row['policy_seed']==s['policy_seed']
        close(row['state_before'],prior,atol=1e-10,rtol=0)
        close(row['agent_position'],row['state_before'][:2],atol=0,rtol=0)
        raw=np.asarray(row['action_raw']);executed=np.asarray(row['action_executed'])
        assert raw.shape==executed.shape==(2,) and np.isfinite(raw).all()
        close(executed,np.clip(raw,0,512),atol=0,rtol=0)
        assert row['clipped']==bool(np.any(raw!=executed))
        assert np.isfinite(row['state_after']).all() and math.isfinite(row['coverage'])
        assert -1e-12<=row['coverage']<=1+1e-12
        assert i==n-1 or row['coverage']<.95,'Action executed after success'
        coverage.append(row['coverage']);prior=row['state_after']
    maximum=max(coverage,default=0.)
    reached=bool(coverage and max(coverage)>=.95)
    assert s['success_reach']==bool(s['valid_run'] and reached)
    close(s['max_coverage'],maximum,atol=0,rtol=0)
    close(s['final_coverage'],coverage[-1] if coverage else s['initial_coverage'],atol=0,rtol=0)
    assert s['model_forward_count']==len(s['inference_steps'])
    if s['valid_run']:
        assert s['inference_steps']==list(range(0,n,4))
    else:
        assert s['termination_reason']=='nonfinite_action' and s['failed_chunk'] is not None
    if reached:
        assert s['termination_reason']=='success' and s['first_success_step']==n
    elif s['valid_run']:
        assert n==300 and s['termination_reason']=='time_limit'
    if with_video:
        import av
        video=Path(s['video_path'])
        if not video.is_file():
            # Portable local copies retain remote provenance paths in episode JSON.
            parts=video.parts;index=parts.index('pusht_lowrank')
            video=EXP.joinpath(*parts[index+1:])
        assert sha256(video)==s['video_sha256'] and s['video_frames']==n+1
        with av.open(video) as container:
            stream=container.streams.video[0]
            assert stream.width==stream.height==224 and float(stream.average_rate)==10
            assert sum(1 for _ in container.decode(video=0))==n+1
            assert container.metadata.get('title')==s['video_title']
    return s

def analysis_checks(group,checkpoint):
    out=EXP/'analysis'/group
    meta=read_json(out/'lock.json');summary=read_json(out/'summary.json')
    assert meta['checkpoint_sha256']==summary['checkpoint_sha256']==checkpoint
    assert meta['config_sha256']==sha256(EXP/'configs/analysis.json')
    assert meta['source_sha256']==sha256(EXP/'scripts/analyze.py')
    spectrum=read_json(out/'spectra.json')
    expected_indices=np.random.default_rng(51000).choice(23136,512,replace=False)
    np.testing.assert_array_equal(spectrum['source_indices'],expected_indices)
    for name,channels in [('F',384),('H',512)]:
        spec=spectrum[name];values=np.array(spec['covariance_eigenvalues'])
        assert values.shape==(channels,) and spec['stacked_tokens']==512*196
        assert np.isfinite(values).all() and (values>=0).all() and (np.diff(values)<=0).all()
        assert spec['collapsed']==bool(values.sum()==0)
        if not spec['collapsed']:
            p=np.sqrt(values)/np.sqrt(values).sum();p=p[p>0]
            close(spec['effective_rank'],np.exp(-np.sum(p*np.log(p))))
            for k in [8,16,32,64,128]:
                close(spec['top_k_energy'][str(k)],values[:k].sum()/values.sum())
    predictions=np.load(out/'validation_predictions.npz')
    pred,target,valid,episodes=[predictions[k] for k in ['prediction','target','valid','episode_index']]
    shuffled=predictions['shuffled_prediction']
    assert pred.shape==target.shape==valid.shape==shuffled.shape==(2514,4,2)
    assert len(np.unique(episodes))==21 and valid.dtype==bool
    assert np.isfinite(pred).all() and np.isfinite(target).all() and np.isfinite(shuffled).all()
    np.testing.assert_array_equal(predictions['shuffle_permutation'],np.random.default_rng(71000).permutation(2514))
    np.testing.assert_array_equal(predictions['sensitivity_indices'],np.random.default_rng(52000).choice(2514,512,replace=False))
    validation=read_json(out/'validation.json')
    from .analyze import trajectory_ci
    for key,values in [('original',pred),('shuffled',shuffled)]:
        measured=trajectory_ci(np.abs(values-target),valid,episodes)
        assert validation[key]==measured
    close(validation['shuffled_action_change_pixels'],np.abs(shuffled-pred)[valid].mean())
    assert [r['noise_seed'] for r in validation['noise_sensitivity']]==list(range(61000,61004))
    for row in validation['noise_sensitivity']:
        assert row['normalized_consistency']>=0 and math.isfinite(row['normalized_consistency'])
        assert row['action_mean_absolute_change_pixels']>=0 and math.isfinite(row['action_mean_absolute_change_pixels'])
    backgrounds=read_json(out/'background_sensitivity.json')
    assert len(backgrounds)==200
    assert {(r['seed'],r['condition']) for r in backgrounds}=={(s,c) for s in range(200000,200100) for c in CONDITIONS[1:]}
    for row in backgrounds:
        assert row['tokens_compared']==196
        for key in ['F_mse','X_mse','H_mse','F_relative_l2','X_relative_l2','H_relative_l2','action_change_pixels']:
            assert math.isfinite(row[key]) and row[key]>=0
    responses=read_json(out/'state_response.json')
    assert len(responses)==300
    assert {(r['seed'],tuple(r['block_delta'])) for r in responses}=={(s,p) for s in range(200000,200100) for p in [(5,0,0),(0,5,0),(0,0,.05)]}
    initial=read_json(EXP/'configs/initial_states.json')['seeds']
    for row in responses:
        close(row['pusher_state'],initial[str(row['seed'])]['state'][:2],atol=1e-10,rtol=0)
        original=np.asarray(row['original_action']);changed=np.asarray(row['changed_action'])
        assert original.shape==changed.shape==(1,4,2)
        close(row['action_change_pixels'],np.abs(original-changed).mean(),atol=1e-5)
    assert summary['complete']
    assert summary['validation']==validation['original']
    assert summary['shuffled_validation']==validation['shuffled']
    assert summary['noise_sensitivity']==validation['noise_sensitivity']
    assert summary['raw_effective_rank']==spectrum['F']['effective_rank']
    assert summary['projected_effective_rank']==spectrum['H']['effective_rank']
    for condition in CONDITIONS[1:]:
        close(summary['background_action_change_pixels'][condition],
              np.mean([r['action_change_pixels'] for r in backgrounds if r['condition']==condition]))
    close(summary['state_response_action_change_pixels'],np.mean([r['action_change_pixels'] for r in responses]))
    return {'validation_frames':2514,'trajectories':21,'spectrum_frames':512,
            'noise_seeds':4,'background_pairs':200,'block_perturbations':300}

def audit_final():
    manifest=verify_manifest()
    requirements=[run_dir(g)/'selection.json' for g in GROUPS]
    requirements += [EXP/'evaluation'/g/'episodes.json' for g in GROUPS]
    requirements += [EXP/'analysis'/g/'summary.json' for g in GROUPS]
    requirements += [EXP/'REPORT.md',EXP/'results.json',EXP/'analysis/training_curves.png',EXP/'analysis/training_curves.pdf']
    missing=[str(p.relative_to(EXP)) for p in requirements if not p.exists()]
    if missing:
        return {'complete':False,'pending':missing,'manifest_verified':True,'checked_at':time.time()}
    initial=read_json(EXP/'configs/initial_states.json')['seeds']
    success=np.zeros((4,100,3));coverage=np.zeros_like(success)
    groups={}
    for m,group in enumerate(GROUPS):
        print(f'Auditing {group}: final checkpoint, monitors, 300 rollouts/videos and diagnostics',flush=True)
        checkpoint=checkpoint_checks(group,100,manifest)
        selection=read_json(run_dir(group)/'selection.json')
        assert selection['epoch']==100 and selection['step']==STEPS and selection['selection']=='last'
        assert selection['checkpoint']=='checkpoints/epoch_100.pt' and selection['sha256']==checkpoint['sha256']
        assert read_json(run_dir(group)/'history.json')==checkpoint['history']
        for epoch in range(10,101,10):
            for seed in range(110000,110010):
                record=read_json(run_dir(group)/f'monitor/epoch_{epoch:03d}/{seed}.json')
                assert record['summary']['condition']=='original' and record['summary']['initial_seed']==seed
                episode_checks(record,None,None)
        ev=EXP/'evaluation'/group
        ev_lock=read_json(ev/'lock.json')
        assert ev_lock['checkpoint_sha256']==checkpoint['sha256']
        for key,relative in [('protocol_sha256','configs/evaluation.json'),('environment_sha256','envs/pusht.py'),
                             ('adapter_sha256','envs/adapter.py'),('rollout_sha256','scripts/rollout.py'),
                             ('initial_states_sha256','configs/initial_states.json')]:
            assert ev_lock[key]==sha256(EXP/relative)
        rows=read_json(ev/'episodes.json')
        indexed={(r['initial_seed'],r['condition']):r for r in rows}
        assert len(rows)==len(indexed)==300
        assert set(indexed)=={(s,c) for s in range(200000,200100) for c in CONDITIONS}
        for j,seed in enumerate(range(200000,200100)):
            for k,condition in enumerate(CONDITIONS):
                record=read_json(ev/f'episodes/{condition}/{seed}.json')
                assert record['summary']==indexed[seed,condition]
                s=episode_checks(record,initial[str(seed)]['state'],checkpoint['sha256'],with_video=True)
                close(s['initial_coverage'],initial[str(seed)]['coverage'],atol=1e-10,rtol=0)
                success[m,j,k]=s['success_reach'];coverage[m,j,k]=s['max_coverage']
        diagnosis=analysis_checks(group,checkpoint['sha256'])
        groups[group]={'checkpoint_sha256':checkpoint['sha256'],'updates':STEPS,'monitor_rollouts':100,
                       'formal_rollouts':300,'videos_decoded':300,'diagnostics':diagnosis}
    from .report import paired_statistics,wilson
    sr,cv,boot_sr,boot_cov,differences=paired_statistics(success,coverage)
    results=read_json(EXP/'results.json')
    assert results['paired_differences']==differences
    for m,group in enumerate(GROUPS):
        for k,condition in enumerate(CONDITIONS):
            stored=results['metrics'][group][condition]
            close(stored['success_rate_percent'],sr[m,k],atol=0,rtol=0)
            close(stored['success_ci95_percent'],wilson(int(success[m,:,k].sum())))
            close(stored['mean_max_coverage'],cv[m,k],atol=0,rtol=0)
            close(stored['coverage_ci95'],np.quantile(boot_cov[m,:,k],[.025,.975]))
        close(results['metrics'][group]['ood_success_percent'],sr[m,1:].mean())
    from PIL import Image
    with Image.open(EXP/'analysis/training_curves.png') as image:
        assert image.width>=1000 and image.height>=400
        image.verify()
    assert (EXP/'analysis/training_curves.pdf').read_bytes().startswith(b'%PDF-')
    report=(EXP/'REPORT.md').read_text()
    for name in [*GROUPS,*CONDITIONS,'Wilson','95%',f'{STEPS:,}',f'batch size={BATCH_SIZE}','seed=42','失败案例']:
        assert name in report,name
    result={'complete':True,'checked_at':time.time(),'manifest_hash':manifest,'groups':groups,
            'formal_rollouts':1200,'videos_decoded':1200,'all_paired_statistics_recomputed':True,
            'audit_source_sha256':sha256(__file__),'report_sha256':sha256(EXP/'REPORT.md')}
    write_json(EXP/'completion_audit.json',result)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engineering',action='store_true')
    args=parser.parse_args()
    result=engineering() if args.engineering else audit_final()
    print({k:v for k,v in result.items() if k!='groups'},flush=True)
