"""Fail-closed completion audit of all five runs and all 1,500 scene-condition pairs."""
import argparse
import math
import numpy as np
import torch
from .common import EXP,ROOT,CONDITIONS,read_json,sha256,write_json
from .h_model import budget
from .h_statistics import summarize,paired
from .rollout import summarize_coverage


def audit(*, spatial=False):
    pose = 'H_pose_spatial' if spatial else 'H_pose'
    full = 'H_full_spatial' if spatial else 'H_full'
    groups = ('H_B50', 'H_aug', pose, full, 'H_B_steps27150')
    pm=read_json(EXP/'data/H_pose/manifest.json')
    assert pm['count']==23136 and pm['source_alignment_verified']
    assert sha256(EXP/'data/H_pose/labels.parquet')==pm['labels_sha256']
    am=read_json(EXP/'data/H_augmentation/manifest.json')
    assert am['total']==34704 and am['original']==23136 and am['color_native']==am['texture_native']==5784
    assert am['method']['name']=='source_foreground_exact_white_background_replacement' and am['method']['user_approved']
    assert am['method']['script_sha256']==sha256(EXP/'scripts/h_background.py')
    assert am['method']['adapter_sha256']==sha256(EXP/'envs/adapter.py')
    assert am['foreground_audit_sha256']==sha256(EXP/'data/H_augmentation/foreground_audit.json')
    foreground=read_json(EXP/'data/H_augmentation/foreground_audit.json')
    assert foreground['passed'] and foreground['source_frames']==23136 and foreground['augmented_frames']==11568
    assert foreground['all_nonwhite_pixels_bitwise_unchanged'] and foreground['clean_source_bitwise_equal'] and foreground['png_roundtrip_exact']
    assert am['pose_manifest_sha256']==sha256(EXP/'data/H_pose/manifest.json')
    for name in (pose,full):
        windows=read_json(EXP/f'data/H_pose/window_audit_{name}.json')
        assert windows['passed'] and windows['all_action_windows_exact'] and windows['all_padding_exact'] and windows['all_current_pose_labels_exact']
        assert windows['rows']==budget(name)['count']
        assert windows['dataset_sha256']==sha256(EXP/'scripts/h_dataset.py')
        assert windows['pose_manifest_sha256']==sha256(EXP/'data/H_pose/manifest.json')
        if name==full:assert windows['augmentation_manifest_sha256']==sha256(EXP/'data/H_augmentation/manifest.json')
    selected=read_json(EXP/'data/H_augmentation/selection.json')
    assert am['selection_sha256']==sha256(EXP/'data/H_augmentation/selection.json')
    assert selected['pose_manifest_sha256']==am['pose_manifest_sha256']
    assert selected['selection_script_sha256']==sha256(EXP/'scripts/h_select.py')
    rows=am['rows'];assert len(rows)==34704
    assert len(selected['rows'])==len(rows)
    for actual,frozen_row in zip(rows,selected['rows']):
        assert {key:actual[key] for key in frozen_row}==frozen_row
    assert [r['source_index'] for r in rows[:23136]]==list(range(23136))
    extras=rows[23136:];assert len(set(r['source_index'] for r in extras))==11568
    assert len(set(r['appearance_seed'] for r in extras))==11568
    assert not {r['appearance_seed'] for r in extras}&set(range(500000,500100))
    for condition in CONDITIONS[1:]:assert sum(r['condition']==condition for r in extras)==5784
    for row in extras:assert sha256(EXP/'data/H_augmentation'/row['image'])==row['sha256']
    scenes=read_json(EXP/'configs/initial_states.json')['seeds'];all_records={};summary={};pins={}
    for group in groups:
        run=EXP/'runs'/group/'seed_42';ev=EXP/'evaluation'/group;b=budget(group)
        assert read_json(run/'train_exit.json')['exit_code']==0
        check=read_json(run/'preflight.json');assert check['passed'] and check['next_update_exact_replay']
        assert check['gt_deleted_shuffled_actions_exact'] and check['optimizer_exact_replay']
        if b['augmented']:
            mixed=read_json(run/'mixed_augmentation_check.json')
            assert mixed['passed'] and mixed['updates']==4 and mixed['batch_size']==64
            assert mixed['counts']==dict(original=32,color_native=16,texture_native=16)
            assert mixed['augmentation_manifest_sha256']==sha256(EXP/'data/H_augmentation/manifest.json')
        frozen=read_json(run/'source_manifest.json')
        assert frozen['budget']==b and not frozen['validation']
        for path,digest in frozen['locked_files'].items():assert sha256(ROOT/path)==digest,path
        selection=read_json(run/'selection.json')
        assert selection['epoch']==b['epochs'] and selection['step']==b['steps'] and selection['selection']=='last'
        checkpoint=run/selection['checkpoint'];assert sha256(checkpoint)==selection['sha256']
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        assert state['epoch']==b['epochs']+1 and state['step']==b['steps'] and state['next_batch']==0
        assert state['manifest_hash']==sha256(run/'source_manifest.json')==check['manifest_hash']
        assert len(state['history'])==b['epochs']
        for epoch,row in enumerate(state['history'],1):
            assert row['epoch']==epoch and row['step']==epoch*b['batches'] and row['samples']==b['count']
            assert row['final_batch']==b['count']%64
        del state
        replay=read_json(EXP/f'reports/H_resume/{group}/resume_integration.json')
        assert replay['passed'] and replay['indices_losses_model_optimizer_exact'] and replay['replayed_updates']==3
        assert replay['manifest_hash']==selection['manifest_hash'] and replay['source_position']['next_batch']>0
        assert replay['script_sha256']==sha256(EXP/'scripts/h_resume_check.py')
        diagnostic=read_json(run/'training_pose_diagnostic.json')
        assert diagnostic['samples']==23136 and not diagnostic['posterior'] and not diagnostic['checkpoint_selection']
        assert diagnostic['checkpoint_sha256']==selection['sha256']
        assert diagnostic['script_sha256']==sha256(EXP/'scripts/h_pose_diagnose.py')
        assert diagnostic['pose_manifest_sha256']==sha256(EXP/'data/H_pose/manifest.json')
        deployment=EXP/'deployments'/group/'experiments/pusht_lowrank'
        dc=read_json(deployment/'deployment_check.json')
        assert dc['passed'] and dc['full_rollout'] and not dc['training_data_access_attempts']
        assert dc['gt_field_permuted_actions_exact'] and dc['gt_field_deleted_actions_exact'] and dc['pose_head_absent']
        ds=read_json(deployment/'deployment.json')
        assert ds['source_checkpoint_sha256']==selection['sha256'] and not ds['pose_head']
        deploy_root=deployment.parents[1]
        assert not (deploy_root/'data').exists() and not (deployment/'data').exists()
        for path,digest in ds['files'].items():assert sha256(deploy_root/path)==digest,path
        videos=read_json(ev/'video_decode_check.json')
        assert videos['passed'] and videos['videos']==300 and videos['first_success_failure_selection_exact']
        assert videos['script_sha256']==sha256(EXP/'scripts/h_video_check.py')
        decoded={(r['seed'],r['condition']):r for r in videos['checks']}
        assert len(decoded)==300
        ex=read_json(ev/'exit.json');assert ex['exit_code']==0 and not ex['limited']
        done=read_json(ev/'completed.json');assert done['episodes']==300 and done['checkpoint_sha256']==selection['sha256']
        signature=read_json(ev/'evaluation_config.json')
        assert sha256(signature['media']['binary'])==signature['media']['sha256']
        for path,digest in signature['files'].items():assert sha256(ROOT/path)==digest,path
        records={}
        for seed in range(200000,200100):
            for condition in CONDITIONS:
                episode=read_json(ev/f'episodes/{condition}/{seed}.json');r=episode['summary'];steps=episode['steps']
                assert r['initial_seed']==seed and r['condition']==condition
                assert r['checkpoint_hash']==selection['sha256'] and r['evaluation_config_sha256']==sha256(ev/'evaluation_config.json')
                np.testing.assert_allclose(r['actual_initial_state'],scenes[str(seed)]['state'],atol=1e-10,rtol=0)
                assert r['executed_steps']==len(steps)<=300 and r['appearance_seed']==300000+seed and r['policy_seed']==400000+seed
                metrics=summarize_coverage([x['coverage'] for x in steps],r['valid_run'],r['initial_coverage'])
                for k,v in metrics.items():assert r[k]==v,(group,seed,condition,k)
                if r['valid_run']:assert r['model_forward_count']==math.ceil(len(steps)/4)
                if r['termination_reason']=='time_limit':assert len(steps)==300
                for i,step in enumerate(steps):
                    assert step['env_step']==i+1 and step['chunk_index']==i%4 and step['inference_id']==i//4
                    np.testing.assert_array_equal(np.clip(step['action_raw'],0,512),step['action_executed'])
                    assert 0<=step['coverage']<=1.0000001
                assert r['video_frames']==len(steps)+1
                video=decoded[seed,condition]
                assert video['sha256']==r['video_sha256'] and video['frames']==r['video_frames'] and video['fps']==10
                assert sha256(r['video_path'])==r['video_sha256']
                records[(seed,condition)]=r
        all_records[group]=records;summary[group]=summarize(records)
        pins[group]=dict(checkpoint=selection['sha256'],source_manifest=sha256(run/'source_manifest.json'),budget=b,
                         gpu=read_json(run/'runtime.json'),preflight=check,training_pose_diagnostic=diagnostic,
                         resume_integration=replay,deployment_check=dc)
    comparisons={g:paired(all_records[full],all_records[g]) for g in groups if g!=full}
    result=dict(passed=True,groups=list(groups),episodes=1500,summary=summary,pins=pins,
                bootstrap=dict(seed=42,repetitions=10000,unit='initial state jointly across all 3 conditions'),
                scope='Known perturbation types, independent scene/texture instances; one training seed only')
    result[f'paired_{full}_minus'] = comparisons
    name = 'H_spatial_comparison.json' if spatial else 'H_comparison.json'
    write_json(EXP/'evaluation'/name,result)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spatial', action='store_true', help='Audit the spatial pose variants with the H controls.')
    audit(spatial=parser.parse_args().spatial)
