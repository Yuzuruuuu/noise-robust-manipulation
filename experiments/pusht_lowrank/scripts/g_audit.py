"""Audit matched A/G training and every rollout, query and video."""
import math
import time
import numpy as np
import torch
from .common import EXP, ROOT, CONDITIONS, read_json, write_json, sha256
from .g_model import GROUPS, BATCHES, STEPS, lr_at, output
from . import g_train
from .g_evaluate import NOISE, SPEC, RGBCorruptor
from .audit import episode_checks
from ..envs.adapter import PushTAdapter


def audit_one(GROUP):
    OUT = output(GROUP)
    EV = EXP / 'evaluation' / GROUP
    g_train.GROUP, g_train.OUT = GROUP, OUT
    frozen = g_train.manifest()
    assert read_json(OUT/'train.log.exit.json')['returncode'] == 0
    selection = read_json(OUT/'selection.json')
    assert selection['epoch'] == 50 and selection['step'] == STEPS and selection['selection'] == 'last'
    checkpoint = OUT/selection['checkpoint']
    assert sha256(checkpoint) == selection['sha256']
    state = torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert state['manifest_hash'] == frozen and state['group'] == GROUP
    assert state['epoch'] == 51 and state['next_batch'] == 0 and state['step'] == STEPS
    assert len(state['history']) == 50 and state['history'] == read_json(OUT/'history.json')
    assert read_json(OUT/'evaluation.log.exit.json')['returncode'] == 0
    for epoch,row in enumerate(state['history'],1):
        assert row['epoch'] == epoch and row['step'] == epoch*BATCHES
        assert row['source_frames'] == 23136 and row['final_batch_source_frames'] == 32
        assert math.isclose(row['lr_end'],lr_at(epoch*BATCHES-1),abs_tol=1e-14)
        assert math.isclose(row['loss'],row['l1']+10*row['kl'],rel_tol=1e-5)
        assert row['lambda'] == row['consistency'] == row['weighted_consistency'] == 0
        assert not any('validation' in key for key in row)
        assert all(math.isfinite(row[k]) for k in ['loss','l1','kl','grad_norm','wall_seconds'])
    assert all(torch.isfinite(v).all() and v.dtype == torch.float32 for v in state['model'].values() if isinstance(v, torch.Tensor) and v.is_floating_point())
    assert all(int(s['step']) == STEPS for s in state['optimizer']['state'].values())
    assert all(torch.isfinite(s[k]).all() for s in state['optimizer']['state'].values() for k in ['exp_avg','exp_avg_sq'])
    width = 1024 if GROUP == GROUPS[1] else 384
    assert state['model']['encoder_img_feat_input_proj.weight'].shape == (512,width,1,1)
    assert {'python','numpy','torch','cuda'} <= set(state['rng'])
    assert isinstance(state['noise_rng'], torch.Tensor)
    for pg in state['optimizer']['param_groups']:
        assert pg['weight_decay'] == 1e-4 and pg['eps'] == 1e-8 and tuple(pg['betas']) == (.9,.999)
    del state
    preflight = read_json(OUT/'preflight.json')
    assert preflight['passed'] and preflight['manifest_hash'] == frozen
    scenes = read_json(EXP/'configs/initial_states.json')['seeds']
    verified = {}
    evidence = {}
    for group,root in [(GROUP,EV)]:
        signature = read_json(root/'evaluation_config.json')
        assert signature['checkpoint_sha256'] == selection['sha256']
        assert signature['expected_episodes'] == 460
        assert read_json(root/'completed.json')['checkpoint_sha256'] == selection['sha256']
        for path,digest in signature['files'].items():
            assert sha256(ROOT/path) == digest,path
        expected = {(s,c) for s in range(200000,200020) for c in NOISE}
        if group == GROUP:
            expected |= {(s,c) for s in range(200000,200100) for c in CONDITIONS}
        assert {tuple(t) for t in signature['tasks']} == expected
        assert read_json(root/'completed.json')['episodes'] == len(expected)
        records = list((root/'episodes').glob('*/*.json'))
        assert len(records) == len(expected)
        summaries = []
        for path in records:
            record = read_json(path);s = record['summary']
            key = s['initial_seed'],s['condition']
            assert key in expected
            expected.remove(key)
            episode_checks(record,scenes[str(key[0])]['state'],signature['checkpoint_sha256'],with_video=True)
            assert s['evaluation_config_sha256'] == sha256(root/'evaluation_config.json')
            query = root/f'queries/{key[1]}/{key[0]}.npz'
            assert sha256(query) == s['query_sha256']
            with np.load(query) as q:
                count = s['model_forward_count']
                assert q['actions'].shape == (count,4,2) and q['states'].shape == (count,2)
                assert q['weights'].size == 0
                assert np.isfinite(q['states']).all()
                if s['valid_run']: assert np.isfinite(q['actions']).all()
                assert q['frame_ids'][0] == 0
                expected_ids = [i for i in [0,10,30,60] if i < count] if key[0] in [200000,200001,200002] else [0]
                np.testing.assert_array_equal(q['frame_ids'],expected_ids)
                env = PushTAdapter(s['environment_condition'],300000+key[0])
                try:
                    initial_rgb,initial_state = env.reset(key[0],scenes[str(key[0])]['state'])
                    np.testing.assert_array_equal(q['raw_rgb'][0],initial_rgb)
                    np.testing.assert_array_equal(q['states'][0],initial_state)
                finally:
                    env.close()
                for row in record['steps']:
                    np.testing.assert_array_equal(q['actions'][row['inference_id'],row['chunk_index']],row['action_raw'])
                    if row['chunk_index'] == 0:
                        np.testing.assert_array_equal(q['states'][row['inference_id']],np.asarray(row['state_before'][:2],dtype=np.float32))
                corruptor = RGBCorruptor(NOISE[key[1]],300000+key[0],SPEC) if key[1] in NOISE else None
                for idx,rgb,raw in zip(q['frame_ids'],q['rgb'],q['raw_rgb']):
                    reproduced = corruptor.apply(raw,'top',int(idx)) if corruptor else raw
                    np.testing.assert_array_equal(rgb,reproduced)
                    if corruptor:
                        assert np.any(rgb != raw)
            evidence[str(query.relative_to(EXP))] = sha256(query)
            evidence[str(__import__('pathlib').Path(s['video_path']).relative_to(EXP))] = s['video_sha256']
            summaries.append(s)
            evidence[str(path.relative_to(EXP))] = sha256(path)
        assert not expected
        write_json(root/'episodes.json',sorted(summaries,key=lambda s:(s['initial_seed'],s['condition'])))
        verified[group] = dict(episodes=len(records),checkpoint_sha256=signature['checkpoint_sha256'])
    result = dict(complete=True, timestamp=time.time(), train_epochs=50, train_steps=STEPS, validation=False,
                  source_manifest_sha256=frozen, verified=verified, evidence=evidence,
                  preflight_sha256=sha256(OUT/'preflight.json'))
    write_json(EV/'audit.json',result)
    print({'audit_complete':True,'group':GROUP,'episodes':460,'epochs':50},flush=True)
    return result


def audit():
    results = {group:audit_one(group) for group in GROUPS}
    assert len({r['source_manifest_sha256'] for r in results.values()}) == 1
    for group in GROUPS:
        preflight = read_json(output(group)/'preflight.json')
        assert preflight['passed'] and preflight['resume_max_abs'] == 0
        assert preflight['common_tensors'] == 132 and preflight['batch_size'] == 64
        assert all(x > 0 for x in preflight['representative_updates'].values())
        assert preflight['parameters'] == preflight['trainable']
    # A/G must use exactly the same scene/condition set and implementation.
    signatures = [read_json(EXP/'evaluation'/g/'evaluation_config.json') for g in GROUPS]
    for key in ['files','tasks','noise_conditions','noise_input']:
        assert signatures[0][key] == signatures[1][key],key
    write_json(EXP/'evaluation/G_comparison_audit.json', dict(complete=True,timestamp=time.time(),
               groups={g:sha256(EXP/'evaluation'/g/'audit.json') for g in GROUPS}))

if __name__ == '__main__':
    audit()
