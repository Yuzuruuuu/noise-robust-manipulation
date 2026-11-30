"""Audit F training and all 460 rollouts, including frozen comparison evidence."""
import math
import time
import numpy as np
import torch
from .common import EXP, ROOT, CONDITIONS, read_json, write_json, sha256
from .f_model import GROUP, BATCHES, OUT, STEPS, lr_at
from .f_train import manifest
from .f_evaluate import NOISE, SPEC, RGBCorruptor, EV
from .e_model import OUT as E_OUT
E_EV = EXP / "evaluation/E_lowrank_patch_weight"
from .audit import episode_checks
from ..envs.adapter import PushTAdapter


def audit():
    frozen = manifest()
    assert int((OUT/'train.exit').read_text()) == 0
    selection = read_json(OUT/'selection.json')
    assert selection['epoch'] == 100 and selection['step'] == STEPS and selection['selection'] == 'last'
    checkpoint = OUT/selection['checkpoint']
    assert sha256(checkpoint) == selection['sha256']
    state = torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert state['manifest_hash'] == frozen and state['group'] == GROUP
    assert state['epoch'] == 101 and state['next_batch'] == 0 and state['step'] == STEPS
    assert len(state['history']) == 100 and state['history'] == read_json(OUT/'history.json')
    assert read_json(OUT/'evaluation_exit.json')['returncode'] == 0
    for epoch,row in enumerate(state['history'],1):
        assert row['epoch'] == epoch and row['step'] == epoch*BATCHES
        assert row['source_frames'] == 23136 and row['final_batch_source_frames'] == 32
        assert math.isclose(row['lr_end'],lr_at(epoch*BATCHES-1),abs_tol=1e-14)
        assert math.isclose(row['loss'],row['l1']+10*row['kl']+row['visual_reconstruction']+0.001*row['visual_kl'],rel_tol=1e-5)
        assert row['lambda'] == row['consistency'] == row['weighted_consistency'] == 0
        assert not any('validation' in key for key in row)
    assert all(torch.isfinite(v).all() and v.dtype == torch.float32 for v in state['model'].values() if isinstance(v, torch.Tensor) and v.is_floating_point())
    assert all(int(s['step']) == STEPS for s in state['optimizer']['state'].values())
    assert all(torch.isfinite(s[k]).all() for s in state['optimizer']['state'].values() for k in ['exp_avg','exp_avg_sq'])
    assert state['model']['encoder_img_feat_input_proj.mu.weight'].shape == (128,256,1,1)
    assert 'visual_rng' in state['model']['encoder_img_feat_input_proj._extra_state']
    assert {'python','numpy','torch','cuda'} <= set(state['rng'])
    assert isinstance(state['noise_rng'], torch.Tensor)
    for pg in state['optimizer']['param_groups']:
        assert pg['weight_decay'] == 1e-4 and pg['eps'] == 1e-8 and tuple(pg['betas']) == (.9,.999)
    del state
    assert read_json(OUT/'preflight.json')['passed']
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
                if group == GROUP:
                    assert q['weights'].size == 0
                    visual_path = query.with_suffix('.visual.json')
                    assert sha256(visual_path) == s['visual_sha256']
                    visual = read_json(visual_path)
                    assert len(visual) == 1
                    v = visual[0]
                    assert v['latent_shape'] == [1,128,14,14] and v['output_shape'] == [1,512,14,14]
                    assert len(v['kl_per_dimension']) == 128
                    for name in ['reconstruction_mse','mu_variance','posterior_std','normalized_feature_variance','dino_feature_variance']:
                        assert math.isfinite(v[name]) and v[name] >= 0
                    assert np.isfinite(v['kl_per_dimension']).all()
                    assert np.isfinite(q['actions']).all() and np.isfinite(q['states']).all()
                    evidence[str(visual_path.relative_to(EXP))] = sha256(visual_path)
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
            summaries.append(s)
            evidence[str(path.relative_to(EXP))] = sha256(path)
        assert not expected
        write_json(root/'episodes.json',sorted(summaries,key=lambda s:(s['initial_seed'],s['condition'])))
        verified[group] = dict(episodes=len(records),checkpoint_sha256=signature['checkpoint_sha256'])
    references, reference_evidence = reference_checks()
    evidence.update(reference_evidence)
    result = dict(complete=True, timestamp=time.time(), train_epochs=100, train_steps=STEPS, validation=False,
                  source_manifest_sha256=frozen, verified=verified, historical_records=300, evidence=evidence,
                  references=references, preflight_sha256=sha256(OUT/'preflight.json'))
    write_json(EV/'audit.json',result)
    print({'audit_complete':True,'F_episodes':460,'F_epochs':100},flush=True)


def reference_checks():
    scenes = read_json(EXP/'configs/initial_states.json')['seeds']
    evidence = {}
    for folder in [EXP/'runs/B_lowrank/seed_42', E_OUT, E_OUT/'extend100']:
        selection = read_json(folder/'selection.json')
        assert sha256(folder/selection['checkpoint']) == selection['sha256']
    # Verify actual historical records used for paired background and clean noise.
    b_hash = read_json(EXP/'runs/B_lowrank/seed_42/selection.json')['sha256']
    for seed in range(200000,200100):
        for condition in CONDITIONS:
            path = EXP/f'evaluation/B_lowrank/episodes/{condition}/{seed}.json'
            episode_checks(read_json(path),scenes[str(seed)]['state'],b_hash)
            evidence[str(path.relative_to(EXP))] = sha256(path)
    # E50 and B100 are frozen references; verify every source used in comparisons.
    references = {}
    for label, root, digest in [
        ('E50', E_EV, read_json(E_OUT/'selection.json')['sha256']),
        ('E100', E_EV/'epoch100', read_json(E_OUT/'extend100/selection.json')['sha256']),
        ('B100_noise', E_EV/'B_reference_noise', b_hash),
    ]:
        signature = read_json(root/'evaluation_config.json')
        assert signature['checkpoint_sha256'] == digest
        expected = {(seed,c) for seed in range(200000,200020) for c in NOISE}
        if label != 'B100_noise':
            expected |= {(seed,c) for seed in range(200000,200100) for c in CONDITIONS}
        summaries = read_json(root/'episodes.json')
        assert {(r['initial_seed'],r['condition']) for r in summaries} == expected
        assert len(summaries) == (160 if label == 'B100_noise' else 460)
        for s in summaries:
            path = root/f"episodes/{s['condition']}/{s['initial_seed']}.json"
            record = read_json(path)
            assert record['summary'] == s
            query = root/f"queries/{s['condition']}/{s['initial_seed']}.npz"
            assert sha256(query) == s['query_sha256']
            assert s['evaluation_config_sha256'] == sha256(root/'evaluation_config.json')
            evidence[str(query.relative_to(EXP))] = sha256(query)
            episode_checks(record, scenes[str(s['initial_seed'])]['state'], digest)
            evidence[str(path.relative_to(EXP))] = sha256(path)
        references[label] = dict(episodes=len(summaries), checkpoint_sha256=digest)
    return references, evidence


if __name__ == '__main__':
    audit()
