"""Audit the complete E100 continuation and all 460 new rollout artifacts."""
import math
import time
import numpy as np
import torch
from .common import EXP, ROOT, CONDITIONS, read_json, write_json, sha256
from .e_model import GROUP, BATCHES, OUT as PARENT, lr_at as parent_lr
from .e_extend_train import OUT, STEPS, lr_at, manifest
from .e_evaluate import NOISE, SPEC, RGBCorruptor
from .e_extend_evaluate import EV
from .audit import episode_checks
from ..envs.adapter import PushTAdapter


def audit():
    frozen = manifest()
    assert read_json(OUT/'training_exit.json')['returncode'] == 0
    selection = read_json(OUT/'selection.json')
    assert selection['epoch'] == 100 and selection['step'] == STEPS and selection['selection'] == 'last'
    checkpoint = OUT/selection['checkpoint']
    assert sha256(checkpoint) == selection['sha256']
    state = torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert state['manifest_hash'] == frozen and state['group'] == GROUP
    assert state['epoch'] == 101 and state['next_batch'] == 0 and state['step'] == STEPS
    assert len(state['history']) == 100 and state['history'] == read_json(OUT/'history.json')
    assert state['history'][:50] == read_json(PARENT/'history.json')
    assert state['parent_checkpoint_sha256'] == read_json(PARENT/'selection.json')['sha256']
    assert read_json(OUT/'resume_audit.json')['passed']
    assert read_json(OUT/'evaluation_exit.json')['returncode'] == 0
    for epoch,row in enumerate(state['history'],1):
        assert row['epoch'] == epoch and row['step'] == epoch*BATCHES
        assert row['source_frames'] == 23136 and row['final_batch_source_frames'] == 32
        assert math.isclose(row['lr_end'],(parent_lr if epoch <= 50 else lr_at)(epoch*BATCHES-1),abs_tol=1e-14)
        assert math.isclose(row['loss'],row['l1']+10*row['kl'],rel_tol=1e-5)
        assert row['lambda'] == row['consistency'] == row['weighted_consistency'] == 0
        assert not any('validation' in key for key in row)
    assert all(torch.isfinite(v).all() and v.dtype == torch.float32 for v in state['model'].values())
    assert all(int(s['step']) == STEPS for s in state['optimizer']['state'].values())
    assert all(torch.isfinite(s[k]).all() for s in state['optimizer']['state'].values() for k in ['exp_avg','exp_avg_sq'])
    assert sum(v.numel() for k,v in state['model'].items() if '.gate.' in k) == 8321
    del state
    assert read_json(PARENT/'preflight.json')['passed']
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
                    assert q['weights'].shape == (count,14,14)
                    assert np.isfinite(q['weights']).all() and np.min(q['weights']) >= 0 and np.max(q['weights']) <= 2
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
        ('E50', EV.parent, read_json(PARENT/'selection.json')['sha256']),
        ('B100_noise', EV.parent/'B_reference_noise', b_hash),
    ]:
        summaries = read_json(root/'episodes.json')
        assert len(summaries) == (460 if label == 'E50' else 160)
        for s in summaries:
            path = root/f"episodes/{s['condition']}/{s['initial_seed']}.json"
            record = read_json(path)
            assert record['summary'] == s
            episode_checks(record, scenes[str(s['initial_seed'])]['state'], digest)
            evidence[str(path.relative_to(EXP))] = sha256(path)
        references[label] = dict(episodes=len(summaries), checkpoint_sha256=digest)
    result = dict(complete=True, timestamp=time.time(), train_epochs=100, train_steps=STEPS, validation=False,
                  source_manifest_sha256=frozen, verified=verified, historical_records=300, evidence=evidence,
                  references=references, resume_audit_sha256=sha256(OUT/'resume_audit.json'))
    write_json(EV/'audit.json',result)
    print({'audit_complete':True,'E_episodes':460,'E100_epochs':100},flush=True)


if __name__ == '__main__':
    audit()
