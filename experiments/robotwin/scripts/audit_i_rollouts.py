"""Accept all 180 new I rollouts, executed commands, input noise and source fingerprints."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .audit_i_execution import verify_execution
from .backend import assert_same_snapshot
from .corruptions import RGBCorruptor
from .i_evaluate import select_conditions, validate_outcome
from .i_protocol import digest, read_config
from .io_utils import sha256, write_json
from .observations import ObservationAdapter


def audit(root):
    read = lambda p: json.loads(p.read_text())
    evaluation = root / 'evaluation_20'
    signature = read(evaluation / 'evaluation_config.json')
    c = signature['config']
    assert c['method'] == 'I_lowrank_augmentation_bbox'
    assert c == read(root / 'runtime.data_accepted.json')
    final = read(root / 'reports/training_final_audit.json')
    assert final['status'] == 'passed' and final['epochs'] == 50
    checkpoint = root / 'checkpoints/final.pt'
    assert sha256(checkpoint) == final['checkpoint_sha256'] == signature['checkpoint_sha256']
    assert final['fingerprint']['config_sha256'] == digest(c)
    plan, noise = read_config('evaluation_v2.json'), read_config('corruptions.json')
    conditions = select_conditions(plan, noise)
    assert signature['conditions'] == conditions and signature['evaluation_protocol'] == plan
    assert signature['corruption_sha256'] == digest(noise)
    frozen_path = root / 'initial_states.json'
    assert signature['scene_sha256'] == sha256(frozen_path)
    frozen = read(frozen_path)
    scenes = frozen['scenes']
    assert [s['seed'] for s in scenes] == list(range(200000, 200020))
    assert frozen['config_sha256'] == digest(c)
    for name, pin in signature['code_sha256'].items():
        assert sha256(Path(__file__).with_name(name)) == pin, name
    status = read(evaluation / 'status.json')
    assert status['status'] == 'complete' and status['completed'] == 180 and status['reused_rollouts'] == 0
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    assert payload['config'] == c and not payload['smoke'] and payload['completed_epochs'] == 50
    statistics = payload['statistics']; del payload
    adapter = ObservationAdapter(c, statistics, 'cpu')
    values = np.zeros((20, 9), dtype=int)
    records, infra, policy_failures, clipping = [], 0, 0, 0
    for i, scene in enumerate(scenes):
        for j, condition in enumerate(conditions):
            folder = evaluation / condition['id'] / str(scene['seed'])
            outcome = read(folder / 'outcome.json')
            validate_outcome(outcome, condition, scene['seed'], signature)
            assert outcome['config_sha256'] == digest(c)
            for name, pin in outcome['source_sha256'].items():
                assert signature['code_sha256'][name] == pin, name
            assert set(outcome['source_sha256']) == set(signature['code_sha256']) - {'i_evaluate.py'}
            assert outcome['policy_source_sha256'] == {name: outcome['source_sha256'][name] for name in (
                'i_policy_server.py', 'i_model.py', 'i_protocol.py', 'i_act_forward.py',
                'i_bbox.py', 'observations.py', 'corruptions.py')}
            assert outcome['method'] == c['method'] and outcome['training_seed'] == 42
            assert outcome['termination'] in ('success', 'time_limit', 'invalid_action')
            assert outcome['success'] == (outcome['termination'] == 'success')
            assert 0 <= outcome['commands'] <= 500
            if outcome['termination'] == 'time_limit': assert outcome['commands'] == 500
            attempt = folder / outcome['attempt']
            assert_same_snapshot(read(attempt / 'initial_state.json'), scene['initial_state'])
            execution = verify_execution(attempt, outcome)
            clipping += execution['arm_clipped_coordinates']
            required = ['attempt.json', 'initial_state.json', 'final_state.json', 'trajectory.npz', 'joint_limits.json']
            if outcome['queries']:
                raw = cv2.cvtColor(cv2.imread(str(attempt / 'initial_raw.png')), cv2.COLOR_BGR2RGB)
                observed = cv2.cvtColor(cv2.imread(str(attempt / 'initial_policy_input.png')), cv2.COLOR_BGR2RGB)
                views = {name: adapter.simulator_frame(frame)
                         for name, frame in zip(c['cameras'], np.split(raw, 3, axis=1))}
                damaged = RGBCorruptor(condition, 300000 + scene['seed'], noise).apply_views(views, 0)
                expected = np.concatenate([damaged[name] for name in c['cameras']], axis=1)
                np.testing.assert_array_equal(observed, expected)
                required += ['initial_raw.png', 'initial_policy_input.png', 'raw.mp4', 'policy_input.mp4', 'predictions.jsonl']
            files = {'outcome.json': sha256(folder / 'outcome.json')}
            for name in required:
                assert (attempt / name).stat().st_size > 0
                files[f"{outcome['attempt']}/{name}"] = sha256(attempt / name)
            for path in folder.glob('attempt_*/attempt.json'):
                infra += read(path)['status'] == 'infrastructure_error'
            policy_failures += outcome['termination'] == 'invalid_action'
            values[i, j] = outcome['success']
            records.append({'seed': scene['seed'], 'condition': condition['id'], 'success': outcome['success'],
                'termination': outcome['termination'], 'commands': outcome['commands'], 'folder': str(folder),
                'files': files, 'execution': execution})
    return {'status': 'passed', 'checked_unix': time.time(), 'I_rollouts': 180, 'complete_denominator': True,
            'checkpoint_sha256': final['checkpoint_sha256'], 'values': values.tolist(),
            'scene_seeds': [s['seed'] for s in scenes], 'condition_ids': [v['id'] for v in conditions],
            'actual_input_noise_pixels_verified': True, 'execution_streams_verified': True,
            'policy_failures_in_denominator': policy_failures, 'infrastructure_error_attempts': infra,
            'arm_clipped_coordinates': clipping, 'records': records,
            'evaluation_signature_sha256': sha256(evaluation / 'evaluation_config.json'),
            'final_audit_sha256': sha256(root / 'reports/training_final_audit.json'),
            'audit_sources': {n: sha256(Path(__file__).with_name(n)) for n in ('audit_i_rollouts.py', 'audit_i_execution.py')}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    write_json(a.root / 'reports/I180_audit.json', audit(a.root.resolve()))


if __name__ == '__main__':
    main()
