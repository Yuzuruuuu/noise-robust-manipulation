"""Verify all D rollout evidence and compare with B on the same 20 fixed scenes."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .backend import assert_same_snapshot
from .corruptions import RGBCorruptor
from .evaluate import summarize
from .evaluate_parallel import select_conditions, validate_outcome
from .io_utils import sha256, write_json
from .observations import ObservationAdapter
from .protocol import digest, read_config


def audit(root, b_root):
    read = lambda path: json.loads(path.read_text())
    config, plan, noise = (read_config(n) for n in ('experiment.json', 'evaluation_v2.json', 'corruptions.json'))
    assert config['method'] == 'D_lowrank_consistency' and config['model']['consistency']
    assert config['evaluation']['scene_count'] == plan['scene_count'] == 20 and plan['rollout_count'] == 180
    selected = select_conditions(plan, noise)
    for path, expected in read(root/'source_manifest.json').items():
        assert (digest(config) if path == 'runtime_config_digest' else sha256(path)) == expected
    initial_audit = read(root/'initialization_audit.json')
    assert initial_audit['status'] == 'passed' and initial_audit['auxiliary_backbone_gradient_l1'] > 0
    run, status = read(root/'run/run.json'), read(root/'run/status.json')
    assert status['status'] == 'complete' and status['completed_epochs'] == 50
    assert run['config'] == config and not run['validation_enabled'] and not run['smoke']
    assert run['budget']['total_updates'] == status['step'] == 28200
    payload = torch.load(root/'run/final.pt', map_location='cpu', weights_only=False)
    assert payload['completed_epochs'] == 50 and payload['step'] == 28200 and not payload['smoke']
    assert payload['config'] == config and payload['fingerprint'] == run['fingerprint']
    prefix = 'model.encoder_img_feat_input_proj.'
    assert payload['model'][prefix+'down.weight'].shape == (128, 384, 1, 1)
    assert payload['model'][prefix+'up.weight'].shape == (512, 128, 1, 1)
    assert all(torch.isfinite(v).all() for v in payload['model'].values())
    statistics = payload['statistics']; del payload
    b_run = read(b_root/'runs/B_lowrank_seed42/run.json')
    assert run['fingerprint']['cache_sha256'] == b_run['fingerprint']['cache_sha256']
    assert statistics == read(b_root/'runs/B_lowrank_seed42/statistics.json')
    epochs = [json.loads(line) for line in (root/'run/epochs.jsonl').read_text().splitlines()]
    assert [e['epoch'] for e in epochs] == list(range(1, 51))
    assert all(e['consistency'] > 0 and e['weighted_consistency'] > 0 for e in epochs)
    frozen = read(root/'initial_states.json'); scenes = frozen['scenes']
    assert frozen['config_sha256'] == digest(config)
    assert scenes == read(b_root/'initial_states.json')['scenes'][:20]
    assert [s['seed'] for s in scenes] == list(range(200000, 200020))
    evaluation = root/'evaluation_20'
    signature, b_signature = read(evaluation/'evaluation_config.json'), read(b_root/'evaluation_v2/evaluation_config.json')
    assert signature['config'] == config and signature['evaluation_protocol'] == plan
    assert signature['checkpoint_sha256'] == sha256(root/'run/final.pt')
    assert signature['scene_sha256'] == sha256(root/'initial_states.json')
    assert signature['corruption_sha256'] == b_signature['corruption_sha256'] == digest(noise)
    assert selected == signature['conditions'] == b_signature['conditions']
    for name, expected in signature['code_sha256'].items():
        assert sha256(Path(__file__).with_name(name)) == expected
        if name != 'model.py': assert expected == b_signature['code_sha256'][name], name
    status = read(evaluation/'status.json')
    assert status['status'] == 'complete' and status['completed'] == 180 and status['scenes_completed'] == 20
    computed = summarize(evaluation, scenes, selected, config)
    assert all(read(evaluation/'summary.json')[k] == v for k, v in computed.items())
    adapter = ObservationAdapter(config, statistics, 'cpu')
    d_values, b_values = np.zeros((20, 9)), np.zeros((20, 9))
    records, exceptions, infra = [], 0, 0
    for i, scene in enumerate(scenes):
        for j, condition in enumerate(selected):
            folder = evaluation/condition['id']/str(scene['seed'])
            outcome = read(folder/'outcome.json')
            validate_outcome(outcome, condition, scene['seed'], signature)
            assert outcome['method'] == 'D_lowrank_consistency' and outcome['training_seed'] == 42
            attempt = folder/outcome['attempt']
            assert_same_snapshot(read(attempt/'initial_state.json'), scene['initial_state'])
            assert outcome['termination'] in ('success', 'time_limit', 'invalid_action')
            assert outcome['success'] == (outcome['termination'] == 'success')
            assert 0 <= outcome['commands'] <= 500
            if outcome['termination'] == 'time_limit': assert outcome['commands'] == 500
            with np.load(attempt/'trajectory.npz') as trajectory:
                assert len(trajectory['action']) == outcome['commands'] and np.isfinite(trajectory['action']).all()
            required = ['attempt.json', 'initial_state.json', 'final_state.json', 'trajectory.npz']
            if outcome['queries']:
                raw = cv2.cvtColor(cv2.imread(str(attempt/'initial_raw.png')), cv2.COLOR_BGR2RGB)
                observed = cv2.cvtColor(cv2.imread(str(attempt/'initial_policy_input.png')), cv2.COLOR_BGR2RGB)
                views = {name: adapter.simulator_frame(frame) for name, frame in zip(config['cameras'], np.split(raw, 3, axis=1))}
                expected = np.concatenate(list(RGBCorruptor(condition, 300000+scene['seed'], noise).apply_views(views, 0).values()), axis=1)
                assert np.array_equal(observed, expected), str(folder)
                predictions = [json.loads(line) for line in (attempt/'predictions.jsonl').read_text().splitlines()]
                assert len(predictions) == outcome['queries']
                assert [p['observation_index'] for p in predictions] == list(range(outcome['queries']))
                required += ['initial_raw.png', 'initial_policy_input.png', 'raw.mp4', 'policy_input.mp4', 'predictions.jsonl']
            files = {'outcome.json': sha256(folder/'outcome.json')}
            for name in required:
                assert (attempt/name).stat().st_size > 0
                files[f"{outcome['attempt']}/{name}"] = sha256(attempt/name)
            exceptions += outcome['termination'] == 'invalid_action'
            infra += sum(read(p)['status'] == 'infrastructure_error' for p in folder.glob('attempt_*/attempt.json'))
            b_outcome = read(b_root/'evaluation_v2'/condition['id']/str(scene['seed'])/'outcome.json')
            validate_outcome(b_outcome, condition, scene['seed'], b_signature)
            b_attempt = b_root/'evaluation_v2'/condition['id']/str(scene['seed'])/b_outcome['attempt']
            assert_same_snapshot(read(b_attempt/'initial_state.json'), scene['initial_state'])
            d_values[i, j], b_values[i, j] = outcome['success'], b_outcome['success']
            records.append({'seed': scene['seed'], 'condition': condition['id'], 'D_success': outcome['success'],
                            'B_success': b_outcome['success'], 'termination': outcome['termination'],
                            'commands': outcome['commands'], 'files': files})
    indices = np.random.default_rng(42).integers(0, 20, size=(10000, 20))
    differences = d_values - b_values
    delta_samples = differences[indices].mean(axis=1)*100
    comparisons = [{'condition': c['id'], 'D_successes': int(d_values[:, j].sum()),
                    'B_successes': int(b_values[:, j].sum()), 'episodes_each': 20,
                    'D_minus_B_pp': float(differences[:, j].mean()*100),
                    'paired_95_pp': np.quantile(delta_samples[:, j], [.025, .975]).tolist()}
                   for j, c in enumerate(selected)]
    macro = {'D': float(d_values[:, 1:].mean()), 'B': float(b_values[:, 1:].mean()),
             'D_minus_B_pp': float(differences[:, 1:].mean()*100),
             'paired_95_pp': np.quantile(delta_samples[:, 1:].mean(axis=1), [.025, .975]).tolist()}
    return {'status': 'passed', 'checked_unix': time.time(), 'method': config['method'],
            'checkpoint_sha256': signature['checkpoint_sha256'], 'training_epochs': 50, 'training_updates': 28200,
            'same_training_data_as_B': True, 'scene_count': 20, 'rollout_count': 180,
            'actual_noise_pixels_verified': True, 'policy_exceptions_in_denominator': int(exceptions),
            'infrastructure_error_attempts': int(infra), 'comparison': comparisons, 'noise_macro': macro,
            'records': records, 'comparison_scope': 'B archived first 20 fixed scenes; D newly executed on those same scenes'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--b-root', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    result = audit(args.root, args.b_root)
    write_json(args.root/'D20_audit.json', result)
    print(json.dumps({k:v for k,v in result.items() if k != 'records'}), flush=True)


if __name__ == '__main__':
    main()
