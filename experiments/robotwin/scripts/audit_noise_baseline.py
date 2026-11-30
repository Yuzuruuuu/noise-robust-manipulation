"""Audit A pixel-noise rollouts against B on the same configured scene prefix."""
import argparse
import copy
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


def inputs(root, b_root, plan):
    read = lambda path: json.loads(path.read_text())
    config = read_config('experiment.json')
    b = read(b_root/'evaluation_v2/evaluation_config.json')
    normalized = copy.deepcopy(config)
    for key in ('version', 'method', 'render_pci'):
        normalized[key] = b['config'][key]
    normalized['model']['rank'] = b['config']['model']['rank']
    count = config['evaluation']['scene_count']
    assert 0 < count <= b['config']['evaluation']['scene_count']
    normalized['evaluation']['scene_count'] = b['config']['evaluation']['scene_count']
    assert normalized == b['config'], 'Non-ablation configuration differs from B'
    assert config['method'] == 'A_full' and config['model']['rank'] is None
    noise = read_config('corruptions.json')
    selected = select_conditions(plan, noise)
    assert selected == b['conditions'] and plan['training_checkpoint'] == b['evaluation_protocol']['training_checkpoint']
    assert plan['scene_count'] == count and len(selected) == 9 and plan['rollout_count'] == count * 9
    assert digest(noise) == b['corruption_sha256']
    frozen, b_frozen = read(root/'initial_states.json'), read(b_root/'initial_states.json')
    assert frozen['config_sha256'] == digest(config)
    assert sha256(b_root/'initial_states.json') == b['scene_sha256']
    assert frozen['scenes'] == b_frozen['scenes'][:count]
    start = config['evaluation']['scene_seed_start']
    assert [s['seed'] for s in frozen['scenes']] == list(range(start, start + count))
    common_code = {}
    for name, expected in b['code_sha256'].items():
        if name == 'model.py':
            continue
        actual = sha256(Path(__file__).with_name(name))
        assert actual == expected, f'Common scientific code differs from B: {name}'
        common_code[name] = actual
    job, train = read(root/'job_status.json'), read(root/'run/run.json')
    assert job['status'] == 'completed' and job['exit_code'] == 0
    checkpoint = root/'run/final.pt'
    checkpoint_hash = sha256(checkpoint)
    assert checkpoint_hash == job['checkpoint_sha256']
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    assert payload['completed_epochs'] == 50 and payload['step'] == 28200 and not payload['smoke']
    assert payload['config'] == config and payload['fingerprint'] == train['fingerprint']
    prefix = 'model.encoder_img_feat_input_proj.'
    keys = [k for k in payload['model'] if k.startswith(prefix)]
    assert set(keys) == {prefix+'full.weight', prefix+'full.bias'}
    weight = payload['model'][prefix+'full.weight']
    assert tuple(weight.shape) == (512, 384, 1, 1)
    assert all(torch.isfinite(v).all() for v in payload['model'].values())
    rank = int(torch.linalg.matrix_rank(weight[:, :, 0, 0]))
    statistics = payload['statistics']
    result = {'status': 'passed', 'checked_unix': time.time(), 'method': 'A_full',
              'checkpoint_sha256': checkpoint_hash, 'training_epochs': 50, 'training_updates': 28200,
              'final_projection_rank': rank, 'no_low_rank_factor_tensors': True,
              'B_checkpoint_sha256': b['checkpoint_sha256'], 'same_non_ablation_configuration': True,
              'same_frozen_scene_prefix': True, 'same_9_conditions': True,
              'same_corruption_specification': True, 'B_identical_scientific_files': common_code,
              'condition_ids': [c['id'] for c in selected], 'scene_count': count, 'planned_rollouts': count * 9}
    return result, config, noise, selected, frozen['scenes'], b, statistics


def audit(root, b_root, evaluation, plan):
    result, config, noise, selected, scenes, b, statistics = inputs(root, b_root, plan)
    signature = json.loads((evaluation/'evaluation_config.json').read_text())
    assert signature['config'] == config and signature['conditions'] == selected
    assert signature['checkpoint_sha256'] == result['checkpoint_sha256']
    assert signature['evaluation_protocol'] == plan and signature['diagnostic_max_commands'] is None
    assert signature['scene_sha256'] == sha256(root/'initial_states.json')
    for name, expected in signature['code_sha256'].items():
        assert sha256(Path(__file__).with_name(name)) == expected
    manifest = json.loads((root/'noise900_source_manifest.json').read_text())
    assert all(sha256(Path(path)) == expected for path, expected in manifest.items())
    status = json.loads((evaluation/'status.json').read_text())
    count = len(scenes)
    assert status['status'] == 'complete' and status['completed'] == count * len(selected) and status['scenes_completed'] == count
    computed = summarize(evaluation, scenes, selected, config)
    recorded = json.loads((evaluation/'summary.json').read_text())
    assert all(recorded[k] == v for k, v in computed.items())
    adapter = ObservationAdapter(config, statistics, 'cpu')
    a_values, b_values = np.zeros((count, len(selected))), np.zeros((count, len(selected)))
    records, exceptions, infra = [], 0, 0
    for i, scene in enumerate(scenes):
        for j, condition in enumerate(selected):
            folder = evaluation/condition['id']/str(scene['seed'])
            outcome = json.loads((folder/'outcome.json').read_text())
            validate_outcome(outcome, condition, scene['seed'], signature)
            assert outcome['method'] == 'A_full' and outcome['training_seed'] == 42
            attempt = folder/outcome['attempt']
            assert_same_snapshot(json.loads((attempt/'initial_state.json').read_text()), scene['initial_state'])
            assert outcome['termination'] in ('success', 'time_limit', 'invalid_action')
            assert outcome['success'] == (outcome['termination'] == 'success')
            assert 0 <= outcome['commands'] <= 500
            if outcome['termination'] == 'time_limit':
                assert outcome['commands'] == 500
            with np.load(attempt/'trajectory.npz') as trajectory:
                assert len(trajectory['action']) == outcome['commands']
                assert np.isfinite(trajectory['action']).all()
            required = ['attempt.json', 'initial_state.json', 'final_state.json', 'trajectory.npz']
            if outcome['queries']:
                raw = cv2.cvtColor(cv2.imread(str(attempt/'initial_raw.png')), cv2.COLOR_BGR2RGB)
                observed = cv2.cvtColor(cv2.imread(str(attempt/'initial_policy_input.png')), cv2.COLOR_BGR2RGB)
                assert raw.shape[1] % 3 == 0
                views = {name: adapter.simulator_frame(frame) for name, frame in zip(config['cameras'], np.split(raw, 3, axis=1))}
                corruptor = RGBCorruptor(condition, 300000+scene['seed'], noise)
                expected = np.concatenate(list(corruptor.apply_views(views, 0).values()), axis=1)
                assert np.array_equal(observed, expected), f'Actual noise pixels differ: {folder}'
                predictions = [json.loads(line) for line in (attempt/'predictions.jsonl').read_text().splitlines()]
                assert len(predictions) == outcome['queries']
                assert [p['observation_index'] for p in predictions] == list(range(outcome['queries']))
                required += ['initial_raw.png', 'initial_policy_input.png', 'raw.mp4', 'policy_input.mp4', 'predictions.jsonl']
            files = {'outcome.json': sha256(folder/'outcome.json')}
            for name in required:
                assert (attempt/name).stat().st_size > 0
                files[f"{outcome['attempt']}/{name}"] = sha256(attempt/name)
            exceptions += outcome['termination'] == 'invalid_action'
            infra += sum(json.loads(p.read_text())['status'] == 'infrastructure_error' for p in folder.glob('attempt_*/attempt.json'))
            b_outcome = json.loads((b_root/'evaluation_v2'/condition['id']/str(scene['seed'])/'outcome.json').read_text())
            validate_outcome(b_outcome, condition, scene['seed'], b)
            assert b_outcome['method'] == 'B_lowrank'
            a_values[i, j], b_values[i, j] = outcome['success'], b_outcome['success']
            records.append({'seed': scene['seed'], 'condition': condition['id'], 'success': outcome['success'],
                            'termination': outcome['termination'], 'commands': outcome['commands'], 'files': files})
    rng = np.random.default_rng(config['evaluation']['bootstrap_seed'])
    indices = rng.integers(0, count, size=(config['evaluation']['bootstrap_replicates'], count))
    differences = a_values-b_values
    delta_samples = differences[indices].mean(axis=1)*100
    comparison = []
    for j, condition in enumerate(selected):
        comparison.append({'condition': condition['id'], 'A_successes': int(a_values[:, j].sum()),
                           'B_successes': int(b_values[:, j].sum()), 'episodes_each': count,
                           'A_minus_B_pp': float(differences[:, j].mean()*100),
                           'paired_95_pp': np.quantile(delta_samples[:, j], [.025, .975]).tolist()})
    macro = {'A': float(a_values[:, 1:].mean()), 'B': float(b_values[:, 1:].mean()),
             'A_minus_B_pp': float(differences[:, 1:].mean()*100),
             'paired_95_pp': np.quantile(delta_samples[:, 1:].mean(axis=1), [.025, .975]).tolist()}
    result.update(checked_unix=time.time(), rollout_count=len(records), actual_noise_pixels_verified=True,
                  policy_exceptions_in_denominator=int(exceptions), infrastructure_error_attempts=int(infra),
                  comparison=comparison, noise_macro=macro, records=records,
                  audit_environment={'opencv': cv2.__version__, 'numpy': np.__version__})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--b-root', type=Path, required=True)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    plan = json.loads(args.plan.read_text())
    result = inputs(args.root, args.b_root, plan)[0] if args.preflight else audit(args.root, args.b_root, args.evaluation, plan)
    write_json(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k != 'records'}), flush=True)


if __name__ == '__main__':
    main()
