"""Audit final full-baseline training and every paired native-background rollout."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .backend import assert_same_snapshot
from .evaluate import summarize
from .evaluate_parallel import validate_outcome
from .io_utils import sha256, write_json
from .native_background import background, native_conditions
from .protocol import digest, read_config


def audit(root, evaluation, scenes_path, plan):
    config = read_config('experiment.json')
    run = json.loads((root / 'run/run.json').read_text())
    job = json.loads((root / 'job_status.json').read_text())
    status = json.loads((root / 'run/status.json').read_text())
    assert job['status'] == 'completed' and job['exit_code'] == 0
    assert status['status'] == 'complete' and status['completed_epochs'] == 50 and status['step'] == 28200
    assert config == run['config'] and config['method'] == 'A_full' and config['model']['rank'] is None
    assert not run['smoke'] and not run['validation_enabled']
    checkpoint = root / 'run/final.pt'
    checkpoint_hash = sha256(checkpoint)
    assert checkpoint_hash == job['checkpoint_sha256']
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    assert not payload['smoke'] and payload['completed_epochs'] == 50 and payload['step'] == 28200
    assert payload['config'] == config and payload['fingerprint'] == run['fingerprint']
    prefix = 'model.encoder_img_feat_input_proj.'
    projection = {k: v for k, v in payload['model'].items() if k.startswith(prefix)}
    assert set(projection) == {prefix + 'full.weight', prefix + 'full.bias'}
    weight = projection[prefix + 'full.weight']
    assert tuple(weight.shape) == (512, 384, 1, 1)
    assert all(torch.isfinite(p).all() for p in payload['model'].values())
    final_rank = int(torch.linalg.matrix_rank(weight[:, :, 0, 0]))
    del payload, projection, weight
    epochs = [json.loads(line) for line in (root / 'run/epochs.jsonl').read_text().splitlines()]
    # This run has no training restart. Any future repeated epoch needs explicit recovery audit.
    assert [e['epoch'] for e in epochs] == list(range(1, 51))
    assert all(e['step'] == e['epoch'] * 564 and e['samples'] == 36088 and np.isfinite(e['loss']) for e in epochs)
    init = json.loads((root / 'initialization_audit.json').read_text())
    assert init['status'] == 'passed' and init['shared_initial_weights_identical'] and init['rng_after_initialization_identical']
    frozen = json.loads(scenes_path.read_text())
    assert frozen['config_sha256'] == digest(config)
    scenes = frozen['scenes']
    count, start = config['evaluation']['scene_count'], config['evaluation']['scene_seed_start']
    assert count == plan['scene_count'] and count > 0
    assert [s['seed'] for s in scenes] == list(range(start, start + count))
    assert frozen['reuse_provenance']['unchanged_scenes_sha256'] == digest(scenes)
    selected = native_conditions(plan)
    signature = json.loads((evaluation / 'evaluation_config.json').read_text())
    assert signature['config'] == config and signature['checkpoint_sha256'] == checkpoint_hash
    assert signature['scene_sha256'] == sha256(scenes_path) and signature['conditions'] == selected
    assert signature['evaluation_protocol'] == plan
    for name, code_hash in signature['code_sha256'].items():
        assert sha256(Path(__file__).with_name(name)) == code_hash, f'Evaluation code changed: {name}'
    summary = summarize(evaluation, scenes, selected, config)
    recorded = json.loads((evaluation / 'summary.json').read_text())
    for key, value in summary.items():
        assert value == recorded[key], f'Summary differs: {key}'
    evaluation_status = json.loads((evaluation / 'status.json').read_text())
    assert evaluation_status['status'] == 'complete' and evaluation_status['completed'] == count * len(selected)
    assert evaluation_status['scenes_completed'] == count
    records, exceptions, infrastructure_attempts = [], 0, 0
    import hashlib
    for scene in scenes:
        reference_targets = None
        for condition in selected:
            folder = evaluation / condition['id'] / str(scene['seed'])
            outcome = json.loads((folder / 'outcome.json').read_text())
            validate_outcome(outcome, condition, scene['seed'], signature)
            assert outcome['method'] == 'A_full' and outcome['training_seed'] == 42 and outcome['task'] == 'place_empty_cup'
            attempt = folder / outcome['attempt']
            assert_same_snapshot(json.loads((attempt / 'initial_state.json').read_text()), scene['initial_state'])
            appearance = json.loads((attempt / 'background_audit.json').read_text())
            assert appearance['applied_before_first_render']
            assert appearance['physics_steps_before'] == appearance['physics_steps_after']
            assert appearance['condition'] == condition['id'] and appearance['appearance_seed'] == 300000 + scene['seed']
            if condition['id'] == 'original':
                reference_targets = appearance['target_materials']
                assert not appearance['surfaces']
            else:
                assert appearance['target_materials'] == reference_targets and appearance['target_materials_unchanged']
                assert [s['name'] for s in appearance['surfaces']] == plan['surfaces']
                assert appearance['texture_file_sha256'] == sha256(attempt / 'background.png')
                expected = background(condition['id'], 300000 + scene['seed'], plan)
                assert appearance['texture_rgb_sha256'] == hashlib.sha256(expected.tobytes()).hexdigest()
            with np.load(attempt / 'trajectory.npz') as trajectory:
                assert len(trajectory['action']) == outcome['commands']
                assert np.isfinite(trajectory['action']).all()
            assert outcome['termination'] in ['success', 'time_limit', 'invalid_action']
            assert outcome['success'] == (outcome['termination'] == 'success')
            if outcome['termination'] == 'time_limit':
                assert outcome['commands'] == config['evaluation']['max_action_commands']
            exceptions += int(outcome['termination'] == 'invalid_action')
            required = ['initial_state.json', 'final_state.json', 'trajectory.npz', 'background_audit.json', 'attempt.json']
            if outcome['queries']:
                required += ['initial_raw.png', 'initial_policy_input.png', 'raw.mp4', 'policy_input.mp4', 'predictions.jsonl']
            files = {'outcome.json': sha256(folder / 'outcome.json')}
            for name in required:
                assert (attempt / name).stat().st_size > 0
                files[f"{outcome['attempt']}/{name}"] = sha256(attempt / name)
            for previous in folder.glob('attempt_*/attempt.json'):
                infrastructure_attempts += int(json.loads(previous.read_text())['status'] == 'infrastructure_error')
            records.append({'seed':scene['seed'], 'condition':condition['id'], 'success':outcome['success'],
                            'termination':outcome['termination'], 'commands':outcome['commands'], 'files':files})
    return {'status':'passed', 'updated_unix':time.time(), 'checkpoint_sha256':checkpoint_hash,
            'method':'A_full', 'training_epochs':50, 'training_updates':28200, 'final_projection_rank':final_rank,
            'no_low_rank_factor_tensors':True, 'scene_count':count, 'rollout_count':len(records),
            'all_conditions_share_frozen_physics':True, 'task_materials_unchanged':True,
            'policy_exceptions_in_denominator':exceptions, 'infrastructure_error_attempts':infrastructure_attempts,
            'mean_ood_success_rate':summary['corrupt_macro']['native_scene']['success_rate'],
            'records':records}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--evaluation', type=Path, required=True)
    p.add_argument('--scenes', type=Path, required=True)
    p.add_argument('--plan', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    result = audit(args.root, args.evaluation, args.scenes, json.loads(args.plan.read_text()))
    write_json(args.root / 'completion_audit.json', result)
    print(json.dumps({k:v for k,v in result.items() if k!='records'}), flush=True)


if __name__ == '__main__':
    main()
