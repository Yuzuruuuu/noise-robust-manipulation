"""Verify all E rollout evidence and compare with B on the same 20 fixed scenes."""
import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .backend import assert_same_snapshot
from .audit_execution import verify_execution
from .corruptions import RGBCorruptor
from .evaluate import summarize
from .evaluate_parallel import select_conditions, validate_outcome
from .io_utils import sha256, write_json
from .observations import ObservationAdapter
from .protocol import digest, read_config


def wilson(successes, n):
    p, z = successes / n, 1.959963984540054
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    half = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1+z*z/n)
    return [center-half, center+half]


def audit(root, b_root, d_root, e_root):
    read = lambda path: json.loads(path.read_text())
    config, plan, noise = (read_config(n) for n in ('experiment.json', 'evaluation_v2.json', 'corruptions.json'))
    assert config['method'] == 'F_vae_latent128' and not config['model']['consistency']
    assert config['evaluation']['scene_count'] == plan['scene_count'] == 20 and plan['rollout_count'] == 180
    selected = select_conditions(plan, noise)
    for path, expected in read(root/'source_manifest.json').items():
        assert (digest(config) if path == 'runtime_config_digest' else sha256(path)) == expected
    initial_audit = read(root/'preflight/initialization_audit.json')
    assert initial_audit['status'] == 'passed' and initial_audit['common_initialization_matches_E']
    assert initial_audit['strict_save_load_actions_exact'] and initial_audit['optimizer_state_restored_exact']
    run, status = read(root/'run/run.json'), read(root/'run/status.json')
    assert status['status'] == 'complete' and status['completed_epochs'] == 50
    assert run['config'] == config and not run['validation_enabled'] and not run['smoke']
    assert run['budget']['total_updates'] == status['step'] == 28200
    payload = torch.load(root/'run/final.pt', map_location='cpu', weights_only=False)
    assert payload['completed_epochs'] == 50 and payload['step'] == 28200 and not payload['smoke']
    assert payload['config'] == config and payload['fingerprint'] == run['fingerprint']
    prefix = 'model.encoder_img_feat_input_proj.'
    expected_shapes = {'encoder.0.weight': (256,384,1,1), 'mu.weight': (128,256,1,1),
                       'logvar.weight': (128,256,1,1), 'projection.weight': (512,128,1,1),
                       'decoder.0.weight': (256,128,1,1), 'decoder.2.weight': (384,256,1,1)}
    for name, shape in expected_shapes.items():
        assert tuple(payload['model'][prefix+name].shape) == shape
    assert all(torch.isfinite(v).all() for v in payload['model'].values() if isinstance(v, torch.Tensor))
    assert payload['model'][prefix+'_extra_state']['visual_rng'].numel() > 0
    assert all(int(v['step']) == 28200 for v in payload['optimizer']['state'].values())
    statistics = payload['statistics']; del payload
    b_run = read(b_root/'runs/B_lowrank_seed42/run.json')
    assert run['fingerprint']['cache_sha256'] == b_run['fingerprint']['cache_sha256']
    assert statistics == read(b_root/'runs/B_lowrank_seed42/statistics.json')
    epochs = [json.loads(line) for line in (root/'run/epochs.jsonl').read_text().splitlines()]
    assert [e['epoch'] for e in epochs] == list(range(1, 51))
    assert all('consistency' not in e and e['samples'] == 36088 for e in epochs)
    assert [e['step'] for e in epochs] == [564*i for i in range(1, 51)]
    frozen = read(root/'initial_states.json'); scenes = frozen['scenes']
    assert frozen['config_sha256'] == digest(config)
    assert scenes == read(b_root/'initial_states.json')['scenes'][:20]
    assert scenes == read(d_root/'initial_states.json')['scenes']
    assert [s['seed'] for s in scenes] == list(range(200000, 200020))
    evaluation = root/'evaluation_20'
    signature, b_signature = read(evaluation/'evaluation_config.json'), read(b_root/'evaluation_v2/evaluation_config.json')
    assert signature['config'] == config and signature['evaluation_protocol'] == plan
    assert signature['checkpoint_sha256'] == sha256(root/'run/final.pt')
    assert signature['code_sha256']['model.py'] == run['fingerprint']['model_sha256']
    assert signature['scene_sha256'] == sha256(root/'initial_states.json')
    assert signature['corruption_sha256'] == b_signature['corruption_sha256'] == digest(noise)
    assert selected == signature['conditions'] == b_signature['conditions']
    for name, expected in signature['code_sha256'].items():
        assert sha256(Path(__file__).with_name(name)) == expected
        if name in ('backend.py', 'corruptions.py', 'observations.py'):
            assert expected == read(d_root/'evaluation_20/evaluation_config.json')['code_sha256'][name], name
    from .audit_f_logging import audit as audit_logging
    logging_audit = audit_logging(Path(read(root/'evaluation_source_audit.json')['d_source']))
    assert logging_audit['status'] == 'passed'
    assert selected == read(d_root/'evaluation_20/evaluation_config.json')['conditions']
    assert not list(evaluation.glob('reuse_manifest.json'))
    status = read(evaluation/'status.json')
    assert status['status'] == 'complete' and status['completed'] == 180 and status['scenes_completed'] == 20
    computed = summarize(evaluation, scenes, selected, config)
    assert all(read(evaluation/'summary.json')[k] == v for k, v in computed.items())
    adapter = ObservationAdapter(config, statistics, 'cpu')
    e_values, b_values = np.zeros((20, 9)), np.zeros((20, 9))
    records, exceptions, infra, query_count = [], 0, 0, 0
    execution_records, pixel_comparison = [], []
    for i, scene in enumerate(scenes):
        for j, condition in enumerate(selected):
            folder = evaluation/condition['id']/str(scene['seed'])
            assert not folder.is_symlink(), 'E outcomes must not be reused'
            outcome = read(folder/'outcome.json')
            validate_outcome(outcome, condition, scene['seed'], signature)
            assert outcome['method'] == 'F_vae_latent128' and outcome['training_seed'] == 42
            attempt = folder/outcome['attempt']
            assert_same_snapshot(read(attempt/'initial_state.json'), scene['initial_state'])
            assert outcome['termination'] in ('success', 'time_limit', 'invalid_action')
            assert outcome['success'] == (outcome['termination'] == 'success')
            assert 0 <= outcome['commands'] <= 500
            if outcome['termination'] == 'time_limit': assert outcome['commands'] == 500
            with np.load(attempt/'trajectory.npz') as trajectory:
                assert len(trajectory['action']) == outcome['commands'] and np.isfinite(trajectory['action']).all()
            execution_records.append(verify_execution(attempt, outcome))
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
            query_files = sorted(attempt.glob('query_*.npz'))
            assert len(query_files) == outcome['queries'] + int(outcome['termination'] == 'invalid_action')
            predictions = ([json.loads(line) for line in (attempt/'predictions.jsonl').read_text().splitlines()]
                           if outcome['queries'] else [])
            for index, path in enumerate(query_files):
                assert path.name == f'query_{index:04d}.npz'
                with np.load(path) as query:
                    assert int(query['scene_seed']) == scene['seed'] and str(query['condition']) == condition['id']
                    assert int(query['observation_index']) == index
                    assert query['cameras'].tolist() == config['cameras']
                    assert query['policy_rgb'].shape == (3, 224, 224, 3) and query['policy_rgb'].dtype == np.uint8
                    if index < outcome['queries']:
                        assert bool(query['valid_prediction'])
                        np.testing.assert_array_equal(query['state'], np.asarray(predictions[index]['state'], np.float32))
                        np.testing.assert_array_equal(query['actions'], predictions[index]['actions'])
                    if index == 0:
                        views = {name: adapter.simulator_frame(query['raw_'+name]) for name in config['cameras']}
                        expected = RGBCorruptor(condition, 300000+scene['seed'], noise).apply_views(views, 0)
                        np.testing.assert_array_equal(query['policy_rgb'], np.stack(list(expected.values())))
                        if outcome['queries']:
                            image = cv2.cvtColor(cv2.imread(str(attempt/'initial_policy_input.png')), cv2.COLOR_BGR2RGB)
                            np.testing.assert_array_equal(np.concatenate(query['policy_rgb'], axis=1), image)
                files[f"{outcome['attempt']}/{path.name}"] = sha256(path)
            diagnostic = read(attempt/'visual_vae_first_query.json')
            assert set(diagnostic) == set(config['cameras'])
            for values in diagnostic.values():
                assert values['latent_shape'] == [1,128,14,14]
                assert values['output_shape'] == [1,512,14,14]
                assert len(values['kl_per_dimension']) == 128
                assert all(np.isfinite(v).all() for v in values.values())
            required.append('visual_vae_first_query.json')
            for name in ('raw.mp4','policy_input.mp4'):
                if outcome['queries']:
                    capture = cv2.VideoCapture(str(attempt/name)); frame_count = 0
                    while True:
                        ok, frame = capture.read()
                        if not ok: break
                        assert frame is not None
                        frame_count += 1
                    capture.release()
                    assert frame_count == outcome['queries'], str(attempt/name)
            query_count += len(query_files)
            for name in required:
                assert (attempt/name).stat().st_size > 0
                files[f"{outcome['attempt']}/{name}"] = sha256(attempt/name)
            exceptions += outcome['termination'] == 'invalid_action'
            infra += sum(read(p)['status'] == 'infrastructure_error' for p in folder.glob('attempt_*/attempt.json'))
            b_outcome = read(b_root/'evaluation_v2'/condition['id']/str(scene['seed'])/'outcome.json')
            validate_outcome(b_outcome, condition, scene['seed'], b_signature)
            b_attempt = b_root/'evaluation_v2'/condition['id']/str(scene['seed'])/b_outcome['attempt']
            assert_same_snapshot(read(b_attempt/'initial_state.json'), scene['initial_state'])
            e_values[i, j], b_values[i, j] = outcome['success'], b_outcome['success']
            records.append({'seed': scene['seed'], 'condition': condition['id'], 'F_success': outcome['success'],
                            'B_success': b_outcome['success'], 'termination': outcome['termination'],
                            'commands': outcome['commands'], 'files': files})
    historical_e = read(e_root/'evaluation_20/evaluation_config.json')
    assert historical_e['conditions'] == selected
    assert read(e_root/'initial_states.json')['scenes'] == scenes
    e_reference = np.zeros((20,9))
    for i, scene in enumerate(scenes):
        for j, condition in enumerate(selected):
            folder = e_root/'evaluation_20'/condition['id']/str(scene['seed'])
            outcome = read(folder/'outcome.json')
            validate_outcome(outcome, condition, scene['seed'], historical_e)
            assert_same_snapshot(read(folder/outcome['attempt']/'initial_state.json'), scene['initial_state'])
            e_reference[i,j] = outcome['success']
            current_folder = evaluation/condition['id']/str(scene['seed'])
            current = read(current_folder/'outcome.json')
            f_image = cv2.imread(str(current_folder/current['attempt']/'initial_raw.png'))
            e_image = cv2.imread(str(folder/outcome['attempt']/'initial_raw.png'))
            assert f_image is not None and e_image is not None and f_image.shape == e_image.shape
            delta = np.abs(f_image.astype(np.int16)-e_image.astype(np.int16))
            pixel_comparison.append({'seed':scene['seed'],'condition':condition['id'],
                                     'exact':bool(np.array_equal(f_image,e_image)),
                                     'mean_abs_difference':float(delta.mean()),
                                     'max_abs_difference':int(delta.max())})
            records[i*9+j]['E_success'] = outcome['success']
    indices = np.random.default_rng(42).integers(0, 20, size=(10000, 20))
    differences = e_values - b_values
    delta_samples = differences[indices].mean(axis=1)*100
    comparisons = [{'condition': c['id'], 'F_successes': int(e_values[:, j].sum()),
                    'B_successes': int(b_values[:, j].sum()), 'episodes_each': 20,
                    'F_wilson_95': wilson(int(e_values[:, j].sum()), 20),
                    'B_wilson_95': wilson(int(b_values[:, j].sum()), 20),
                    'F_minus_B_pp': float(differences[:, j].mean()*100),
                    'paired_95_pp': np.quantile(delta_samples[:, j], [.025, .975]).tolist()}
                   for j, c in enumerate(selected)]
    macro = {'F': float(e_values[:, 1:].mean()), 'B': float(b_values[:, 1:].mean()),
             'F_minus_B_pp': float(differences[:, 1:].mean()*100),
             'paired_95_pp': np.quantile(delta_samples[:, 1:].mean(axis=1), [.025, .975]).tolist()}
    e_delta = e_values-e_reference
    e_samples = e_delta[indices].mean(axis=1)*100
    for j, row in enumerate(comparisons):
        row.update(E_successes=int(e_reference[:,j].sum()),
                   E_wilson_95=wilson(int(e_reference[:,j].sum()),20),
                   F_minus_E_pp=float(e_delta[:,j].mean()*100),
                   F_minus_E_paired_95_pp=np.quantile(e_samples[:,j],[.025,.975]).tolist())
    macro.update(E=float(e_reference[:,1:].mean()), F_minus_E_pp=float(e_delta[:,1:].mean()*100),
                 F_minus_E_paired_95_pp=np.quantile(e_samples[:,1:].mean(axis=1),[.025,.975]).tolist())
    return {'status': 'passed' , 'checked_unix': time.time(), 'method': config['method'],
            'checkpoint_sha256': signature['checkpoint_sha256'], 'training_epochs': 50, 'training_updates': 28200,
            'same_training_data_as_B': True, 'scene_count': 20, 'rollout_count': 180,
            'actual_noise_pixels_verified': True, 'policy_exceptions_in_denominator': int(exceptions),
            'infrastructure_error_attempts': int(infra), 'comparison': comparisons, 'noise_macro': macro,
            'all_conditions_macro': {'E': float(e_reference.mean()), 'F_minus_E_pp': float(e_delta.mean()*100),
                                    'F_minus_E_paired_95_pp': np.quantile(e_samples.mean(axis=1),[.025,.975]).tolist(), 'F': float(e_values.mean()), 'B': float(b_values.mean()),
                                    'F_minus_B_pp': float(differences.mean()*100),
                                    'paired_95_pp': np.quantile(delta_samples.mean(axis=1), [.025, .975]).tolist()},
            'execution_records': execution_records, 'initial_RGB_vs_E':pixel_comparison,
            'query_logs_verified': query_count, 'logging_source_audit': logging_audit,
            'records': records, 'comparison_scope': 'B archived first 20 fixed scenes; F newly executed on those same scenes'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--b-root', type=Path, required=True)
    p.add_argument('--d-root', type=Path, required=True)
    p.add_argument('--e-root', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    result = audit(args.root, args.b_root, args.d_root, args.e_root)
    write_json(args.root/'F20_audit.json', result)
    print(json.dumps({k:v for k,v in result.items() if k != 'records'}), flush=True)


if __name__ == '__main__':
    main()
