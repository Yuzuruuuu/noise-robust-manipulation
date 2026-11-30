"""Frozen-checkpoint interventions and predetermined E weight visualizations."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .io_utils import sha256, write_json
from .model import build_policy
from .observations import ObservationAdapter
from .protocol import digest, read_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    args = p.parse_args()
    root = args.root
    config = read_config('experiment.json')
    audit = json.loads((root/'E20_audit.json').read_text())
    assert audit['status'] == 'passed' and audit['rollout_count'] == 180
    checkpoint = root/'run/final.pt'
    assert sha256(checkpoint) == audit['checkpoint_sha256']
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    assert digest(payload['config']) == digest(config)
    policy = build_policy(config, 'cuda')
    policy.load_state_dict(payload['model'], strict=True); policy.eval()
    adapter = ObservationAdapter(config, payload['statistics'], 'cuda')
    del payload
    projection = policy.model.encoder_img_feat_input_proj
    output = root/'diagnostics'; output.mkdir(exist_ok=True)
    modes = ('normal', 'ones', 'mean', 'shuffle')
    rows, weight_rows, visualizations = [], [], []
    for record in audit['records']:
        folder = root/'evaluation_20'/record['condition']/str(record['seed'])
        outcome = json.loads((folder/'outcome.json').read_text())
        attempt = folder/outcome['attempt']
        first = attempt/'query_0000.npz'
        if not first.exists():
            raise ValueError('Mechanism protocol requires a first query for all 180 episodes')
        with np.load(first) as query:
            images = dict(zip(config['cameras'], query['policy_rgb']))
            prepared = adapter.prepare(images, query['state'])
            actions = {}
            with torch.inference_mode():
                for mode in modes:
                    projection.intervention = mode
                    projection.capture = mode == 'normal'; projection.captured_weights.clear()
                    normalized = policy.predict_action_chunk(prepared)
                    actions[mode] = adapter.unnormalize_action(normalized)[0].cpu().numpy()
                    if mode == 'normal':
                        maps = torch.stack(projection.captured_weights)[:, 0, 0].cpu().numpy()
                        np.testing.assert_allclose(maps, query['weights'], rtol=1e-5, atol=1e-6)
                        if bool(query['valid_prediction']):
                            np.testing.assert_allclose(actions[mode], query['actions'], rtol=1e-5, atol=1e-6)
                projection.intervention = 'normal'; projection.capture = False
                projection.captured_weights.clear()
            for mode in modes[1:]:
                difference = actions[mode] - actions['normal']
                rows.append({'scene_seed': record['seed'], 'condition': record['condition'],
                             'mode': mode, 'mean_abs_action_difference': float(np.abs(difference).mean()),
                             'max_abs_action_difference': float(np.abs(difference).max()),
                             'rms_action_difference': float(np.sqrt(np.square(difference).mean()))})
            np.savez_compressed(output/f"actions_{record['seed']}_{record['condition']}.npz", **actions)
        for path in sorted(attempt.glob('query_*.npz')):
            with np.load(path) as query:
                for camera, weights in zip(config['cameras'], query['weights']):
                    weight_rows.append({'scene_seed': record['seed'], 'condition': record['condition'],
                        'observation_index': int(query['observation_index']), 'camera': camera,
                        'mean': float(weights.mean()), 'spatial_std': float(weights.std()),
                        'q05': float(np.quantile(weights, .05)), 'q50': float(np.quantile(weights, .5)),
                        'q95': float(np.quantile(weights, .95)), 'below_0_1': float((weights < .1).mean()),
                        'above_1_9': float((weights > 1.9).mean())})
        if record['seed'] in (200000, 200001, 200002):
            for index in (0, 10, 30, 60):
                path = attempt/f'query_{index:04d}.npz'
                item = {'scene_seed': record['seed'], 'condition': record['condition'], 'observation_index': index}
                if not path.exists():
                    visualizations.append({**item, 'status': 'no_frame_episode_ended'})
                    continue
                import matplotlib
                matplotlib.use('Agg')
                import matplotlib.pyplot as plt
                with np.load(path) as query:
                    fig, axes = plt.subplots(2, 3, figsize=(10, 7), constrained_layout=True)
                    for column, camera in enumerate(config['cameras']):
                        rgb, weights = query['policy_rgb'][column], query['weights'][column]
                        axes[0, column].imshow(rgb); axes[0, column].set_title(camera)
                        axes[1, column].imshow(rgb)
                        overlay = axes[1, column].imshow(weights, extent=(-.5, 223.5, 223.5, -.5),
                            interpolation='nearest', cmap='viridis', vmin=0, vmax=2, alpha=.6)
                        axes[0, column].axis('off'); axes[1, column].axis('off')
                    fig.colorbar(overlay, ax=axes[1, :], label='Patch weight (0–2)')
                    fig.suptitle(f"{record['seed']} / {record['condition']} / query {index}")
                    filename = f"heatmap_{record['seed']}_{record['condition']}_{index:04d}.png"
                    fig.savefig(output/filename, dpi=120); plt.close(fig)
                    visualizations.append({**item, 'status': 'saved', 'path': filename,
                                           'query_sha256': sha256(path), 'sha256': sha256(output/filename)})
    assert len(rows) == 540 and len(visualizations) == 108
    for name, data in (('mechanism.csv', rows), ('weights.csv', weight_rows)):
        with (output/name).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
    aggregates = {mode: {metric: float(np.mean([r[metric] for r in rows if r['mode'] == mode]))
                        for metric in ('mean_abs_action_difference', 'max_abs_action_difference', 'rms_action_difference')}
                  for mode in modes[1:]}
    cameras = {camera: {metric: float(np.mean([r[metric] for r in weight_rows if r['camera'] == camera]))
                       for metric in ('mean', 'spatial_std', 'below_0_1', 'above_1_9')}
               for camera in config['cameras']}
    write_json(output/'mechanism.json', {'status': 'passed', 'episodes': 180,
        'checkpoint_sha256': audit['checkpoint_sha256'], 'audit_sha256': sha256(root/'E20_audit.json'),
        'interventions': aggregates, 'records': rows, 'per_camera_weights': cameras,
        'weight_camera_observations': len(weight_rows), 'visualizations': visualizations,
        'shuffle_seed': 42, 'color_scale': [0, 2],
        'interpretation_scope': 'Post-hoc offline action changes only; not B and not closed-loop success or causal importance'})


if __name__ == '__main__': main()
