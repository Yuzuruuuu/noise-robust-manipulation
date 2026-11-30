"""Real-renderer check: identical frozen physics and changed native background RGB."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .backend import assert_same_snapshot, close_task, initialize_backend, make_task, seed_scene, snapshot, task_arguments
from .io_utils import write_json
from .native_background import install_scene_background, finalize_scene_background, native_conditions
from .protocol import read_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--plan', required=True, type=Path)
    p.add_argument('--scenes', required=True, type=Path)
    p.add_argument('--seed', type=int, default=200000)
    p.add_argument('--render-pci', required=True)
    args = p.parse_args()
    output = args.output.resolve()
    plan = json.loads(args.plan.read_text())
    scenes = json.loads(args.scenes.read_text())
    frozen = next(s['initial_state'] for s in scenes['scenes'] if s['seed'] == args.seed)
    config = read_config('experiment.json')
    config['render_pci'] = args.render_pci
    initialize_backend(config)
    task = make_task(config)
    images, audits, target_reference = {}, [], None
    for condition in native_conditions(plan):
        directory = output / condition['id']
        directory.mkdir(parents=True, exist_ok=True)
        try:
            seed_scene(args.seed)
            restore = install_scene_background(task, condition, args.seed + plan['appearance_seed_offset'], plan, directory)
            try:
                task.setup_demo(seed=args.seed, now_ep_num=0, **task_arguments(config, directory, evaluation=True))
            finally:
                restore()
            before = snapshot(task)
            assert_same_snapshot(before, frozen)
            targets = finalize_scene_background(task, directory, target_reference)
            if condition['id'] == 'original':
                target_reference = targets
            audit = json.loads((directory / 'background_audit.json').read_text())
            after = snapshot(task)
            assert_same_snapshot(after, before)
            write_json(directory / 'initial_state.json', after)
            obs = task.get_obs()['observation']
            views = {name: obs[name]['rgb'].copy() for name in config['cameras']}
            images[condition['id']] = views
            for name, rgb in views.items():
                cv2.imwrite(str(directory / f'{name}.png'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            grid = np.concatenate([views[name] for name in config['cameras']], axis=1)
            cv2.imwrite(str(directory / 'all_cameras.png'), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
            audits.append(audit)
        finally:
            close_task(task)
    differences = {}
    for name in ['color_native', 'texture_native']:
        differences[name] = {}
        for camera in config['cameras']:
            delta = np.abs(images[name][camera].astype(float) - images['original'][camera])
            if delta.mean() < .1:
                raise RuntimeError(f'Background has no visible effect: {name}/{camera}')
            differences[name][camera] = {'rgb_mae': float(delta.mean()), 'changed_fraction': float((delta.max(2)>0).mean())}
    texture_delta = float(np.abs(images['texture_native']['head_camera'].astype(float) - images['color_native']['head_camera']).mean())
    if texture_delta < .01:
        raise RuntimeError('Native texture is indistinguishable from native color')
    write_json(output / 'verification.json', {'status':'passed', 'seed':args.seed,
               'all_initial_physics_match_frozen':True, 'rendered_differences':differences,
               'texture_vs_color_rgb_mae':texture_delta, 'audits':audits})
    print(json.dumps(differences), flush=True)


if __name__ == '__main__':
    main()
