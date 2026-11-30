"""Frozen PushT backgrounds and E RGB noise suite, with first-query visual VAE diagnostics."""
import argparse
import os
import time
import traceback
import numpy as np
import torch
from .common import EXP, ROOT, IMAGE, CONDITIONS, configure, read_json, write_json, sha256, lock
from .model import build_model, processors, Predictor
from .f_model import OUT, GROUP, STEPS, f_config, training_data, make_f
from .rollout import run_episode
from ...robotwin.scripts.corruptions import RGBCorruptor

EV = EXP / 'evaluation' / GROUP
SPEC_PATH = ROOT / 'experiments/robotwin/configs/corruptions.json'
SPEC = read_json(SPEC_PATH)
NOISE = {}
for alias, family in [('gaussian','gaussian'),('shot','shot'),('blur','gaussian_blur'),('dirt','lens_dirt')]:
    for level in [1,2]:
        NOISE[f'{alias}_L{level}'] = dict(family=family, cameras=['top'], parameters=SPEC['families'][family][level-1])


class RecordedPredictor(Predictor):
    def setup(self, seed, condition, output):
        self.seed, self.condition, self.output = seed, condition, output
        self.corruptor = RGBCorruptor(NOISE[condition], 300000+seed, SPEC) if condition in NOISE else None
        self.weights, self.predictions, self.states = [], [], []
        self.visual = []
        self.frames, self.raw_frames, self.frame_ids = [], [], []

    def __call__(self, rgb, state):
        index = self.forward_count
        image = self.corruptor.apply(rgb, 'top', index) if self.corruptor else rgb
        p = self.model.encoder_img_feat_input_proj
        if hasattr(p, 'begin'):
            p.begin(capture=index == 0)
        raw_variance = []
        hook = self.model.backbone.register_forward_hook(
            lambda m, i, o: raw_variance.append(o['feature_map'].detach().var((0,2,3), unbiased=False).mean().item())) if index == 0 else None
        try:
            action = super().__call__(image, state)
        finally:
            if hook is not None:
                hook.remove()
        if hasattr(p, 'records') and index == 0:
            self.visual = p.records.copy()
            self.visual[0]['dino_feature_variance'] = raw_variance[0]
        p = self.model.encoder_img_feat_input_proj
        if hasattr(p, 'last_weights'):
            self.weights.append(p.last_weights[0,0].cpu().numpy().copy())
        self.predictions.append(action.copy())
        self.states.append(state.copy())
        if index == 0 or (self.seed in [200000,200001,200002] and index in [10,30,60]):
            self.frames.append(image.copy())
            self.raw_frames.append(rgb.copy())
            self.frame_ids.append(index)
        return action

    def save(self):
        if self.visual:
            write_json(self.output.with_suffix('.visual.json'), self.visual)
        self.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.output.with_suffix('.tmp.npz')
        np.savez_compressed(temporary, weights=np.asarray(self.weights), actions=np.asarray(self.predictions),
                            states=np.asarray(self.states), rgb=np.asarray(self.frames), raw_rgb=np.asarray(self.raw_frames),
                            frame_ids=np.asarray(self.frame_ids), camera=np.asarray('top'))
        os.replace(temporary, self.output)


def load(group):
    cfg = f_config()
    dataset = training_data(cfg)
    pre, post = processors(cfg, dataset)
    folder = OUT if group == GROUP else EXP / 'runs/B_lowrank/seed_42'
    selection = read_json(folder / 'selection.json')
    expected_epoch = 100
    assert selection['epoch'] == expected_epoch and selection['selection'] == 'last'
    ckpt = folder / selection['checkpoint']
    assert sha256(ckpt) == selection['sha256']
    state = torch.load(ckpt, map_location='cpu', weights_only=False)
    assert state['epoch'] == expected_epoch+1 and state['step'] == expected_epoch*362
    if group == GROUP:
        from .f_train import manifest
        assert state['group'] == GROUP and state['manifest_hash'] == manifest()
    model = make_f(cfg, initialize=False) if group == GROUP else build_model(cfg, 'B_lowrank', initialize=False)
    model.load_state_dict(state['model'], strict=True)
    model.eval()
    if group == GROUP:
        model.encoder_img_feat_input_proj.capture = True
    return RecordedPredictor(model, pre, post), selection['sha256']


def evaluate(group=GROUP, limit=None):
    configure()
    predictor, digest = load(group)
    root = EV if group == GROUP else EV / 'B_reference_noise'
    scenes = read_json(EXP / 'configs/initial_states.json')['seeds']
    tasks = [(seed,c) for seed in range(200000,200100) for c in CONDITIONS] if group == GROUP else []
    tasks += [(seed,c) for seed in range(200000,200020) for c in NOISE]
    paths = [EXP / 'scripts' / n for n in ['f_evaluate.py','f_model.py','f_visual_vae.py','f_audit.py','f_report.py','e_report.py','report.py','audit.py','e_model.py','rollout.py','model.py','common.py','architecture.py']]
    paths += list((EXP / 'envs').glob('*.py'))
    paths += [SPEC_PATH, ROOT / 'experiments/robotwin/scripts/corruptions.py', EXP / 'configs/initial_states.json',
              EXP / 'configs/evaluation.json', EXP / 'configs/F_vae_latent128.json']
    signature = dict(group=group, checkpoint_sha256=digest, expected_episodes=len(tasks),
                     files={str(p.relative_to(ROOT)):sha256(p) for p in paths}, noise_conditions=NOISE,
                     noise_input='PushT native RGB resized224 -> corruption -> normalization; no additional JPEG roundtrip',
                     videos='Native environment frames; actual noisy policy inputs are in query NPZ files',
                     tasks=tasks)
    signature['tasks'] = [list(t) for t in tasks]
    sig_path = root / 'evaluation_config.json'
    if sig_path.exists():
        assert read_json(sig_path) == signature, 'Evaluation inputs changed'
    else:
        write_json(sig_path, signature)
    completed = 0
    for seed, condition in tasks:
        record = root / f'episodes/{condition}/{seed}.json'
        queries = root / f'queries/{condition}/{seed}.npz'
        if record.exists():
            old = read_json(record)['summary']
            assert old['checkpoint_hash'] == digest and queries.exists()
            assert old['query_sha256'] == sha256(queries)
            assert old['evaluation_config_sha256'] == sha256(sig_path)
            if group == GROUP:
                assert queries.with_suffix('.visual.json').exists()
                assert old['visual_sha256'] == sha256(queries.with_suffix('.visual.json'))
            completed += 1
            continue
        predictor.setup(seed, condition, queries)
        env_condition = 'original' if condition in NOISE else condition
        try:
            summary = run_episode(predictor, seed, env_condition, expected=scenes[str(seed)]['state'],
                                  checkpoint_hash=digest, record_path=record.with_suffix('.partial.json'),
                                  video_path=root / f'videos/{condition}/{seed}.mp4')
            predictor.save()
            data = read_json(record.with_suffix('.partial.json'))
            summary.update(condition=condition, environment_condition=env_condition, query_path=str(queries),
                           query_sha256=sha256(queries), corruption_seed=300000+seed,
                           evaluation_config_sha256=sha256(sig_path))
            if group == GROUP:
                summary['visual_sha256'] = sha256(queries.with_suffix('.visual.json'))
            data['summary'] = summary
            for row in data['steps']:
                row['condition'] = condition
            write_json(record, data)
            record.with_suffix('.partial.json').unlink()
        except Exception:
            write_json(root / f'interruptions/{time.time_ns()}_{condition}_{seed}.json', dict(traceback=traceback.format_exc(), seed=seed, condition=condition))
            raise
        completed += 1
        progress = dict(group=group, completed=completed, total=len(tasks), seed=seed, condition=condition,
                        max_coverage=summary['max_coverage'], success=summary['success_reach'], timestamp=time.time())
        write_json(root / 'status.json', progress)
        print(progress, flush=True)
        if limit and completed >= limit:
            return
    write_json(root / 'completed.json', dict(episodes=completed, checkpoint_sha256=digest, timestamp=time.time()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--group', choices=[GROUP,'B_lowrank'], default=GROUP)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    with lock(EV / f'{args.group}.lock'):
        evaluate(args.group, args.limit)
