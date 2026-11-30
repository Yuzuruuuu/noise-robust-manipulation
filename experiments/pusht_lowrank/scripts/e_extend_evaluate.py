"""Re-evaluate the final E100 checkpoint under the unchanged E50 protocol."""
import argparse
import time
import traceback
import torch
from .common import EXP, ROOT, CONDITIONS, configure, read_json, write_json, sha256, lock
from .model import processors
from .e_model import GROUP, e_config, training_data, make_e
from .e_extend_train import OUT, STEPS, manifest
from .e_evaluate import RecordedPredictor, NOISE, SPEC_PATH
from .rollout import run_episode

EV = EXP / 'evaluation' / GROUP / 'epoch100'


def load():
    frozen = manifest()
    assert read_json(OUT / 'training_exit.json')['returncode'] == 0
    cfg = e_config()
    cfg.steps = STEPS
    dataset = training_data(cfg)
    pre, post = processors(cfg, dataset)
    selection = read_json(OUT / 'selection.json')
    assert selection['epoch'] == 100 and selection['selection'] == 'last' and selection['step'] == STEPS
    ckpt = OUT / selection['checkpoint']
    assert sha256(ckpt) == selection['sha256']
    state = torch.load(ckpt, map_location='cpu', weights_only=False)
    assert state['epoch'] == 101 and state['step'] == STEPS and state['manifest_hash'] == frozen
    model = make_e(cfg, initialize=False)
    model.load_state_dict(state['model'], strict=True)
    model.eval()
    model.encoder_img_feat_input_proj.capture = True
    return RecordedPredictor(model, pre, post), selection['sha256']


def evaluate(limit=None):
    group = GROUP
    configure()
    predictor, digest = load()
    root = EV
    scenes = read_json(EXP / 'configs/initial_states.json')['seeds']
    tasks = [(seed,c) for seed in range(200000,200100) for c in CONDITIONS]
    tasks += [(seed,c) for seed in range(200000,200020) for c in NOISE]
    paths = [EXP / 'scripts' / n for n in ['e_extend_evaluate.py','e_evaluate.py','e_model.py','rollout.py','model.py','common.py','architecture.py']]
    paths += list((EXP / 'envs').glob('*.py'))
    paths += [SPEC_PATH, ROOT / 'experiments/robotwin/scripts/corruptions.py', EXP / 'configs/initial_states.json',
              EXP / 'configs/evaluation.json', EXP / 'configs/E_lowrank_patch_weight.json', EXP / 'configs/E_epoch100_continuation.json']
    signature = dict(group=group, checkpoint_sha256=digest, expected_episodes=len(tasks),
                     files={str(p.relative_to(ROOT)):sha256(p) for p in paths}, noise_conditions=NOISE,
                     noise_input='PushT native RGB resized224 -> corruption -> normalization; no additional JPEG roundtrip',
                     videos='Native environment frames; actual noisy policy inputs are in query NPZ files',
                     tasks=tasks)
    signature['tasks'] = [list(t) for t in tasks]
    previous_protocol = read_json(EV.parent / 'evaluation_config.json')
    for key in ['tasks', 'noise_conditions', 'noise_input', 'expected_episodes']:
        assert signature[key] == previous_protocol[key], f'E50 protocol changed: {key}'
    for path, old_digest in previous_protocol['files'].items():
        assert sha256(ROOT / path) == old_digest, f'E50 evaluation dependency changed: {path}'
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
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    with lock(EV / 'evaluation.lock'):
        evaluate(args.limit)
