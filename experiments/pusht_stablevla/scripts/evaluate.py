"""Evaluate epoch-100 last on the exact 300 paired native-background rollouts."""
import argparse
import time
import traceback
import av
import torch
from .common import (EXP, METHOD, CONDITIONS, STEPS, configure, read_json, write_json,
                     run_dir, sha256, lock)
from .model import config, processors, build_model, Predictor
from .prepare import verify_manifest
from .rollout import run_episode


def load_last(device='cuda'):
    manifest_hash = verify_manifest()
    selection = read_json(run_dir() / 'selection.json')
    if (selection['epoch'], selection['step'], selection['selection']) != (100, STEPS, 'last'):
        raise RuntimeError('Only epoch-100 last is eligible for formal evaluation')
    path = run_dir() / selection['checkpoint']
    digest = sha256(path)
    if digest != selection['sha256']:
        raise RuntimeError('Checkpoint checksum mismatch')
    cfg = config(device)
    pre, post = processors(cfg)
    model = build_model(cfg, initialize=False)
    state = torch.load(path, map_location='cpu', weights_only=False)
    if (state['epoch'], state['step'], state['method'], state['manifest_hash']) != (101, STEPS, METHOD, manifest_hash):
        raise RuntimeError('Checkpoint provenance mismatch')
    model.load_state_dict(state['model'], strict=True)
    return Predictor(model.eval(), pre, post), digest


def evaluate(device='cuda'):
    configure()
    predictor, digest = load_last(device)
    out = EXP / 'evaluation'
    initial = read_json(EXP / 'configs/initial_states.json')['seeds']
    frozen = {'checkpoint_sha256': digest, 'method': METHOD,
              'protocol_sha256': sha256(EXP / 'configs/evaluation.json'),
              'environment_sha256': sha256(EXP / 'envs/pusht.py'),
              'adapter_sha256': sha256(EXP / 'envs/adapter.py'),
              'rollout_sha256': sha256(EXP / 'scripts/rollout.py'),
              'initial_states_sha256': sha256(EXP / 'configs/initial_states.json')}
    if (out / 'lock.json').exists():
        if read_json(out / 'lock.json') != frozen:
            raise RuntimeError('Evaluation inputs changed')
    else:
        write_json(out / 'lock.json', frozen)
    summaries = []
    for seed in range(200000, 200100):
        for condition in CONDITIONS:
            record = out / f'episodes/{condition}/{seed}.json'
            if record.exists():
                summary = read_json(record)['summary']
                assert summary['initial_seed'] == seed and summary['condition'] == condition
                assert summary['checkpoint_hash'] == digest
                assert sha256(summary['video_path']) == summary['video_sha256']
            else:
                try:
                    summary = run_episode(predictor, seed, condition, expected=initial[str(seed)]['state'],
                         checkpoint_hash=digest, video_path=out / f'videos/{condition}/{seed}.mp4', record_path=record)
                except BaseException:
                    write_json(out / f'interruptions/{time.time_ns()}_{condition}_{seed}.json',
                               {'seed': seed, 'condition': condition, 'traceback': traceback.format_exc()})
                    raise
            with av.open(summary['video_path']) as video:
                assert sum(1 for _ in video.decode(video=0)) == summary['executed_steps'] + 1
            summaries.append(summary)
            write_json(out / 'status.json', {'completed': len(summaries), 'total': 300, 'time': time.time()})
            print({'completed': len(summaries), 'seed': seed, 'condition': condition,
                   'success': summary['success_reach']}, flush=True)
    write_json(out / 'episodes.json', summaries)
    write_json(out / 'acceptance.json', {'complete': True, 'rollouts': 300, 'videos_verified': 300,
                                       'episodes_sha256': sha256(out / 'episodes.json'), **frozen})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    with lock(EXP / 'evaluation/evaluate.lock'):
        evaluate(args.device)
