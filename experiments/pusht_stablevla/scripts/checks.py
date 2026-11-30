"""Real batch-64 gradients, exact interrupted training, physics and MP4 checks."""
import argparse
import gc
import tempfile
import time
from pathlib import Path
from unittest.mock import patch
import av
import numpy as np
import torch
from .common import (ROOT, EXP, IMAGE, CONDITIONS, configure, read_json, write_json,
                     sha256, learning_rate)
from .model import config, dataset, loader, processors, build_model, training_loss, Predictor
from .prepare import verify_manifest


def environment_checks():
    from ..envs.adapter import PushTAdapter
    # Both copies are independently instantiated and use identical protocol files.
    from experiments.pusht_lowrank.envs.adapter import PushTAdapter as Reference
    initial = read_json(EXP / 'configs/initial_states.json')['seeds']
    checked = 0
    for seed in range(200000, 200100):
        envs = [PushTAdapter(c, 300000 + seed) for c in CONDITIONS]
        reference = Reference('original', 300000 + seed)
        try:
            ref_rgb, _ = reference.reset(seed, initial[str(seed)]['state'])
            for env in envs:
                env.reset(seed, initial[str(seed)]['state'])
                assert abs(env.coverage() - initial[str(seed)]['coverage']) < 1e-10
            np.testing.assert_array_equal(ref_rgb, envs[0].observation()[0])
            for action in np.random.default_rng(seed).uniform(0, 512, (4, 2)):
                ref, *_ = reference.step(action)
                outputs = [env.step(action) for env in envs]
                np.testing.assert_array_equal(ref[0], outputs[0][0][0])
                for env in envs[1:]:
                    np.testing.assert_array_equal(envs[0].state(), env.state())
                    assert abs(env.coverage() - envs[0].coverage()) < 1e-12
                checked += 1
        finally:
            reference.close()
            for env in envs:
                env.close()
    return {'initial_states': 100, 'identical_post_step_original_frames': checked,
            'cross_background_physics_equal': True}


def real_model_checks(device):
    configure()
    cfg = config(device)
    cfg.num_workers = 0
    train = dataset(cfg)
    pre, post = processors(cfg)
    # Test the persisted normalization against the original training-stat route.
    fresh_pre, fresh_post = processors(cfg, train)
    raw = next(iter(loader(train, cfg, list(range(64)))))
    batch = pre(raw)
    fresh = fresh_pre(raw)
    for key in [IMAGE, 'observation.state', 'action']:
        torch.testing.assert_close(batch[key], fresh[key], rtol=0, atol=0)
    torch.testing.assert_close(post(batch['action']), fresh_post(batch['action']), rtol=0, atol=0)
    model = build_model(cfg)
    shared = torch.load(ROOT / read_json(EXP / 'configs/method.json')['common_initialization'],
                        map_location='cpu', weights_only=True)
    for name, tensor in model.state_dict().items():
        if not name.startswith('encoder_img_feat_input_proj.'):
            assert torch.equal(tensor.cpu(), shared[name]), name
    del shared
    model.train()
    calls = []
    handle = model.backbone.register_forward_hook(lambda *args: calls.append(1))
    if device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
    begin = time.monotonic()
    loss, metrics = training_loss(model, batch)
    loss.backward()
    if device.startswith('cuda'):
        torch.cuda.synchronize()
    elapsed = time.monotonic() - begin
    handle.remove()
    assert len(calls) == 1
    gradients = {}
    for name, module in [('backbone', model.backbone), ('ib_adapter', model.encoder_img_feat_input_proj),
                         ('act_encoder', model.encoder), ('act_decoder', model.decoder)]:
        norm = sum(float(p.grad.square().sum()) for p in module.parameters() if p.grad is not None) ** .5
        assert np.isfinite(norm) and norm > 0, name
        gradients[name] = norm
    peak = torch.cuda.max_memory_allocated() if device.startswith('cuda') else None
    model.zero_grad(set_to_none=True)
    predictor = Predictor(model, pre, post)
    one = {IMAGE: raw[IMAGE][:1], 'observation.state': raw['observation.state'][:1]}
    a = predictor.batch(one)
    b = predictor.batch({**one, 'action': torch.full((1, 4, 2), 999.),
                         'action_is_pad': torch.ones(1, 4, dtype=torch.bool)})
    assert a.shape == (1, 4, 2) and torch.isfinite(a).all()
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    # One genuine simulation rollout with untrained weights is plumbing evidence only.
    from .rollout import run_episode
    with tempfile.TemporaryDirectory(dir=EXP / 'logs') as tmp:
        summary = run_episode(predictor, 200000, 'texture_native',
                              expected=read_json(EXP / 'configs/initial_states.json')['seeds']['200000']['state'],
                              video_path=Path(tmp) / 'smoke.mp4', record_path=Path(tmp) / 'episode.json')
        with av.open(summary['video_path']) as video:
            frames = sum(1 for _ in video.decode(video=0))
        assert frames == summary['executed_steps'] + 1
    return {'batch_size': 64, 'losses': metrics, 'gradient_norms': gradients,
            'backbone_calls': len(calls), 'forward_backward_seconds': elapsed,
            'peak_cuda_bytes': peak, 'shared_initialization_exact': True,
            'saved_processors_exact': True, 'deterministic_label_free_inference': True,
            'untrained_rollout_steps': summary['executed_steps'], 'verified_video_frames': frames}


def resume_checks(device):
    # Exercise the actual training entry point, including permutation/worker/RNG state.
    from . import train as training
    with tempfile.TemporaryDirectory(dir=EXP / 'logs') as tmp:
        resumed, uninterrupted = Path(tmp) / 'resumed', Path(tmp) / 'uninterrupted'
        with patch.object(training, 'run_dir', return_value=resumed):
            training.train(stop_step=1, device=device)
            training.train(resume=True, stop_step=2, device=device)
        with patch.object(training, 'run_dir', return_value=uninterrupted):
            training.train(stop_step=2, device=device)
        a = torch.load(resumed / 'checkpoints/latest.pt', map_location='cpu', weights_only=False)
        b = torch.load(uninterrupted / 'checkpoints/latest.pt', map_location='cpu', weights_only=False)
        assert a['step'] == b['step'] == 2 and a['next_batch'] == b['next_batch'] == 2
        assert a['totals'] == b['totals']
        assert torch.equal(a['permutation'], b['permutation'])
        assert a['epoch_source_frames'] == b['epoch_source_frames'] == 128
        for key in a['model']:
            torch.testing.assert_close(a['model'][key], b['model'][key], rtol=0, atol=0)
        for key, value in a['optimizer']['state'].items():
            for name, tensor in value.items():
                torch.testing.assert_close(tensor, b['optimizer']['state'][key][name], rtol=0, atol=0)
        assert a['optimizer']['param_groups'][0]['lr'] == learning_rate(1)
    return {'real_batch_size': 64, 'optimizer_steps_compared': 2, 'restored_next_batch': 2,
            'max_parameter_difference': 0., 'optimizer_state_exact': True,
            'training_metrics_exact': True, 'schedule_continued': True}


def main(device):
    verify_manifest()
    configure()
    result = {'environment': environment_checks()}
    write_json(EXP / 'logs/checks.json', result)
    print({'environment': result['environment']}, flush=True)
    result['model'] = real_model_checks(device)
    write_json(EXP / 'logs/checks.json', result)
    print({'model': result['model']}, flush=True)
    gc.collect()
    if device.startswith('cuda'):
        torch.cuda.empty_cache()
    result['resume'] = resume_checks(device)
    result['passed'] = True
    result['manifest_sha256'] = sha256(EXP / 'manifest.json')
    write_json(EXP / 'logs/checks.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cuda')
    main(p.parse_args().device)
