"""Independent real batch64 I admission; diagnostics never become formal initialization."""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataset import BatchAdapter
from .i_bbox import training_loss, zero_latent_diagnostic
from .i_model import build_policy
from .i_protocol import learning_rate, read_config, training_budget
from .i_runtime import fingerprint, setup, verified_dataset
from .i_train import random_state, restore_random_state, save_checkpoint
from .io_utils import append_json, write_json


def hashes(module):
    return {k: hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            for k, v in module.state_dict().items()}


def assert_tree_equal(a, b):
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a.cpu(), b.cpu(), rtol=0, atol=0)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_tree_equal(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_tree_equal(x, y)
    else:
        assert a == b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    a = parser.parse_args()
    if a.output.exists():
        raise FileExistsError('Preflight output must be a new directory')
    a.output.mkdir(parents=True)
    c = read_config('experiment.json'); setup(c)
    assert c['method'] == 'I_lowrank_augmentation_bbox'
    assert c['training']['batch_size_per_gpu'] == 64
    data = verified_dataset(c, a.cache)
    pin = fingerprint(c, a.cache, data)
    budget = training_budget(c, len(data))
    loader = DataLoader(data, batch_size=64, shuffle=True, num_workers=4,
                        generator=torch.Generator().manual_seed(42))
    iterator = iter(loader)
    batches = [next(iterator) for _ in range(4)]
    del iterator, loader
    assert all(len(batch['state']) == 64 and batch['cup_bbox_valid'].any() for batch in batches)
    adapter = BatchAdapter(c, data.manifest['statistics'], 'cuda')
    first = adapter(batches[0])
    base = copy.deepcopy(c)
    base['method'] = 'B_lowrank'; base['training']['image_augmentation'] = False
    base['model'].pop('bbox')
    setup(base); b = build_policy(base, 'cuda')
    b_hash = hashes(b); init_rng = random_state()
    b.eval()
    with torch.no_grad():
        b_actions = b.predict_action_chunk(first).clone()
    del b; torch.cuda.empty_cache()
    setup(c); policy = build_policy(c, 'cuda')
    i_hash = hashes(policy)
    assert {k: v for k, v in i_hash.items() if not k.startswith('bbox_head.')} == b_hash
    assert torch.equal(init_rng['torch'], random_state()['torch'])
    assert all(torch.equal(x, y) for x, y in zip(init_rng['cuda'], random_state()['cuda']))
    h_reference = getattr(policy, 'initialization_reference_audit', None)
    assert h_reference and h_reference['all_common_parameters_match_H']
    write_json(a.output / 'initialization.json', {'B_same_runtime': b_hash, 'I': i_hash, 'H_reference': h_reference})
    policy.eval()
    clean_observation = {k: v for k, v in first.items() if k.startswith('observation.')}
    torch.save({k: v[:1].cpu() for k, v in clean_observation.items()}, a.output / 'gt_free_observation.pt')
    with torch.no_grad():
        torch.testing.assert_close(policy.predict_action_chunk(clean_observation), b_actions, rtol=0, atol=0)
        from lerobot.utils.constants import OBS_IMAGES
        inp = dict(clean_observation)
        inp[OBS_IMAGES] = [inp[key] for key in policy.config.image_features]
        enabled, _, embedding = policy.model(inp, return_embedding=True)
        policy.bbox_head(embedding)
        disabled, _ = policy.model(inp)
        torch.testing.assert_close(enabled, disabled, rtol=0, atol=0)
    del b_actions, embedding, enabled, disabled
    t = c['training']
    assert all(p.requires_grad for p in policy.parameters())
    opt = torch.optim.AdamW(policy.parameters(), lr=t['lr_start'], weight_decay=t['weight_decay'],
                           betas=tuple(t['betas']), eps=t['eps'])
    assert {id(p) for g in opt.param_groups for p in g['params']} == {id(p) for p in policy.parameters()}

    def update(step, diagnostic):
        policy.train(); opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:
            group['lr'] = learning_rate(c, step, budget['total_updates'])
        prepared = adapter(batches[step])
        target = batches[step]['cup_bbox'].cuda()
        valid = batches[step]['cup_bbox_valid'].cuda()
        start = time.monotonic()
        loss, values = training_loss(policy, prepared, target, valid, diagnostics=diagnostic)
        assert torch.isfinite(loss)
        if diagnostic:
            assert all(values['gradient_bbox_' + name] > 0 for name in ('dino', 'projection', 'act'))
            assert all(values['gradient_action_l1_' + name] > 0 for name in ('dino', 'projection', 'act'))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), t['grad_clip'], error_if_nonfinite=True)
        opt.step(); torch.cuda.synchronize()
        values['update_seconds_including_diagnostics'] = time.monotonic() - start
        return values

    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    for step in range(4):
        values = update(step, True)
        append_json(a.output / 'updates.jsonl', {'step': step + 1, **values})
        if step == 1:
            save_checkpoint(a.output / 'resume_test.pt', {'model': policy.state_dict(),
                'optimizer': opt.state_dict(), 'rng': random_state(), 'smoke': True,
                'next_epoch_sampler_rng': torch.Generator().manual_seed(43).get_state()})
    seconds = time.monotonic() - start
    end_hash = hashes(policy)
    for prefix in ('model.backbone.', 'model.encoder_img_feat_input_proj.', 'model.decoder.', 'model.action_head.', 'bbox_head.'):
        assert any(end_hash[k] != v for k, v in i_hash.items() if k.startswith(prefix)), prefix
    expected_optimizer = copy.deepcopy(opt.state_dict())
    # Save memory while holding the expected optimizer values for exact comparison.
    for state in expected_optimizer['state'].values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor): state[key] = value.cpu()
    saved = torch.load(a.output / 'resume_test.pt', map_location='cpu', weights_only=False)
    policy.load_state_dict(saved['model'], strict=True); opt.load_state_dict(saved['optimizer'])
    restore_random_state(saved['rng'])
    assert torch.equal(saved['next_epoch_sampler_rng'], torch.Generator().manual_seed(43).get_state())
    def epoch_order(generator):
        # Exercise DataLoader's base-seed consumption as well as RandomSampler;
        # the merged indices must be visited exactly once in the resumed epoch.
        loader = DataLoader(torch.arange(len(data)), batch_size=64, shuffle=True,
                            drop_last=False, generator=generator, num_workers=0)
        return torch.cat(list(loader))
    expected_order = epoch_order(torch.Generator().manual_seed(43))
    restored_generator = torch.Generator()
    restored_generator.set_state(saved['next_epoch_sampler_rng'])
    resumed_order = epoch_order(restored_generator)
    assert torch.equal(expected_order, resumed_order)
    assert torch.equal(torch.sort(resumed_order).values, torch.arange(len(data)))
    assert not torch.equal(resumed_order, epoch_order(torch.Generator().manual_seed(42)))
    del saved
    for step in (2, 3): update(step, True)
    assert end_hash == hashes(policy)
    assert_tree_equal(expected_optimizer, opt.state_dict())
    benchmark = [update(step, False)['update_seconds_including_diagnostics'] for step in range(3)]
    zero = zero_latent_diagnostic(policy, first, batches[0]['cup_bbox'].cuda(), batches[0]['cup_bbox_valid'].cuda())
    result = {'status': 'passed', 'steps': 4, 'physical_batch': 64, 'fingerprint': pin,
              'checks': {'common_initialization_equal': True, 'H_initialization_exact_equal': True, 'initialization_rng_equal': True,
                         'gt_free_action_input': True, 'head_enabled_disabled_actions_equal': True,
                         'bbox_and_action_gradients_to_all_shared_modules': True,
                         'all_modules_updated': True, 'finite_losses': True,
                         'optimizer_rng_resume_exact': True, 'epoch_sampler_state': True,
                         'zero_latent_without_action_targets': True},
              'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
              'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
              'four_updates_seconds_including_diagnostics': seconds, 'zero_latent': zero,
              'additional_benchmark_updates': 3, 'resume_replayed_updates': 2,
              'benchmark_update_seconds': benchmark,
              'estimated_pure_training_minutes': sorted(benchmark)[1] * budget['total_updates'] / 60,
              'preflight_weights_for_formal_training': False}
    write_json(a.output / 'admission.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
