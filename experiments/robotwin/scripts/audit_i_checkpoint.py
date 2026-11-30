"""I final checkpoint, training-budget and label-independent inference acceptance."""
import argparse
import copy
import json
from pathlib import Path

import torch

from .i_model import build_policy
from .i_protocol import digest, training_budget
from .io_utils import sha256, write_json


def audit(checkpoint, run, admission_path, observation_path):
    before = checkpoint.stat()
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    c = payload['config']
    assert c['method'] == 'I_lowrank_augmentation_bbox' and not payload['smoke']
    descriptor = json.loads((run / 'run.json').read_text())
    admission = json.loads(admission_path.read_text())
    assert admission['status'] == 'passed' and all(admission['checks'].values())
    assert descriptor['config'] == c and descriptor['fingerprint'] == payload['fingerprint'] == admission['fingerprint']
    assert payload['fingerprint']['config_sha256'] == digest(c)
    budget = descriptor['budget']; expected = training_budget(c, budget['frames'])
    assert budget == expected and payload['completed_epochs'] == 50 and payload['step'] == budget['total_updates']
    assert c['training']['batch_size_per_gpu'] == 64 and not c['training']['validation_enabled']
    assert descriptor['validation_enabled'] is False and descriptor['smoke'] is False
    initialization = json.loads((run / 'initialization.json').read_text())
    preflight_initialization = json.loads((admission_path.parent / 'initialization.json').read_text())
    assert initialization['parameter_hashes'] == preflight_initialization['I']
    assert initialization['H_reference']['all_common_parameters_match_H']
    for name, pin in payload['fingerprint']['sources'].items():
        assert sha256(Path(__file__).with_name(name)) == pin, name
    status = json.loads((run / 'status.json').read_text())
    assert status['status'] == 'complete' and status['step'] == payload['step']
    assert len(payload['rng']['cuda']) == 1
    assert torch.equal(payload['next_epoch_sampler_rng'], torch.Generator().manual_seed(92).get_state())
    assert payload['augmentation_exposures'] == 50 * (budget['frames'] // 3)

    def finite(value):
        if isinstance(value, torch.Tensor):
            assert torch.isfinite(value).all()
        elif isinstance(value, dict):
            for item in value.values(): finite(item)
        elif isinstance(value, (list, tuple)):
            for item in value: finite(item)
    finite(payload['model']); finite(payload['optimizer'])
    epochs = [json.loads(line) for line in (run / 'epochs.jsonl').read_text().splitlines()]
    # A crash between epoch logging and atomic checkpoint replacement can leave a
    # prior attempt. The last complete instance is authoritative after replay.
    by_epoch = {row['epoch']: row for row in epochs}
    assert sorted(by_epoch) == list(range(1, 51))
    for epoch, row in by_epoch.items():
        assert row['step'] == epoch * budget['updates_per_epoch'] and row['samples'] == budget['frames']
        assert row['augmented_samples'] == budget['frames'] // 3 and row['bbox_valid_views'] > 0
        assert torch.isfinite(torch.tensor(row['loss']))
    for epoch in range(10, 51, 10):
        assert (checkpoint.parent / f'epoch_{epoch:03d}.pt').is_file()
    # Prove construction/loading/inference work with no usable label path.
    no_gt = copy.deepcopy(c)
    no_gt['labels'] = {'directory': '/nonexistent_i_labels_removed', 'manifest_sha256': None}
    torch.set_num_threads(4)
    policy = build_policy(no_gt, 'cpu')
    policy.load_state_dict(payload['model'], strict=True)
    assert all(p.requires_grad for p in policy.parameters())
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-4)
    optimizer.load_state_dict(payload['optimizer'])
    group = payload['optimizer']['param_groups'][0]
    assert len(payload['optimizer']['param_groups']) == 1 and group['lr'] == 1e-5
    assert len(group['params']) == len(list(policy.parameters()))
    states = payload['optimizer']['state']
    assert all(int(s['step']) == payload['step'] for s in states.values())
    missing = [n for (n, _), index in zip(policy.named_parameters(), group['params']) if index not in states]
    assert missing == ['model.backbone.model.embeddings.mask_token'], missing
    observation = torch.load(observation_path, weights_only=True, map_location='cpu')
    assert set(observation) == {'observation.state', *[f'observation.images.{name}' for name in c['cameras']]}
    policy.eval()
    from lerobot.utils.constants import OBS_IMAGES
    with torch.inference_mode():
        actions = policy.predict_action_chunk(observation)
        inp = dict(observation); inp[OBS_IMAGES] = [inp[k] for k in policy.config.image_features]
        enabled, latent, embedding = policy.model(inp, return_embedding=True)
        box = policy.bbox_head(embedding)
        assert latent == (None, None) and torch.isfinite(box).all()
        torch.testing.assert_close(actions, enabled, rtol=0, atol=0)
        assert actions.shape == (1, 8, 14) and torch.isfinite(actions).all()
    after = checkpoint.stat()
    assert (before.st_size, before.st_mtime_ns, before.st_ino) == (after.st_size, after.st_mtime_ns, after.st_ino)
    return {'status': 'passed', 'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint),
            'epochs': 50, 'steps': payload['step'], 'fingerprint': payload['fingerprint'],
            'complete_budget_and_exposures': True, 'strict_model_optimizer_load': True,
            'model_optimizer_all_finite': True, 'all_rng_and_sampler_present': True,
            'gt_free_inference_nonexistent_label_path': True, 'head_enabled_disabled_actions_equal': True,
            'unused_parameters': missing, 'admission_sha256': sha256(admission_path),
            'observation_sha256': sha256(observation_path), 'audit_code_sha256': sha256(Path(__file__))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--admission', type=Path, required=True)
    p.add_argument('--observation', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    write_json(a.output, audit(a.checkpoint, a.run, a.admission, a.observation))


if __name__ == '__main__':
    main()
