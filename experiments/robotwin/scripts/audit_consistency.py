"""Real DINOv3/ACT initialization, auxiliary gradient and zero-noise checks."""
import argparse
import copy
import hashlib

import torch
from torch.utils.data import DataLoader

from .consistency import consistency_loss, feature_actions, sample_noise, training_loss
from .dataset import BatchAdapter, Demonstrations
from .io_utils import write_json
from .model import build_policy
from .protocol import read_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = read_config('experiment.json')
    assert config['method'] == 'D_lowrank_consistency'
    b = copy.deepcopy(config)
    b['method'], b['model']['consistency'] = 'B_lowrank', False
    b['training'].pop('consistency')
    torch.manual_seed(42)
    policy_b = build_policy(b)
    def hashes(policy):
        return {k: hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                for k, v in policy.state_dict().items()}
    b_hashes = hashes(policy_b)
    del policy_b
    torch.manual_seed(42)
    policy = build_policy(config)
    assert hashes(policy) == b_hashes, 'D and B must have identical initialization'
    policy.to('cuda').train()
    data = Demonstrations(args.cache)
    batch = next(iter(DataLoader(data, batch_size=2, shuffle=False)))
    prepared = BatchAdapter(config, data.manifest['statistics'], 'cuda')(batch)
    model = policy.model
    with torch.no_grad():
        policy.eval()
        # DINOv3 uses training-only RoPE rescaling. Compare the two deployment
        # routes on the same eval features, then separately audit training graphs.
        features = [model.backbone(prepared[key])['feature_map'] for key in policy.config.image_features]
        expected = policy.predict_action_chunk(prepared)
        policy.train()
        actual = feature_actions(model, prepared, features)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        changed = {**prepared, 'action': torch.full_like(prepared['action'], 1e6)}
        torch.testing.assert_close(feature_actions(model, changed, features), actual, rtol=0, atol=0)
    features = [model.backbone(prepared[key])['feature_map'] for key in policy.config.image_features]
    zero = consistency_loss(model, prepared, features, [torch.zeros_like(x) for x in features], sigma=0)
    assert zero.item() == 0
    del zero
    noise = sample_noise(features, batch['index'].tolist(), 0, 42)
    loss = consistency_loss(model, prepared, features, noise)
    loss.backward()
    backbone_grad = sum(float(p.grad.abs().sum()) for p in model.backbone.parameters() if p.grad is not None)
    assert backbone_grad > 0 and torch.isfinite(loss)
    assert model.vae_encoder_action_input_proj.weight.grad is None
    del features, loss, noise
    policy.zero_grad(set_to_none=True)
    total, values = training_loss(policy, prepared, config, 2820, 5, batch['index'].tolist(), 564)
    total.backward()
    assert torch.isfinite(total) and values['lambda'] == .1
    assert model.vae_encoder_action_input_proj.weight.grad.abs().sum() > 0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in policy.parameters())
    result = {'status': 'passed', 'identical_B_D_initialization': True, 'zero_noise_loss': 0,
              'auxiliary_matches_deployment': True, 'auxiliary_label_isolation': True,
              'auxiliary_backbone_gradient_l1': backbone_grad, 'auxiliary_vae_gradient_absent': True,
              'supervised_vae_gradient_present': True, 'full_weight_loss': float(total.detach()),
              'full_weight_metrics': values, 'all_gradients_finite': True, 'batch_size': 2,
              'peak_cuda_allocated_gib': torch.cuda.max_memory_allocated()/2**30}
    write_json(args.output, result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
