"""Verify the full baseline and B have identical non-projection initialization."""
import argparse
import copy
import hashlib

import torch

from .io_utils import write_json
from .model import RMSFullProjection, RMSLowRankProjection, build_policy
from .protocol import read_config


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    config = read_config('experiment.json')
    if config['method'] != 'A_full':
        raise ValueError('Expected A_full configuration')
    torch.manual_seed(config['training']['seed'])
    full = build_policy(config, 'cpu')
    full_rng = torch.get_rng_state().clone()
    projection = full.model.encoder_img_feat_input_proj
    assert isinstance(projection, RMSFullProjection)
    assert not any(isinstance(m, RMSLowRankProjection) for m in full.modules())
    weights = projection.full.weight.detach()[:, :, 0, 0]
    rank = int(torch.linalg.matrix_rank(weights))
    assert rank == 384
    prefix = 'model.encoder_img_feat_input_proj.'
    full_hashes = {k: tensor_hash(v) for k, v in full.state_dict().items() if not k.startswith(prefix)}
    result = {'method': config['method'], 'rank': rank, 'projection': 'RMS -> Conv2d(384,512,1)',
              'projection_parameters': sum(p.numel() for p in projection.parameters()),
              'total_parameters': sum(p.numel() for p in full.parameters()),
              'trainable_parameters': sum(p.numel() for p in full.parameters() if p.requires_grad),
              'initial_projection_sha256': tensor_hash(weights)}
    del full, projection, weights
    b_config = copy.deepcopy(config)
    b_config['method'], b_config['model']['rank'] = 'B_lowrank', 128
    torch.manual_seed(config['training']['seed'])
    lowrank = build_policy(b_config, 'cpu')
    b_hashes = {k: tensor_hash(v) for k, v in lowrank.state_dict().items() if not k.startswith(prefix)}
    assert full_hashes == b_hashes, 'A/B shared weights differ at initialization'
    assert torch.equal(full_rng, torch.get_rng_state()), 'Projection altered training RNG'
    result.update(status='passed', shared_tensor_count=len(full_hashes),
                  shared_initial_weights_identical=True, rng_after_initialization_identical=True,
                  b_total_parameters=sum(p.numel() for p in lowrank.parameters()),
                  shared_tensor_sha256=full_hashes)
    write_json(args.output, result)
    print({k: v for k, v in result.items() if k != 'shared_tensor_sha256'}, flush=True)


if __name__ == '__main__':
    main()
