"""Verify server I initialization exactly matches the recorded untrained H weights."""
import argparse
import json
import torch

from .i_model import build_policy
from .i_protocol import read_config
from .i_runtime import setup, model_hashes
from .io_utils import write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    config = read_config('experiment.json')
    assert config['method'] == 'I_lowrank_augmentation_bbox'
    setup(config)
    policy = build_policy(config, 'cpu')
    reference = torch.load(config['common_initialization_reference']['path'], weights_only=True, map_location='cpu')
    common = {k: v for k, v in model_hashes(policy).items() if not k.startswith('bbox_head.')}
    assert common == reference['parameter_hashes']
    result = {'status': 'passed', 'common_tensor_count': len(common),
              'common_parameter_hashes': common, **policy.initialization_reference_audit}
    write_json(a.output, result)
    print(json.dumps({k: v for k, v in result.items() if k != 'common_parameter_hashes'}), flush=True)


if __name__ == '__main__':
    main()
