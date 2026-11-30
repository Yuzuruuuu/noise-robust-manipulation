"""Shared I provenance and training initialization for admission and formal runs."""
import os
import hashlib
import random
from pathlib import Path

import numpy as np
import torch

from .io_utils import sha256
from .i_protocol import ROOT, digest


def model_hashes(module):
    return {key: hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            for key, value in module.state_dict().items()}


def setup(config):
    if config.get('execution', {}).get('deterministic_algorithms'):
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = config['execution']['cublas_workspace_config']
        torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    seed = config['training']['seed']
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def fingerprint(config, cache, dataset):
    scripts = Path(__file__).parent
    names = ('i_model.py', 'i_protocol.py', 'i_act_forward.py', 'i_bbox.py', 'i_dataset.py',
             'i_runtime.py', 'i_train.py', 'audit_i_preflight.py', 'dataset.py',
             'h_augmentation.py', 'protocol.py', 'corruptions.py', 'io_utils.py')
    dependency = ROOT / config.get('lerobot_source', 'third_party/lerobot/src')
    reference = config.get('common_initialization_reference')
    return {'common_initialization_reference_sha256': sha256(ROOT / reference['path']) if reference else None,
            'config_sha256': digest(config), 'cache_sha256': sha256(Path(cache) / 'manifest.json'),
            'label_manifest_sha256': sha256(dataset.labels_directory / 'manifest.json'),
            'augmentation_manifest_sha256': sha256(dataset.directory / 'manifest.json'),
            'sources': {name: sha256(scripts / name) for name in names},
            'backbone': {name: sha256(ROOT / config['backbone'] / name)
                         for name in ('config.json', 'model.safetensors')},
            'lerobot_sources': {str(p.relative_to(dependency)): sha256(p)
                               for p in sorted((dependency / 'lerobot').rglob('*.py'))}}


def verified_dataset(config, cache):
    from .i_dataset import BBoxDemonstrations
    from .h_augmentation import verify_source
    verify_source(cache)
    result = BBoxDemonstrations(cache, ROOT / config['augmentation']['directory'],
                               ROOT / config['labels']['directory'], config['model']['chunk_size'],
                               config['labels']['manifest_sha256'])
    if len(result.manifest['episodes']) != 200 or len(result.records) != len(result.base) // 2:
        raise ValueError('Expected all 200 demonstrations and floor(0.5N) augmentation')
    if result.manifest['cameras'] != config['cameras'] or result.manifest['image_size'] != 224:
        raise ValueError('Camera/image mismatch')
    return result
