"""Freeze initialization, processors, data and code before any training."""
import os
import subprocess
import torch
from .common import (ROOT, EXP, METHOD, configure, seed_all, write_json, read_json,
                     sha256, lock, preserve_rng)
from .architecture import FeatureACT
from .model import config, dataset, processors
from .ib_adapter import IBAdapter2d


def verify_manifest():
    manifest = read_json(EXP / 'manifest.json')
    for name, digest in manifest['locked_files'].items():
        path = ROOT / name
        if not path.is_file() or sha256(path) != digest:
            raise RuntimeError(f'Frozen input changed or missing: {name}')
    return sha256(EXP / 'manifest.json')


def prepare():
    # Idempotent but never silently refreeze an already-started experiment.
    if (EXP / 'manifest.json').exists():
        print({'manifest_sha256': verify_manifest(), 'already_prepared': True})
        return
    if any((EXP / 'runs').rglob('*.pt')):
        raise RuntimeError('Training checkpoints exist without a manifest')
    configure()
    cfg = config('cpu')
    method = read_json(EXP / 'configs/method.json')
    source = ROOT / method['common_initialization']
    if not source.is_file():
        raise FileNotFoundError(f'Restore the untrained pusht_lowrank initialization: {source}')
    if sha256(source) != method['common_initialization_sha256']:
        raise RuntimeError('Reference initialization hash mismatch; refusing trained/unknown weights')
    train = dataset(cfg)
    pre, post = processors(cfg, train)
    pre.save_pretrained(EXP / 'configs/processors')
    post.save_pretrained(EXP / 'configs/processors')
    cfg.policy.save_pretrained(EXP / 'configs/resolved_model')

    model = FeatureACT(cfg.policy)
    shared = torch.load(source, map_location='cpu', weights_only=True)
    model.load_state_dict(shared, strict=True)
    with preserve_rng():
        seed_all(method['seed'])
        a = method['adapter']
        model.encoder_img_feat_input_proj = IBAdapter2d(
            a['vision_dim'], a['output_dim'], a['clean_dropout'])
    for name, tensor in model.state_dict().items():
        if not name.startswith('encoder_img_feat_input_proj.'):
            if not torch.equal(tensor, shared[name]):
                raise RuntimeError(f'Shared initialization changed: {name}')
    initial = EXP / 'configs/initial_model.pt'
    tmp = initial.with_suffix('.tmp')
    torch.save(model.state_dict(), tmp)
    os.replace(tmp, initial)
    summary = {
        'method': METHOD, 'seed': method['seed'], 'sha256': sha256(initial),
        'common_initialization_sha256': sha256(source),
        'shared_backbone_and_act_exact': True,
        'adapter_initialization': 'random seed 42; official default initialization, no pretrained IB weights',
        'model_parameters': sum(p.numel() for p in model.parameters()),
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'adapter_parameters': sum(p.numel() for p in model.encoder_img_feat_input_proj.parameters()),
        'gate_is_buffer': True, 'validation_enabled': False,
    }
    write_json(EXP / 'configs/initialization.json', summary)
    files = [source, ROOT / 'configs/trajectory_split.json', ROOT / 'configs/dinov3_assets.json']
    for folder in [ROOT / 'cache/dinov3-vits16-pretrain-lvd1689m', ROOT / 'data/pusht_lerobot/train',
                   EXP / 'configs', EXP / 'scripts', EXP / 'envs', EXP / 'vendor',
                   ROOT / 'third_party/lerobot/src/lerobot/policies/dinoact',
                   ROOT / 'third_party/lerobot/src/lerobot/policies/act']:
        files += [p for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    write_json(EXP / 'manifest.json', {
        'schema': 1, 'method': METHOD, 'train_frames': len(train), 'validation_enabled': False,
        'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'locked_files': {str(p.relative_to(ROOT)): sha256(p) for p in sorted(set(files))},
    })
    print(summary, flush=True)


if __name__ == '__main__':
    with lock(EXP / 'logs/prepare.lock'):
        prepare()
