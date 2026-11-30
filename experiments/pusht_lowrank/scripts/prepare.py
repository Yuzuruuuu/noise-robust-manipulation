"""Freeze the protocol, common initialization, statistics and actual input hashes."""
import argparse
import subprocess
import torch
from .common import ROOT, EXP, GROUPS, configure, write_json, sha256, lock, read_json
from .model import config, datasets, processors, build_model
from .architecture import FeatureACT

def prepare():
    configure()
    cfg = config('cpu')
    train, val = datasets(cfg)
    pre, post = processors(cfg, train)
    pre.save_pretrained(EXP / 'configs/processors')
    post.save_pretrained(EXP / 'configs/processors')
    cfg.policy.save_pretrained(EXP / 'configs/resolved_model')
    init = EXP / 'configs/common_initialization.pt'
    if not init.exists():
        configure()
        common = FeatureACT(cfg.policy)
        torch.save(common.state_dict(), init)
        del common
    summary = {}
    full = torch.load(init, map_location='cpu', weights_only=True)['encoder_img_feat_input_proj.weight'][:,:,0,0]
    for group in GROUPS:
        model = build_model(cfg, group)
        projection = model.encoder_img_feat_input_proj
        effective = (projection[1].weight[:,:,0,0] @ projection[0].weight[:,:,0,0]) if GROUPS[group][0] else projection.weight[:,:,0,0]
        summary[group] = {'model_parameters': sum(p.numel() for p in model.parameters()),
                          'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
                          'projection_parameters': sum(p.numel() for p in projection.parameters()),
                          'projection_initial_relative_frobenius_error': float((effective-full).norm()/full.norm())}
        del model
    write_json(EXP / 'configs/initialization.json', {'seed':42, 'sha256':sha256(init), 'groups':summary,
               'common_rms_epsilon':1e-6, 'initialization':'shared random ACT; truncated SVD only of random projection'})
    files = [ROOT / 'configs/trajectory_split.json', ROOT / 'configs/dinov3_assets.json',
             ROOT / 'docs/protocol_pusht.md']
    for directory in [ROOT / 'cache/dinov3-vits16-pretrain-lvd1689m', ROOT / 'data/pusht_lerobot',
                      EXP / 'configs', EXP / 'scripts', EXP / 'envs']:
        files += [p for p in directory.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    files += [ROOT / 'third_party/lerobot/src/lerobot/policies/dinoact/modeling_dinoact.py',
              ROOT / 'third_party/lerobot/src/lerobot/policies/dinoact/configuration_dinoact.py',
              ROOT / 'third_party/lerobot/src/lerobot/policies/act/configuration_act.py']
    locked = {str(p.relative_to(ROOT)): sha256(p) for p in sorted(set(files))}
    write_json(EXP / 'manifest.json', {'schema':1, 'locked_files':locked,
               'git_head': subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT,text=True).strip(),
               'train_frames':len(train),'validation_frames':len(val),
               'protocol':'docs/protocol_pusht.md; native 512 canvas rendering, common RMS; no historical result comparisons'})
    print(summary, flush=True)

def verify_manifest():
    for path, digest in read_json(EXP / 'manifest.json')['locked_files'].items():
        if sha256(ROOT / path) != digest:
            raise RuntimeError(f'Frozen input changed: {path}')
    return sha256(EXP / 'manifest.json')

if __name__ == '__main__':
    with lock(EXP / 'logs/prepare.lock'):
        prepare()
