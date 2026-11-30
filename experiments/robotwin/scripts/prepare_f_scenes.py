"""Bind D's exact 20 frozen physical records to F; never generate scenes."""
import argparse
import copy
import json
from pathlib import Path

from .evaluate_parallel import select_conditions
from .io_utils import sha256, write_json
from .protocol import digest, read_config, validate_config


def rebind(frozen, signature, target, source_sha256):
    validate_config(target)
    source = signature['config']
    if target['method'] != 'F_vae_latent128' or source['method'] != 'D_lowrank_consistency':
        raise ValueError('Expected frozen D protocol and F target')
    if frozen['config_sha256'] != digest(source):
        raise ValueError('D scene/config signature mismatch')
    a, b = copy.deepcopy(source), copy.deepcopy(target)
    for c in (a, b):
        for key in ('version', 'method', 'render_pci', 'cache_manifest_sha256'): c.pop(key, None)
        c['model'].pop('patch_weight', None)
        c['model'].pop('visual_latent_dim', None)
        c['model'].pop('visual_vae', None)
        c['model'].pop('consistency')
        c['training'].pop('consistency', None)
    if a != b: raise ValueError('E changes settings beyond the planned method')
    if [s['seed'] for s in frozen['scenes']] != list(range(200000, 200020)):
        raise ValueError('Require all 20 ordered frozen scene records')
    result = copy.deepcopy(frozen)
    result['config_sha256'] = digest(target)
    result['reuse_provenance'] = {'source_sha256': source_sha256,
                                'source_config_sha256': digest(source),
                                'selected_scenes_sha256': digest(frozen['scenes']),
                                'policy': 'exact D 20 physical scene records, only F config rebound'}
    assert result['scenes'] == frozen['scenes']
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--d-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    source = args.d_root/'initial_states.json'
    signature = json.loads((args.d_root/'evaluation_20/evaluation_config.json').read_text())
    if sha256(source) != signature['scene_sha256']:
        raise ValueError('D frozen scene file differs from its executed evaluation signature')
    result = rebind(json.loads(source.read_text()), signature, read_config('experiment.json'), sha256(source))
    selected = select_conditions(read_config('evaluation_v2.json'), read_config('corruptions.json'))
    if selected != signature['conditions'] or len(selected)*len(result['scenes']) != 180:
        raise ValueError('E must use the exact D 9-condition/180-episode protocol')
    if args.output.exists() and json.loads(args.output.read_text()) != result:
        raise ValueError('Existing F scenes differ')
    write_json(args.output, result)


if __name__ == '__main__':
    main()
