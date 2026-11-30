"""Reuse a fixed prefix of B physical initial states for A, without outcome filtering."""
import argparse
import copy
import json
from pathlib import Path

from .io_utils import sha256, write_json
from .protocol import digest, read_config


def rebind(frozen, source_config, target_config, source_hash):
    if frozen['config_sha256'] != digest(source_config):
        raise ValueError('Source frozen scenes do not belong to source configuration')
    if source_config['method'] != 'B_lowrank' or target_config['method'] != 'A_full':
        raise ValueError('Only B-to-A ablation reuse is supported')
    if source_config['model']['rank'] != 128 or target_config['model']['rank'] is not None:
        raise ValueError('Unexpected ablation rank')
    a, b = copy.deepcopy(source_config), copy.deepcopy(target_config)
    for c in (a, b):
        for name in ['method', 'version', 'render_pci']:
            c.pop(name, None)
        c['model'].pop('rank')
        c['evaluation'].pop('scene_count')
    if a != b:
        raise ValueError('Non-ablation settings changed; cannot reuse frozen scenes')
    start = target_config['evaluation']['scene_seed_start']
    count = target_config['evaluation']['scene_count']
    source_count = source_config['evaluation']['scene_count']
    if not 0 < count <= source_count:
        raise ValueError('Target scene count must be a nonempty prefix of source scenes')
    source_seeds = list(range(start, start + source_count))
    if [s['seed'] for s in frozen['scenes']] != source_seeds:
        raise ValueError('Incomplete or reordered frozen scene list')
    result = copy.deepcopy(frozen)
    result['scenes'] = result['scenes'][:count]
    result['config_sha256'] = digest(target_config)
    result['reuse_provenance'] = {'source_sha256':source_hash, 'source_config_sha256':digest(source_config),
                                'unchanged_scenes_sha256':digest(result['scenes']),
                                'source_scene_count':source_count, 'selected_scene_count':count,
                                'allowed_changes':['method','version','model.rank','render_pci','evaluation.scene_count'],
                                'policy':f'first {count} fixed states reused without success filtering; each rollout checks physical snapshot'}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scenes', type=Path, required=True)
    p.add_argument('--source-config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    result = rebind(json.loads(args.scenes.read_text()), json.loads(args.source_config.read_text()),
                    read_config('experiment.json'), sha256(args.scenes))
    if args.output.exists() and json.loads(args.output.read_text()) != result:
        raise ValueError('Destination frozen scenes differ')
    write_json(args.output, result)
    print(json.dumps(result['reuse_provenance']), flush=True)


if __name__ == '__main__':
    main()
