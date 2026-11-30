"""Take a predetermined prefix of B's frozen scenes for D, never filtering success."""
import argparse
import copy
import json
from pathlib import Path

from .io_utils import sha256, write_json
from .protocol import digest, read_config, validate_config


def subset(frozen, source, target, source_hash):
    validate_config(target)
    if frozen['config_sha256'] != digest(source):
        raise ValueError('Source scene configuration mismatch')
    if source['method'] != 'B_lowrank' or target['method'] != 'D_lowrank_consistency':
        raise ValueError('Expected B source and D target')
    a, b = copy.deepcopy(source), copy.deepcopy(target)
    for config in (a, b):
        for key in ('version', 'method', 'render_pci'): config.pop(key, None)
        config['model'].pop('consistency')
        config['training'].pop('consistency', None)
        config['evaluation'].pop('scene_count')
    if a != b:
        raise ValueError('Non-D/non-count settings differ from B')
    start, count = target['evaluation']['scene_seed_start'], target['evaluation']['scene_count']
    if count != 20 or source['evaluation']['scene_seed_start'] != start:
        raise ValueError('D requires the first 20 paired seeds')
    if [s['seed'] for s in frozen['scenes']] != list(range(start, start + source['evaluation']['scene_count'])):
        raise ValueError('Source scene sequence incomplete or reordered')
    result = copy.deepcopy(frozen)
    result['scenes'] = result['scenes'][:count]
    result['config_sha256'] = digest(target)
    result['reuse_provenance'] = {'source_sha256': source_hash, 'source_config_sha256': digest(source),
                                'source_scene_count': len(frozen['scenes']), 'selected_count': count,
                                'selected_scenes_sha256': digest(result['scenes']),
                                'policy': 'fixed first 20 seeds, before D training, without outcome filtering'}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scenes', type=Path, required=True)
    p.add_argument('--source-config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    result = subset(json.loads(args.scenes.read_text()), json.loads(args.source_config.read_text()),
                    read_config('experiment.json'), sha256(args.scenes))
    if args.output.exists() and json.loads(args.output.read_text()) != result:
        raise ValueError('Existing D frozen scenes differ')
    write_json(args.output, result)
    print(result['reuse_provenance'], flush=True)


if __name__ == '__main__':
    main()
