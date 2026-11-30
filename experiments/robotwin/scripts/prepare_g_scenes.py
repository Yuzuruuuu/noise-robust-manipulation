"""Bind the exact first 20 audited A noise scenes to G, without regeneration."""
import argparse
import copy
import json
from pathlib import Path
from .evaluate_parallel import select_conditions
from .io_utils import sha256, write_json
from .protocol import digest, read_config, validate_config


def rebind(frozen, signature, target, source_sha256):
    validate_config(target)
    source=signature['config']
    assert source['method']=='A_full' and target['method']=='G_full_dinov3_large'
    assert frozen['config_sha256']==digest(source)
    for key in ('task','robotwin_commit','cameras','training'):
        assert source[key]==target[key],key
    source_ev=dict(source['evaluation']); target_ev=dict(target['evaluation'])
    source_ev.pop('scene_count'); target_ev.pop('scene_count')
    assert source_ev==target_ev
    assert target['evaluation']['scene_count']==20
    scenes=copy.deepcopy(frozen['scenes'][:20])
    assert [s['seed'] for s in scenes]==list(range(200000,200020))
    result=copy.deepcopy(frozen)
    result.update(config_sha256=digest(target), scenes=scenes)
    result['reuse_provenance']={'source_sha256':source_sha256,'source_config_sha256':digest(source),
                              'selected_scenes_sha256':digest(scenes),
                              'policy':'exact first 20 A frozen physical records; no success filtering'}
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--a-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); read=lambda path:json.loads(path.read_text())
    source=a.a_root/'initial_states.json'
    signature=read(a.a_root/'evaluation_v2/evaluation_config.json')
    assert signature['scene_sha256']==sha256(source)
    selected=select_conditions(read_config('evaluation_v2.json'),read_config('corruptions.json'))
    assert signature['conditions']==selected and len(selected)==9
    result=rebind(read(source),signature,read_config('experiment.json'),sha256(source))
    if a.output.exists(): assert read(a.output)==result
    write_json(a.output,result)

if __name__=='__main__':main()
