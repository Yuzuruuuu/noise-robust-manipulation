"""Bind I to all first 20 frozen B scenes, without observing their outcomes."""
import argparse
import copy
import json
from pathlib import Path
from .evaluate_parallel import select_conditions
from .io_utils import sha256,write_json
from .i_protocol import digest,read_config,validate_config


def rebind(root, target):
    root=Path(root); read=lambda p:json.loads(p.read_text())
    validate_config(target)
    assert target['evaluation']['scene_count']==20
    signature=read(root/'evaluation_v2/evaluation_config.json')
    source=signature['config']; frozen=read(root/'initial_states.json')
    assert source['method']=='B_lowrank' and target['method']=='I_lowrank_augmentation_bbox'
    assert signature['scene_sha256']==sha256(root/'initial_states.json')
    assert frozen['config_sha256']==digest(source)
    for k in ('task','robotwin_commit','cameras'): assert source[k]==target[k],k
    assert source['model']=={k:v for k,v in target['model'].items() if k!='bbox'}
    assert dict(source['training'],image_augmentation=True)==target['training']
    a,b=copy.deepcopy(source['evaluation']),copy.deepcopy(target['evaluation'])
    a.pop('scene_count'); b.pop('scene_count'); assert a==b
    selected=select_conditions(read_config('evaluation_v2.json'),read_config('corruptions.json'))
    assert selected==signature['conditions']
    scenes=copy.deepcopy(frozen['scenes'][:20])
    assert len(frozen['scenes'])==100
    assert [s['seed'] for s in scenes]==list(range(200000,200020))
    result=copy.deepcopy(frozen); result.update(scenes=scenes,config_sha256=digest(target))
    result['reuse_provenance']={'source_sha256':sha256(root/'initial_states.json'),
        'source_signature_sha256':sha256(root/'evaluation_v2/evaluation_config.json'),
        'selected_scenes_sha256':digest(scenes),
        'policy':'first 20 frozen B scenes, no outcome filtering, exact physical records'}
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--b-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); result=rebind(a.b_root,read_config('experiment.json'))
    if a.output.exists(): assert json.loads(a.output.read_text())==result
    write_json(a.output,result)
