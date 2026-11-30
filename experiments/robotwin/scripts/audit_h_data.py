"""Full H data admission: exact mapping, labels, replay, source immutability."""
import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np
from .h_augmentation import MixedDemonstrations, mapping, verify_source
from .corruptions import RGBCorruptor
from .io_utils import sha256, write_json
from .protocol import read_config


def audit(source, augmented, output):
    cv2.setNumThreads(1)
    start=time.monotonic()
    manifest=verify_source(source)
    data=MixedDemonstrations(source, augmented)
    levels, records=mapping(manifest,read_config('corruptions.json'))
    assert records==data.records
    assert levels==data.augmentation['conditions']
    assert data.augmentation['specification']==read_config('corruptions.json')
    assert len(data)==54132 and len(records)==18044
    by_id={c['id']:c for c in levels}
    corruptors={}
    clean_corruptor=RGBCorruptor({'family':'clean'},0,data.augmentation['specification'])
    for i in range(len(data.base)):
        actual=data[i]; expected=data.base[i]
        for k in ('rgb','state','action','action_is_pad'):
            np.testing.assert_array_equal(actual[k],expected[k])
        if i%200==0:
            for rgb in actual['rgb']:
                np.testing.assert_array_equal(clean_corruptor.apply(rgb,'head_camera',i),rgb)
    dirt_preview={}
    for i,rec in enumerate(records):
        actual=data[len(data.base)+i]; expected=data.base[rec['source_index']]
        for k in ('index','state','action','action_is_pad'):
            np.testing.assert_array_equal(actual[k],expected[k])
        key=(rec['episode'],rec['condition'])
        if key not in corruptors:
            corruptors[key]=RGBCorruptor(by_id[rec['condition']],rec['seed'],data.augmentation['specification'])
        for cam,camera in enumerate(manifest['cameras']):
            regenerated=corruptors[key].apply(expected['rgb'][cam],camera,rec['frame'])
            np.testing.assert_array_equal(actual['rgb'][cam],regenerated)
        if by_id[rec['condition']]['family']=='lens_dirt' and rec['episode']==0:
            dirt_preview.setdefault(rec['condition'],[]).append((expected['rgb'],actual['rgb'],rec['frame']))
        if (i+1)%512==0: print(f'Audited {i+1}/{len(records)}',flush=True)
    for condition, frames in dirt_preview.items():
        rows=[]
        for clean,dirty,frame in frames[:3]:
            rows.append(np.concatenate([np.concatenate([clean[c],dirty[c]],axis=1) for c in range(3)],axis=1))
        cv2.imwrite(str(Path(augmented)/(condition+'_temporal.png')),cv2.cvtColor(np.concatenate(rows,axis=0),cv2.COLOR_RGB2BGR))
    verify_source(source)
    write_json(output,{'status':'passed','source_frames':len(data.base),'augmented_frames':len(records),
                       'all_labels_and_padding_identical':True,'all_augmented_pixels_replayed':True,
                       'all_clean_pixels_identical':True,'source_hashes_unchanged':True,
                       'mapping_balanced_unique':True,'elapsed_seconds':time.monotonic()-start,
                       'manifest_sha256':sha256(Path(augmented)/'manifest.json')})

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--augmented',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); audit(a.source,a.augmented,a.output)
