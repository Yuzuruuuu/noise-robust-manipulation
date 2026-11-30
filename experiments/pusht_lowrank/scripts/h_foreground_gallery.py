"""Engineering previews by source trajectory endpoints and angle strata; not training rows."""
import json
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from .common import EXP, ROOT, read_json, write_json
from .h_background import composite
from ..envs.adapter import background


def gallery():
    torch.set_num_threads(4)
    out=EXP/'data/H_augmentation/stratified_previews';out.mkdir(exist_ok=True)
    mapping=read_json(ROOT/'data/pusht_lerobot/train/meta/source_mapping.json')['episodes']
    labels=pq.read_table(EXP/'data/H_pose/labels.parquet').to_pydict()
    rows=[];offset=0
    for entry in mapping:
        source=entry['source_episode_index'];n=entry['length']
        images=torch.load(ROOT/'data/pusht_dataset/obses'/f'episode_{source:03d}.pth',weights_only=True).numpy()
        angles=np.asarray(labels['theta'][offset:offset+n]);order=np.argsort(np.arctan2(np.sin(angles),np.cos(angles)),kind='stable')
        frames=sorted({0,n//2,n-1,*[int(order[round(q*(n-1))]) for q in (0,.25,.5,.75,1)]})
        for frame in frames:
            original=images[frame];seed=2000000+offset+frame
            color,mask=composite(original,background('color_native',seed))
            texture,_=composite(original,background('texture_native',seed))
            assert np.array_equal(original[~mask],color[~mask]) and np.array_equal(original[~mask],texture[~mask])
            path=out/f'{source:03d}_{frame:03d}.png'
            Image.fromarray(np.concatenate([original,color,texture],axis=1)).save(path)
            rows.append(dict(source_episode=source,frame=frame,theta=float(angles[frame]),seed=seed,path=path.name))
        offset+=n
    write_json(out/'index.json',dict(engineering_previews_only=True,not_training_data=True,
               layout=['source','color background','texture background'],trajectories=len(mapping),frames=len(rows),
               selection='first/middle/last frame and wrapped-angle five quantiles in every source trajectory',rows=rows))
    print(dict(trajectories=len(mapping),previews=len(rows)))


if __name__=='__main__':gallery()
