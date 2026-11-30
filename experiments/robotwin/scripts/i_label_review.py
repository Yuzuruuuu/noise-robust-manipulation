"""Prepare readable four-episode contact sheets from completed synchronous replays."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from .i_visualize_labels import sheet
from .io_utils import sha256, write_json


def prepare(replays,output):
    output.mkdir(parents=True,exist_ok=True)
    completed=[]
    for index in range(200):
        replay=replays/f'episode_{index:04d}'
        if not (replay/'replay_audit.json').exists():continue
        audit=json.loads((replay/'replay_audit.json').read_text())
        if not audit['old_rgb_labels_approved']:continue
        single=output/'episodes'/f'episode_{index:04d}.png'
        if not single.exists():sheet(replay,single)
        completed.append(index)
    packs=[]
    # Stable groups never shift as asynchronous workers finish.
    for group in range(50):
        indices=list(range(group*4,group*4+4))
        if not set(indices)<=set(completed):continue
        target=output/f'contact_{group:02d}.png'
        if not target.exists():
            cells=[]
            for index in indices:
                rgb=cv2.imread(str(output/'episodes'/f'episode_{index:04d}.png'))
                assert rgb.shape==(768,1344,3)
                # Keep all nine full-resolution 224px overlays, with camera/frame labels.
                compact=np.concatenate([rgb[:,c*448+224:(c+1)*448] for c in range(3)],axis=1)
                canvas=np.full((802,672,3),255,np.uint8);canvas[34:]=compact
                cv2.putText(canvas,f'Episode {index:03d} | HEAD / LEFT / RIGHT',(10,24),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,0),1)
                cells.append(canvas)
            cv2.imwrite(str(target),np.concatenate([np.concatenate(cells[:2],axis=1),np.concatenate(cells[2:],axis=1)],axis=0))
        packs.append({'file':target.name,'episodes':indices,'sha256':sha256(target)})
    write_json(output/'index.json',{'status':'prepared_not_visually_accepted','completed_episodes':completed,'packs':packs,
        'source_audits':{str(i):sha256(replays/f'episode_{i:04d}/replay_audit.json') for i in completed}})
    print(json.dumps({'episodes':len(completed),'packs':len(packs)}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--replays',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();prepare(a.replays,a.output)
