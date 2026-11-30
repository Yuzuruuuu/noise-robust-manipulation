"""Exhaustively verify source action windows, padding and current-pose labels for every wrapper row."""
import argparse
import numpy as np
import torch
from .common import EXP,ROOT,read_json,write_json,sha256,configure
from .h_model import h_config,GROUPS
from .h_dataset import HDataset


def check(group):
    configure();d=HDataset(h_config(group,'cpu'),group)
    states=torch.load(ROOT/'data/pusht_dataset/states.pth',weights_only=True)
    actions=torch.load(ROOT/'data/pusht_dataset/abs_actions.pth',weights_only=True)
    mapping=read_json(ROOT/'data/pusht_lerobot/train/meta/source_mapping.json')['episodes']
    for row in range(len(d)):
        b=d[row];source=d.rows[row]['source_index'];local=int(b['episode_index']);frame=int(b['frame_index'])
        entry=mapping[local];episode=entry['source_episode_index'];length=entry['length']
        expected=torch.tensor([min(frame+i,length-1) for i in range(4)])
        torch.testing.assert_close(b['action'],actions[episode,expected],atol=0,rtol=0)
        torch.testing.assert_close(b['action_is_pad'],torch.arange(frame,frame+4)>=length,atol=0,rtol=0)
        torch.testing.assert_close(b['observation.state'],states[episode,frame,:2],atol=0,rtol=0)
        torch.testing.assert_close(b['target.object_pose'],states[episode,frame,2:5],atol=0,rtol=0)
        if row%2000==0:print(f'{group}: {row}/{len(d)} source windows exact',flush=True)
    report=dict(passed=True,group=group,rows=len(d),all_action_windows_exact=True,all_padding_exact=True,
                all_current_pose_labels_exact=True,dataset_sha256=sha256(EXP/'scripts/h_dataset.py'),
                pose_manifest_sha256=sha256(EXP/'data/H_pose/manifest.json'))
    if len(d)>23136:report['augmentation_manifest_sha256']=sha256(EXP/'data/H_augmentation/manifest.json')
    write_json(EXP/f'data/H_pose/window_audit_{group}.json',report)
    print(report,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--group',choices=GROUPS,required=True)
    check(parser.parse_args().group)
