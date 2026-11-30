"""Index wrapper: each augmented row queries its source episode's action window."""
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset
from lerobot.datasets.factory import make_dataset
from .common import EXP, IMAGE, read_json, sha256
from .h_model import budget


class HDataset(Dataset):
    def __init__(self,cfg,group):
        self.base=make_dataset(cfg)
        self.meta=self.base.meta
        self.pose_dir=EXP/'data/H_pose'; self.aug_dir=EXP/'data/H_augmentation'
        pm=read_json(self.pose_dir/'manifest.json')
        assert sha256(self.pose_dir/'labels.parquet')==pm['labels_sha256']
        self.labels=pq.read_table(self.pose_dir/'labels.parquet').to_pydict()
        if budget(group)['augmented']:
            am=read_json(self.aug_dir/'manifest.json')
            assert sha256(self.pose_dir/'manifest.json')==am['pose_manifest_sha256']
            self.rows=am['rows']
        else:
            self.rows=[dict(source_index=i,condition='original') for i in range(23136)]
        assert len(self.base)==23136 and len(self.rows)==budget(group)['count']
        for row in self.rows:
            if row['condition']!='original':
                assert sha256(self.aug_dir/row['image'])==row['sha256']

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        row=self.rows[index]; source=row['source_index']
        batch=dict(self.base[source])
        assert int(batch['index'])==source
        assert int(batch['episode_index'])==self.labels['episode_index'][source]
        assert int(batch['frame_index'])==self.labels['frame_index'][source]
        if row['condition']!='original':
            with Image.open(self.aug_dir/row['image']) as image:
                batch[IMAGE]=torch.from_numpy(np.array(image)).permute(2,0,1).float()/255
        batch['target.object_pose']=torch.tensor([self.labels[k][source] for k in ('x','y','theta')],dtype=torch.float32)
        batch['h_row_index']=torch.tensor(index)
        return batch


def preprocess(pre,batch):
    # Labels are not passed into any policy processor or normalization statistics.
    pose=batch['target.object_pose']
    out=pre({k:v for k,v in batch.items() if k not in ('target.object_pose','h_row_index')})
    out['target.object_pose']=pose.to(out[IMAGE].device)
    return out
