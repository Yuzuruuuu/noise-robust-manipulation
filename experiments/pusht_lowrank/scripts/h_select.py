"""Freeze source-row/condition/seed selection independently of the unresolved renderer."""
import numpy as np
from pathlib import Path
from .common import EXP,ROOT,read_json,write_json,sha256
from .h_prepare import allocation


def selection():
    mapping_path=ROOT/'data/pusht_lerobot/train/meta/source_mapping.json'
    mapping=read_json(mapping_path)['episodes']
    counts=allocation([r['length'] for r in mapping]);rng=np.random.default_rng(42)
    chosen=[];offset=0;quotas=[]
    for entry,count in zip(mapping,counts):
        frames=sorted(rng.choice(entry['length'],int(count),replace=False).tolist())
        chosen.extend(offset+i for i in frames)
        quotas.append(dict(episode_index=entry['episode_index'],source_episode_index=entry['source_episode_index'],
                           length=entry['length'],extra_count=int(count),selected_frame_indices=frames))
        offset+=entry['length']
    assert offset==23136 and len(chosen)==len(set(chosen))==11568
    chosen=sorted(chosen)
    kinds=rng.permutation(np.repeat(['color_native','texture_native'],5784))
    rows=[dict(source_index=i,condition='original') for i in range(23136)]
    rows += [dict(source_index=index,condition=str(kind),appearance_seed=1000000+j,image=f'images/{j:05d}.png')
             for j,(index,kind) in enumerate(zip(chosen,kinds))]
    test_spec=read_json(EXP/'configs/evaluation.json')
    test_seeds={s+test_spec['appearance_seed_offset'] for s in range(test_spec['initial_seed_start'],test_spec['initial_seed_start']+test_spec['count'])}
    assert not test_seeds & {r['appearance_seed'] for r in rows if 'appearance_seed' in r}
    for condition in ('color_native','texture_native'):assert sum(r['condition']==condition for r in rows)==5784
    result=dict(seed=42,original=23136,color_native=5784,texture_native=5784,total=34704,
                render_status='not generated; renderer approval/compatibility pending',
                source_mapping_sha256=sha256(mapping_path),pose_manifest_sha256=sha256(EXP/'data/H_pose/manifest.json'),
                selection_script_sha256=sha256(Path(__file__)),quotas=quotas,rows=rows)
    path=EXP/'data/H_augmentation/selection.json'
    if path.exists():assert read_json(path)==result,'Frozen selection changed'
    else:write_json(path,result)
    print(dict(rows=len(rows),extra=len(chosen),sha256=sha256(path),rendered=False))

if __name__=='__main__':selection()
