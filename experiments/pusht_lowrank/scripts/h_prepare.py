"""Freeze H labels and augmentation; require pixel-exact clean rendering on every frame."""
import io
import pickle
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image
from .common import EXP, ROOT, IMAGE, read_json, write_json, sha256
from ..envs.adapter import PushTAdapter, background

POSE = EXP / 'data/H_pose'
AUG = EXP / 'data/H_augmentation'


def allocation(lengths):
    quotas = np.asarray(lengths, dtype=np.float64) * 11568 / sum(lengths)
    counts = np.floor(quotas).astype(int)
    order = np.argsort(-(quotas-counts), kind='stable')
    counts[order[:11568-int(counts.sum())]] += 1
    return counts


def prepare(audit_only=False):
    torch.set_num_threads(4)
    POSE.mkdir(parents=True, exist_ok=True)
    (AUG/'images').mkdir(parents=True, exist_ok=True)
    (AUG/'comparisons').mkdir(exist_ok=True)
    raw = ROOT/'data/pusht_dataset'
    mapping_path = ROOT/'data/pusht_lerobot/train/meta/source_mapping.json'
    mapping = read_json(mapping_path)['episodes']
    states = torch.load(raw/'states.pth', weights_only=True).numpy()
    actions = torch.load(raw/'abs_actions.pth', weights_only=True).numpy()
    with (raw/'seq_lengths.pkl').open('rb') as f:
        lengths = list(map(int,pickle.load(f)))
    files = sorted((ROOT/'data/pusht_lerobot/train/data').rglob('*.parquet'))
    table = pa.concat_tables([pq.read_table(p) for p in files]).to_pydict()
    assert len(table['index']) == 23136 and len(mapping) == 185
    counts = allocation([m['length'] for m in mapping])
    rng = np.random.default_rng(42)
    chosen = []
    offset = 0
    for m, count in zip(mapping, counts):
        chosen.extend((offset + rng.choice(m['length'],count,replace=False)).tolist())
        offset += m['length']
    assert offset == 23136 and len(set(chosen)) == 11568
    chosen = sorted(chosen)
    kinds = rng.permutation(np.repeat(['color_native','texture_native'],5784))
    extra = {index:dict(source_index=index,condition=str(kind),appearance_seed=1000000+j,
                        image=f'images/{j:05d}.png') for j,(index,kind) in enumerate(zip(chosen,kinds))}
    spec = read_json(EXP/'configs/evaluation.json')
    test_seeds = {s+spec['appearance_seed_offset'] for s in range(200000,200100)}
    assert not test_seeds & {r['appearance_seed'] for r in extra.values()}
    env = PushTAdapter(); env.reset(42)
    discrepancies=[]
    labels=[]; rows=[]; inputs=[mapping_path,raw/'states.pth',raw/'abs_actions.pth',raw/'seq_lengths.pkl',*files]
    index=0
    for m in mapping:
        source=m['source_episode_index']; length=m['length']; assert length==lengths[source]
        image_path=raw/'obses'/f'episode_{source:03d}.pth'; inputs.append(image_path)
        images=torch.load(image_path,weights_only=True).numpy()
        for frame in range(length):
            st=states[source,frame]; assert np.isfinite(st).all()
            assert table['index'][index]==index and table['frame_index'][index]==frame
            assert table['episode_index'][index]==m['episode_index']
            np.testing.assert_array_equal(table['observation.state'][index],st[:2])
            np.testing.assert_array_equal(table['action'][index],actions[source,frame])
            stored=table[IMAGE][index]
            original=np.asarray(Image.open(io.BytesIO(stored['bytes'])))
            np.testing.assert_array_equal(original,images[frame])
            # Never call _set_state: it advances physics. Angle first, geometric position second.
            env.env.block.angle=float(st[4]); env.env.block.position=tuple(map(float,st[2:4]))
            env.env.agent.position=tuple(map(float,st[:2]))
            env.env.space.reindex_shapes_for_body(env.env.agent)
            env.env.space.reindex_shapes_for_body(env.env.block)
            np.testing.assert_allclose(env.state(),st,atol=1e-10,rtol=0)
            env.env.native_background=None
            clean=env.observation()[0]
            if not np.array_equal(clean,original):
                Image.fromarray(np.concatenate([original,clean],axis=1)).save(AUG/'comparisons/mismatch.png')
                difference=np.abs(clean.astype(int)-original.astype(int))
                discrepancies.append(dict(index=index,source=source,frame=frame,pixels=int(np.any(difference,axis=2).sum()),max=int(difference.max()),mae=float(difference.mean())))
                if not audit_only:
                    raise ValueError(f'Render mismatch at {index}, source={source}, frame={frame}')
            labels.append(dict(index=index,episode_index=m['episode_index'],source_episode_index=source,
                               frame_index=frame,x=float(st[2]),y=float(st[3]),theta=float(st[4])))
            rows.append(dict(source_index=index,condition='original'))
            if index in extra and not audit_only:
                row=extra[index]; env.env.native_background=background(row['condition'],row['appearance_seed'])
                augmented=env.observation()[0]
                path=AUG/row['image']; Image.fromarray(augmented).save(path)
                row['sha256']=sha256(path)
            if frame in (0,length-1) or (frame==length//2):
                Image.fromarray(np.concatenate([original,clean,np.rint(.5*original+.5*clean).astype('uint8')],axis=1)).save(AUG/'comparisons'/f'{source:03d}_{frame:03d}.png')
            index+=1
        print(f'geometry and source audit: {index}/23136',flush=True)
    env.close()
    pq.write_table(pa.Table.from_pylist(labels),POSE/'labels.parquet')
    inputs += [__import__('pathlib').Path(__file__),EXP/'envs/adapter.py',EXP/'envs/pusht.py',EXP/'configs/evaluation.json']
    hashes={str(p.relative_to(ROOT)):sha256(p) for p in inputs}
    write_json(POSE/'manifest.json',dict(count=len(labels),labels_sha256=sha256(POSE/'labels.parquet'),
               source_alignment_verified=True,render_exact_frames=index-len(discrepancies),inputs=hashes))
    if audit_only:
        write_json(AUG/'render_audit.json',dict(frames=index,exact_frames=index-len(discrepancies),discrepancies=discrepancies))
        return
    write_json(AUG/'manifest.json',dict(seed=42,original=23136,color_native=5784,texture_native=5784,
               total=34704,clean_pixel_exact_frames=index,pose_manifest_sha256=sha256(POSE/'manifest.json'),
               rows=rows+list(extra.values())))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument('--audit-only',action='store_true')
    prepare(parser.parse_args().audit_only)
