import copy
import json
import unittest
from collections import Counter
import numpy as np
from experiments.robotwin.scripts.h_augmentation import mapping, seed_for
from experiments.robotwin.scripts.corruptions import RGBCorruptor
from experiments.robotwin.tests.fixtures import training_manifest
from experiments.robotwin.scripts.protocol import EXP, read_config, training_budget, validate_config


class HTest(unittest.TestCase):
    def test_balanced_selection_and_rng_isolation(self):
        manifest = training_manifest()
        spec = read_config('corruptions.json')
        before = np.random.get_state()
        levels, records = mapping(manifest, spec)
        after = np.random.get_state()
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])
        self.assertEqual((levels, records), mapping(manifest, spec))
        self.assertEqual(len(records), 18044)
        self.assertEqual(len({r['source_index'] for r in records}), 18044)
        self.assertEqual(sorted(Counter(r['condition'] for r in records).values()), [2255]*4+[2256]*4)
        counts = Counter(r['episode'] for r in records)
        for e in manifest['episodes']:
            self.assertLessEqual(abs(counts[e['index']]-(e['stop']-e['start'])/2), .5)
        for r in records:
            e=manifest['episodes'][r['episode']]
            self.assertEqual(r['source_index'], e['start']+r['frame'])
            self.assertLess(r['source_index'],e['stop'])
            self.assertNotIn(r['seed'], range(500000,500020))

    def test_noise_replay_clean_identity_and_persistent_dirt(self):
        spec=read_config('corruptions.json')
        manifest=training_manifest()
        levels,_=mapping(manifest,spec)
        x=np.random.default_rng(0).integers(0,256,(224,224,3),dtype=np.uint8)
        original=x.copy()
        for c in levels:
            seed=seed_for(0,c['family'],c['severity'])
            a=RGBCorruptor(c,seed,spec)
            b=RGBCorruptor(c,seed,spec)
            y=a.apply(x,'head_camera',0)
            np.testing.assert_array_equal(y,b.apply(x,'head_camera',0))
            self.assertEqual(y.dtype,np.uint8)
            if c['family']=='lens_dirt':
                np.testing.assert_array_equal(y,a.apply(x,'head_camera',10))
                self.assertFalse(np.array_equal(a.dirt_alpha('head_camera',224,224),a.dirt_alpha('left_camera',224,224)))
            elif c['family'] in ('gaussian','shot'):
                self.assertFalse(np.array_equal(y,a.apply(x,'head_camera',1)))
        clean=RGBCorruptor({'family':'clean'},0,spec)
        np.testing.assert_array_equal(clean.apply(x,'head_camera',0),original)
        np.testing.assert_array_equal(x,original)

    def test_mixed_labels_epoch_coverage_and_corrupt_shard(self):
        import tempfile
        from pathlib import Path
        import torch
        from experiments.robotwin.scripts.h_augmentation import MixedDemonstrations
        from experiments.robotwin.scripts.io_utils import write_json, sha256
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source=root/'source'; aug=root/'aug'; source.mkdir(); aug.mkdir()
            rgb=np.zeros((6,3,4,4,3),dtype=np.uint8)
            for name,array in {'rgb':rgb,'state':np.arange(84).reshape(6,14),
                               'action':np.arange(84).reshape(6,14)+100,
                               'episode_end':np.array([3,3,3,6,6,6])}.items():
                np.save(source/(name+'.npy'),array)
            manifest={'split':'train_only','episodes':[{'index':0,'start':0,'stop':3},{'index':1,'start':3,'stop':6}]}
            write_json(source/'manifest.json',manifest)
            spec=read_config('corruptions.json'); levels,records=mapping(manifest,spec)
            np.save(aug/'rgb.npy',np.ones((3,3,4,4,3),dtype=np.uint8))
            write_json(aug/'manifest.json',{'source_manifest_sha256':sha256(source/'manifest.json'),
                'records':records,'conditions':levels,'specification':spec,
                'shards':[{'path':'rgb.npy','start':0,'stop':3,'shape':[3,3,4,4,3],'sha256':sha256(aug/'rgb.npy')}]})
            data=MixedDemonstrations(source,aug)
            for i,r in enumerate(records):
                sample=data[6+i]; expected=data.base[r['source_index']]
                for key in ('state','action','action_is_pad'): np.testing.assert_array_equal(sample[key],expected[key])
            batches=list(torch.utils.data.DataLoader(data,batch_size=4,shuffle=True,generator=torch.Generator().manual_seed(42)))
            self.assertEqual(sum(len(b['index']) for b in batches),9)
            self.assertEqual(sum(int(b['augmented'].sum()) for b in batches),3)
            self.assertEqual(len(batches[-1]['index']),1)
            with (aug/'rgb.npy').open('r+b') as f: f.seek(-1,2); f.write(b'\xff')
            with self.assertRaisesRegex(ValueError,'Corrupt augmentation'): MixedDemonstrations(source,aug)

    def test_protocol(self):
        c=read_config('H_lowrank_augmentation.json')
        self.assertEqual(training_budget(c,54132)['total_updates'],42300)
        for section,key,value in [('model','rank',64),('training','image_augmentation',False),('training','epochs',10)]:
            bad=copy.deepcopy(c); bad[section][key]=value
            with self.assertRaises(ValueError): validate_config(bad)

if __name__=='__main__': unittest.main()
