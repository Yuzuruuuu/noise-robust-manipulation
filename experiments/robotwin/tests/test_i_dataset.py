import tempfile
import unittest
from pathlib import Path
import numpy as np
from experiments.robotwin.scripts.h_augmentation import mapping
from experiments.robotwin.scripts.i_dataset import BBoxDemonstrations
from experiments.robotwin.scripts.io_utils import sha256, write_json
from experiments.robotwin.scripts.protocol import read_config


class BBoxData(unittest.TestCase):
    def test_current_frame_dirty_identity_and_hash_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, aug, labels = [Path(tmp)/n for n in ('source','aug','labels')]
            for p in (source,aug,labels): p.mkdir()
            for n,a in {'rgb':np.zeros((6,3,4,4,3),np.uint8),'state':np.zeros((6,14)),
                        'action':np.zeros((6,14)),'episode_end':np.array([3,3,3,6,6,6])}.items():
                np.save(source/(n+'.npy'),a)
            cameras=['head_camera','left_camera','right_camera']
            manifest={'frames':6,'split':'train_only','cameras':cameras,
                      'episodes':[{'index':0,'start':0,'stop':3},{'index':1,'start':3,'stop':6}]}
            write_json(source/'manifest.json',manifest)
            spec=read_config('corruptions.json'); conditions, records=mapping(manifest,spec)
            np.save(aug/'rgb.npy',np.ones((3,3,4,4,3),np.uint8))
            write_json(aug/'manifest.json',{'source_manifest_sha256':sha256(source/'manifest.json'),
                'conditions':conditions,'records':records,'specification':spec,
                'shards':[{'start':0,'stop':3,'path':'rgb.npy','shape':[3,3,4,4,3],'sha256':sha256(aug/'rgb.npy')}]})
            boxes=np.stack([np.full((3,4),i/10,np.float32) for i in range(6)])
            np.save(labels/'cup_bbox.npy',boxes); np.save(labels/'cup_bbox_valid.npy',np.ones((6,3),bool))
            write_json(labels/'manifest.json',{'status':'accepted','frames':6,'cameras':cameras,
                'source_cache_manifest_sha256':sha256(source/'manifest.json'),
                'coordinate_definition':'visible_mask_224_nearest_half_open_xyxy_div224',
                'files':{n:sha256(labels/n) for n in ('cup_bbox.npy','cup_bbox_valid.npy')}})
            pin=sha256(labels/'manifest.json')
            data=BBoxDemonstrations(source,aug,labels,expected_label_hash=pin)
            for j,r in enumerate(records):
                np.testing.assert_array_equal(data[6+j]['cup_bbox'],data[r['source_index']]['cup_bbox'])
            np.testing.assert_array_equal(data[2]['cup_bbox'],boxes[2])
            self.assertTrue(data[2]['action_is_pad'][1:].all())
            self.assertTrue(data[2]['cup_bbox_valid'].all())
            with self.assertRaisesRegex(ValueError,'explicitly pinned'):
                BBoxDemonstrations(source,aug,labels)
            np.save(labels/'cup_bbox.npy',np.zeros_like(boxes))
            with self.assertRaisesRegex(ValueError,'fingerprint mismatch'):
                BBoxDemonstrations(source,aug,labels,expected_label_hash=pin)


if __name__=='__main__': unittest.main()
