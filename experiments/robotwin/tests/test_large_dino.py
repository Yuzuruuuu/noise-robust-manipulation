import copy
import unittest
from experiments.robotwin.scripts.protocol import read_config, validate_config, training_budget

class LargeDinoProtocolTest(unittest.TestCase):
    def test_exact_budget(self):
        c=read_config('G_full_dinov3_large.json')
        validate_config(c)
        self.assertEqual(training_budget(c,36088)['total_updates'],28200)

    def test_protocol_drift_rejected(self):
        c=read_config('G_full_dinov3_large.json')
        for section,key,value in [('model','rank',128),('model','backbone_channels',384),
                                  ('model','backbone_trainable',False),
                                  ('training','precision','bfloat16'),('training','batch_size_per_gpu',32),
                                  ('training','gradient_accumulation',2)]:
            with self.subTest(key=key):
                bad=copy.deepcopy(c);bad[section][key]=value
                with self.assertRaises(ValueError):validate_config(bad)
        c['method']='unknown'
        with self.assertRaises(ValueError):validate_config(c)
