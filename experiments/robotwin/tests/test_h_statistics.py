import unittest
import numpy as np
from experiments.robotwin.scripts.h_statistics import paired_statistics

class HStatisticsTest(unittest.TestCase):
    ids=['clean']+[f'noise{i}' for i in range(8)]
    def test_identical_pair_is_exactly_zero(self):
        x=np.random.default_rng(123).integers(0,2,(20,9))
        d=paired_statistics(x,x,self.ids)
        self.assertEqual(d['noise_macro']['paired_95_pp'],[0,0])
        self.assertEqual(d['noise_macro']['H_minus_B_pp'],0)
    def test_noise_excludes_clean_and_all_failure_stays_in_denominator(self):
        g=np.zeros((20,9));a=np.ones((20,9));g[:,0]=1;a[:,0]=0
        d=paired_statistics(g,a,self.ids)
        self.assertEqual(d['noise_macro']['H_minus_B_pp'],-100)
        self.assertEqual(d['noise_macro']['paired_95_pp'],[-100,-100])
        self.assertEqual(d['comparison'][0]['H_successes'],20)
        self.assertEqual(d['comparison'][1]['episodes_each'],20)
    def test_unpaired_or_missing_records_rejected(self):
        with self.assertRaises(ValueError):paired_statistics(np.zeros((100,9)),np.zeros((20,9)),self.ids)
        x=np.zeros((20,9));x[0,0]=np.nan
        with self.assertRaises(ValueError):paired_statistics(x,np.zeros((20,9)),self.ids)
    def test_scene_correlation_is_preserved_across_conditions(self):
        # Repeating one outcome across cameras/noises must not invent extra
        # independent observations and narrow the macro confidence interval.
        g=np.repeat(np.array([0]*10+[1]*10)[:,None],9,axis=1)
        d=paired_statistics(g,np.zeros((20,9)),self.ids)
        self.assertEqual(d['noise_macro']['paired_95_pp'],d['comparison'][1]['paired_95_pp'])
