import unittest
from experiments.pusht_lowrank.scripts.common import CONDITIONS
from experiments.pusht_lowrank.scripts.h_statistics import paired,wilson


class HStatistics(unittest.TestCase):
    def test_paired_identity_has_zero_interval(self):
        rows={(s,c):dict(max_coverage=(s-200000)/100,success_reach=s%2==0)
              for s in range(200000,200100) for c in CONDITIONS}
        for metric in paired(rows,rows).values():
            for value in metric.values():
                self.assertEqual(value['difference'],0)
                self.assertEqual(value['ci95'],[0,0])

    def test_shared_scene_bootstrap_preserves_macro_cancellation(self):
        ref={(s,c):dict(max_coverage=.5,success_reach=False)
             for s in range(200000,200100) for c in CONDITIONS}
        full={key:dict(value) for key,value in ref.items()}
        for s in range(200000,200100):
            d=(s-200050)/100
            full[s,'color_native']['max_coverage']+=d
            full[s,'texture_native']['max_coverage']-=d
        out=paired(full,ref)['max_coverage']['robust_macro']
        self.assertAlmostEqual(out['difference'],0)
        self.assertTrue(all(abs(v)<1e-14 for v in out['ci95']))

    def test_wilson_extremes(self):
        self.assertAlmostEqual(wilson(0,100)[0],0)
        self.assertGreater(wilson(0,100)[1],0)
        self.assertAlmostEqual(wilson(100,100)[1],1)
        self.assertLess(wilson(100,100)[0],1)

if __name__=='__main__':unittest.main()
