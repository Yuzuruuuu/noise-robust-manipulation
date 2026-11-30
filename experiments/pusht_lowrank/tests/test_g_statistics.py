import unittest
from experiments.pusht_lowrank.scripts.g_statistics import compare

class PairedStatisticsTest(unittest.TestCase):
    def rows(self, clean, shift):
        return [dict(initial_seed=s,condition=c,success_reach=v,max_coverage=float(v))
                for s in range(4) for c,v in [('original',clean),('noise',shift)]]

    def test_identical(self):
        rows=self.rows(True,False)
        r=compare(['original','noise'],range(4),rows,rows)
        self.assertEqual(r['aggregates']['shift']['success_difference_ci'],[0.,0.])
        self.assertEqual(r['relative_to_clean']['success_reach']['paired_ci'],[0.,0.])

    def test_shift_gain(self):
        r=compare(['original','noise'],range(4),self.rows(True,False),self.rows(True,True))
        self.assertEqual(r['aggregates']['shift']['success_difference_pp'],100.)
        self.assertEqual(r['relative_to_clean']['success_reach']['G_minus_A_change_pp'],100.)

    def test_clean_gain_is_not_robustness_gain(self):
        r=compare(['original','noise'],range(4),self.rows(False,False),self.rows(True,False))
        self.assertEqual(r['relative_to_clean']['success_reach']['G_minus_A_change_pp'],-100.)

    def test_missing_and_duplicate_rejected(self):
        rows=self.rows(True,False)
        for invalid in [rows[:-1], rows+[rows[0]]]:
            with self.assertRaises(ValueError): compare(['original','noise'],range(4),rows,invalid)

if __name__=='__main__': unittest.main()
