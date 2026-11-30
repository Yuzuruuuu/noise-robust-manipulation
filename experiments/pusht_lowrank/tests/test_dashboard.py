"""Estimates must use wall time and must not invent live work or completed phases."""
import copy
import unittest
from experiments.pusht_lowrank.scripts.common import BATCHES, STEPS
from experiments.pusht_lowrank.scripts.dashboard import estimate, collect

class DashboardTests(unittest.TestCase):
    def row(self,step=BATCHES,live=True):
        return {'process_live':live,'status':{'step':step,'epoch':2,'update_seconds':.001},
                'history':[{'epoch':1,'segment_wall_seconds':BATCHES*.2,'validation_mae_pixels':20}]}

    def test_wall_time_not_fast_optimizer_sample(self):
        e=estimate(self.row(),1000,0,[])
        self.assertAlmostEqual(e['seconds'],(STEPS-BATCHES)*.2)
        self.assertEqual(e['confidence'],'初步估算')
        self.assertLess(e['lower_seconds'],e['seconds'])
        self.assertGreater(e['upper_seconds'],e['seconds'])

    def test_no_live_process_no_eta(self):
        self.assertIsNone(estimate(self.row(live=False),1000,0,[]))

    def test_first_epoch_uses_elapsed(self):
        r=self.row(1000);r['history']=[]
        e=estimate(r,1200,1000,[])
        self.assertAlmostEqual(e['seconds_per_step'],.2)
        self.assertIsNone(estimate({**r,'status':{'step':2}},1200,1000,[]))

    def test_completed_training_is_not_completed_report(self):
        r=self.row(STEPS,False)
        state={'sampled_at':1000,'launch':{'launched_at':0},'groups':{'A_full':r}}
        data,_=collect(state)
        self.assertEqual(data['tasks'][0]['phase'],'训练完成')
        self.assertEqual(data['training_finished'],1)
        self.assertEqual(data['rollouts_completed'],0)
        self.assertFalse(data['report_complete'])
        self.assertIsNone(data['latest_training_finish_at'])

    def test_duplicate_samples_not_recounted(self):
        state={'sampled_at':1000,'groups':{'A_full':self.row()}}
        data,archive=collect(state)
        data,archive=collect(state,archive)
        self.assertEqual(len(archive['A_full']),1)

    def test_failure_remains_visible(self):
        state={'sampled_at':1000,'groups':{'A_full':self.row(live=False)},
               'supervisor':{'failures':{'A_full':1}}}
        data,_=collect(state)
        self.assertEqual(data['tasks'][0]['phase'],'阶段异常')
        self.assertIsNone(data['tasks'][0]['eta'])

if __name__=='__main__':
    unittest.main()
