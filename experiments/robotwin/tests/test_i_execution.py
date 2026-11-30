import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from experiments.robotwin.scripts.audit_i_execution import verify_execution

class ExecutionTest(unittest.TestCase):
    def test_native_arm_and_gripper_clipping_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); limits=np.tile([-2.,2.],(14,1)); limits[[6,13]]=[0.,1.]
            actions=np.zeros((8,14)); actions[:,0]=3.; actions[:,6]=-1.
            safe=np.clip(actions,limits[:,0],limits[:,1])[:3]
            np.savez(p/'trajectory.npz',action=safe,native_state=np.zeros((3,14)))
            (p/'joint_limits.json').write_text(json.dumps({'limits':limits.tolist()}))
            (p/'predictions.jsonl').write_text(json.dumps(dict(observation_index=0,command_index=0,actions=actions.tolist(),state=[0.]*14))+'\n')
            outcome=dict(commands=3,queries=1,termination='success',clipped_coordinates=6,seed=200000,condition={'id':'clean'})
            report=verify_execution(p,outcome)
            self.assertEqual(report['arm_clipped_coordinates'],3)
            safe[1,1]=.1
            np.savez(p/'trajectory.npz',action=safe,native_state=np.zeros((3,14)))
            with self.assertRaises(AssertionError):verify_execution(p,outcome)
    def test_zero_command_policy_failure_stays_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); limits=np.tile([-2.,2.],(14,1)); limits[[6,13]]=[0.,1.]
            np.savez(p/'trajectory.npz',action=np.array([]),native_state=np.array([]))
            (p/'joint_limits.json').write_text(json.dumps({'limits':limits.tolist()}))
            report=verify_execution(p,dict(commands=0,queries=0,termination='invalid_action',clipped_coordinates=0,seed=200000,condition={'id':'clean'}))
            self.assertTrue(report['commands_exact'])

if __name__=='__main__':unittest.main()
