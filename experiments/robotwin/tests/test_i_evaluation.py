import copy
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from experiments.robotwin.scripts.i_protocol import EXP,read_config,digest
from experiments.robotwin.scripts.prepare_i_scenes import rebind
from experiments.robotwin.scripts import i_evaluate
from experiments.robotwin.tests.fixtures import baseline_reference


class IEvaluationTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='synthetic-i-scenes-')
        self.addCleanup(temporary.cleanup)
        self.reference = baseline_reference(Path(temporary.name))
    def test_frozen_first_twenty_no_selection(self):
        c=read_config('I_lowrank_augmentation_bbox.json'); result=rebind(self.reference,c)
        original=json.loads((self.reference/'initial_states.json').read_text())
        self.assertEqual(result['scenes'],original['scenes'][:20])
        self.assertEqual(result['config_sha256'],digest(c))
        for key,value in [('scene_count',19),('scene_seed_start',200001),('policy_seed_offset',0)]:
            changed=copy.deepcopy(c);changed['evaluation'][key]=value
            with self.assertRaises((ValueError,AssertionError)):rebind(self.reference,changed)
    def test_source_semantics_and_changed_action_rejected(self):
        from experiments.robotwin.scripts.audit_i_eval_sources import audit
        self.assertEqual(audit(self.reference)['status'],'passed')
        with tempfile.TemporaryDirectory() as temp:
            target=Path(temp)
            for name in ('corruptions.py','observations.py','backend.py','h_rollout.py','h_policy_server.py',
                         'h_rollout_device.py','i_rollout.py','i_policy_server.py','i_rollout_device.py','rollout_device.py'):
                shutil.copy2(EXP/'scripts'/name,target/name)
            path=target/'i_rollout.py'
            before=path.read_text();after=before.replace('safe = np.clip(action,','safe = np.clip(action * 0.5,')
            self.assertNotEqual(before,after);path.write_text(after)
            with self.assertRaises(AssertionError):audit(self.reference,target)
    def test_i_refuses_legacy_import_before_gpu_use(self):
        with tempfile.TemporaryDirectory() as temp:
            args=['i_evaluate','--scenes','missing','--checkpoint','missing','--output',temp,
                  '--gpus','0','--reuse-from','anything']
            with patch.dict(os.environ,{'LOW_RANK_ROBOTWIN_CONFIG':str(EXP/'configs/I_lowrank_augmentation_bbox.json')}),patch('sys.argv',args):
                with self.assertRaisesRegex(ValueError,'legacy reuse forbidden'):i_evaluate.main()

if __name__=='__main__':unittest.main()
