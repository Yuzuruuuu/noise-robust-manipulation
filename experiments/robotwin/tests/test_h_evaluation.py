import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from experiments.robotwin.scripts.protocol import EXP,read_config,digest
from experiments.robotwin.scripts.prepare_h_scenes import rebind
from experiments.robotwin.scripts.audit_h_eval_sources import audit
from experiments.robotwin.scripts import h_evaluate
from experiments.robotwin.tests.fixtures import baseline_reference


class HEvaluationTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='synthetic-h-scenes-')
        self.addCleanup(temporary.cleanup)
        self.reference = baseline_reference(Path(temporary.name))
    def test_frozen_first_twenty_no_selection(self):
        c=read_config('H_lowrank_augmentation.json'); result=rebind(self.reference,c)
        original=json.loads((self.reference/'initial_states.json').read_text())
        self.assertEqual(result['scenes'],original['scenes'][:20])
        self.assertEqual(result['config_sha256'],digest(c))
        for key,value in [('scene_count',19),('scene_seed_start',200001),('policy_seed_offset',0)]:
            changed=copy.deepcopy(c);changed['evaluation'][key]=value
            with self.assertRaises((ValueError,AssertionError)):rebind(self.reference,changed)
    def test_reference_source_identity_and_tampering(self):
        self.assertTrue(audit(self.reference)['exact_B_rollout_and_policy_sources'])
        path = self.reference / 'evaluation_v2/evaluation_config.json'
        signature = json.loads(path.read_text())
        signature['code_sha256']['rollout.py'] = '0' * 64
        path.write_text(json.dumps(signature))
        with self.assertRaises(AssertionError):
            audit(self.reference)
    def test_h_refuses_legacy_import_before_gpu_use(self):
        with tempfile.TemporaryDirectory() as temp:
            args=['h_evaluate','--scenes','missing','--checkpoint','missing','--output',temp,
                  '--gpus','0','--reuse-from','anything']
            with patch.dict(os.environ,{'LOW_RANK_ROBOTWIN_CONFIG':str(EXP/'configs/H_lowrank_augmentation.json')}),patch('sys.argv',args):
                with self.assertRaisesRegex(ValueError,'legacy reuse forbidden'):h_evaluate.main()

if __name__=='__main__':unittest.main()
