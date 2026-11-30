import copy
import json
import tempfile
import unittest
from pathlib import Path
from experiments.robotwin.scripts.audit_i_pairs import compatible_configs,verify_record
from experiments.robotwin.scripts.i_protocol import read_config
from experiments.robotwin.scripts.io_utils import sha256

class PairAdmissionTest(unittest.TestCase):
    def test_common_protocol_exact_except_paths_and_bbox(self):
        i=read_config('I_lowrank_augmentation_bbox.json');h=read_config('H_lowrank_augmentation.json')
        compatible_configs(i,h)
        for key in ('seed','epochs','batch_size_per_gpu','drop_last'):
            bad=copy.deepcopy(i);bad['training'][key]='changed'
            with self.assertRaises(ValueError):compatible_configs(bad,h)
        bad=copy.deepcopy(i);bad['model']['rank']=64
        with self.assertRaises(ValueError):compatible_configs(bad,h)
    def test_artifact_changes_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);f=p/'outcome.json';f.write_text(json.dumps({'success':False}))
            record=dict(folder=str(p),success=False,files={'outcome.json':sha256(f)})
            self.assertFalse(verify_record(record,p)['success'])
            f.write_text(json.dumps({'success':True}))
            with self.assertRaises(ValueError):verify_record(record,p)

if __name__=='__main__':unittest.main()
