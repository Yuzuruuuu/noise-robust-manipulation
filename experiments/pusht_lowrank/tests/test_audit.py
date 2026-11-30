import copy
from pathlib import Path
import shutil
import tempfile
import unittest
import numpy as np
from experiments.pusht_lowrank.scripts.common import ROOT, read_json
from experiments.pusht_lowrank.scripts.audit import episode_checks
from experiments.pusht_lowrank.scripts.rollout import run_episode


class StationaryPredictor:
    """Deterministic diagnostic policy; no learned-model performance claim."""

    def reset(self):
        self.forward_count = 0

    def __call__(self, rgb, state):
        self.forward_count += 1
        return np.zeros((4, 2), dtype=np.float32)

class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        smoke = ROOT / 'results/smoke'
        smoke.mkdir(parents=True, exist_ok=True)
        cls.folder = Path(tempfile.mkdtemp(prefix='pusht-rollout-', dir=smoke))
        cls.path = cls.folder / 'episode.json'
        run_episode(StationaryPredictor(), 200000, 'original',
                    video_path=cls.folder / 'rollout.mp4', record_path=cls.path)
        cls.real=read_json(cls.path)
        episode_checks(cls.real, None, None, with_video=True)
        cls.failed = False

    def tearDown(self):
        result = self._outcome.result
        if any(test is self for test, _ in result.failures + result.errors):
            type(self).failed = True

    @classmethod
    def tearDownClass(cls):
        if not cls.failed:
            summary = cls.real['summary']
            description = (f'# PushT rollout smoke\n\nPASS: real CPU physics with a stationary diagnostic policy.\n\n'
                           f"Steps: {summary['executed_steps']}; decoded video frames: {summary['video_frames']}.\n\n"
                           'Video hash, frame count, title, action chunks, seeds, coverage, and stop rules checked.\n'
                           'Five artifact-audit tests passed, including deliberate corruption rejection.\n'
                           'No trained policy was evaluated. Successful smoke artifacts were deleted.\n')
            (cls.folder.parent / f'{cls.folder.name}.md').write_text(description)
            shutil.rmtree(cls.folder)

    def test_real_rollout_and_video(self):
        row=episode_checks(self.real,None,None,with_video=True)
        self.assertEqual(row['executed_steps'],300)
        self.assertEqual(row['video_frames'],301)

    def test_changed_chunk_execution_rejected(self):
        broken=copy.deepcopy(self.real)
        broken['steps'][5]['chunk_index']=0
        with self.assertRaises(AssertionError):episode_checks(broken,None,None)

    def test_wrong_maximum_rejected(self):
        broken=copy.deepcopy(self.real)
        broken['summary']['max_coverage']=1.
        with self.assertRaises(AssertionError):episode_checks(broken,None,None)

    def test_continue_after_success_rejected(self):
        broken=copy.deepcopy(self.real)
        broken['steps'][2]['coverage']=.96
        with self.assertRaises(AssertionError):episode_checks(broken,None,None)

    def test_changed_seed_rejected(self):
        broken=copy.deepcopy(self.real)
        broken['summary']['appearance_seed']+=1
        with self.assertRaises(AssertionError):episode_checks(broken,None,None)

if __name__=='__main__':unittest.main()
