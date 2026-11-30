import ast
import copy
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from experiments.robotwin.scripts.native_background import background, native_conditions
from experiments.robotwin.scripts.protocol import read_config
from experiments.robotwin.scripts.protocol import digest
from experiments.robotwin.scripts.rebind_baseline_scenes import rebind
from experiments.robotwin.scripts.evaluate import summarize
from experiments.robotwin.scripts.io_utils import write_json


class NativeBackgroundTest(unittest.TestCase):
    def test_exact_reference_pixels_and_rng_isolation(self):
        exp = Path(__file__).resolve().parents[2] / 'pusht_lowrank'
        tree = ast.parse((exp / 'envs/adapter.py').read_text())
        fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'background')
        env = {'cv2':cv2, 'np':np, 'EXP':exp, 'read_json':lambda p:json.loads(p.read_text())}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), 'reference_background', 'exec'), env)
        plan = read_config('evaluation_native.json')
        np.random.seed(123)
        before = np.random.get_state()
        for seed in [500000, 500001, 500021, 500099]:
            for name in plan['conditions']:
                actual, expected = background(name, seed, plan), env['background'](name, seed)
                if actual is None:
                    self.assertIsNone(expected)
                else:
                    np.testing.assert_array_equal(actual, expected)
        after = np.random.get_state()
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])
        selected = native_conditions(plan)
        self.assertEqual([c['id'] for c in selected], plan['conditions'])
        self.assertTrue(all(not c['cameras'] for c in selected))

    def test_rebind_preserves_every_state_and_rejects_physics_changes(self):
        b = read_config('experiment.json')
        a = copy.deepcopy(b)
        a['method'], a['model']['rank'], a['version'] = 'A_full', None, 'baseline'
        scenes = [{'seed':seed, 'initial_state':{'pose':[seed, 0, 0]}} for seed in range(200000,200020)]
        frozen = {'config_sha256':digest(b), 'scenes':scenes}
        result = rebind(frozen, b, a, 'original-file-sha256')
        self.assertEqual(result['scenes'], scenes)
        self.assertEqual(result['reuse_provenance']['unchanged_scenes_sha256'], digest(scenes))
        a['evaluation']['max_action_commands'] = 300
        with self.assertRaisesRegex(ValueError,'Non-ablation'):
            rebind(frozen, b, a, 'original-file-sha256')

    def test_native_paired_statistics_include_both_ood_conditions(self):
        selected = native_conditions(read_config('evaluation_native.json'))
        scenes = [{'seed':s} for s in range(4)]
        values = {'original':[True,True,False,False], 'color_native':[True,False,False,False],
                  'texture_native':[True,True,True,False]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for condition in selected:
                for scene in scenes:
                    write_json(root/condition['id']/str(scene['seed'])/'outcome.json',
                               {'status':'valid','diagnostic':False,'success':values[condition['id']][scene['seed']],
                                'commands':500,'wall_seconds':1,'simulation_seconds':1})
            result = summarize(root, scenes, selected, read_config('experiment.json'))
            self.assertEqual(result['rollouts'], 12)
            self.assertEqual(result['corrupt_macro']['native_scene']['success_rate'], .5)
            self.assertEqual([r['successes'] for r in result['conditions']], [2,1,3])

    def test_twenty_scene_baseline_from_archived_hundred_scene_source(self):
        b = read_config('experiment.json')
        b['evaluation']['scene_count'] = 100
        a = copy.deepcopy(b)
        a['method'], a['model']['rank'], a['evaluation']['scene_count'] = 'A_full', None, 20
        scenes = [{'seed':seed, 'initial_state':{'pose':[seed, 0, 0]}} for seed in range(200000,200100)]
        frozen = {'config_sha256':digest(b), 'scenes':scenes}
        result = rebind(frozen, b, a, 'source-hash')
        self.assertEqual(result['scenes'], scenes[:20])
        self.assertEqual(result['reuse_provenance']['unchanged_scenes_sha256'], digest(scenes[:20]))
        self.assertEqual(len(frozen['scenes']), 100)
        a['evaluation']['scene_count'] = 101
        with self.assertRaisesRegex(ValueError, 'prefix'):
            rebind(frozen, b, a, 'source-hash')


if __name__ == '__main__':
    unittest.main()
