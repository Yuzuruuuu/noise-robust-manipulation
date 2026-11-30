"""评测协议收窄及复用边界：不按成功筛选，不接受不同输入/权重结果。"""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from experiments.robotwin.scripts.evaluate_parallel import import_matching, progress, select_conditions
from experiments.robotwin.scripts.io_utils import write_json
from experiments.robotwin.scripts.protocol import conditions, digest, read_config
from experiments.robotwin.scripts.prepare_d_scenes import subset


class ParallelEvaluationTest(unittest.TestCase):
    def test_d20_prefix_preserves_physics_and_rejects_unrelated_changes(self):
        source, target = read_config('experiment.json'), read_config('D_lowrank_consistency.json')
        source['evaluation']['scene_count'] = 100
        scenes = [{'seed': s, 'initial_state': {'pose': [s, 0, 0]}} for s in range(200000, 200100)]
        frozen = {'config_sha256': digest(source), 'scenes': scenes}
        result = subset(frozen, source, target, 'source-hash')
        self.assertEqual(result['scenes'], scenes[:20])
        self.assertEqual(len(frozen['scenes']), 100)
        target['evaluation']['max_action_commands'] = 300
        with self.assertRaisesRegex(ValueError, 'Non-D'):
            subset(frozen, source, target, 'source-hash')

    def test_v2_exact_conditions_preserve_parameters(self):
        noise = read_config('corruptions.json')
        selected = select_conditions(read_config('evaluation_v2.json'), noise)
        self.assertEqual(len(selected), 9)
        self.assertEqual(selected[0]['id'], 'clean')
        self.assertEqual(read_config('evaluation_v2.json')['scene_count'], 20)
        self.assertEqual(read_config('evaluation_v2.json')['rollout_count'], 180)
        self.assertTrue(all(c['scope']=='all_cameras' and c['severity'] in (1,2) for c in selected[1:]))
        original = {c['id']:c for c in conditions(noise)}
        for condition in selected:
            self.assertEqual(condition, original[condition['id']])

    def test_reuse_includes_failures_and_rejects_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); legacy=root/'legacy'; output=root/'v2'
            legacy.mkdir();output.mkdir()
            noise=read_config('corruptions.json'); selected=select_conditions(read_config('evaluation_v2.json'),noise)
            signature={'config':{'evaluation':{'corruption_seed_offset':300000,'policy_seed_offset':400000}},
                       'checkpoint_sha256':'weights','scene_sha256':'scenes','corruption_sha256':'noise',
                       'code_sha256':{'model.py':'same'},'policy_device':'cuda','conditions':selected}
            write_json(legacy/'evaluation_config.json',{**signature,'conditions':conditions(noise)})
            scenes=[{'seed':200000,'initial_state':{'pose':[1,2,3]}},{'seed':200001,'initial_state':{'pose':[4,5,6]}}]
            for scene,success in zip(scenes,[True,False]):
                seed=scene['seed']; d=legacy/'clean'/str(seed); attempt=d/'attempt_0';attempt.mkdir(parents=True)
                write_json(attempt/'initial_state.json',scene['initial_state'])
                for name in ('initial_policy_input.png','policy_input.mp4','trajectory.npz','final_state.json'):
                    (attempt/name).write_bytes(b'fixture')
                write_json(d/'outcome.json',{'seed':seed,'condition':selected[0],'status':'valid','diagnostic':False,'success':success,
                           'checkpoint_sha256':'weights','corruption_seed':300000+seed,'policy_seed':400000+seed,'attempt':'attempt_0'})
            reused=import_matching(legacy,output,signature,scenes)
            self.assertEqual(len(reused),2)
            self.assertFalse(json.loads((output/'clean/200001/outcome.json').read_text())['success'])
            count,paired,pending=progress(output,scenes,selected,signature)
            self.assertEqual((count,paired,len(pending)),(2,0,2))
            changed=copy.deepcopy(signature);changed['checkpoint_sha256']='different'
            with self.assertRaisesRegex(ValueError,'checkpoint_sha256'):
                import_matching(legacy,root/'bad',changed,scenes)
            write_json(legacy/'clean/200001/attempt_0/initial_state.json',{'pose':[9,9,9]})
            with self.assertRaisesRegex(RuntimeError,'Initial state mismatch'):
                import_matching(legacy,output,signature,scenes)


if __name__=='__main__':unittest.main()
