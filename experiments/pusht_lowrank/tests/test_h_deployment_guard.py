import tempfile
from pathlib import Path
import unittest
from experiments.pusht_lowrank.scripts.h_infer import training_data_path


class DeploymentGuard(unittest.TestCase):
    def test_group_name_does_not_block_own_policy_or_config(self):
        for name in ['deployment.json','policy.pt','configs/train.json','processors/policy_preprocessor.json']:
            self.assertFalse(training_data_path('/deployments/H_pose/experiments/pusht_lowrank/'+name))

    def test_training_data_and_labels_are_denied(self):
        for name in ['/repo/experiments/pusht_lowrank/data/H_pose/manifest.json',
                     '/repo/experiments/pusht_lowrank/data/H_augmentation/images/00000.png',
                     '/repo/data/pusht_lerobot/train/meta/stats.json','/repo/data/pusht_dataset/obses/episode_000.pth',
                     '/relocated/labels.parquet','/relocated/states.pth']:
            self.assertTrue(training_data_path(name),name)

    def test_symlink_to_training_data_is_denied(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root);target=root/'data/H_pose/manifest.json';target.parent.mkdir(parents=True);target.write_text('{}')
            alias=root/'disguised.json';alias.symlink_to(target)
            self.assertTrue(training_data_path(alias))

if __name__=='__main__':unittest.main()
