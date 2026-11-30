"""配对统计与不完整结果隔离。"""

import tempfile
import unittest
from pathlib import Path

from experiments.robotwin.scripts.evaluate import summarize
from experiments.robotwin.scripts.io_utils import write_json
from experiments.robotwin.scripts.protocol import read_config


class EvaluationTest(unittest.TestCase):
    def test_paired_intervals_and_reject_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scenes = [{"seed": seed} for seed in range(4)]
            conditions = [{"id": "clean", "scope": "none"}, {"id": "noise", "scope": "head_only"}]
            for condition in conditions:
                for scene in scenes:
                    write_json(root / condition["id"] / str(scene["seed"]) / "outcome.json",
                               {"status": "valid", "diagnostic": False, "success": scene["seed"] % 2 == 0,
                                "commands": 4, "wall_seconds": 2, "simulation_seconds": 1})
            summary = summarize(root, scenes, conditions, read_config("experiment.json"))
            self.assertEqual(summary["rollouts"], 8)
            self.assertEqual(summary["conditions"][1]["paired_delta_95_pp"], [0., 0.])
            self.assertEqual(summary["corrupt_macro"]["head_only"]["success_rate"], .5)
            target = root / "noise/0/outcome.json"
            target.unlink()
            with self.assertRaises(FileNotFoundError):
                summarize(root, scenes, conditions, read_config("experiment.json"))
            write_json(target, {"status": "valid", "diagnostic": True})
            with self.assertRaisesRegex(ValueError, "diagnostic"):
                summarize(root, scenes, conditions, read_config("experiment.json"))


if __name__ == "__main__":
    unittest.main()
