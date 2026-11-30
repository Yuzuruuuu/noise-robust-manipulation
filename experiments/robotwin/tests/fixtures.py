"""Temporary synthetic inputs for CPU tests, never formal experiment evidence."""

from pathlib import Path

from experiments.robotwin.scripts.evaluate_parallel import select_conditions
from experiments.robotwin.scripts.io_utils import sha256, write_json
from experiments.robotwin.scripts.protocol import EXP, digest, read_config

CODEC_WORKSPACE = Path(__file__).parent / "fixtures"


def training_manifest() -> dict:
    """Exercise odd/even trajectory quotas at the original total frame count."""
    episodes = []
    start = 0
    for index in range(200):
        length = 181 if index < 88 else 180
        episodes.append({"index": index, "start": start, "stop": start + length})
        start += length
    return {"synthetic_test_fixture": True, "episodes": episodes}


def baseline_reference(root: Path) -> Path:
    """Create a paired-scene/signature fixture without real rollout outcomes."""
    config = read_config("experiment.json")
    config["evaluation"]["scene_count"] = 100
    scenes = [{"seed": seed, "synthetic_test_fixture": True, "physical_record": [seed, 0, 1]}
              for seed in range(200000, 200100)]
    write_json(root / "initial_states.json", {"config_sha256": digest(config), "scenes": scenes,
                                             "synthetic_test_fixture": True})
    code = {}
    for name in ("rollout.py", "policy_server.py", "corruptions.py", "observations.py", "backend.py"):
        actual = "h_" + name if name in ("rollout.py", "policy_server.py") else name
        code[name] = sha256(EXP / "scripts" / actual)
    write_json(root / "evaluation_v2/evaluation_config.json", {
        "synthetic_test_fixture": True, "config": config,
        "scene_sha256": sha256(root / "initial_states.json"),
        "conditions": select_conditions(read_config("evaluation_v2.json"), read_config("corruptions.json")),
        "code_sha256": code,
    })
    return root
