"""生成机器可读评测计划和静态依赖审计；不启动采集或 GPU 作业。"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from .protocol import EXP, ROOT, evaluation_manifest, read_config


def audit(config):
    agentic = (ROOT / config["agentic_root"]).resolve()
    robotwin = agentic / "third_party/RoboTwin"
    result = subprocess.run(["git", "-C", str(robotwin), "rev-parse", "HEAD"],
                            capture_output=True, text=True)
    actual = result.stdout.strip() if result.returncode == 0 else None
    sources = ["envs/_base_task.py", "envs/camera/camera.py", "envs/place_empty_cup.py",
               "envs/utils/pkl2hdf5.py", "data/decode_image_bit.py",
               "env_cfg/task_config/demo_randomized.yml", "env_cfg/task_config/_eval_step_limit.yml"]
    hashes = {}
    for relative in sources:
        path = robotwin / relative
        hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    requirements = {
        "robotwin_python": agentic / ".envs/robotwin/bin/python",
        "training_python": ROOT / config.get("training_python", ".venv/bin/python"),
        "backbone_config": ROOT / config["backbone"] / "config.json",
        "backbone_weights": ROOT / config["backbone"] / "model.safetensors",
        "cup_asset_directory": robotwin / "assets/objects/021_cup",
        "coaster_asset_directory": robotwin / "assets/objects/019_coaster",
    }
    missing = [name for name, path in requirements.items() if not path.exists()]
    if actual != config["robotwin_commit"]:
        missing.append("pinned_robotwin_commit")
    return {"status": "static_only", "robotwin_commit": actual,
            "robotwin_commit_matches": actual == config["robotwin_commit"],
            "source_sha256": hashes,
            "requirements": {name: {"path": str(path), "exists": path.exists()}
                             for name, path in requirements.items()},
            "missing": missing,
            "static_prerequisites_present": not missing,
            "simulator_render_verified": False,
            "task_expert_verified": False,
            "training_executed": False,
            "closed_loop_evaluation_executed": False,
            "note": "目录存在不等于模型成员完整；仍需资产校验、真实渲染、任务与闭环验收。"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXP / "reports")
    args = parser.parse_args()
    config, noise = read_config("experiment.json"), read_config("corruptions.json")
    manifest = evaluation_manifest(config, noise)
    report = audit(config)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, value in (("evaluation_plan.json", manifest), ("preflight.json", report)):
        (args.output / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"conditions": manifest["condition_count"],
                      "planned_rollouts": manifest["rollout_count"],
                      "missing": report["missing"], "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
