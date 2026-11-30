"""训练前按 scene_count 冻结测试初态；不执行策略或按成功率筛选。"""

import argparse
import json
import time
from pathlib import Path

from .io_utils import write_json
from .protocol import digest, read_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int)
    args = parser.parse_args()
    output = args.output.resolve()
    config = read_config("experiment.json")
    expected = args.count or config["evaluation"]["scene_count"]
    if output.exists():
        existing = json.loads(output.read_text())
        if existing["config_sha256"] != digest(config) or len(existing["scenes"]) != expected:
            raise ValueError("Existing frozen scenes do not match this run")
        return
    from .backend import close_task, initialize_backend, make_task, seed_scene, snapshot, task_arguments, assert_same_snapshot
    initialize_backend(config)
    task = make_task(config)
    result = {"version": "cup-initial-states-v1", "config_sha256": digest(config), "scenes": [],
              "selection": "fixed_candidates_no_expert_success_filter", "absolute_reset_tolerance": 1e-6}
    for seed in range(config["evaluation"]["scene_seed_start"], config["evaluation"]["scene_seed_start"] + expected):
        seed_scene(seed)
        arguments = task_arguments(config, output.parent / "freeze_tmp", evaluation=True)
        task.setup_demo(seed=seed, now_ep_num=0, **arguments)
        frozen = snapshot(task)
        close_task(task)
        # Reset twice before admitting a state, independent of future policy results.
        seed_scene(seed)
        task.setup_demo(seed=seed, now_ep_num=0, **arguments)
        assert_same_snapshot(snapshot(task), frozen)
        close_task(task)
        result["scenes"].append({"seed": seed, "initial_state": frozen})
        write_json(output.with_suffix(".progress.json"), {"completed": len(result["scenes"]), "total": expected,
                                                         "updated_unix": time.time()})
        print(f"Frozen {len(result['scenes'])}/{expected}: seed {seed}", flush=True)
    write_json(output, result)


if __name__ == "__main__":
    main()
