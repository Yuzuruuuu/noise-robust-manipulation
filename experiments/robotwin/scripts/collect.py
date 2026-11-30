"""按 seed 逐条规划、回放和审计原生专家示范，支持断点继续。"""

import argparse
import json
import time
import traceback
from pathlib import Path

from .io_utils import sha256, write_json
from .protocol import digest, read_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--max-candidates", type=int, default=10000)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = read_config("experiment.json")
    target = args.episodes or config["training"]["successful_demonstrations"]
    manifest_path = output / "dataset.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        "version": "native-cup-demonstrations-v1", "task": config["task"],
        "config_sha256": digest(config), "episodes": [], "next_seed": 0, "attempts": 0}
    if manifest["config_sha256"] != digest(config) or len(manifest["episodes"]) > target:
        raise ValueError("Existing collection belongs to another configuration or count")
    for entry in manifest["episodes"]:
        if sha256(output / entry["path"]) != entry["sha256"]:
            raise ValueError("Collected episode checksum mismatch")
    if len(manifest["episodes"]) == target:
        return
    from .backend import close_task, initialize_backend, make_task, seed_scene, snapshot, task_arguments, assert_same_snapshot
    initialize_backend(config)
    from collect_data import build_episode_instructions
    import h5py
    import numpy as np
    task = make_task(config)
    consecutive_failures = 0
    for seed in range(manifest["next_seed"], args.max_candidates):
        if len(manifest["episodes"]) == target:
            break
        if config["evaluation"]["scene_seed_start"] <= seed < config["evaluation"]["scene_seed_start"] + config["evaluation"]["scene_count"]:
            raise ValueError("Training candidate overlaps test seeds")
        index = len(manifest["episodes"])
        attempt = output / "attempts" / f"seed_{seed:06d}"
        attempt.mkdir(exist_ok=True, parents=True)
        start = time.monotonic()
        status = {"seed": seed, "index": index, "status": "running"}
        write_json(attempt / "attempt.json", status)
        try:
            arguments = task_arguments(config, attempt)
            seed_scene(seed)
            task.setup_demo(now_ep_num=index, seed=seed, **arguments)
            planned_initial = snapshot(task)
            task.play_once()
            legal, excess = task.planned_joints_legal() if task.plan_success and task.check_success() else (False, None)
            if not task.plan_success or not task.check_success() or not legal:
                raise RuntimeError(f"Expert planning unsuccessful or joint limits exceeded: {excess}")
            task.save_traj_data(index)
            close_task(task)
            arguments.update(need_plan=False, save_data=True)
            seed_scene(seed)
            task.setup_demo(now_ep_num=index, seed=seed, **arguments)
            initial = snapshot(task)
            assert_same_snapshot(initial, planned_initial)
            trajectory = task.load_tran_data(index)
            arguments.update(left_joint_path=trajectory["left_joint_path"], right_joint_path=trajectory["right_joint_path"])
            task.set_path_lst(arguments)
            info = task.play_once()
            if not task.check_success():
                raise RuntimeError("Expert replay did not satisfy native check_success")
            descriptions = build_episode_instructions(arguments, info, index, seed)
            write_json(attempt / "initial_state.json", initial)
            close_task(task)
            task.merge_pkl_to_hdf5_video(instructions=descriptions["seen"])
            task.remove_data_cache()
            path = attempt / "data" / f"episode_{index:07d}.hdf5"
            with h5py.File(path, "r") as data:
                frames = len(data["state/left_arm_joint_states"])
                if frames < 1:
                    raise ValueError("Empty demonstration")
                for group in ("state", "action"):
                    for field, dim in (("left_arm_joint_states", 6), ("left_ee_joint_states", 1),
                                       ("right_arm_joint_states", 6), ("right_ee_joint_states", 1)):
                        value = data[f"{group}/{field}"][:]
                        if value.shape != (frames, dim) or not np.isfinite(value).all():
                            raise ValueError("Invalid native joint field")
                for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
                    if len(data[f"vision/{camera}/colors"]) != frames:
                        raise ValueError("Unaligned camera frames")
            entry = {"index": index, "seed": seed, "frames": frames,
                     "path": str(path.relative_to(output)), "sha256": sha256(path),
                     "expert_native_success": True, "initial_state_path": str((attempt / "initial_state.json").relative_to(output))}
            manifest["episodes"].append(entry)
            status.update(status="success", frames=frames)
            consecutive_failures = 0
        except Exception as error:
            consecutive_failures += 1
            status.update(status="failed", error=str(error), traceback=traceback.format_exc())
            print(status["traceback"], flush=True)
            try:
                close_task(task)
            except Exception:
                pass
            # Failed attempt files are not admitted to dataset.json.
            try:
                task.remove_data_cache()
            except Exception:
                pass
        status["wall_seconds"] = time.monotonic() - start
        write_json(attempt / "attempt.json", status)
        manifest.update(next_seed=seed + 1, attempts=manifest["attempts"] + 1,
                        status="complete" if len(manifest["episodes"]) == target else "collecting")
        write_json(manifest_path, manifest)
        write_json(output / "status.json", {"accepted": len(manifest["episodes"]), "target": target,
                                           "last_seed": seed, "last_attempt": status["status"],
                                           "updated_unix": time.time()})
        print(json.dumps({"accepted": len(manifest["episodes"]), **status}), flush=True)
        if consecutive_failures >= 20:
            raise RuntimeError("20 consecutive collection failures; inspect attempts before resuming")
    if len(manifest["episodes"]) != target:
        raise RuntimeError(f"Collected only {len(manifest['episodes'])}/{target}")


if __name__ == "__main__":
    main()
