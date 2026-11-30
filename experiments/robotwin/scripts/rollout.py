"""原生杯子任务闭环 worker；每个进程处理一个初态的配对条件。"""

import argparse
import json
import time
from multiprocessing.connection import Client
from pathlib import Path

import cv2
import numpy as np

from .io_utils import append_json, write_json
from .protocol import conditions, read_config


def joint_limits(task):
    values = []
    for side in ("left", "right"):
        for joint in getattr(task.robot, f"{side}_arm_joints"):
            values.append(np.asarray(joint.get_limits())[0])
        values.append([0., 1.])
    limits = np.asarray(values, dtype=np.float64)
    if limits.shape != (14, 2) or not np.isfinite(limits).all() or np.any(limits[:, 0] > limits[:, 1]):
        raise ValueError("Invalid native robot joint/gripper limits")
    return limits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--address", required=True)
    parser.add_argument("--auth-file", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--conditions", nargs="+")
    parser.add_argument("--diagnostic-max-commands", type=int)
    parser.add_argument("--native-plan", type=Path)
    args = parser.parse_args()
    output, scenes = args.output.resolve(), json.loads(args.scenes.read_text())
    authkey = args.auth_file.read_bytes()
    config = read_config("experiment.json")
    entry = next(e for e in scenes["scenes"] if e["seed"] == args.seed)
    protocol_conditions = conditions(read_config("corruptions.json"))
    native_plan = json.loads(args.native_plan.read_text()) if args.native_plan else None
    if native_plan:
        from .native_background import install_scene_background, finalize_scene_background, native_conditions
        protocol_conditions = native_conditions(native_plan)
    selected = [c for c in protocol_conditions if not args.conditions or c["id"] in args.conditions]
    if args.conditions and set(args.conditions) != {c["id"] for c in selected}:
        raise ValueError("Unknown condition requested")
    from .backend import assert_same_snapshot, close_task, initialize_backend, make_task, seed_scene, snapshot, task_arguments
    initialize_backend(config)
    task = make_task(config)
    with Client(args.address, family="AF_UNIX", authkey=authkey) as connection:
        for condition in selected:
            directory = output / condition["id"] / str(args.seed)
            directory.mkdir(parents=True, exist_ok=True)
            outcome_path = directory / "outcome.json"
            if outcome_path.exists():
                previous = json.loads(outcome_path.read_text())
                if previous["checkpoint_sha256"] != args.checkpoint_sha256 or previous["diagnostic"] != bool(args.diagnostic_max_commands):
                    raise ValueError("Existing rollout belongs to another checkpoint/protocol")
                continue
            attempt = directory / f"attempt_{len(list(directory.glob('attempt_*')))}"
            attempt.mkdir()
            videos = []
            started = time.monotonic()
            status = {"seed": args.seed, "condition": condition, "checkpoint_sha256": args.checkpoint_sha256,
                      "diagnostic": bool(args.diagnostic_max_commands), "status": "running"}
            write_json(attempt / "attempt.json", status)
            try:
                seed_scene(args.seed)
                restore_background = install_scene_background(task, condition,
                    native_plan['appearance_seed_offset'] + args.seed, native_plan, attempt) if native_plan else lambda: None
                try:
                    task.setup_demo(seed=args.seed, now_ep_num=0, **task_arguments(config, attempt, evaluation=True))
                finally:
                    restore_background()
                task.step_lim = config["evaluation"]["max_action_commands"]
                if native_plan:
                    reference = None
                    if condition['id'] != 'original':
                        original_dir = output / 'original' / str(args.seed)
                        original_outcome = json.loads((original_dir / 'outcome.json').read_text())
                        reference = json.loads((original_dir / original_outcome['attempt'] / 'background_audit.json').read_text())['target_materials']
                    finalize_scene_background(task, attempt, reference)
                initial = snapshot(task)
                assert_same_snapshot(initial, entry["initial_state"])
                write_json(attempt / "initial_state.json", initial)
                start_physics_steps = task.scene.physics_steps
                limits = joint_limits(task)
                connection.send({"op": "reset", "condition": condition["id"],
                                 "corruption_seed": config["evaluation"]["corruption_seed_offset"] + args.seed,
                                 "policy_seed": config["evaluation"]["policy_seed_offset"] + args.seed})
                reset = connection.recv()
                if not reset["ok"]:
                    raise RuntimeError("Policy reset failed")
                status.update(corruption_seed=config["evaluation"]["corruption_seed_offset"] + args.seed,
                              policy_seed=config["evaluation"]["policy_seed_offset"] + args.seed,
                              mask_statistics=reset["mask_statistics"], attempt=attempt.name,
                              method=config["method"], training_seed=config["training"]["seed"], task=config["task"])
                commands, states, measured, clipped, queries = [], [], [], 0, 0
                reason = "time_limit"
                limit = args.diagnostic_max_commands or config["evaluation"]["max_action_commands"]
                success = bool(task.check_success())
                while not success and task.take_action_cnt < limit:
                    obs = task.get_obs()
                    rgb = {name: obs["observation"][name]["rgb"] for name in config["cameras"]}
                    state = np.asarray(obs["joint_action"]["vector"], dtype=np.float32)
                    connection.send({"op": "predict", "rgb": rgb, "state": state})
                    reply = connection.recv()
                    if not reply["ok"]:
                        reason = "invalid_action"; break
                    actions = np.asarray(reply["actions"], dtype=np.float64)
                    if actions.shape != (config["model"]["chunk_size"], 14) or not np.isfinite(actions).all():
                        reason = "invalid_action"; break
                    policy_images = reply["policy_images"]
                    frames = [np.concatenate([rgb[name] for name in config["cameras"]], axis=1),
                              np.concatenate([policy_images[name] for name in config["cameras"]], axis=1)]
                    if not videos:
                        for name, frame in zip(("raw", "policy_input"), frames):
                            writer = cv2.VideoWriter(str(attempt / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                                     5, (frame.shape[1], frame.shape[0]))
                            if not writer.isOpened():
                                raise RuntimeError("Could not open rollout video writer")
                            videos.append(writer)
                            cv2.imwrite(str(attempt / f"initial_{name}.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                    for writer, frame in zip(videos, frames):
                        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                    queries += 1
                    append_json(attempt / "predictions.jsonl", {"observation_index": queries - 1,
                                "command_index": task.take_action_cnt, "state": state.tolist(), "actions": actions.tolist(),
                                "simulation_seconds": (task.scene.physics_steps - start_physics_steps) * task.scene.get_timestep()})
                    for action in actions:
                        safe = np.clip(action, limits[:, 0], limits[:, 1])
                        clipped += int(np.count_nonzero(safe != action))
                        states.append(task.robot.get_left_arm_jointState() + task.robot.get_right_arm_jointState())
                        measured.append(task.robot.get_left_arm_real_jointState() + task.robot.get_right_arm_real_jointState())
                        commands.append(safe)
                        before = task.take_action_cnt
                        task.take_action(safe, action_type="qpos")
                        if task.take_action_cnt != before + 1:
                            raise RuntimeError("Native action counter did not advance")
                        success = bool(task.eval_success or task.check_success())
                        if success or task.take_action_cnt >= limit:
                            break
                    write_json(output / "heartbeat.json", {"seed": args.seed, "condition": condition["id"],
                                                           "command": task.take_action_cnt, "updated_unix": time.time()})
                reason = "success" if success else reason
                final = snapshot(task)
                write_json(attempt / "final_state.json", final)
                np.savez_compressed(attempt / "trajectory.npz", native_state=np.asarray(states),
                                    measured_arm_with_commanded_gripper=np.asarray(measured), action=np.asarray(commands))
                status.update(status="valid", success=success, termination=reason, commands=task.take_action_cnt,
                              queries=queries, clipped_coordinates=clipped,
                              simulation_seconds=(task.scene.physics_steps - start_physics_steps) * task.scene.get_timestep(),
                              wall_seconds=time.monotonic() - started,
                              video_sampling="one frame per policy query, playback 5 fps; actual times in predictions.jsonl")
                write_json(outcome_path, status)
                print(json.dumps({k: status[k] for k in ("seed", "success", "termination", "commands")}), flush=True)
            except BaseException as error:
                status.update(status="infrastructure_error", error=repr(error), wall_seconds=time.monotonic() - started)
                write_json(attempt / "attempt.json", status)
                raise
            finally:
                for video in videos:
                    video.release()
                close_task(task)
                write_json(attempt / "attempt.json", status)


if __name__ == "__main__":
    main()
