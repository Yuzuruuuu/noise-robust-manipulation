"""远程持久化流水线：等待采集、真实数据验收、50 epoch、最终模型完整评测。"""

import argparse
import fcntl
import json
import os
import signal
import subprocess
import time
import traceback
from pathlib import Path

from .io_utils import append_json, sha256, write_json
from .protocol import EXP, ROOT, digest, read_config, validate_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--collection-session", default="lowrank-cup-collect")
    parser.add_argument("--freeze-session", default="lowrank-cup-freeze")
    parser.add_argument("--max-cuda-memory-gib", type=float, default=18.5)
    args = parser.parse_args()
    work = args.workdir.resolve(); work.mkdir(parents=True, exist_ok=True)
    lock = (work / "pipeline.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = read_config("experiment.json")
    validate_config(config)
    status = {"pid": os.getpid(), "config_sha256": digest(config), "workdir": str(work),
              "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "started_unix": time.time()}

    def update(phase, **extra):
        status.update(phase=phase, updated_unix=time.time(), **extra)
        write_json(work / "pipeline_status.json", status)
        print(json.dumps(status), flush=True)

    def session_alive(name):
        return subprocess.run(["tmux", "has-session", "-t", name], capture_output=True).returncode == 0

    def run(module, options, label):
        command = [config["training_python"], "-u", "-m", f"experiments.robotwin.scripts.{module}", *map(str, options)]
        update(label, command=command)
        with (work / f"{label}.log").open("a") as log:
            child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            update(label, child_pid=child.pid)
            try:
                while child.poll() is None:
                    time.sleep(20)
                    update(label, child_pid=child.pid)
            except BaseException:
                os.killpg(child.pid, signal.SIGTERM)
                try: child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL); child.wait()
                raise
        append_json(work / "stages.jsonl", {"stage": label, "exit_code": child.returncode, "updated_unix": time.time()})
        if child.returncode:
            raise RuntimeError(f"{label} failed with code {child.returncode}; see {label}.log")

    try:
        robotwin = ROOT / config["agentic_root"] / "third_party/RoboTwin"
        revision = subprocess.check_output(["git", "-C", str(robotwin), "rev-parse", "HEAD"], text=True).strip()
        if revision != config["robotwin_commit"]:
            raise ValueError("RoboTwin revision mismatch")
        assets = read_config("assets.json")
        for member in assets["members"]:
            if sha256(robotwin / "assets" / member["path"]) != member["sha256"]:
                raise ValueError(f"Asset checksum mismatch: {member['path']}")
        provenance = {"config": config, "assets": assets, "robotwin_commit": revision,
                      "code": {str(p.relative_to(EXP)): sha256(p) for directory in ("scripts", "configs")
                               for p in sorted((EXP / directory).glob("*")) if p.is_file()},
                      "native_source": {name: sha256(robotwin / name) for name in (
                          "envs/_base_task.py", "envs/place_empty_cup.py", "envs/robot/robot.py",
                          "envs/utils/pkl2hdf5.py", "data/decode_image_bit.py")},
                      "lerobot_source": {name: sha256(ROOT / config["lerobot_source"] / name) for name in (
                          "lerobot/policies/dinoact/modeling_dinoact.py", "lerobot/policies/dinoact/configuration_dinoact.py")},
                      "backbone": {name: sha256(ROOT / config["backbone"] / name)
                                   for name in ("config.json", "model.safetensors")}}
        provenance_path = work / "provenance.json"
        if provenance_path.exists() and json.loads(provenance_path.read_text()) != provenance:
            raise ValueError("Pipeline source or artifact changed since launch; audit before resuming")
        write_json(provenance_path, provenance)
        source = work / "data/native/dataset.json"
        scenes = work / "initial_states.json"
        while True:
            manifest = json.loads(source.read_text()) if source.exists() else {}
            count = len(manifest.get("episodes", []))
            done = count == config["training"]["successful_demonstrations"] and manifest.get("status") == "complete"
            freeze_done = scenes.exists()
            update("waiting_for_data", accepted_demonstrations=count, target_demonstrations=config["training"]["successful_demonstrations"],
                   frozen_scenes_ready=freeze_done)
            if done and freeze_done:
                frozen = json.loads(scenes.read_text())
                if manifest["config_sha256"] != digest(config) or frozen["config_sha256"] != digest(config):
                    raise ValueError("Collection/frozen scene configuration mismatch")
                if len(frozen["scenes"]) != config["evaluation"]["scene_count"]:
                    raise ValueError("Incomplete frozen scene set")
                if not session_alive(args.collection_session) and not session_alive(args.freeze_session):
                    break
            if not done and not session_alive(args.collection_session):
                raise RuntimeError("Collector stopped before all demonstrations completed; see collection.log")
            if not freeze_done and not session_alive(args.freeze_session):
                raise RuntimeError("Scene freezer stopped without final manifest; see freeze.log")
            time.sleep(30)
        cache = work / "data/cache"
        for name, expected_hash in provenance["code"].items():
            if sha256(EXP / name) != expected_hash:
                raise RuntimeError(f"Source changed while waiting for data: {name}")
        run("prepare_data", ["--collection", source, "--output", cache], "prepare")
        # This is only a scheduling check; the CUDA allocator also has a hard cap.
        while True:
            free = float(subprocess.check_output(["nvidia-smi", "-i", status["gpu"],
                         "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip()) / 1024
            if free >= args.max_cuda_memory_gib:
                break
            update("waiting_for_gpu_memory", free_gib=free, required_gib=args.max_cuda_memory_gib)
            time.sleep(30)
        smoke = work / "checks/real_batch64"
        if not (smoke / "smoke_complete.json").exists():
            if smoke.exists() and any(smoke.iterdir()):
                smoke.rename(smoke.with_name(f"real_batch64_failed_{int(time.time())}"))
            run("train", ["--cache", cache, "--output", smoke, "--smoke-steps", 4,
                          "--max-cuda-memory-gib", args.max_cuda_memory_gib], "real_batch64")
        diagnostic = work / "checks/closed_loop"
        if not (diagnostic / "summary.json").exists():
            run("evaluate", ["--scenes", scenes, "--initial-model", "--statistics", smoke / "statistics.json",
                             "--output", diagnostic, "--scene-count", 1, "--conditions", "clean", "lens_dirt_s3_head_only",
                             "--diagnostic-max-commands", 2], "closed_loop_check")
        training = work / "runs/B_lowrank_seed42"
        if not (training / "final.pt").exists():
            options = ["--cache", cache, "--output", training, "--max-cuda-memory-gib", args.max_cuda_memory_gib]
            if (training / "latest.pt").exists():
                options.append("--resume")
            elif training.exists() and any(training.iterdir()):
                training.rename(training.with_name(f"B_failed_before_epoch1_{int(time.time())}"))
            run("train", options, "training")
        run("evaluate", ["--scenes", scenes, "--checkpoint", training / "final.pt", "--output", work / "evaluation"], "evaluation")
        update("complete", child_pid=None)
    except BaseException as error:
        update("failed", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
