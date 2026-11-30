"""在独立进程监督原生 collector，防止 Vulkan/CUDA C++ 调用挂起无限阻塞。"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from .io_utils import append_json, write_json
from .protocol import ROOT


def stop(child):
    if child.poll() is not None:
        return
    os.killpg(child.pid, signal.SIGTERM)
    try:
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--wait-for-scenes", type=Path)
    parser.add_argument("--freeze-session", default="lowrank-cup-freeze")
    parser.add_argument("--stall-seconds", type=int, default=600)
    parser.add_argument("--max-restarts", type=int, default=3)
    args = parser.parse_args()
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    status_path = output / "watchdog_status.json"
    while args.wait_for_scenes:
        alive = subprocess.run(["tmux", "has-session", "-t", args.freeze_session], capture_output=True).returncode == 0
        if not alive:
            if not args.wait_for_scenes.exists():
                raise RuntimeError("Freezer stopped before writing scenes; inspect freeze.log")
            break
        write_json(status_path, {"phase": "waiting_for_freeze", "updated_unix": time.time(), "pid": os.getpid()})
        time.sleep(10)
    manifest_path = output / "dataset.json"
    for attempt in range(args.max_restarts + 1):
        current = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        if current.get("status") == "complete" and len(current.get("episodes", [])) == args.episodes:
            write_json(status_path, {"phase": "complete", "updated_unix": time.time()})
            return
        # Preserve unfinished artifacts before retrying the same seed. Never skip an
        # infrastructure-failed seed or alter already admitted demonstrations.
        seed = current.get("next_seed", 0)
        pending = output / "attempts" / f"seed_{seed:06d}"
        if pending.exists():
            archive = output / "interrupted"; archive.mkdir(exist_ok=True)
            pending.rename(archive / f"seed_{seed:06d}_{time.time_ns()}")
        command = [sys.executable, "-u", "-m", "experiments.robotwin.scripts.collect", "--output", str(output),
                   "--episodes", str(args.episodes)]
        progress = manifest_path.stat().st_mtime_ns if manifest_path.exists() else 0
        last_change = time.monotonic()
        stalled = False
        with args.log.open("a") as log:
            child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                while child.poll() is None:
                    time.sleep(10)
                    changed = manifest_path.stat().st_mtime_ns if manifest_path.exists() else 0
                    if changed != progress:
                        progress, last_change = changed, time.monotonic()
                    age = time.monotonic() - last_change
                    write_json(status_path, {"phase": "collecting", "pid": os.getpid(), "child_pid": child.pid,
                                             "restart": attempt, "seconds_since_progress": age, "updated_unix": time.time()})
                    if age > args.stall_seconds:
                        stalled = True
                        stop(child)
                        break
            finally:
                stop(child)
        record = {"restart": attempt, "seed_at_start": seed, "exit_code": child.returncode,
                  "stalled": stalled, "updated_unix": time.time()}
        append_json(output / "collector_restarts.jsonl", record)
        if child.returncode == 0:
            complete = json.loads(manifest_path.read_text())
            if complete.get("status") != "complete" or len(complete["episodes"]) != args.episodes:
                raise RuntimeError("Collector exited zero without the full requested dataset")
            write_json(status_path, {"phase": "complete", **record})
            return
    write_json(status_path, {"phase": "failed", "updated_unix": time.time(), "reason": "restart budget exhausted"})
    raise RuntimeError("Collector restart budget exhausted; inspect attempts and collection.log")


if __name__ == "__main__":
    main()
