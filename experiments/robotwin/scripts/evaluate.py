"""管理策略/仿真进程，断点续评，按固定初态成组配对统计。"""

import argparse
import json
import math
import os
import secrets
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .io_utils import sha256, write_json
from .protocol import ROOT, conditions, digest, read_config


def summarize(output, scenes, selected, config):
    values = np.empty((len(scenes), len(selected)), dtype=float)
    rows = []
    timing = []
    for j, condition in enumerate(selected):
        for i, scene in enumerate(scenes):
            outcome = json.loads((output / condition["id"] / str(scene["seed"]) / "outcome.json").read_text())
            if outcome["status"] != "valid" or outcome["diagnostic"]:
                raise ValueError("Incomplete/diagnostic result cannot enter the formal summary")
            values[i, j] = outcome["success"]
            timing.append((j, outcome))
    rng = np.random.default_rng(config["evaluation"]["bootstrap_seed"])
    indices = rng.integers(0, len(scenes), size=(config["evaluation"]["bootstrap_replicates"], len(scenes)))
    means = values[indices].mean(axis=1)
    clean = next(i for i, c in enumerate(selected) if c["id"] in ("clean", "original"))
    for j, condition in enumerate(selected):
        n, p, z = len(scenes), float(values[:, j].mean()), 1.959963984540054
        center = (p + z*z/(2*n)) / (1 + z*z/n)
        half = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1+z*z/n)
        delta = (means[:, j] - means[:, clean]) * 100
        outcomes = [o for column, o in timing if column == j]
        successful = [o for o in outcomes if o["success"]]
        rows.append({"condition": condition["id"], "successes": int(values[:, j].sum()), "episodes": n,
                     "success_rate": p, "wilson_95": [center-half, center+half],
                     "delta_clean_pp": float((p-values[:, clean].mean())*100),
                     "paired_delta_95_pp": np.quantile(delta, [.025, .975]).tolist(),
                     "mean_commands": float(np.mean([o["commands"] for o in outcomes])),
                     "mean_wall_seconds": float(np.mean([o["wall_seconds"] for o in outcomes])),
                     "mean_simulation_seconds": float(np.mean([o["simulation_seconds"] for o in outcomes])),
                     "successful_mean_simulation_seconds": float(np.mean([o["simulation_seconds"] for o in successful])) if successful else None})
    macro = {}
    for scope in ("head_only", "all_cameras", "native_scene"):
        ids = [j for j, c in enumerate(selected) if c["scope"] == scope]
        if ids:
            macro[scope] = {"success_rate": float(values[:, ids].mean()),
                            "bootstrap_95": np.quantile(means[:, ids].mean(axis=1), [.025, .975]).tolist()}
    return {"status": "complete", "scene_count": len(scenes), "rollouts": int(values.size),
            "conditions": rows, "corrupt_macro": macro, "training_seeds": [config["training"]["seed"]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--statistics", type=Path)
    parser.add_argument("--initial-model", action="store_true")
    parser.add_argument("--diagnostic-policy-device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--diagnostic-max-commands", type=int)
    parser.add_argument("--scene-count", type=int)
    parser.add_argument("--conditions", nargs="+")
    parser.add_argument("--native-plan", type=Path)
    args = parser.parse_args()
    if args.initial_model and not args.diagnostic_max_commands:
        parser.error("Initial model is diagnostic only")
    if bool(args.checkpoint) == args.initial_model or (args.initial_model and not args.statistics):
        parser.error("Specify a checkpoint, or --initial-model with --statistics")
    if not args.diagnostic_max_commands and (args.scene_count or args.conditions):
        parser.error("Formal evaluation requires the complete scene/condition matrix")
    if args.diagnostic_policy_device == "cpu" and not args.initial_model:
        parser.error("CPU inference is only supported for initial-model diagnostics")
    config = read_config("experiment.json")
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    frozen = json.loads(args.scenes.read_text())
    if frozen["config_sha256"] != digest(config):
        raise ValueError("Frozen scene configuration mismatch")
    scenes = frozen["scenes"]
    expected_seeds = list(range(config["evaluation"]["scene_seed_start"], config["evaluation"]["scene_seed_start"] + config["evaluation"]["scene_count"]))
    if not args.diagnostic_max_commands and [s["seed"] for s in scenes] != expected_seeds:
        raise ValueError("Formal evaluation requires all predefined scene seeds in order")
    if args.scene_count:
        scenes = scenes[:args.scene_count]
    available = conditions(read_config("corruptions.json"))
    native_plan = json.loads(args.native_plan.read_text()) if args.native_plan else None
    if native_plan:
        from .native_background import native_conditions
        available = native_conditions(native_plan)
    selected = [c for c in available if not args.conditions or c["id"] in args.conditions]
    if not selected or (args.conditions and set(args.conditions) != {c["id"] for c in selected}):
        raise ValueError("Unknown or empty condition set")
    temp = Path(os.environ.get("TMPDIR", "/tmp")) / f"robotwin-b-ipc-{os.getpid()}"
    temp.mkdir(mode=0o700)
    auth = temp / "auth"; auth.write_bytes(secrets.token_bytes(32)); auth.chmod(0o600)
    address, ready = str(temp / "policy.sock"), temp / "ready.json"
    server_args = [sys.executable, "-u", "-m", "experiments.robotwin.scripts.policy_server", "--address", address,
                   "--auth-file", str(auth), "--ready", str(ready), "--device", args.diagnostic_policy_device]
    if args.native_plan:
        server_args += ['--native-plan', str(args.native_plan.resolve())]
    if args.initial_model:
        server_args += ["--initial-model", "--statistics", str(args.statistics.resolve())]
        checkpoint_hash = "untrained-diagnostic"
    else:
        server_args += ["--checkpoint", str(args.checkpoint.resolve())]
        checkpoint_hash = sha256(args.checkpoint)
    signature = {"config": config, "checkpoint_sha256": checkpoint_hash, "scene_sha256": sha256(args.scenes),
                 "conditions": selected, "diagnostic_max_commands": args.diagnostic_max_commands,
                 "policy_device": args.diagnostic_policy_device,
                 "scene_seeds": [s["seed"] for s in scenes], "corruption_sha256": digest(read_config("corruptions.json")),
                 "code_sha256": {name: sha256(Path(__file__).with_name(name))
                                  for name in ("rollout.py", "policy_server.py", "corruptions.py", "observations.py", "model.py", "backend.py")}}
    if native_plan:
        signature['native_background_plan'] = native_plan
        signature['code_sha256']['native_background.py'] = sha256(Path(__file__).with_name('native_background.py'))
    signature_path = output / "evaluation_config.json"
    if signature_path.exists() and json.loads(signature_path.read_text()) != signature:
        raise ValueError("Existing evaluation differs in checkpoint, scenes, conditions, or code")
    write_json(signature_path, signature)
    with (output / "policy.log").open("a") as server_log:
        server = subprocess.Popen(server_args, cwd=ROOT, stdout=server_log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 120
            while not ready.exists():
                if server.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("Policy server failed to start; see policy.log")
                time.sleep(.2)
            for i, scene in enumerate(scenes):
                command = [config["simulation_python"], "-u", "-m", "experiments.robotwin.scripts.rollout",
                           "--scenes", str(args.scenes.resolve()), "--seed", str(scene["seed"]), "--output", str(output),
                           "--address", address, "--auth-file", str(auth), "--checkpoint-sha256", checkpoint_hash]
                if args.conditions: command += ["--conditions", *args.conditions]
                if args.native_plan: command += ['--native-plan', str(args.native_plan.resolve())]
                if args.diagnostic_max_commands: command += ["--diagnostic-max-commands", str(args.diagnostic_max_commands)]
                simulation_env = os.environ.copy()
                if simulation_env.get("TORCH_EXTENSIONS_DIR"):
                    simulation_env["TORCH_EXTENSIONS_DIR"] = str(Path(simulation_env["TORCH_EXTENSIONS_DIR"]).with_name("robotwin"))
                for attempt in range(3):
                    with (output / f"scene_{scene['seed']}_worker_{attempt}.log").open("a") as log:
                        worker = subprocess.Popen(command, cwd=ROOT, env=simulation_env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                        try:
                            code = worker.wait(timeout=7200)
                        except BaseException:
                            os.killpg(worker.pid, signal.SIGTERM)
                            try: worker.wait(timeout=10)
                            except subprocess.TimeoutExpired:
                                os.killpg(worker.pid, signal.SIGKILL); worker.wait()
                            raise
                    if code == 0:
                        break
                    if server.poll() is not None:
                        raise RuntimeError("Policy server exited during evaluation")
                else:
                    raise RuntimeError(f"Scene {scene['seed']} failed three infrastructure attempts")
                write_json(output / "status.json", {"status": "evaluating", "scenes_completed": i + 1,
                                                    "scenes_total": len(scenes), "updated_unix": time.time()})
            result = {"status": "diagnostic_complete", "scenes": len(scenes), "conditions": len(selected)} if args.diagnostic_max_commands else summarize(output, scenes, selected, config)
            write_json(output / "summary.json", result)
            write_json(output / "status.json", {"status": result["status"], "updated_unix": time.time()})
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try: server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL); server.wait()
            for path in temp.iterdir(): path.unlink()
            temp.rmdir()


if __name__ == "__main__":
    main()
