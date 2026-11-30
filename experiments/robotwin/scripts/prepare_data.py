"""校验原生 HDF5、解码三相机、统计所有训练帧；没有 validation 分支。"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from .io_utils import sha256, write_json
from .observations import ObservationAdapter
from .protocol import read_config

FIELDS = ("left_arm_joint_states", "left_ee_joint_states", "right_arm_joint_states", "right_ee_joint_states")
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


def prepare(config, source, output, expected_episodes=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    manifest = json.loads(source.read_text())
    expected = expected_episodes or config["training"]["successful_demonstrations"]
    if manifest.get("status") != "complete" or manifest["task"] != config["task"] or len(manifest["episodes"]) != expected:
        raise ValueError("Source collection is incomplete, wrong task, or wrong episode count")
    if len({e["seed"] for e in manifest["episodes"]}) != expected:
        raise ValueError("Duplicate source scene seeds")
    test_seeds = range(config["evaluation"]["scene_seed_start"], config["evaluation"]["scene_seed_start"] + config["evaluation"]["scene_count"])
    if any(e["seed"] in test_seeds for e in manifest["episodes"]):
        raise ValueError("Train/test scene seed overlap")
    source_hash = sha256(source)
    if (output / "manifest.json").exists():
        existing = json.loads((output / "manifest.json").read_text())
        if existing["source_manifest_sha256"] != source_hash:
            raise ValueError("Existing cache is from another collection")
        for name, record in existing["files"].items():
            if sha256(output / name) != record["sha256"]:
                raise ValueError("Existing cache checksum mismatch")
        return existing
    output.mkdir(parents=True, exist_ok=True)
    count = sum(e["frames"] for e in manifest["episodes"])
    size = config["model"]["image_size"]
    shapes = {"rgb": (count, 3, size, size, 3), "state": (count, 14), "action": (count, 14), "episode_end": (count,)}
    arrays = {name: np.lib.format.open_memmap(output / f"{name}.npy", mode="w+", shape=shape,
              dtype=np.uint8 if name == "rgb" else np.int64 if name == "episode_end" else np.float32)
              for name, shape in shapes.items()}
    dummy = {f"{key}_{stat}": [value] * 14 for key in ("state", "action") for stat, value in (("mean", 0.), ("std", 1.))}
    adapter = ObservationAdapter(config, dummy)
    sums = {key: np.zeros(14, np.float64) for key in ("state", "action")}
    squares = {key: np.zeros(14, np.float64) for key in sums}
    episodes, offset = [], 0
    for entry in manifest["episodes"]:
        path = source.parent / entry["path"]
        if not entry.get("expert_native_success") or sha256(path) != entry["sha256"]:
            raise ValueError("Unverified or modified expert demonstration")
        stop = offset + entry["frames"]
        with h5py.File(path, "r") as data:
            for key in ("state", "action"):
                values = np.concatenate([data[f"{key}/{field}"][:] for field in FIELDS], axis=1)
                if values.shape != (entry["frames"], 14) or not np.isfinite(values).all():
                    raise ValueError("Invalid state/action alignment")
                arrays[key][offset:stop] = values
                sums[key] += values.astype(np.float64).sum(axis=0)
                squares[key] += np.square(values.astype(np.float64)).sum(axis=0)
            for i, camera in enumerate(CAMERAS):
                encoded = data[f"vision/{camera}/colors"]
                if len(encoded) != entry["frames"]:
                    raise ValueError("RGB not aligned to source state")
                for j, frame in enumerate(encoded):
                    arrays["rgb"][offset + j, i] = adapter.decode_training_frame(frame)
        arrays["episode_end"][offset:stop] = stop
        episodes.append({**entry, "start": offset, "stop": stop})
        offset = stop
        write_json(output / "prepare_status.json", {"episodes_completed": len(episodes), "episodes_total": expected,
                                                   "frames_completed": offset, "frames_total": count})
        print(f"Prepared {len(episodes)}/{expected}: {offset}/{count} frames", flush=True)
    statistics = {}
    for key in sums:
        mean = sums[key] / count
        variance = np.maximum(squares[key] / count - mean ** 2, 0)
        statistics[f"{key}_mean"] = mean.tolist()
        statistics[f"{key}_std"] = np.maximum(np.sqrt(variance), config["training"]["std_floor"]).tolist()
    for array in arrays.values():
        array.flush()
    result = {"version": "native-cup-cache-v1", "split": "train_only", "frames": count,
              "episodes": episodes, "statistics": statistics, "source_manifest_sha256": source_hash,
              "source_manifest": str(source), "image_size": size, "cameras": list(config["cameras"]),
              "action_semantics": "next_recorded_native_drive_target_and_normalized_gripper_no_second_shift",
              "files": {f"{name}.npy": {"sha256": sha256(output / f"{name}.npy"), "shape": list(shape)}
                        for name, shape in shapes.items()}}
    write_json(output / "manifest.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(read_config("experiment.json"), args.collection, args.output)
    print(json.dumps({"frames": result["frames"], "episodes": len(result["episodes"]), "split": result["split"]}))


if __name__ == "__main__":
    main()
