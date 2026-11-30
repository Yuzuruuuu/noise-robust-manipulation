"""Convert the checksum-pinned Push-T demonstrations to local LeRobot v3 datasets.

Run with .venv/bin/python. RGB images are stored losslessly in Parquet;
the two-dimensional state/action values retain their original pixel units.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "cache/huggingface-lerobot"))
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

SOURCE_URL = "https://huggingface.co/datasets/gaoyuezhou/patch-policy-datasets/resolve/main/pusht_dataset.zip"
RAW = ROOT / "data/pusht_dataset"
OUTPUT = ROOT / "data/pusht_lerobot"
IMAGE_KEY = "observation.images.top"
FPS = 10
TASK = "Push the T-shaped block onto the green target."
FEATURES = {
    IMAGE_KEY: {"dtype": "image", "shape": (224, 224, 3),
                "names": ["height", "width", "channels"]},
    "observation.state": {"dtype": "float32", "shape": (2,),
                          "names": ["agent_x", "agent_y"]},
    "action": {"dtype": "float32", "shape": (2,),
               "names": ["target_x", "target_y"]},
}


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def ensure_source():
    archive = ROOT / "data/pusht_dataset.zip"
    expected = json.loads((ROOT / "configs/pusht_assets.json").read_text())["data/pusht_dataset.zip"]
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        partial = archive.with_suffix(".zip.partial")
        with urllib.request.urlopen(SOURCE_URL, timeout=120) as response, partial.open("wb") as stream:
            for block in iter(lambda: response.read(1024 * 1024), b""):
                stream.write(block)
        if sha256(partial) != expected:
            raise ValueError("Downloaded dataset does not match configs/pusht_assets.json")
        partial.rename(archive)
    if sha256(archive) != expected:
        raise ValueError("Dataset archive checksum mismatch")
    # Extraction verifies ZIP CRCs. Existing source files are never silently replaced.
    with zipfile.ZipFile(archive) as source:
        for entry in source.infolist():
            target = (archive.parent / entry.filename).resolve()
            if not target.is_relative_to(archive.parent.resolve()):
                raise ValueError(f"Unsafe archive path: {entry.filename}")
            if (entry.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"Unexpected symlink: {entry.filename}")
        if not RAW.exists():
            source.extractall(archive.parent)
        for entry in source.infolist():
            if not entry.is_dir():
                path = archive.parent / entry.filename
                if not path.is_file() or path.stat().st_size != entry.file_size:
                    raise ValueError(f"Incomplete source file: {path}")
    return expected


def load_source():
    states = torch.load(RAW / "states.pth", map_location="cpu", weights_only=True).numpy()
    actions = torch.load(RAW / "abs_actions.pth", map_location="cpu", weights_only=True).numpy()
    relative = torch.load(RAW / "rel_actions.pth", map_location="cpu", weights_only=True).numpy()
    # This small NumPy-scalar pickle belongs to the checksum-verified source archive.
    with (RAW / "seq_lengths.pkl").open("rb") as stream:
        lengths = [int(value) for value in pickle.load(stream)]
    assert states.shape == (206, 246, 5) and states.dtype == np.float32
    assert actions.shape == relative.shape == (206, 246, 2)
    assert actions.dtype == relative.dtype == np.float32
    assert len(lengths) == 206 and sum(lengths) == 25650
    for episode, length in enumerate(lengths):
        assert 0 < length <= states.shape[1]
        assert np.isfinite(states[episode, :length]).all()
        assert np.isfinite(actions[episode, :length]).all()
        np.testing.assert_allclose(
            actions[episode, :length] - states[episode, :length, :2],
            relative[episode, :length], rtol=0, atol=1e-5,
        )
    expected_files = {f"episode_{episode:03d}.pth" for episode in range(206)}
    assert {path.name for path in (RAW / "obses").glob("*.pth")} == expected_files
    split = json.loads((ROOT / "configs/trajectory_split.json").read_text())
    train, validation = split["train"], split["development"]
    assert len(train) == 185 and len(validation) == 21
    assert len(set(train)) == 185 and len(set(validation)) == 21
    assert not set(train) & set(validation)
    assert set(train) | set(validation) == set(range(206))
    return states, actions, lengths, {"train": train, "validation": validation}


def read_images(episode, length):
    images = torch.load(RAW / "obses" / f"episode_{episode:03d}.pth",
                        map_location="cpu", weights_only=True)
    assert images.dtype == torch.uint8 and tuple(images.shape) == (length, 224, 224, 3)
    return images.numpy()


def convert_split(name, episodes, states, actions, lengths, source_hash):
    destination = OUTPUT / name
    identity = {
        "format": "pusht-to-lerobot-v1",
        "archive_sha256": source_hash,
        "trajectory_split_sha256": sha256(ROOT / "configs/trajectory_split.json"),
        "source_episode_ids": episodes,
        "repo_id": f"local/pusht_act_{name}",
    }
    if destination.exists():
        metadata = json.loads((destination / "meta/source_mapping.json").read_text())
        if any(metadata.get(key) != value for key, value in identity.items()):
            raise ValueError(f"Existing dataset has different inputs: {destination}")
        print(f"Reusing completed split: {name}", flush=True)
        return metadata
    staging = OUTPUT / f".{name}.preparing"
    if staging.exists():
        raise FileExistsError(f"Incomplete conversion exists; inspect before removing or moving: {staging}")
    dataset = LeRobotDataset.create(
        repo_id=identity["repo_id"], root=staging, fps=FPS, robot_type="pusht",
        features=FEATURES, use_videos=False, video_backend="pyav", image_writer_threads=4,
    )
    episode_map = []
    try:
        for local_id, source_id in enumerate(episodes):
            length = lengths[source_id]
            images = read_images(source_id, length)
            for frame_id in range(length):
                dataset.add_frame({
                    IMAGE_KEY: images[frame_id],
                    "observation.state": states[source_id, frame_id, :2].copy(),
                    "action": actions[source_id, frame_id].copy(),
                    "task": TASK,
                })
            dataset.save_episode()
            episode_map.append({"episode_index": local_id, "source_episode_index": source_id,
                                "length": length})
            if (local_id + 1) % 10 == 0 or local_id + 1 == len(episodes):
                print(f"{name}: {local_id + 1}/{len(episodes)} episodes saved", flush=True)
    finally:
        dataset.finalize()
    metadata = {
        **identity, "total_episodes": len(episodes),
        "total_frames": sum(lengths[i] for i in episodes), "episodes": episode_map,
        "fps": FPS, "source_url": SOURCE_URL,
        "storage": "Lossless PNG RGB embedded in LeRobot v3.0 Parquet",
        "observation_state": "states.pth[..., :2]: agent x/y in the 512x512 workspace",
        "action": "abs_actions.pth: target agent x/y in the 512x512 workspace",
        "alignment": "Original observation[t], state[t], action[t]; no shift or resampling",
        "normalization": "LeRobot statistics are computed independently per split",
        "object_pose": "states.pth[..., 2:5] retained only in the original source files",
        "preparation_script_sha256": sha256(Path(__file__)),
    }
    write_json(staging / "meta/source_mapping.json", metadata)
    staging.rename(destination)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    source_hash = ensure_source()
    states, actions, lengths, splits = load_source()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    results = {}
    if not args.audit_only:
        for name, episodes in splits.items():
            results[name] = convert_split(name, episodes, states, actions, lengths, source_hash)
    else:
        for episode, length in enumerate(lengths):
            read_images(episode, length)
    report = {
        "source_url": SOURCE_URL, "source_archive_sha256": source_hash,
        "source_episodes": len(lengths), "source_frames": sum(lengths),
        "split_disjoint": True, "image_shape_hwc": [224, 224, 3],
        "splits": {name: {"episodes": len(ids), "frames": sum(lengths[i] for i in ids),
                           "path": str((OUTPUT / name).relative_to(ROOT))}
                   for name, ids in splits.items()},
        "conversion_complete": bool(results),
    }
    write_json(ROOT / "logs/dataset_preparation/source_audit.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
