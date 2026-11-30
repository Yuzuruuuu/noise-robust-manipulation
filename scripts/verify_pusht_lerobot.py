"""Verify every converted frame and DINOv3 + ACT forward/backward, without training."""
import argparse
import importlib.metadata
from io import BytesIO
import json
from pathlib import Path

from prepare_pusht_lerobot import (
    FPS, IMAGE_KEY, OUTPUT, ROOT, ensure_source, load_source, read_images, sha256, write_json,
)
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import torch
from torch.utils.data import default_collate
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def check_split(name, episodes, states, actions, lengths):
    root = OUTPUT / name
    mapping = json.loads((root / "meta/source_mapping.json").read_text())
    assert mapping["source_episode_ids"] == episodes
    expected_count = sum(lengths[i] for i in episodes)
    count, current_episode = 0, -1
    images = None
    previous_local_episode, previous_frame = -1, -1
    for path in sorted((root / "data").glob("*/*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
            for row in batch.to_pylist():
                local_id, frame_id = row["episode_index"], row["frame_index"]
                source_id = episodes[local_id]
                assert row["index"] == count
                if local_id != previous_local_episode:
                    assert local_id == previous_local_episode + 1 and frame_id == 0
                    if previous_local_episode >= 0:
                        assert previous_frame + 1 == lengths[episodes[previous_local_episode]]
                else:
                    assert frame_id == previous_frame + 1
                if source_id != current_episode:
                    images = read_images(source_id, lengths[source_id])
                    current_episode = source_id
                assert abs(row["timestamp"] - frame_id / FPS) < 1e-5
                np.testing.assert_array_equal(row["observation.state"], states[source_id, frame_id, :2])
                np.testing.assert_array_equal(row["action"], actions[source_id, frame_id])
                assert row["task_index"] == 0
                # Decode the embedded PNG instead of trusting the metadata or file count.
                encoded = row[IMAGE_KEY]["bytes"]
                assert encoded and encoded.startswith(b"\x89PNG\r\n\x1a\n")
                with Image.open(BytesIO(encoded)) as image:
                    np.testing.assert_array_equal(np.asarray(image.convert("RGB")), images[frame_id])
                previous_local_episode, previous_frame = local_id, frame_id
                count += 1
    assert count == expected_count
    assert previous_local_episode == len(episodes) - 1
    assert previous_frame + 1 == lengths[episodes[-1]]
    print(f"{name}: all {count} RGB/state/action frames match source exactly", flush=True)

    dataset = LeRobotDataset(mapping["repo_id"], root=root, video_backend="pyav",
                             delta_timestamps={"action": [i / FPS for i in range(100)]})
    assert len(dataset) == expected_count
    assert dataset.num_episodes == len(episodes)
    offset, boundary_checks = 0, 0
    for source_id in episodes:
        length = lengths[source_id]
        for frame_id in sorted({0, length // 2, length - 1}):
            sample = dataset[offset + frame_id]
            assert tuple(sample[IMAGE_KEY].shape) == (3, 224, 224)
            assert sample[IMAGE_KEY].dtype == torch.float32
            assert 0 <= sample[IMAGE_KEY].min() <= sample[IMAGE_KEY].max() <= 1
            np.testing.assert_array_equal(sample["observation.state"].numpy(),
                                          states[source_id, frame_id, :2])
            indices = np.minimum(frame_id + np.arange(100), length - 1)
            np.testing.assert_array_equal(sample["action"].numpy(), actions[source_id, indices])
            np.testing.assert_array_equal(sample["action_is_pad"].numpy(),
                                          frame_id + np.arange(100) >= length)
            boundary_checks += 1
        offset += length

    stats_errors = {}
    for key, values in [("observation.state", states[:, :, :2]), ("action", actions)]:
        original = np.concatenate([values[i, :lengths[i]] for i in episodes]).astype(np.float64)
        stats = dataset.meta.stats[key]
        for statistic, expected in [("mean", original.mean(0)), ("std", original.std(0)),
                                    ("min", original.min(0)), ("max", original.max(0))]:
            actual = np.asarray(stats[statistic])
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-3)
            stats_errors[f"{key}.{statistic}"] = float(np.max(np.abs(actual - expected)))
        assert int(np.asarray(stats["count"]).reshape(-1)[0]) == expected_count
    print(f"{name}: {boundary_checks} ACT action-window checks and split-only stats passed", flush=True)
    return dataset, {
        "episodes": len(episodes), "frames": count, "all_rgb_pixels_exact": True,
        "all_states_and_actions_exact": True, "frame_order_and_timestamps_valid": True,
        "action_chunk_size": 100, "action_window_checks": boundary_checks,
        "action_padding_never_crosses_episodes": True,
        "statistics_use_only_this_split": True, "statistics_max_absolute_errors": stats_errors,
    }


def check_dinoact(train_dataset, validation_dataset, device):
    import lerobot
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.datasets.factory import IMAGENET_STATS, make_dataset
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from lerobot.processor import NormalizerProcessorStep

    assert Path(lerobot.__file__).resolve().is_relative_to(ROOT / "third_party/lerobot")
    assets = json.loads((ROOT / "configs/dinov3_assets.json").read_text())
    weights = ROOT / assets["local_path"]
    for name, entry in assets["files"].items():
        assert sha256(weights / name) == entry["sha256"]

    # Use the same configuration, dataset factory and processors as the real trainer.
    cfg = TrainPipelineConfig.from_pretrained(ROOT / "configs/pusht_dinoact.json")
    cfg.dataset.root = str(ROOT / cfg.dataset.root)
    cfg.policy.dinov3_model_id = str(weights)
    cfg.policy.device = device
    assert cfg.policy.type == "dinoact" and cfg.dataset.use_imagenet_stats
    assert not cfg.policy.use_rot6d_chordal_loss
    dataset = make_dataset(cfg)
    assert len(dataset) == len(train_dataset)
    for key in ("observation.state", "action"):
        for stat in ("mean", "std"):
            np.testing.assert_array_equal(dataset.meta.stats[key][stat], train_dataset.meta.stats[key][stat])

    torch.manual_seed(42)
    policy = make_policy(cfg.policy, ds_meta=dataset.meta).train()
    preprocess, postprocess = make_pre_post_processors(cfg.policy, dataset_stats=dataset.meta.stats)
    normalizer = next(step for step in preprocess.steps if isinstance(step, NormalizerProcessorStep))
    batch = default_collate([dataset[0], dataset[len(dataset) - 1]])
    processed = preprocess(batch)
    mean = torch.tensor(IMAGENET_STATS["mean"], device=device)
    std = torch.tensor(IMAGENET_STATS["std"], device=device)
    torch.testing.assert_close(processed[IMAGE_KEY], (batch[IMAGE_KEY].to(device) - mean) / (std + normalizer.eps))

    # The backbone must actually contain the pretrained checkpoint, not random fallback weights.
    from safetensors.torch import load_file
    checkpoint = load_file(str(weights / "model.safetensors"))
    backbone_state = policy.model.backbone.model.state_dict()
    assert checkpoint.keys() == backbone_state.keys()
    for key, value in checkpoint.items():
        torch.testing.assert_close(backbone_state[key].cpu(), value, rtol=0, atol=0)
    del checkpoint, backbone_state

    loss, metrics = policy(processed)
    assert torch.isfinite(loss)
    loss.backward()
    gradients = [p.grad for p in policy.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(grad).all() for grad in gradients)
    assert any(torch.count_nonzero(grad) > 0 for grad in gradients)
    backbone_gradients = [p.grad for p in policy.model.backbone.parameters() if p.grad is not None]
    assert backbone_gradients and any(torch.count_nonzero(grad) > 0 for grad in backbone_gradients)
    policy.zero_grad(set_to_none=True)

    # Validation observations use the training processors, including action unnormalization.
    val_batch = default_collate([validation_dataset[0], validation_dataset[len(validation_dataset) - 1]])
    val_batch.pop("action")
    val_batch.pop("action_is_pad", None)
    val_processed = preprocess(val_batch)
    with torch.inference_mode():
        predicted = policy.predict_action_chunk(val_processed)
        assert tuple(predicted.shape) == (2, 100, 2) and torch.isfinite(predicted).all()
        policy.reset()
        action = postprocess(policy.select_action(val_processed))
        assert tuple(action.shape) == (2, 2) and torch.isfinite(action).all()
        action_mean = torch.as_tensor(dataset.meta.stats["action"]["mean"], dtype=action.dtype)
        action_std = torch.as_tensor(dataset.meta.stats["action"]["std"], dtype=action.dtype)
        torch.testing.assert_close(action, predicted[:, 0].cpu() * (action_std + normalizer.eps) + action_mean)
    print(f"DINOv3 + ACT {device}: forward/backward and validation inference passed, loss={loss.item():.6f}", flush=True)
    return {
        "passed": True, "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "batch_size": 2, "chunk_size": 100,
        "image_batch_shape": list(processed[IMAGE_KEY].shape),
        "state_batch_shape": list(processed["observation.state"].shape),
        "action_batch_shape": list(processed["action"].shape),
        "loss": float(loss.detach()), "metrics": metrics,
        "finite_nonzero_gradients": True, "optimizer_steps": 0,
        "policy_type": cfg.policy.type,
        "lerobot_source": lerobot.__file__,
        "lerobot_version": importlib.metadata.version("lerobot"),
        "transformers_version": importlib.metadata.version("transformers"),
        "pretrained_backbone": assets,
        "all_backbone_weights_match_checkpoint": True,
        "backbone_has_nonzero_gradients": True,
        "image_normalization": IMAGENET_STATS,
        "normalization_epsilon": normalizer.eps,
        "state_action_statistics": "training split only",
        "validation_inference_chunk_shape": list(predicted.shape),
        "unnormalized_action_shape": list(action.shape),
        "purpose": "Data/model interface verification, not a trained-policy result",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(4)
    source_hash = ensure_source()
    states, actions, lengths, splits = load_source()
    results, datasets = {}, {}
    for name, episodes in splits.items():
        datasets[name], results[name] = check_split(name, episodes, states, actions, lengths)
    report = {"passed": True, "archive_sha256": source_hash, "splits": results,
              "dinoact_smoke": check_dinoact(datasets["train"], datasets["validation"], args.device),
              "training_started": False}
    write_json(ROOT / "logs/dataset_preparation/dinoact_validation.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
