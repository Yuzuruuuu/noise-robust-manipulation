"""独立策略进程：只接收 RGB、本体状态和评测条件，不接收任务真值。"""

import argparse
import json
import random
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np
import torch

from .corruptions import RGBCorruptor
from .io_utils import write_json
from .model import build_policy
from .observations import ObservationAdapter
from .protocol import conditions, digest, read_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--address", required=True)
    parser.add_argument("--auth-file", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--statistics", type=Path)
    parser.add_argument("--initial-model", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--ready", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.checkpoint) == args.initial_model or (args.initial_model and args.statistics is None):
        parser.error("Use a final checkpoint, or --initial-model with --statistics for diagnostics")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = read_config("experiment.json")
    torch.manual_seed(config["training"]["seed"])
    if args.device == "cpu" and not args.initial_model:
        parser.error("CPU inference is only supported for initial-model diagnostics")
    policy = build_policy(config, args.device)
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if checkpoint["smoke"] or checkpoint["completed_epochs"] != config["training"]["epochs"]:
            raise ValueError("Formal evaluation requires the final epoch checkpoint")
        if digest(checkpoint["config"]) != digest(config):
            raise ValueError("Checkpoint configuration differs from evaluation configuration")
        policy.load_state_dict(checkpoint["model"], strict=True)
        stats = checkpoint["statistics"]
        del checkpoint
    else:
        stats = json.loads(args.statistics.read_text())
    adapter = ObservationAdapter(config, stats, args.device)
    noise = read_config("corruptions.json")
    available = {c["id"]: c for c in conditions(noise)}
    policy.eval()
    listener = Listener(args.address, family="AF_UNIX", authkey=args.auth_file.read_bytes())
    write_json(args.ready, {"status": "ready", "initial_model": args.initial_model})
    shutdown = False
    try:
        while not shutdown:
            connection = listener.accept()
            corruptor = None
            observation_index = 0
            try:
                while True:
                    message = connection.recv()
                    if message["op"] == "shutdown":
                        connection.send({"ok": True}); shutdown = True; break
                    if message["op"] == "reset":
                        random.seed(message["policy_seed"]); np.random.seed(message["policy_seed"])
                        torch.manual_seed(message["policy_seed"])
                        policy.reset()
                        corruptor = RGBCorruptor(available[message["condition"]], message["corruption_seed"], noise)
                        observation_index = 0
                        masks = {}
                        if corruptor.condition["family"] == "lens_dirt":
                            size = config["model"]["image_size"]
                            for camera in corruptor.condition["cameras"]:
                                alpha = corruptor.dirt_alpha(camera, size, size)
                                masks[camera] = {"coverage_at_half": float((alpha >= .5).mean()),
                                                 "mean_alpha": float(alpha.mean()),
                                                 "mean_effective_alpha": float(alpha.mean() * corruptor.condition["parameters"]["opacity"])}
                        connection.send({"ok": True, "mask_statistics": masks})
                    elif message["op"] == "predict" and corruptor is not None:
                        views = {name: adapter.simulator_frame(message["rgb"][name]) for name in config["cameras"]}
                        damaged = corruptor.apply_views(views, observation_index)
                        prepared = adapter.prepare(damaged, message["state"])
                        with torch.inference_mode():
                            # E_DIAGNOSTICS_BEGIN
                            projection = policy.model.encoder_img_feat_input_proj
                            projection.captured_weights.clear()
                            projection.capture = True
                            # E_DIAGNOSTICS_END
                            normalized = policy.predict_action_chunk(prepared)
                            # E_DIAGNOSTICS_BEGIN
                            if len(projection.captured_weights) != 3:
                                raise RuntimeError('Expected three patch weight maps')
                            patch_weights = torch.stack(projection.captured_weights)[:, 0, 0].cpu().numpy()
                            projection.captured_weights.clear()
                            projection.capture = False
                            if patch_weights.shape != (3, 14, 14) or not np.isfinite(patch_weights).all():
                                raise RuntimeError('Invalid patch weights')
                            # E_DIAGNOSTICS_END
                            if normalized.shape != (1, config["model"]["chunk_size"], 14) or not torch.isfinite(normalized).all():
                                connection.send({"ok": False, "error": "invalid_action",
                                                 "patch_weights": patch_weights, "policy_images": damaged})
                                continue
                            actions = adapter.unnormalize_action(normalized)[0].cpu().numpy()
                        connection.send({"ok": True, "actions": actions, "policy_images": damaged,
                                         "patch_weights": patch_weights})
                        observation_index += 1
                    else:
                        raise ValueError("Invalid IPC operation or predict before reset")
            except EOFError:
                pass
            finally:
                connection.close()
    finally:
        listener.close()


if __name__ == "__main__":
    main()
