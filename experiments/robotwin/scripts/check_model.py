"""真实 DINOv3 + B 的 CPU/CUDA 短验收，不是正式训练或仿真成功率。"""

import argparse
import io
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from .model import build_policy
from .protocol import EXP, digest, read_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXP / "reports/model_check.json")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--optimizer-steps", type=int, default=0,
                        help="0 checks backward only; positive values perform diagnostic AdamW updates")
    parser.add_argument("--max-cuda-memory-gib", type=float,
                        help="Bound this process's PyTorch allocator on a shared GPU")
    args = parser.parse_args()
    if args.batch_size < 1 or args.optimizer_steps < 0:
        parser.error("Batch must be positive; optimizer steps must be nonnegative")
    config = read_config("experiment.json")
    torch.set_num_threads(4)
    torch.manual_seed(config["training"]["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    cuda = args.device == "cuda"
    if cuda:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        if args.max_cuda_memory_gib is not None:
            total = torch.cuda.get_device_properties(0).total_memory
            fraction = args.max_cuda_memory_gib * 2**30 / total
            if not 0 < fraction <= 1:
                parser.error("CUDA allocator cap must be positive and at most total device memory")
            torch.cuda.set_per_process_memory_fraction(fraction)
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    policy = build_policy(config, args.device)
    size, chunk = config["model"]["image_size"], config["model"]["chunk_size"]
    batch = {f"observation.images.{camera}": torch.randn(args.batch_size, 3, size, size, device=args.device)
             for camera in config["cameras"]}
    batch["observation.state"] = torch.zeros(args.batch_size, 14, device=args.device)
    train = {**batch, "action": torch.zeros(args.batch_size, chunk, 14, device=args.device),
             "action_is_pad": torch.zeros(args.batch_size, chunk, dtype=torch.bool, device=args.device)}
    projection = policy.model.encoder_img_feat_input_proj
    groups = {"down": projection.down, "up": projection.up,
              "backbone": policy.model.backbone, "action_head": policy.model.action_head}
    t = config["training"]
    optimizer = torch.optim.AdamW(policy.parameters(), lr=t["lr_start"], betas=tuple(t["betas"]),
                                  eps=t["eps"], weight_decay=t["weight_decay"]) if args.optimizer_steps else None
    losses, step_times = [], []
    initial_down = projection.down.weight.detach().cpu().clone()
    gradients = {name: True for name in groups}
    for step in range(max(1, args.optimizer_steps)):
        if cuda:
            torch.cuda.synchronize()
        step_start = time.monotonic()
        policy.train()
        policy.zero_grad(set_to_none=True)
        loss, logs = policy(train)
        loss.backward()
        for name, module in groups.items():
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            gradients[name] &= bool(grads and all(torch.isfinite(g).all() for g in grads)
                                    and any(g.abs().sum() > 0 for g in grads))
        if not torch.isfinite(loss) or not all(gradients.values()):
            raise RuntimeError("Training-path loss or gradient check failed")
        if optimizer is not None:
            torch.nn.utils.clip_grad_norm_(policy.parameters(), t["grad_clip"], error_if_nonfinite=True)
            optimizer.step()
        if cuda:
            torch.cuda.synchronize()
        step_times.append(time.monotonic() - step_start)
        losses.append(float(loss.detach()))
        print(json.dumps({"step": step + 1, "loss": losses[-1],
                          "seconds": step_times[-1]}), flush=True)
    updated = not torch.equal(initial_down, projection.down.weight.detach().cpu())
    if optimizer is not None and not updated:
        raise RuntimeError("AdamW did not update the low-rank projection")
    # Deployment uses batch=1 regardless of the physical training batch.
    observation = {key: value[:1] for key, value in batch.items()}
    policy.eval()
    policy.reset()
    first = policy.predict_action_chunk(observation)
    second = policy.predict_action_chunk(observation)
    if first.shape != (1, chunk, 14) or not torch.isfinite(first).all() or not torch.equal(first, second):
        raise RuntimeError("Deployment must be deterministic and return an 8x14 chunk")
    # Verify state_dict reloading uses the B factory and retains the same action.
    stream = io.BytesIO()
    torch.save(policy.state_dict(), stream)
    stream.seek(0)
    policy.load_state_dict(torch.load(stream, map_location="cpu", weights_only=True), strict=True)
    if not torch.equal(first, policy.predict_action_chunk(observation)):
        raise RuntimeError("Checkpoint roundtrip changed predictions")
    result = {"status": "passed", "device": args.device, "batch_size": args.batch_size,
              "generated_at": datetime.now(timezone.utc).isoformat(),
              "hostname": platform.node(), "python": platform.python_version(),
              "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "gpu": torch.cuda.get_device_name() if cuda else None,
              "config_sha256": digest(config), "config": config,
              "input": "synthetic_three_camera_tensors_not_task_demonstrations",
              "loss": losses[-1], "losses": losses, "gradient_checks": gradients,
              "optimizer_updates": args.optimizer_steps, "projection_updated": updated,
              "step_wall_seconds": step_times,
              "output_shape": list(first.shape), "deterministic_inference": True,
              "state_dict_roundtrip": True,
              "projection_parameters": sum(p.numel() for p in projection.parameters()),
              "total_parameters": sum(p.numel() for p in policy.parameters()),
              "wall_seconds": time.monotonic() - start,
              "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 2**30 if cuda else None,
              "peak_cuda_reserved_gib": torch.cuda.max_memory_reserved() / 2**30 if cuda else None,
              "cuda_allocator_cap_gib": args.max_cuda_memory_gib,
              "simulator_tested": False,
              "batch_64_gpu_tested": cuda and args.batch_size == 64}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
