"""Isolated I trainer: H sampling with current-frame bbox targets, epoch-boundary resume.

Formal deployment requires data acceptance and independent batch64 admission.
"""

import argparse
import json
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import BatchAdapter, Demonstrations
from .io_utils import append_json, sha256, write_json
from .i_model import build_policy
from .i_protocol import digest, learning_rate, read_config, training_budget


def random_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_random_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(payload, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--admission", type=Path)
    parser.add_argument("--smoke-steps", type=int, default=0)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--max-cuda-memory-gib", type=float)
    args = parser.parse_args()
    config = read_config("experiment.json")
    from .i_runtime import setup, verified_dataset
    setup(config)
    t = config['training']
    if config['method'] != 'I_lowrank_augmentation_bbox':
        raise ValueError('This isolated trainer is only for I')
    if args.max_cuda_memory_gib and args.device == 'cuda':
        total = torch.cuda.get_device_properties(0).total_memory
        fraction = args.max_cuda_memory_gib * 2**30 / total
        if not 0 < fraction <= 1:
            raise ValueError('Invalid CUDA memory cap')
        torch.cuda.set_per_process_memory_fraction(fraction)
    dataset = verified_dataset(config, args.cache)
    is_h = True  # H merged sampling and epoch checkpoint semantics
    budget = training_budget(config, len(dataset))
    if args.smoke_steps < 0 or args.smoke_steps > budget["total_updates"]:
        raise ValueError("Smoke update count must fit within the configured budget")
    from .i_runtime import fingerprint as input_fingerprint
    fingerprint = input_fingerprint(config, args.cache, dataset)
    is_e = is_f = is_g = False
    if not args.smoke_steps:
        if args.admission is None:
            raise ValueError('Formal I training requires a successful independent batch64 admission')
        admission = json.loads(args.admission.read_text())
        if (admission['status'] != 'passed' or admission['fingerprint'] != fingerprint
                or admission['steps'] < 4 or admission['physical_batch'] != 64
                or not all(admission['checks'].values())):
            raise ValueError('Admission/config/data/source mismatch')
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError("Output exists; use a new directory or explicit --resume")
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = args.checkpoint_dir.resolve() if args.checkpoint_dir else output
    if checkpoint_dir != output and checkpoint_dir.exists() and any(checkpoint_dir.iterdir()) and not args.resume:
        raise FileExistsError('Checkpoint directory is not empty')
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    policy = build_policy(config, args.device)
    if is_h and not args.resume:
        from .i_runtime import model_hashes as hashes
        write_json(output/'initialization.json', {'parameter_hashes': hashes(policy),
                   'H_reference': getattr(policy, 'initialization_reference_audit', None)})
    optimizer = torch.optim.AdamW(policy.parameters(), lr=t["lr_start"], weight_decay=t["weight_decay"],
                                  betas=tuple(t["betas"]), eps=t["eps"])
    adapter = BatchAdapter(config, dataset.manifest["statistics"], args.device)
    epoch_start, step = 0, 0
    if args.resume:
        payload = torch.load(checkpoint_dir / "latest.pt", map_location="cpu", weights_only=False)
        if payload["fingerprint"] != fingerprint or payload["smoke"]:
            raise ValueError("Resume input/config/code mismatch or smoke checkpoint")
        policy.load_state_dict(payload["model"], strict=True)
        optimizer.load_state_dict(payload["optimizer"])
        epoch_start, step = payload["completed_epochs"], payload["step"]
        append_json(output / "resumes.jsonl", {"completed_epochs": epoch_start, "step": step,
                                               "updated_unix": time.time(), "replay": "restart next epoch from its beginning"})
        restore_random_state(payload["rng"])
        if is_h:
            expected = torch.Generator().manual_seed(t['seed']+epoch_start).get_state()
            if not torch.equal(payload['next_epoch_sampler_rng'], expected):
                raise ValueError('H epoch sampler state mismatch')
        del payload
    write_json(output / "run.json", {"config": config, "budget": budget, "fingerprint": fingerprint,
                                    "device": args.device, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                                    "validation_enabled": False, "smoke": bool(args.smoke_steps)})
    write_json(output / "statistics.json", dataset.manifest["statistics"])
    start = time.monotonic()
    for epoch in range(epoch_start, t["epochs"]):
        generator = torch.Generator().manual_seed(t["seed"] + epoch)
        loader = DataLoader(dataset, batch_size=t["batch_size_per_gpu"], shuffle=True, drop_last=False,
                            num_workers=t["num_workers"], pin_memory=args.device == "cuda", generator=generator)
        policy.train()
        totals, samples, augmented_samples = {}, 0, 0
        valid_views = 0
        empty_bbox_batches = 0
        epoch_time = time.monotonic()
        for batch_index, batch in enumerate(loader):
            log_step = bool(args.smoke_steps or batch_index == 0 or (step + 1) % 10 == 0 or batch_index + 1 == len(loader))
            if is_e and log_step:
                projection = start_capture(policy)
            lr = learning_rate(config, step, budget["total_updates"])
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            if is_f:
                from .visual_vae import training_loss as visual_training_loss
                loss, values = visual_training_loss(policy, adapter(batch), capture=log_step)
            elif config["model"]["consistency"]:
                from .consistency import training_loss
                loss, values = training_loss(policy, adapter(batch), config, step, epoch,
                                             batch["index"].tolist(), budget["updates_per_epoch"])
            else:
                from .i_bbox import training_loss as bbox_training_loss
                loss, values = bbox_training_loss(policy, adapter(batch),
                    batch['cup_bbox'].to(args.device), batch['cup_bbox_valid'].to(args.device),
                    diagnostics=bool(args.smoke_steps or step == 0 or (step + 1) % 1000 == 0))
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at update {step}")
            loss.backward()
            gate_diagnostics = {}
            if is_e and log_step:
                gate_diagnostics = {'patch_weights': weight_statistics(projection, config['cameras']),
                                    'gradient_norms': gradient_norms(policy)}
            if is_f and log_step:
                from .visual_vae import gradient_norms as visual_gradient_norms
                gate_diagnostics = {'visual_vae': dict(zip(config['cameras'],
                    policy.model.encoder_img_feat_input_proj.records)),
                    'gradient_norms': visual_gradient_norms(policy)}
            grad = torch.nn.utils.clip_grad_norm_(policy.parameters(), t["grad_clip"], error_if_nonfinite=True)
            optimizer.step()
            if batch_index == 0:
                from .i_bbox import zero_latent_diagnostic
                values.update(zero_latent_diagnostic(policy, adapter(batch),
                    batch['cup_bbox'].to(args.device), batch['cup_bbox_valid'].to(args.device)))
            step += 1
            valid_views += int(batch['cup_bbox_valid'].sum())
            empty_bbox_batches += int(not batch['cup_bbox_valid'].any())
            size = len(batch["state"])
            samples += size
            if is_h:
                augmented_samples += int(batch['augmented'].sum())
            values = {key: float(value) for key, value in values.items()}
            values["loss"] = float(loss.detach())
            for name, value in values.items():
                if name.startswith(('zero_latent_', 'gradient_')):
                    continue  # Sparse diagnostics stay in updates.jsonl with their actual values.
                totals[name] = totals.get(name, 0.) + size * value
            if log_step:
                status = {"status": "training", "epoch": epoch + 1, "epochs": t["epochs"],
                          "batch": batch_index + 1, "batches": len(loader), "step": step,
                          "total_steps": budget["total_updates"], "total_epochs": t["epochs"], **values,
                          "lr": lr, "grad_norm": float(grad), **gate_diagnostics,
                          "samples_per_second": samples / (time.monotonic() - epoch_time),
                          "elapsed_seconds": time.monotonic() - start,
                          "updated_unix": time.time(), "pid": os.getpid(),
                          "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 2**30 if args.device == "cuda" else None}
                write_json(output / "status.json", status)
                append_json(output / "updates.jsonl", status)
                print(json.dumps(status), flush=True)
            if args.smoke_steps and step >= args.smoke_steps:
                smoke_status = {"status": "passed", "steps": step, "last_loss": values["loss"],
                           "batch_size": t["batch_size_per_gpu"], "validation_enabled": False,
                           "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 2**30 if args.device == "cuda" else None}
                write_json(output / "smoke_complete.json", smoke_status)
                write_json(output / "status.json", {**smoke_status, "status": "diagnostic_complete"})
                return
        if valid_views == 0:
            raise RuntimeError('Entire epoch contains no valid bbox supervision')
        metrics = {"bbox_valid_views": valid_views, "bbox_empty_batches": empty_bbox_batches, "epoch": epoch + 1, "step": step, "samples": samples,
                   "augmented_samples": augmented_samples,
                   "wall_seconds": time.monotonic() - epoch_time,
                   "samples_per_second": samples / (time.monotonic() - epoch_time),
                   **{key: value / samples for key, value in totals.items()}}
        append_json(output / "epochs.jsonl", metrics)
        if args.smoke_steps:
            continue  # Diagnostic runs never create a checkpoint usable for formal evaluation.
        if is_h and (samples != len(dataset) or augmented_samples != len(dataset.records)):
            raise RuntimeError('H complete epoch exposure mismatch')
        payload = {"model": policy.state_dict(), "optimizer": optimizer.state_dict(), "rng": random_state(),
                   "config": config, "statistics": dataset.manifest["statistics"], "fingerprint": fingerprint,
                   "completed_epochs": epoch + 1, "step": step, "smoke": False}
        if is_h:
            payload['next_epoch_sampler_rng'] = torch.Generator().manual_seed(t['seed']+epoch+1).get_state()
            payload['augmentation_exposures'] = (epoch+1)*len(dataset.records)
        save_checkpoint(checkpoint_dir / "latest.pt", payload)
        if (epoch + 1) % t["checkpoint_every_epochs"] == 0:
            shutil.copyfile(checkpoint_dir / "latest.pt", checkpoint_dir / f"epoch_{epoch + 1:03d}.pt")
        if epoch + 1 == t["epochs"]:
            shutil.copyfile(checkpoint_dir / "latest.pt", checkpoint_dir / "final.pt")
    if step != budget["total_updates"]:
        raise RuntimeError("Training did not complete the declared epoch budget")
    write_json(output / "status.json", {"status": "complete", "completed_epochs": t["epochs"], "step": step,
                                        "checkpoint": "final.pt", "updated_unix": time.time()})


if __name__ == "__main__":
    main()
