"""冻结配置、评测矩阵及训练预算；不导入仿真器或训练库。"""

import hashlib
import json
import math
import os
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]


def read_config(name):
    path = EXP / "configs" / name
    if name == "experiment.json" and os.environ.get("LOW_RANK_ROBOTWIN_CONFIG"):
        path = Path(os.environ["LOW_RANK_ROBOTWIN_CONFIG"])
    return json.loads(path.read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def validate_config(config):
    model, train = config["model"], config["training"]
    expected_rank = {"A_full": None, "B_lowrank": 128, "D_lowrank_consistency": 128,
                     "E_lowrank_patch_weight": 128, "F_vae_latent128": 128,
                     "G_full_dinov3_large": None, "H_lowrank_augmentation": 128,
                     "I_lowrank_augmentation_bbox": 128}
    if config["method"] not in expected_rank or model["rank"] != expected_rank[config["method"]]:
        raise ValueError("Expected A_full rank=null, B_lowrank/D_lowrank_consistency rank=128")
    if model["consistency"] != (config["method"] == "D_lowrank_consistency"):
        raise ValueError("Consistency must be enabled exactly for D")
    if config['method'] == 'G_full_dinov3_large':
        baseline = read_config('baseline_full.json')
        expected_model = dict(baseline['model'], backbone_channels=1024)
        if model != expected_model or train != baseline['training']:
            raise ValueError('G must preserve the full A model/training protocol except backbone width')
        if config.get('backbone_repo_id') != 'facebook/dinov3-vitl16-pretrain-lvd1689m':
            raise ValueError('G requires the LVD1689M ViT-L checkpoint')
        if config.get('backbone_revision') != 'ea8dc2863c51be0a264bab82070e3e8836b02d51':
            raise ValueError('G requires the pinned backbone revision')
        if not config.get('initialization_backbone'):
            raise ValueError('G requires the original A initialization backbone')
    if config['method'] == 'E_lowrank_patch_weight':
        if model.get('patch_weight') != {'hidden': 64, 'seed': 42, 'gate': '2sigmoid',
                                       'output_zero_init': True}:
            raise ValueError('E requires the fixed patch weight protocol')
        if train.get('consistency') is not None or train['batch_size_per_gpu'] != 64:
            raise ValueError('E requires batch64 and no consistency loss')
    elif 'patch_weight' in model:
        raise ValueError('Patch weights are enabled exactly for E')
    if config['method'] == 'F_vae_latent128':
        if model.get('visual_latent_dim') != 128 or model['latent_dim'] != 32:
            raise ValueError('F requires visual128 and action32')
        if model.get('visual_vae') != {'hidden': 256, 'seed': 42, 'logvar_bounds': [-10, 10],
                'reconstruction_weight': 1.0, 'kl_weight': 0.001, 'kl_reduction': 'mean_all_elements'}:
            raise ValueError('F requires the frozen VAE protocol')
        if train['batch_size_per_gpu'] != 64:
            raise ValueError('F requires physical batch64')
    if model["consistency"]:
        expected = {"sigma": 0.05, "rho": 0.5, "weight": 0.1, "warmup_epochs": 5,
                    "auxiliary_activation_checkpointing": True}
        if train.get("consistency") != expected:
            raise ValueError("D requires the fixed feature consistency protocol")
    if train["validation_enabled"] or train["validation_fraction"] != 0:
        raise ValueError("Training validation must remain disabled")
    is_h = config['method'] == 'H_lowrank_augmentation'
    is_i = config['method'] == 'I_lowrank_augmentation_bbox'
    if is_i:
        baseline = json.loads((EXP / 'configs' / 'experiment.json').read_text())
        expected_bbox = {'hidden': 256, 'seed': 42, 'query': 0, 'weight': 0.1,
                         'beta': 0.05, 'coordinates': 'normalized_half_open_xyxy',
                         'target': 'clean_visible_cup', 'views': ['head', 'left', 'right']}
        if model != dict(baseline['model'], bbox=expected_bbox):
            raise ValueError('I requires the B model and frozen bbox head protocol')
        if train != dict(baseline['training'], image_augmentation=True):
            raise ValueError('I must preserve the B/H training protocol')
        aug = config.get('augmentation', {})
        if {k: v for k, v in aug.items() if k != 'directory'} != {
                'extra_fraction': 0.5, 'namespace': 'H_train_aug_v1',
                'sampling': 'merged_without_replacement'} or not aug.get('directory'):
            raise ValueError('I requires the fixed H augmentation protocol')
    if is_h:
        baseline = json.loads((EXP / 'configs' / 'experiment.json').read_text())
        if model != baseline['model'] or train != dict(baseline['training'], image_augmentation=True):
            raise ValueError('H must preserve the B architecture and training protocol')
        if config.get('augmentation') != {
                'directory': 'experiments/robotwin/data/h_lowrank_augmentation_v1',
                'extra_fraction': 0.5, 'namespace': 'H_train_aug_v1',
                'sampling': 'merged_without_replacement'}:
            raise ValueError('H requires the fixed offline 50% augmentation protocol')
    if train["image_augmentation"] != (is_h or is_i) or not model["backbone_trainable"]:
        raise ValueError("A/B/D use clean RGB and end-to-end backbone finetuning")
    if train["epochs"] != 50 or train["checkpoint_selection"] != "last_epoch_050":
        raise ValueError("Protocol requires 50 epochs and the final checkpoint")
    if train["world_size"] != 1 or train["gradient_accumulation"] != 1 or train["drop_last"]:
        raise ValueError("Budget formula requires one GPU, no accumulation, and no dropped tail")
    if train["batch_size_per_gpu"] < 1:
        raise ValueError("Batch size must be positive")
    if config["cameras"] != ["head_camera", "left_camera", "right_camera"]:
        raise ValueError("Camera order is part of the protocol")
    if model["state_dim"] != 14 or model["action_dim"] != 14:
        raise ValueError("Expected ALOHA 6+1+6+1 joint/gripper coordinates")
    if model["n_action_steps"] != model["chunk_size"]:
        raise ValueError("Execute one complete chunk before refreshing observations")


def training_budget(config, frames):
    validate_config(config)
    if frames < 1:
        raise ValueError("Training frame count must be measured and positive")
    train = config["training"]
    steps = math.ceil(frames / train["batch_size_per_gpu"])
    return {"frames": frames, "updates_per_epoch": steps,
            "total_updates": steps * train["epochs"],
            "physical_batch_per_gpu": train["batch_size_per_gpu"],
            "effective_global_batch": train["batch_size_per_gpu"]}


def learning_rate(config, step, total_updates):
    if not 0 <= step < total_updates:
        raise ValueError("Optimizer step outside the declared budget")
    train = config["training"]
    fraction = step / max(1, total_updates - 1)
    return train["lr_end"] + (train["lr_start"] - train["lr_end"]) * (
        1 + math.cos(math.pi * fraction)) / 2


def conditions(noise):
    result = [{"id": "clean", "family": "clean", "severity": 0,
               "scope": "none", "cameras": [], "parameters": {}}]
    for family, levels in noise["families"].items():
        for severity, parameters in enumerate(levels, 1):
            for scope, cameras in noise["scopes"].items():
                result.append({"id": f"{family}_s{severity}_{scope}", "family": family,
                               "severity": severity, "scope": scope,
                               "cameras": list(cameras), "parameters": dict(parameters)})
    return result


def evaluation_manifest(config, noise):
    validate_config(config)
    ev = config["evaluation"]
    runs = []
    for seed in range(ev["scene_seed_start"], ev["scene_seed_start"] + ev["scene_count"]):
        for condition in conditions(noise):
            runs.append({"id": f"{seed}_{condition['id']}", "scene_seed": seed,
                         "corruption_seed": ev["corruption_seed_offset"] + seed,
                         "policy_seed": ev["policy_seed_offset"] + seed,
                         "condition": condition})
    return {"version": config["version"], "status": "planned_not_simulator_validated",
            "config_sha256": digest(config), "corruption_sha256": digest(noise),
            "condition_count": len(conditions(noise)), "rollout_count": len(runs),
            "scene_selection": ev["scene_selection"], "runs": runs}
