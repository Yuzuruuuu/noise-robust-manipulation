# Experiment mapping

Paper labels below follow the supplied migration plan. The paper source and tables
were not included, so their exact wording and numerical values remain unverified.
Paths below are relative to `experiments/`. Prefix script names with
`python -m experiments.<directory>.scripts.` when running them.

## PushT

| Paper label / method | Directory | Configuration | Training / evaluation / report |
| --- | --- | --- | --- |
| A: dense | `pusht_lowrank` | `A_full.json` | `train --group A_full` / `evaluate --group A_full` / `report` |
| B: rank 128 | `pusht_lowrank` | `B_lowrank.json` | `train --group B_lowrank` / `evaluate --group B_lowrank` / `report` |
| C: consistency | `pusht_lowrank` | `C_consistency.json` | `train --group C_consistency` / `evaluate --group C_consistency` / `report` |
| D: rank 128 + consistency | `pusht_lowrank` | `D_lowrank_consistency.json` | `train --group D_lowrank_consistency` / `evaluate --group D_lowrank_consistency` / `report` |
| E: IB-Adapter | `pusht_stablevla` | `method.json` | `train` / `evaluate` / `report` |
| F: visual VAE | `pusht_lowrank` | `F_vae_latent128.json` | `f_train` / `f_evaluate` / `f_report` |
| G: ViT-L/16 | `pusht_lowrank` | `G_full_dinov3_large.json` | `g_train --group G_full_dinov3_large` / `g_evaluate` / `g_report` |
| G matched dense control | `pusht_lowrank` | `G_full_dinov3_large.json` | `g_train --group A_full_matched50` / `g_evaluate --group A_full_matched50` |
| Ours: augmentation + pose | `pusht_lowrank` | `scripts/h_model.py: GROUPS` | `h_train --group H_full` / `h_evaluate --group H_full` / `h_report` |
| Pose-only ablation | `pusht_lowrank` | `scripts/h_model.py: GROUPS` | `h_train --group H_pose` / `h_evaluate --group H_pose` |
| Augmentation-only ablation | `pusht_lowrank` | `scripts/h_model.py: GROUPS` | `h_train --group H_aug` / `h_evaluate --group H_aug` |
| H controls | `pusht_lowrank` | `scripts/h_model.py: GROUPS` | `H_B50`, `H_B_steps27150` through the H train/evaluate modules |
| Additional patch weighting (code E) | `pusht_lowrank` | `E_lowrank_patch_weight.json` | `e_train` / `e_evaluate` / `e_report` |

The JSON configurations above live in each experiment's `configs/` directory.
H uses constants in `h_model.py`; there is no H JSON template in this archive.
E/F/G/H require their respective preflight checks before training; see the protocol.
Standalone E10/E11 paper ablation definitions were not supplied and are not mapped
onto other experiments by guesswork.

## RoboTwin 2.0

| Paper label / method | Configuration in `robotwin/configs/` | Training / evaluation |
| --- | --- | --- |
| A: dense | `baseline_full.json` | `train` / `evaluate` |
| B: rank 128 | `experiment.json` | `train` / `evaluate` |
| D: rank 128 + consistency | `D_lowrank_consistency.json` | `train` / `evaluate_parallel` |
| E: IB-Adapter | Not included | No implementation in the supplied archive |
| F: visual VAE | `F_vae_latent128.json` | `train` / `evaluate_parallel` |
| G: ViT-L/16 | `G_full_dinov3_large.json` | `train` or `train_g_ddp` / `evaluate_parallel` |
| Augmentation ablation (code H) | `H_lowrank_augmentation.json` | `train` / `h_evaluate` |
| Ours (code I): augmentation + 2D boxes | `I_lowrank_augmentation_bbox.json` | `i_train` / `i_evaluate` / `i_report` |
| Additional patch weighting (code E) | `E_lowrank_patch_weight.json` | `train` / `evaluate_parallel` |

Select a local runtime configuration with `LOW_RANK_ROBOTWIN_CONFIG`. The I modules
use `i_protocol.py`; the other methods use `protocol.py`. High-level `run_*` scripts
also enforce historical provenance, baseline environments, paired scenes, and
preflight admissions. They require those artifacts and cannot be run from a config
alone. See the RoboTwin protocol for these boundaries.
