# Experiment mapping

Paper labels below have been checked against the supplied `main.pdf`, including
Tables 1–4. See [paper_results.md](paper_results.md) for the transcribed numbers.
The mapping identifies method components, not a verified checkpoint-to-result
association. Paper protocols and current executable defaults are distinguished
in the benchmark protocol documents. Configurations without an implementation
are listed explicitly.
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
| Table 3 Consistency (full-channel + augmentation + consistency) | Not implemented here | Not provided | No corresponding entry point |
| Legacy decoder-pose + augmentation (`H_full`) | `pusht_lowrank` | `scripts/h_model.py: GROUPS` | `h_train --group H_full` / `h_evaluate --group H_full` / `h_report` |
| Legacy decoder-pose supervision (`H_pose`) | `pusht_lowrank` | `scripts/h_model.py: GROUPS` | `h_train --group H_pose` / `h_evaluate --group H_pose` |
| Low-rank + spatial pose supervision (`H_pose_spatial`) | `pusht_lowrank` | `scripts/h_model.py: SPATIAL_GROUPS` | `h_train --group H_pose_spatial` / `h_evaluate --group H_pose_spatial` / `h_report --spatial` |
| Paper Ours components: low-rank + spatial pose + augmentation (`H_full_spatial`) | `pusht_lowrank` | `scripts/h_model.py: SPATIAL_GROUPS` | `h_train --group H_full_spatial` / `h_evaluate --group H_full_spatial` / `h_report --spatial` |
| Low-rank + background augmentation (`H_aug`) | `pusht_lowrank` | `scripts/h_model.py: GROUPS` | `h_train --group H_aug` / `h_evaluate --group H_aug` |
| Table 3 Pose supervision (without low rank) | Not implemented here | Not provided | No corresponding entry point |
| H controls | `pusht_lowrank` | `scripts/h_model.py: GROUPS` | `H_B50`, `H_B_steps27150` through the H train/evaluate modules |
| Additional patch weighting (code E) | `pusht_lowrank` | `E_lowrank_patch_weight.json` | `e_train` / `e_evaluate` / `e_report` |

The JSON configurations above live in each experiment's `configs/` directory.
H uses constants in `h_model.py`. For source results and spatial pose variants,
see [PushT pose supervision](pusht_pose_supervision.md).
E/F/G/H require their respective preflight checks before training; see the protocol.
`H_aug` uses 50 epochs and 27,150 updates on an expanded offline dataset.
See [protocol_pusht.md](protocol_pusht.md) for its settings and commands.

## RoboTwin 2.0

| Paper label / method | Configuration in `robotwin/configs/` | Training / evaluation |
| --- | --- | --- |
| A: dense | `baseline_full.json` | `train` / `evaluate` |
| B: rank 128 | `experiment.json` | `train` / `evaluate` |
| D: rank 128 + consistency | `D_lowrank_consistency.json` | `train` / `evaluate_parallel` |
| E: IB-Adapter | Paper Table 2 reports results; separate source not located | No independently identified RoboTwin entry point in the inspected sources |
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
