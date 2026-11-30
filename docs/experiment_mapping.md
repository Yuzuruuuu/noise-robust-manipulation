# Experiment mapping

Paper labels below have been checked against the supplied `main.pdf`, including
Tables 1–4. E10/E11 definitions were recovered from the original project.
See [paper_results.md](paper_results.md) for the transcribed numbers and
[ablation_definitions.md](ablation_definitions.md) for original source locations.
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
| Paper Ours: E11 low-rank + background augmentation | Original `exp/lowrank_aug_vits` (pipeline not ported) | Snapshot: `docs/reference_configs/E11.json` from repository root | Original `run prepare`, `run start`; see recovered definition |
| Paper Table 3 full-channel + augmentation + consistency: E10 baseline | Original `exp/augcons_disjoint_vits` (pipeline not ported) | Snapshot: `docs/reference_configs/E10.json` from repository root | Original `run prepare`, `run start`; use its `baseline` variant |
| Paper Section 3.2 pose supervision | Exact executable source not yet identified | Paper: bottleneck Conv2d pose head | Do not substitute the decoder-based H head |
| Additional H augmentation + decoder-pose experiment | `pusht_lowrank` | `scripts/h_model.py: GROUPS` | `h_train --group H_full` / `h_evaluate --group H_full` / `h_report` |
| Additional H decoder-pose experiment | `pusht_lowrank` | `scripts/h_model.py: GROUPS` | `h_train --group H_pose` / `h_evaluate --group H_pose` |
| Additional H augmentation experiment | `pusht_lowrank` | `scripts/h_model.py: GROUPS` | `h_train --group H_aug` / `h_evaluate --group H_aug` |
| H controls | `pusht_lowrank` | `scripts/h_model.py: GROUPS` | `H_B50`, `H_B_steps27150` through the H train/evaluate modules |
| Additional patch weighting (code E) | `pusht_lowrank` | `E_lowrank_patch_weight.json` | `e_train` / `e_evaluate` / `e_report` |

The JSON configurations above live in each experiment's `configs/` directory.
H uses constants in `h_model.py`; there is no H JSON template in this archive.
E/F/G/H require their respective preflight checks before training; see the protocol.
The E10/E11 configuration snapshots are documentary records, not runnable
substitutes for their original pipelines. In particular, E11 runs 100 epochs with
two-view averaged BC, whereas H_aug runs 50 epochs on an expanded offline dataset.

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
