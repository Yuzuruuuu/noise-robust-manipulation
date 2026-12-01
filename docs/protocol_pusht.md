# PushT protocol

## Paper protocol and current defaults

The current paper (§4.1) specifies 200 training trajectories, 100 epochs,
batch size 64, and 100 rollouts per background. Ours combines the rank-128
interface, spatial pose supervision and background augmentation, using AdamW,
weight decay 1e-4, cosine learning rate 1e-4 to 1e-5, gradient clipping at 10,
and training seed 42. Section 4.4 also specifies 100 epochs for the separate
low-rank + pose experiment.

The commands below use the repository's current defaults: 185 training and 21
development trajectories; 100 epochs for A–D, 50 for the spatial H groups and G.
The local spatial groups implement the paper's method components but do not yet
provide a completed run under its full training protocol. The existing 100-epoch
H continuation supports only legacy `H_full` and uses a fixed 1e-5 learning rate
for the second 50 epochs; it is not a spatial-group 100-epoch cosine run.

## Executable setup

Use the pinned DINOv3 ViT-S/16 snapshot and the checksum-verified source dataset.
`configs/trajectory_split.json` fixes 185 training and 21 development trajectories;
there are 23,136 training frames. The common A–D budget is 100 epochs / 36,200
updates at batch 64. The ACT action chunk has four commands. Native evaluation
uses 100 fixed scenes for each of original, color, and texture backgrounds.
Success, coverage, clipping, and first-success stopping are recorded by `rollout.py`.
Training-only consistency or auxiliary heads must not receive evaluation labels.

## Common preparation and A–D

```bash
source .venv/bin/activate
python scripts/download_assets.py
python scripts/prepare_pusht_lerobot.py
python scripts/verify_pusht_lerobot.py
python -m experiments.pusht_lowrank.scripts.prepare
for group in A_full B_lowrank C_consistency D_lowrank_consistency; do
    python -m experiments.pusht_lowrank.scripts.train --group "$group"
    python -m experiments.pusht_lowrank.scripts.evaluate --group "$group"
done
python -m experiments.pusht_lowrank.scripts.report
```

Preparation creates common initialization, processor statistics, and a hash manifest.
Initialize Git and commit source changes before preparation: the manifest records
`git rev-parse HEAD`. Once preparation freezes inputs, do not edit them during a run.
Use `--resume` only with the matching checkpoint and unchanged manifest.

## IB-Adapter

```bash
python -m experiments.pusht_stablevla.scripts.prepare
python -m experiments.pusht_stablevla.scripts.train
python -m experiments.pusht_stablevla.scripts.evaluate
python -m experiments.pusht_stablevla.scripts.report
```

This is paper E. Its environment, rollout, and architecture copies match the
low-rank package byte for byte. The provenance manifest records both the local
source hashes and the upstream StableVLA utility provenance. The report uses
completed A–D results as references; generate those first.

## Patch weighting and visual VAE

Run common preparation first, then the required real-data/GPU admission checks.

```bash
python -m experiments.pusht_lowrank.scripts.e_check
python -m experiments.pusht_lowrank.scripts.e_train
python -m experiments.pusht_lowrank.scripts.e_evaluate
python -m experiments.pusht_lowrank.scripts.e_report
python -m experiments.pusht_lowrank.scripts.f_check
python -m experiments.pusht_lowrank.scripts.f_train
python -m experiments.pusht_lowrank.scripts.f_evaluate
python -m experiments.pusht_lowrank.scripts.f_report
```

The check outputs are admission records required by training. They are distinct
from disposable smoke-test artifacts. Check each method's JSON and constants for
its budget before comparisons; the E continuation and F runs are not interchangeable.

## Large backbone

G uses `facebook/dinov3-vitl16-pretrain-lvd1689m` at revision
`ea8dc2863c51be0a264bab82070e3e8836b02d51`, under
`cache/dinov3-vitl16-pretrain-lvd1689m`. The archive supplies the revision but no
independently verified large-model SHA-256 manifest. Obtain the upstream snapshot
metadata and weights at that revision, then verify them with
`experiments.robotwin.scripts.pin_large_backbone --directory <snapshot> --metadata <metadata.json>`.
That verifier expects `repo_id`, `revision`, and per-file `size`, `lfs_sha256`, and
`blob_id` for config, preprocessor config, weights, and README. Alternatively provide
a manifest with the same schema as `configs/dinov3_assets.json` to
`scripts/download_assets.py --manifest <verified-manifest.json>`.
Do not substitute an unpinned model or invent its hash.

```bash
for group in A_full_matched50 G_full_dinov3_large; do
    python -m experiments.pusht_lowrank.scripts.g_check --group "$group"
    python -m experiments.pusht_lowrank.scripts.g_train --group "$group"
    python -m experiments.pusht_lowrank.scripts.g_evaluate --group "$group"
done
python -m experiments.pusht_lowrank.scripts.g_report
```

A/G here are matched at 50 epochs / 18,100 updates. Historical A100 is context only.

## Augmentation and pose supervision

The following commands run the H experiments. `H_aug` combines the rank-128
projection with background augmentation and uses zero pose-loss weight.

| Setting | `H_aug` |
| --- | --- |
| Backgrounds | Palette from `configs/evaluation.json`; 12-by-12 interpolated noise textures; training appearance seeds separate from evaluation seeds |
| Foreground preservation | Replace only source RGB=(255,255,255); preserve all non-white pixels exactly, including antialiased boundaries |
| Augmentation | Fixed offline augmentation of half the source frames |
| Objective | ACT behavior cloning on shuffled original and augmented rows |
| Dataset | 23,136 original + 11,568 augmented frames (2:1) |
| Budget | 50 epochs / 27,150 updates; batch size 64 |
| Pose supervision | Weight zero; shared H data preparation requires pose labels |

The spatial variants `H_pose_spatial` and `H_full_spatial` use a training-only
head on the rank-128 visual feature map. They reuse the H data, training budgets
and closed-loop evaluation. See [PushT pose supervision](pusht_pose_supervision.md)
for the spatial variants and their commands.

The original `H_pose` and `H_full` variants use the decoder head. Their
implementation in
[`h_model.py`](../experiments/pusht_lowrank/scripts/h_model.py) uses:

- Input: the first action-query ACT decoder feature (512 dimensions), captured
  immediately before the action head.
- Head: Linear(512, 256), GELU, Linear(256, 4).
- Target: `[x / 256 - 1, y / 256 - 1, sin(theta), cos(theta)]`, using T-block
  positions and angles from the recorded simulator states.
- Pose loss: mean squared error over all four outputs, averaged across the batch.
- Total loss: `masked L1 + 10 * KL + 0.1 * pose MSE` for `H_pose` and `H_full`.
  `H_aug` and the H controls use zero pose-loss weight.

Pose predictions do not feed into the action head. The deployment exporter removes
pose-head weights; inference uses RGB observations and pusher state without pose
labels. Label preparation, augmentation, training, and deployment use `h_prepare`,
`h_select`, `h_background`, `h_dataset`, `h_train`, `h_deploy`, and `h_infer`.
The background generator creates 512-by-512 images, resizes them bilinearly to
224-by-224, and composites only white source pixels, as described in §3.3.
Use this preparation sequence in a fresh workspace; existing frozen manifests
must retain their original files and hashes.

```bash
python -m experiments.pusht_lowrank.scripts.h_prepare --audit-only
python -m experiments.pusht_lowrank.scripts.h_select
python -m experiments.pusht_lowrank.scripts.h_background
for group in H_B50 H_aug H_pose H_full H_B_steps27150; do
    python -m experiments.pusht_lowrank.scripts.h_check --group "$group"
    python -m experiments.pusht_lowrank.scripts.h_train --group "$group"
    python -m experiments.pusht_lowrank.scripts.h_evaluate --group "$group"
done
python -m experiments.pusht_lowrank.scripts.h_report
```

The augmentation adds 11,568 examples. H_B50/H_pose use 18,100 updates;
H_aug/H_full use 27,150 updates; H_B_steps27150 uses 75 clean-data epochs to match
that update count. The pose head is training-only. Deployment admission and the
H aggregate audit additionally require `h_deploy`/`h_infer` artifacts; see
`h_job.py` for the complete supervised sequence.

## Artifacts

Keep each method's existing `runs/`, `evaluation/`, and `analysis/` hierarchy.
A–D and IB-Adapter evaluators record all 300 native-background episodes with video
hashes and frame-count checks. Other evaluation families have their own subfolders.
Do not move or delete videos referenced by accepted summaries. Smoke tests belong
under `results/smoke/`; after a pass, retain only the Markdown record of the check.
