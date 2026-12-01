# Reported paper results

Source: the user-supplied `main.pdf`, SHA-256 `96eb12a579778a60ab75cbbc20c3ff82b4452160dbc50e86a8bb655271f47a22`.
This 10-page version was checked on 2026-12-01. Table 1 is on page 6,
Tables 2–3 on page 8, and Table 4 on page 9. All numbers are percentages.
Values and episode counts below are transcribed as reported in the paper;
they are not new measurements or verification of the underlying rollout records.
The PDF and raw rollout artifacts are not part of the tracked source release.
Machine-readable values and source metadata: [paper_results.json](paper_results.json).

## Table 1: mean maximum coverage

| Method | original | color | texture |
| --- | --- | --- | --- |
| A: full-channel | 60.87 | 39.96 | 40.06 |
| B: low-rank | 79.79 | 77.05 | 78.30 |
| C: full-channel + consistency | 17.01 | 17.53 | 17.77 |
| D: low-rank + consistency | 80.19 | 79.37 | 74.43 |
| E: IB-Adapter | 78.54 | 76.00 | 78.00 |
| F: visual VAE | 24.49 | 19.56 | 18.58 |
| Ours (low-rank + spatial pose supervision + background augmentation) | 80.24 | 82.04 | 82.13 |

## Table 2: success rate

| Method | n per condition | clean | shot_noise_L1 | shot_noise_L2 | blur_L1 | blur_L2 | lens_dirt_L1 | lens_dirt_L2 | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A: full-channel | 100 | 33.00 | 37.00 | 2.00 | 39.00 | 25.00 | 6.00 | 0.00 | 20.29 |
| B: low-rank | 100 | 26.00 | 39.00 | 19.00 | 29.00 | 20.00 | 13.00 | 1.00 | 21.00 |
| D: low-rank + consistency | 100 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| E: IB-Adapter | 100 | 15.00 | 5.00 | 5.00 | 10.00 | 25.00 | 5.00 | 0.00 | 9.29 |
| F: visual VAE | 100 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Ours (I) | 100 | 40.00 | 35.00 | 25.00 | 25.00 | 30.00 | 30.00 | 20.00 | 29.29 |

## Table 3: mean maximum coverage

| Method | original | color | texture |
| --- | --- | --- | --- |
| Baseline | 60.87 | 39.96 | 40.06 |
| Consistency | 52.95 | 46.48 | 51.63 |
| Pose supervision | 72.99 | 78.60 | 76.73 |
| Low-rank | 79.79 | 77.05 | 78.30 |
| Low-rank + pose supervision | 77.85 | 75.22 | 75.81 |
| Ours (low-rank + spatial pose supervision + background augmentation) | 80.24 | 82.04 | 82.13 |

## Table 4: success rate

| Method | n per condition | clean | shot_noise_L1 | shot_noise_L2 | blur_L1 | blur_L2 | lens_dirt_L1 | lens_dirt_L2 | Mean | Corruption mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A: full-channel (ViT-S/16) | 100 | 33.00 | 37.00 | 2.00 | 39.00 | 25.00 | 6.00 | 0.00 | 20.29 | 18.17 |
| Ours (I) | 100 | 40.00 | 35.00 | 25.00 | 25.00 | 30.00 | 30.00 | 20.00 | 29.29 | 27.50 |
| G: ViT-L/16 | 100 | 35.00 | 30.00 | 35.00 | 35.00 | 50.00 | 45.00 | 10.00 | 34.29 | 34.17 |

Tables 1 and 3 report 100 episodes per PushT background. Tables 2 and 4 report
100 episodes per RoboTwin condition for all methods. Seven-condition means include
clean; corruption means include the six shot-noise, blur and lens-dirt conditions.
Section 4.4 compares low-rank + pose supervision with the baseline and low-rank-only
rows. Section 6 notes that the pose and primary experiments use different protocols
and calls for matched-budget, multi-seed ablations. The current Table 3 does not
include the previous paper version's matched-retrain row.

## Method definitions and implementation coverage

- PushT Ours combines the rank-128 interface, spatial pose supervision (§3.2),
  and background augmentation (§3.3), without a consistency loss. The component
  implementation is `H_full_spatial`; `H_pose_spatial` omits augmentation.
- The pose head takes the 128-channel bottleneck map, uses Conv2d(128, 8, 1),
  ReLU, Flatten, Linear(1568, 64), ReLU and Linear(64, 4), and predicts
  `[x/512, y/512, sin(theta), cos(theta)]`. Training adds position Smooth L1
  plus orientation MSE with weight 0.1; deployment removes the auxiliary head.
- Table 3's `Consistency` row is described as full-channel augmentation with
  consistency in §4.4. It is distinct from Table 1's feature-consistency C, and
  has no corresponding local training entry point.
- Table 3's standalone `Pose supervision` row has no identified full-channel
  pose implementation here. Both local spatial variants use the low-rank model.
- RoboTwin Ours combines low rank, camera corruption augmentation and training-only
  2D cup-box supervision, implemented by `I_lowrank_augmentation_bbox`.
- RoboTwin E is IB-Adapter in the paper; its independent implementation is not
  available here. The local patch-weight method is a separate experiment.

## Paper protocol and executable defaults

The paper states 200 PushT training trajectories and 100 epochs; the current
split contains 185 training and 21 development trajectories, and both spatial H
groups default to 50 epochs. The paper reports 100 RoboTwin episodes per condition;
current templates use 20, with a nine-condition final grid. These are executable
defaults, not evidence for the paper's reported sample counts. See the
[PushT protocol](protocol_pusht.md), [spatial pose protocol](pusht_pose_supervision.md)
and [RoboTwin protocol](protocol_robotwin.md) before running experiments.

Local closed-loop results for the spatial groups remain pending. The numerical
rows above retain the paper's attribution; matching checkpoints and rollout
records are required to establish their provenance for a local run.
