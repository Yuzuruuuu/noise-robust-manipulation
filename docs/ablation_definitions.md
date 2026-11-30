# Recovered E10/E11 definitions

These definitions were recovered on 2026-11-30 from the user-supplied original
`patch-policy-prevalidation` project. Its method summary explicitly identifies
E10 as `exp/augcons_disjoint_vits` and E11 as `exp/lowrank_aug_vits`.
Their configurations, model objectives, augmentation code, launchers, and completed
comparison reports were inspected. Configuration snapshots and source hashes are
included here; the original executable pipelines and their shared dependencies
have not yet been ported into this release.

| Series | Original source directory | Snapshot | Paper correspondence |
| --- | --- | --- | --- |
| E10 | `exp/augcons_disjoint_vits/` | [E10.json](reference_configs/E10.json) | Table 3 full-channel + augmentation + consistency uses its `baseline` variant |
| E11 | `exp/lowrank_aug_vits/` | [E11.json](reference_configs/E11.json) | PushT Ours in Tables 1 and 3 |

The snapshots preserve the original bytes, including references to the original
project layout. They are evidence of the definitions, not launch configs for
`experiments/pusht_lowrank`. Hashes of `config.json`, `common.py`, `model.py`,
`augmentation.py`, `run.py`, README, and the completed comparison report are in
[source_provenance.json](source_provenance.json).

## E10: background augmentation and action consistency

Four variants (`baseline`, `gate`, `residual`, `signed_gate`) share the same
pretrained DINOv3 and untrained ACT initialization. They use seed 42, 100 epochs,
batch 64, 36,200 optimizer updates, and the epoch-100 checkpoint.

The `baseline` retains the full 384-to-512 projection and has no low-rank correction.
The other variants use a trainable rank-8 correction subspace before that full
projection; this is different from the rank-128 channel bottleneck in E11.

The objective averages ACT behavior-cloning losses on original and augmented views
(`masked L1 + 10 * KL`), adds action-consistency MSE with a five-epoch linear
warmup to weight 0.1, and adds a correction penalty with weight 0.01 (zero for
`baseline`). The clean-view teacher is detached; consistency predictions disable
dropout and use zero action latent. A source batch produces one optimizer update.

Only background pixels receive photometric changes. Non-white pixels and a
two-pixel margin remain unchanged. Brightness, contrast, and saturation lie in
[0.8, 1.2], and channel gains in [0.9, 1.1]. Rejection sampling keeps generated
background colors outside the evaluation color/texture ranges, with a 0.5-level
rounding margin. There are up to 16 attempts and a checked dark-background fallback.
The mask is neither a model input nor a regional-supervision target.

The completed local report's baseline MMC values are **52.95 / 46.48 / 51.63%**
(original/color/texture), matching Table 3 on page 9 of the supplied PDF.
This RGB-pair action consistency is not the feature-perturbation consistency used
by paper C/D.

## E11: low-rank bottleneck and background augmentation

`B_lowrank_aug` reuses the teammate FeatureACT and patch-RMS interface with the
linear rank-128 projection (384 to 128 to 512), without an intermediate activation.
It uses seed 42, 100 epochs, batch 64, 36,200 updates, AdamW, cosine learning rate
from 1e-4 to 1e-5, and the epoch-100 final checkpoint. DINOv3 and ACT are fine-tuned.
The source README records regenerated random initialization because the historical
shared initialization file was unavailable; equality with that historical file
is not claimed.

Each source batch contributes the mean of original-view and augmented-view ACT
losses. There is no pose loss, action-consistency loss, or regional loss.
Foreground pixels and a two-pixel margin are preserved. Backgrounds use a separate
four-color training palette plus analytical sine stripes or checkerboards. Texture
amplitude is 14, frequencies are 4/7/10, and angles are 0/45/90/135 degrees.
The generated training color intervals are checked against evaluation intervals;
training does not use the evaluation's 12-by-12 interpolated random texture.

The completed local report's MMC values are **80.24 / 82.04 / 82.13%**, matching
PushT Ours in Tables 1 and 3. Both series use the historical fixed 100 scene seeds
200000–200099 and three appearance conditions, with four-command chunks, a
300-step limit, and success at coverage 0.95. Their historical configurations keep
three videos per condition (nine per method); no evaluation was rerun in this update.

## Original entry points and dependencies

In the original project environment, the documented launch sequence for each series is:

```bash
python -m exp.augcons_disjoint_vits.run prepare
python -m exp.augcons_disjoint_vits.smoke
python -m exp.augcons_disjoint_vits.run start --gpus <baseline_gpu> <gate_gpu> <residual_gpu> <signed_gate_gpu>

python -m exp.lowrank_aug_vits.run prepare
python -m exp.lowrank_aug_vits.smoke
python -m exp.lowrank_aug_vits.run start --gpu <gpu>
```

These commands target the original project, not this repository. The pipelines
import shared code from `exp.maskfree_vits` and `exp.lowrank_dinoact`; E11 also
uses the original teammate low-rank package. Copying only the two experiment
folders would leave unresolved imports and initialization/provenance dependencies.
Porting must preserve the original objective, initialization rules, fixed scene
protocol, output separation, and video evidence requirements.

## Distinctions from retained H variants and paper pose supervision

| Property | E11 / paper PushT Ours | Retained H_aug | Retained H_full |
| --- | --- | --- | --- |
| Training epochs | 100 | 50 | 50 |
| Updates | 36,200 | 27,150 | 27,150 |
| Augmentation batching | Original and augmented views contribute averaged BC per source batch | Expanded offline dataset | Expanded offline dataset |
| Auxiliary pose loss | None | None | Weight 0.1 from ACT decoder features |

Section 3.2's pose-supervised paper variant is also distinct:

| Property | Paper Section 3.2 | Retained H_pose |
| --- | --- | --- |
| Head input | 128-channel bottleneck grid before up-projection | First action-query ACT decoder feature, width 512 |
| Head | 1x1 Conv 128 to 8, ReLU, flatten 1,568, Linear 64, ReLU, Linear 4 | Linear 512 to 256, GELU, Linear 4 |
| Position target | x/512, y/512 | x/256-1, y/256-1 |
| Pose objective | Position Smooth L1 plus orientation MSE | Mean squared error across all four outputs |
| Pose weight | 0.1 | 0.1 |

The exact Section 3.2 implementation and its matched retrain were not identified
in the inspected original source files. Table 3's **77.85 / 75.22 / 75.81%** pose
result and **67.02 / 63.76 / 69.07%** matched baseline are retained as paper-reported
values, not attributed to H_pose or H_B50.

## RoboTwin IB-Adapter

The PDF reports E as IB-Adapter in Table 2: clean 15%, shot noise 5%/5%, blur
10%/25%, lens dirt 5%/0%, mean 9.29%, with 20 episodes per condition. Thus its
reported result is available. The inspected RoboTwin source directory does not
identify a separate IB-Adapter implementation, and the PDF's evaluated-baselines
paragraph still includes a TODO for E's local integration details. The existing
PushT IB-Adapter and the RoboTwin patch-weight experiment must not be substituted
for this executable-source gap.
