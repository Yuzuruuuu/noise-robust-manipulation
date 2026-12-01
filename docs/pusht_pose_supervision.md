# PushT spatial pose supervision

`H_pose_spatial` predicts the current T-block pose from the `[128, 14, 14]` map
between the two layers of the rank-128 visual projection. `H_full_spatial`
combines the same supervision with the H background augmentation. The earlier
`H_pose` and `H_full` variants predict pose from the first ACT decoder action
token and use a four-component MSE with coordinates scaled to `[-1, 1]`.

The spatial head uses `Conv2d(128, 8, 1) → ReLU → Flatten → Linear(1568, 64) →
ReLU → Linear(64, 4)` and has 101,708 trainable parameters. The target is
`[x / 512, y / 512, sin(theta), cos(theta)]`, from the aligned current-frame
label in the H training dataset. The objective adds `0.1 * (position Smooth L1 +
orientation MSE)` to the existing ACT loss. Each term averages its two components
per sample before the batch reduction. The auxiliary loss updates the head,
down-projection and DINOv3 backbone. Deployment uses RGB and pusher position, and
the exported policy weights exclude the auxiliary head.

## Correspondence with the current paper

These spatial heads implement §3.2. `H_full_spatial` combines the rank-128
interface, spatial pose objective and foreground-preserving augmentation described
as PushT Ours in §3.3. `H_pose_spatial` is the low-rank + pose variant. The older
decoder-head groups remain separate implementations.

The paper specifies 200 training trajectories and 100 training epochs. Current
local groups use the 185-training/21-development split and 50 epochs shown below.
The original 100-epoch pose study is described separately under Source experiment
results. Neither its metrics nor the paper's combined-model metrics are newly
measured results of these local groups. The full-channel-only pose ablation in
Table 3 has no corresponding group in this package.

## Local experiment protocol

| Group | Training images | Epochs | Updates |
| --- | --- | ---: | ---: |
| `H_pose_spatial` | 23,136 original | 50 | 18,100 |
| `H_full_spatial` | 23,136 original + 11,568 augmented | 50 | 27,150 |

Both variants use the shared ACT initialization, rank-128 SVD initialization,
training seed 42, auxiliary initialization seed 4242 and batch size 64. The H
evaluation uses the final checkpoint and seeds `200000–200099` under
`original`, `color_native` and `texture_native`. Each group yields 300 episodes
with video evidence. New group names give each variant its own training,
deployment and evaluation directories. For a frozen decoder-head run, use its
recorded source revision and matching manifest when resuming or auditing.

Run the common asset, dataset and initialization setup from the
[PushT protocol](protocol_pusht.md). Use the same verified H labels and
augmentation as the comparison runs. In a fresh workspace, the following
preparation generates the foreground-preserving augmentation required by the H
aggregate audit.

```bash
python -m experiments.pusht_lowrank.scripts.h_prepare --audit-only
python -m experiments.pusht_lowrank.scripts.h_select
python -m experiments.pusht_lowrank.scripts.h_background
```

```bash
for group in H_pose_spatial H_full_spatial; do
    python -m experiments.pusht_lowrank.scripts.h_data_check --group "$group"
    python -m experiments.pusht_lowrank.scripts.h_check --group "$group"
done
python -m experiments.pusht_lowrank.scripts.h_aug_check --group H_full_spatial
for group in H_pose_spatial H_full_spatial; do
    python -m experiments.pusht_lowrank.scripts.h_job --group "$group"
    python -m experiments.pusht_lowrank.scripts.h_video_check --group "$group"
done
```

`h_job` runs training, the pose diagnostic, deployment checks and evaluation.
For the five-group audit, capture the mid-epoch replay with `h_resume_check
--group <group>` while each group trains. Once the three H controls (`H_B50`,
`H_aug`, `H_B_steps27150`) and both spatial variants have complete audit records
from the same source, run `python -m experiments.pusht_lowrank.scripts.h_report
--spatial`. The audit verifies artifact hashes and the report writes
`H_SPATIAL_REPORT.md` and `evaluation/H_spatial_comparison.json` inside the
experiment directory.

## Source experiment results

The implementation comes from `patch-policy-prevalidation` branch `dev_shu`,
commit `0b133c1c5e6cee6dc378fe1b19c1f6057d9f902a`. The source method is `I_pose`
in `exp/privileged_b_v1`. The results are recorded in the source repository's
`docs/archive/reports/low_rank_supervision_results.md` and
`docs/archive/reports/low_rank_supervision_experiments.md`.

| Method | Original success | Color success | Texture success | Background-shift mean success | Background-shift mean maximum coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| `B_ref` | 18% | 17% | 26% | 21.5% | 0.6642 |
| `I_pose` | 47% | 49% | 53% | 51.0% | 0.7552 |

`I_pose` improved mean success under background shifts by **29.5 percentage
points**, with a paired 95% bootstrap interval of **[20.5, 38.5]**. The source
trained for 100 epochs (36,200 updates) with seed 42 on original images and
evaluated 100 paired initial states (`930000–930099`) across the same three
background families. The interval quantifies variation across initial states
for that trained pair. The study used a single training seed and did not test
whether the gain is specific to the rank-128 architecture.

Local closed-loop results for `H_pose_spatial` and `H_full_spatial` are pending.
To measure the effect of replacing the decoder-head scheme locally, compare
`H_pose_spatial` with `H_pose` and `H_full_spatial` with `H_full` on the same
training budgets, data and evaluation scenes. Use paired scene differences for
success rate and mean maximum coverage.
