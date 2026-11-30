# Reported paper results

Source: the user-supplied `main.pdf`, SHA-256 `b0571414dddd868f168c73b6edadf07d725cc7641687039064748a6d80d2d4fd`.
Tables 1–2 are on page 7; Tables 3–4 are on page 9. All numbers are percentages.
These are reported historical results, not measurements from the source-release CPU tests.
The PDF contains draft TODOs; no confidence intervals or failure explanations are inferred here.
The original PDF and raw rollout artifacts are not bundled.
Machine-readable values: [paper_results.json](paper_results.json). Paper metadata and checksum are recorded in that JSON file.

## Table 1: mean maximum coverage

| Method | original | color | texture |
| --- | --- | --- | --- |
| A: full-channel | 60.87 | 39.96 | 40.06 |
| B: low-rank | 79.79 | 77.05 | 78.30 |
| C: full-channel + consistency | 17.01 | 17.53 | 17.77 |
| D: low-rank + consistency | 80.19 | 79.37 | 74.43 |
| E: IB-Adapter | 78.54 | 76.00 | 78.00 |
| F: visual VAE | 24.49 | 19.56 | 18.58 |
| Ours (low-rank + background augmentation) | 80.24 | 82.04 | 82.13 |

## Table 2: success rate

| Method | n per condition | clean | shot_noise_L1 | shot_noise_L2 | blur_L1 | blur_L2 | lens_dirt_L1 | lens_dirt_L2 | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A: full-channel | 100 | 33.00 | 37.00 | 2.00 | 39.00 | 25.00 | 6.00 | 0.00 | 20.29 |
| B: low-rank | 100 | 26.00 | 39.00 | 19.00 | 29.00 | 20.00 | 13.00 | 1.00 | 21.00 |
| D: low-rank + consistency | 20 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| E: IB-Adapter | 20 | 15.00 | 5.00 | 5.00 | 10.00 | 25.00 | 5.00 | 0.00 | 9.29 |
| F: visual VAE | 20 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Ours (I) | 20 | 40.00 | 35.00 | 25.00 | 25.00 | 30.00 | 30.00 | 20.00 | 29.29 |

## Table 3: mean maximum coverage

| Method | original | color | texture |
| --- | --- | --- | --- |
| Low-rank only (primary B) | 79.79 | 77.05 | 78.30 |
| Low-rank only (matched retrain) | 67.02 | 63.76 | 69.07 |
| Low-rank + pose supervision | 77.85 | 75.22 | 75.81 |
| Full-channel + augmentation + consistency | 52.95 | 46.48 | 51.63 |
| Ours (low-rank + background augmentation) | 80.24 | 82.04 | 82.13 |

## Table 4: success rate

| Method | n per condition | clean | shot_noise_L1 | shot_noise_L2 | blur_L1 | blur_L2 | lens_dirt_L1 | lens_dirt_L2 | Mean | Corruption mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A: full-channel (ViT-S/16) | 100 | 33.00 | 37.00 | 2.00 | 39.00 | 25.00 | 6.00 | 0.00 | 20.29 | 18.17 |
| Ours (I) | 20 | 40.00 | 35.00 | 25.00 | 25.00 | 30.00 | 30.00 | 20.00 | 29.29 | 27.50 |
| G: ViT-L/16 | 20 | 35.00 | 30.00 | 35.00 | 35.00 | 50.00 | 45.00 | 10.00 | 34.29 | 34.17 |

Table 1 uses 100 episodes per background. Table 3 combines separate experiment series;
compare pose supervision with its matched retrain, not the primary B row.
Table 2/4 means include clean; corruption means exclude clean and include six perturbations.
The published tables select seven RoboTwin conditions. The repository also has wider grids;
their all-condition aggregates must not be substituted for these seven-condition means.

## Implementation correspondence

- Paper PushT Ours combines low-rank projection and background augmentation, with no pose or consistency loss.
- Table 3 full-channel augmentation + consistency is a paper-reported configuration without a corresponding implementation here.
- The repository provides `H_pose` (low-rank + pose supervision) and `H_full` (augmentation + pose supervision). Their decoder-based head, normalized targets, and loss are documented in [protocol_pusht.md](protocol_pusht.md).
- RoboTwin Ours is `I_lowrank_augmentation_bbox`; the PDF explicitly identifies this run.
- RoboTwin IB-Adapter is reported in Table 2. Its separate executable source is not identified in the inspected RoboTwin directory; the paper also leaves local integration details as a TODO.

See [protocol_pusht.md](protocol_pusht.md) for H experiment settings and commands.
