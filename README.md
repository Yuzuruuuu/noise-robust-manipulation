# Noise Robust Visual Representations for Robotic Manipulation

HKU COMP9501 Group 14. Research code for DINOv3 + ACT policies on PushT and
RoboTwin 2.0, including low-rank visual projections, consistency training,
patch weighting, a visual VAE, IB-Adapter, and augmentation with auxiliary supervision.

```mermaid
flowchart LR
    RGB[RGB observations] --> DINO[DINOv3 patch features]
    DINO --> RMS[Patch RMS normalization]
    RMS --> Projection[Dense / low-rank / IB-Adapter projection]
    Projection --> ACT[ACT transformer]
    State[Robot state] --> ACT
    ACT --> Actions[Action chunk]
    ACT -. training only .-> Auxiliary[RoboTwin 2D box head]
```

This is a source release. Training data, model weights, simulator assets, and raw
historical rollout artifacts are not bundled. Reported numerical results have been
transcribed from the supplied `main.pdf` in [paper_results.md](docs/paper_results.md).
The diagram is a simplified interface overview; the separate PushT pose variant
and its relationship to the shipped H experiments are explained below.

## Paper-to-code mapping

| Paper method | PushT implementation | RoboTwin implementation |
| --- | --- | --- |
| A: dense projection | `pusht_lowrank`, `A_full.json` | `baseline_full.json` |
| B: low-rank projection | `pusht_lowrank`, `B_lowrank.json` | `experiment.json` |
| C: consistency only | `pusht_lowrank`, `C_consistency.json` | Not included |
| D: low-rank + consistency | `D_lowrank_consistency.json` | `D_lowrank_consistency.json` |
| E: IB-Adapter | `pusht_stablevla`, `method.json` | Paper Table 2 reports results; separate source not yet located |
| F: visual VAE | `F_vae_latent128.json` | `F_vae_latent128.json` |
| G: large backbone | `G_full_dinov3_large.json` | `G_full_dinov3_large.json` |
| Ours | E11 `B_lowrank_aug` in the original project; definition recovered | `I_lowrank_augmentation_bbox.json` |
| Additional H experiments | `H_aug`, `H_pose`, `H_full` (distinct from paper E11 / pose variant) | `H_lowrank_augmentation.json` |
| Additional patch-weight experiment | `E_lowrank_patch_weight.json` | `E_lowrank_patch_weight.json` |

**Code E is patch weighting; paper E is IB-Adapter.** See
[experiment_mapping.md](docs/experiment_mapping.md) for exact modules, preparation
steps, and available ablations. E10/E11 definitions and configuration snapshots
are in [ablation_definitions.md](docs/ablation_definitions.md); their original
training pipelines have not yet been ported into this repository.

**PushT Ours uses low-rank + background augmentation only (E11), not `H_full`.**
Section 3.2's pose head acts on the bottleneck feature map; the retained `H_pose`
head acts on the ACT decoder output. They must not be assigned the same paper result.

## Installation

Use Python 3.12 on Linux. Training uses PyTorch 2.7.1 and an appropriate CUDA
runtime; CPU installation is sufficient for unit tests. FFmpeg is needed for videos.

```bash
bash scripts/setup_env.sh
source .venv/bin/activate
python scripts/download_assets.py
python scripts/prepare_pusht_lerobot.py
python scripts/verify_pusht_lerobot.py
```

For CPU-only validation use `CPU_ONLY=1 bash scripts/setup_env.sh` instead.
DINOv3 access may require accepting the upstream model terms and authenticating
with Hugging Face. Credentials belong in the local credential store, never in
configuration files. The downloader pins the ViT-S revision and verifies sizes
and SHA-256 hashes. Large-backbone setup is documented in the PushT protocol.

## Reproduction

Run all commands from the repository root. The standard PushT A–D sequence is:

```bash
python -m experiments.pusht_lowrank.scripts.prepare
for group in A_full B_lowrank C_consistency D_lowrank_consistency; do
    python -m experiments.pusht_lowrank.scripts.train --group "$group"
    python -m experiments.pusht_lowrank.scripts.evaluate --group "$group"
done
python -m experiments.pusht_lowrank.scripts.report
```

For the other PushT variants and their required admission checks, see
[protocol_pusht.md](docs/protocol_pusht.md). RoboTwin requires a separately installed
simulator and assets; its complete configuration, collection, training, and
assessment sequence is in [protocol_robotwin.md](docs/protocol_robotwin.md).
These experiments have different budgets. Do not treat historical or unmatched
budgets as controlled comparisons.

Keep run artifacts under their experiment family, method, and run identifier.
PushT uses `experiments/<family>/runs/` and `evaluation/<method>/`; RoboTwin accepts
explicit output paths. Preserve evaluation videos (at least five episodes per task
when sampling a large evaluation; existing evaluators record more). Put smoke
artifacts in `results/smoke/<run>/`, then delete successful smoke artifacts after
writing a Markdown description. Failed smoke artifacts remain available for diagnosis.

## Validation

```bash
python scripts/validate_release.py
```

The validator checks Python syntax, JSON, obsolete paths, private infrastructure
references and likely credential values, imports ten core LeRobot modules, and
runs all 33 retained CPU test files. Logs and summaries go to
`results/validation/<UTC timestamp>/<suite>/`. CI runs the same command on
Python 3.12 with CPU PyTorch. A local pass does not imply GitHub Actions has run.

## Main results

Reported values from `main.pdf`, Tables 1–2 (page 7). These are historical paper
results, not new benchmark runs. PushT reports mean maximum coverage (MMC, %),
with 100 episodes per background:

| Method | Original | Color | Texture |
| --- | ---: | ---: | ---: |
| A: full-channel | 60.87 | 39.96 | 40.06 |
| B: low-rank | 79.79 | 77.05 | 78.30 |
| C: full-channel + consistency | 17.01 | 17.53 | 17.77 |
| D: low-rank + consistency | 80.19 | 79.37 | 74.43 |
| E: IB-Adapter | 78.54 | 76.00 | 78.00 |
| F: visual VAE | 24.49 | 19.56 | 18.58 |
| Ours (E11: low-rank + background augmentation) | 80.24 | 82.04 | 82.13 |

RoboTwin reports success rate (%). The mean includes clean plus six shot-noise,
blur, and lens-dirt conditions:

| Method | Episodes per condition | Clean | Seven-condition mean |
| --- | ---: | ---: | ---: |
| A: full-channel | 100 | 33 | 20.29 |
| B: low-rank | 100 | 26 | 21.00 |
| D: low-rank + consistency | 20 | 0 | 0.00 |
| E: IB-Adapter | 20 | 15 | 9.29 |
| F: visual VAE | 20 | 0 | 0.00 |
| Ours (I: augmentation + 2D box supervision) | 20 | 40 | 29.29 |

The [complete Tables 1–4](docs/paper_results.md) include component and
encoder-capacity comparisons, with [machine-readable values](docs/paper_results.json)
and source hashes. E10/E11 definitions and their historical summaries were found
in the original project; their matching rows were cross-checked against the PDF.
The remaining source gaps are the E10/E11 pipeline port, the exact Section 3.2
pose implementation, and a separately identified RoboTwin IB-Adapter implementation.
Reported results and executable source coverage are tracked separately.

## Layout and licenses

`experiments/pusht_lowrank`, `experiments/pusht_stablevla`, and
`experiments/robotwin` retain the two-level directory depth used by their path
resolvers. `third_party/lerobot` contains LeRobot 0.4.3 with DINOACT extensions
and a reduced set of dependencies. The identical PushT environment/architecture
copies are retained and checked through provenance hashes.

Project code is released under [Apache-2.0](LICENSE), except code with its own
preserved notices. StableVLA vendored utilities carry their original MIT license;
ACT components retain Apache-2.0 notices. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
