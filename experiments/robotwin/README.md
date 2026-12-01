# RoboTwin 2.0 experiments

This package implements A/B/D, patch weighting (code E), visual VAE (F), ViT-L (G),
augmentation (H), and augmentation with training-only 2D box supervision (I).
The paper's RoboTwin Ours implementation is I (low rank + corruption augmentation
+ training-only 2D cup-box supervision). The supplied paper reports E
(IB-Adapter) results, but its separate executable source has not been located in
the inspected RoboTwin sources. See [the paper results](../../docs/paper_results.md).

Read [the RoboTwin protocol](../../docs/protocol_robotwin.md) before starting a run.
It describes the external simulator layout, local runtime configuration, provenance
requirements, output paths, and video retention. See [the method mapping](../../docs/experiment_mapping.md).
CPU tests do not require launching the native simulator.
