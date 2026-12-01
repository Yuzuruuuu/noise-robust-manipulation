# PushT low-rank experiments

This package implements A–D, patch weighting (code E), visual VAE (F), ViT-L (G),
and H augmentation/pose ablations. `H_full_spatial` implements the components of
paper PushT Ours (rank 128 + spatial pose + background augmentation);
`H_pose_spatial` omits augmentation. See [spatial pose supervision](../../docs/pusht_pose_supervision.md)
for paper correspondence, current training budgets and result status.
Keep the package depth unchanged: `scripts/`
resolves this directory and the repository root from its own location.

See [the PushT protocol](../../docs/protocol_pusht.md) for setup and command sequences,
and [the experiment mapping](../../docs/experiment_mapping.md) for paper labels.
Unit tests run through `python scripts/validate_release.py` from the repository root.
Generated checkpoints, evaluation traces, videos, and analysis are ignored by Git.
