# Local release validation

Initial release validation: 2026-11-30 (Asia/Hong_Kong).
Paper documentation update: 2026-12-01 (Asia/Hong_Kong).

The local environment uses Python 3.12.15, PyTorch 2.7.1+cpu, TorchVision 0.22.1+cpu,
TorchCodec 0.4.0, NumPy 1.26.4, Transformers 4.57.6, and the editable LeRobot 0.4.3
subset. The CPU setup script and dependency consistency check completed successfully.

At the initial release revision, the retained 33 test files executed 105 tests:
PushT low-rank 31, PushT IB-Adapter 6, and RoboTwin 68. All passed with no skipped tests in that full local run.
The ten required LeRobot imports, Python compilation, JSON parsing, relative-module
resolution, obsolete-path audit, private-reference scan, and credential-pattern
scan also passed.

The PushT audit fixture runs actual CPU physics with a stationary diagnostic policy
for 300 steps and checks its 301-frame MP4, checksum, metadata, action chunking,
seeds, coverage, and stopping rules. Deliberately corrupted records are rejected.
Successful smoke artifacts are deleted; their descriptions remain under
`results/smoke/`. Additional engineering smoke checks cover asset integrity/path
traversal, GPU selection admission, local runtime configuration, and baseline
package-inventory drift.

RoboTwin CPU tests use the exact pinned native codec and temporary synthetic
scene/dataset/report fixtures. They do not launch SAPIEN or demonstrate trained
policy success.

This repository consolidates, cleans up, and ports the original project into a
single source release. Validation to date has focused on migration integrity and
engineering checks; formal model training, benchmark evaluation, and numerical
reproduction of the paper results have not yet been completed in this repository.
The initial published commit `b07a7bf`
also passed [GitHub Actions run 46391097167](https://github.com/Yuzuruuuu/noise-robust-manipulation/actions/runs/46391097167).

At commit `35b17d6`, the four H component tests passed, including the new spatial
head's dimensions, targets and loss reductions. A full-suite result for that
revision is not claimed by the initial release totals above.

Documentation now follows the current 10-page PDF: PushT Ours combines low rank,
spatial pose supervision and augmentation; Table 3 contains six component rows;
RoboTwin tables report 100 episodes per condition. The PDF checksum and table pages
are recorded in `docs/paper_results.json`. Paper protocols are distinguished from
current local defaults in the benchmark guides. Updating reported sample counts
and method names does not verify checkpoint or rollout provenance. Formal training,
evaluation and numerical reproduction remain outstanding in this repository.

Detailed local logs are in `results/validation/` and are excluded from the source
release. Vendored reference files retain upstream whitespace so that their original
provenance hashes remain valid.
