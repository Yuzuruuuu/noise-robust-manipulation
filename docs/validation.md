# Local release validation

Date: 2026-11-30 (Asia/Hong_Kong).

The local environment uses Python 3.12.15, PyTorch 2.7.1+cpu, TorchVision 0.22.1+cpu,
TorchCodec 0.4.0, NumPy 1.26.4, Transformers 4.57.6, and the editable LeRobot 0.4.3
subset. The CPU setup script and dependency consistency check completed successfully.

The retained 33 test files execute 105 tests: PushT low-rank 31, PushT IB-Adapter 6,
and RoboTwin 68. All passed with no skipped tests in the final full local run.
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

Paper tables were checked against the supplied PDF. The paper checksum, means,
and documentation links were verified. H experiment settings are documented in
the PushT protocol. Transcribing reported results is separate from reproducing them.

Detailed local logs are in `results/validation/` and are excluded from the source
release. Vendored reference files retain upstream whitespace so that their original
provenance hashes remain valid.
