# Source preparation notes

The supplied archive was extracted into a new directory without importing Git
history. The three retained experiment families were moved into `experiments/`
without changing the depth used by their root resolvers. Obsolete experiments,
cluster operations, internal documentation, hardware extensions, and camera SDK
copies were removed.

Import paths, subprocess module names, source/config paths, model cache locations,
and offline-loading variables were updated. Identical PushT source copies remain
separate; StableVLA provenance paths and hashes were checked. The native environment
check now compares the adapter with its retained native environment implementation.
The preparation manifest references the new protocol document.

Two changes to the supplied plan were necessary to preserve dependencies:

- The PushT dataset archive checksum was retained in `configs/pusht_assets.json`;
  the converter still requires it after obsolete asset locks are removed.
- The generic LeRobot training logger was retained under `utils/`; optional GUI
  visualization dependencies were separated from the NumPy 1.x experiment stack.
  Generic factory-registered policy modules remain to preserve imports.

Advanced RoboTwin checks read package inventories and asset hashes from the chosen
baseline's run artifacts. No check was changed to accept missing baseline evidence.
The source audit distinguishes credential-shaped strings from normal API identifiers.
A raw substring search for common API prefixes or hyphenated CSS classes is not a
reliable credential detector.

New files provide environment setup, pinned asset download and verification,
local RoboTwin configuration, environment recording, source auditing, CPU test
execution, documentation, licenses, and GitHub Actions configuration.

The 2026-12-01 supplied paper's Tables 1–4 are transcribed with its SHA-256 checksum,
updated table pages, six-row PushT ablation table and reported 100-episode RoboTwin
sample counts. These are paper-reported values, not new evaluation evidence.
Paper configurations are documented independently of local experiment identifiers.
External experiment snapshots and their source-mapping records are not included.
`H_aug` provides low-rank projection with background augmentation; its settings
and commands are documented in the PushT protocol. `H_pose_spatial` and
`H_full_spatial` implement the paper's bottleneck-map pose head, normalized targets
and spatial loss. `H_full_spatial` adds background augmentation as in paper Ours.
Legacy `H_pose` and `H_full` retain the ACT decoder head. Paper training and
evaluation protocols are distinguished from the current executable defaults. The PDF establishes
the RoboTwin IB-Adapter result, but does not supply that executable implementation.
No model training or policy evaluation was rerun for this documentation update.
The current PDF links to the public `Yuzuruuuu/noise-robust-manipulation` repository.

CPU tests that previously read absent historical datasets and baseline reports now
use explicitly synthetic, temporary fixtures. Scene selection and mutation
rejection are still tested. The native codec fixture is copied byte-for-byte from
the pinned RoboTwin revision with its license and SHA-256 provenance. These tests
do not establish that a historical baseline was reproduced or that the simulator
can render. Formal-run evidence requirements remain unchanged.
