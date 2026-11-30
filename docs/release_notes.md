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

The initial ZIP did not include the paper and separate E10/E11 definitions.
On 2026-11-30 the user identified `main.pdf` and the original project directory.
Tables 1–4 and the E10/E11 definitions/configurations have now been reconciled and
documented, including source SHA-256 hashes. E10/E11 historical report rows match
their paper values. No model training or policy evaluation was rerun for this update.

The mapping now identifies PushT Ours as E11, not H_full. The paper's bottleneck
pose head also differs from the retained decoder-based H_pose implementation.
E10/E11 pipeline porting and identification of the exact paper pose/RoboTwin
IB-Adapter executable sources remain separate work. The PDF establishes the
RoboTwin IB-Adapter result, but does not supply that executable implementation.
The public repository exists; updating the paper's old links still requires its
editable report sources.

CPU tests that previously read absent historical datasets and baseline reports now
use explicitly synthetic, temporary fixtures. Scene selection and mutation
rejection are still tested. The native codec fixture is copied byte-for-byte from
the pinned RoboTwin revision with its license and SHA-256 provenance. These tests
do not establish that a historical baseline was reproduced or that the simulator
can render. Formal-run evidence requirements remain unchanged.
