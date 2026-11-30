# Third-party notices

- `third_party/lerobot`: Hugging Face LeRobot 0.4.3 and the supplied DINOACT
  extensions, under the included Apache-2.0 license and retained file headers.
  This release removes unused hardware extensions, camera SDK copies, RL entry
  points, examples, and upstream development assets. The retained generic training
  logger was moved to `utils/training_wandb.py`; the training import was updated.
  The offline model environment variable, robot factory, and CLI metadata were adjusted.
- `experiments/pusht_stablevla/vendor/nn_utils.py` and the reference implementation:
  DAGroup-PKU/HumanNet (StableVLA), commit
  `e3c6ca8a0638c87543ad0269692806c33afb8a46`. Original MIT terms are retained in
  `experiments/pusht_stablevla/vendor/LICENSE`. Source paths and hashes are recorded
  in `configs/provenance.json` within that experiment.
- ACT-derived components retain their source headers and
  `experiments/pusht_stablevla/vendor/LICENSE-ACT-Apache-2.0`.
- PushT environment files retain their original source comments. Both copies are
  kept byte-identical for protocol compatibility.
- DINOv3 weights, PushT data, and RoboTwin simulator/assets are downloaded or
  installed separately and remain subject to their upstream terms. This repository's
  license does not replace those terms.

Changes made during source preparation are described in `docs/release_notes.md`.

- `experiments/robotwin/tests/fixtures/third_party/RoboTwin`: the native image codec
  from RoboTwin commit `ea8b21121ebb3cd201ff5b3fe361944ac94eda3f`, with its MIT
  license. `provenance.json` pins the exact source bytes. This fixture does not
  include or emulate the simulator.
