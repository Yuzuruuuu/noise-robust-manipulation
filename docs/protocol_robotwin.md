# RoboTwin 2.0 protocol

## Paper protocol and current defaults

The current paper (§4.1, Tables 2 and 4) reports 100 episodes per condition for
all methods over seven conditions: clean, shot noise L1/L2, Gaussian blur L1/L2,
and lens dirt L1/L2. The mean includes clean; the corruption mean excludes clean.
The paper's Ours combines rank 128, camera corruption augmentation and training-only
2D cup-box supervision. It uses 200 successful demonstrations, 36,088 original
plus 18,044 augmented frames, 50 epochs, batch size 64 and seed 42 (42,300 updates).

Current method templates set `scene_count` to 20. `evaluation_v2.json` requests
nine conditions (including Gaussian noise L1/L2), totaling 180 rollouts. The
final evaluators enforce this plan. These defaults do not execute the paper's
100-episode protocol; their nine-condition aggregate is not the paper's
seven-condition mean. The reported table counts are transcribed from the paper,
not established by running these templates.

## Executable setup

The supplied templates use `place_empty_cup`, three RGB cameras in fixed
head/left/right order, 14-dimensional robot state and action, and eight-command
ACT chunks. Standard A/B/D training uses 200 successful demonstrations, seed 42,
50 epochs, physical batch 64, and the final checkpoint. Validation-based checkpoint
selection is disabled. The exact model, augmentation, and evaluation settings are
in each method's JSON template.

## External installation and runtime config

The experiment expects an external workspace with `third_party/RoboTwin`, its
assets, and a simulator Python environment. The helper asset downloader additionally
expects `configs/sim/robotwin/versions.json` in that workspace. A bare RoboTwin clone
alone does not provide that outer workspace's metadata. Install RoboTwin and its
assets separately; pin its revision to
`ea8b21121ebb3cd201ff5b3fe361944ac94eda3f` and use the renderer specified by the
experiment (`optix` for the supplied final protocols).

Run from the repository root with the policy environment activated. The following
paths are examples to replace with local locations:

```bash
source .venv/bin/activate
export ROBOTWIN_WORKSPACE="$PWD/../robotwin-workspace"
export SIM_PYTHON="$ROBOTWIN_WORKSPACE/.envs/robotwin/bin/python"
export RUN="$PWD/results/robotwin/B_lowrank/run_001"
python scripts/configure_robotwin.py \
    --template experiments/robotwin/configs/experiment.json \
    --agentic-root "$ROBOTWIN_WORKSPACE" \
    --simulation-python "$SIM_PYTHON" \
    --output "$RUN/runtime.json"
export LOW_RANK_ROBOTWIN_CONFIG="$RUN/runtime.json"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m experiments.robotwin.scripts.prepare_plan --output "$RUN/preflight"
```

Inspect `preflight/preflight.json`; a generated plan is not a passing simulator
admission. The helper adds `agentic_root`, `simulation_python`, `training_python`,
and `lerobot_source` to a local copy without changing model/training settings.
Keep this runtime file and all absolute paths out of Git. The relative `backbone`
path resolves from the repository root. Do not change source/configuration after
an evaluation signature or training manifest is frozen.

## B baseline: collect, prepare, train, evaluate

Once simulator assets, expert collection, and rendering work:

```bash
"$SIM_PYTHON" -m experiments.robotwin.scripts.collect --output "$RUN/data/native"
"$SIM_PYTHON" -m experiments.robotwin.scripts.freeze_scenes --output "$RUN/initial_states.json"
python -m experiments.robotwin.scripts.prepare_data \
    --collection "$RUN/data/native/dataset.json" --output "$RUN/data/cache"
python -m experiments.robotwin.scripts.train \
    --cache "$RUN/data/cache" --output "$RUN/runs/B_lowrank_seed42"
python scripts/record_robotwin_environment.py \
    --simulation-python "$SIM_PYTHON" --output "$RUN/evaluation_packages.json"
python -m experiments.robotwin.scripts.evaluate \
    --scenes "$RUN/initial_states.json" \
    --checkpoint "$RUN/runs/B_lowrank_seed42/final.pt" \
    --output "$RUN/evaluation"
```

`evaluate` writes `summary.json`, episode traces, and videos. The standard
corruption grid comes from `corruptions.json`; `evaluation_v2.json` defines the
separate final comparison grid. Do not combine different grids into one result.
For A or D, generate a separate runtime config from the corresponding template and
use a separate method directory. Frozen scenes and cache manifests include config
hashes: reuse must follow the method's explicit scene/cache conversion tools,
not manual removal of their checks.

## Paired comparisons and I (Ours)

The advanced E/F/G/H/I supervisors require baseline evidence, not only weights:
`provenance.json` records simulator/source/backbone/asset hashes, and
`evaluation_packages.json` records both policy and simulation package versions.
Use the baseline pipeline's provenance collection when constructing that baseline.
The supplied archive contains no completed baseline artifacts. Historical package
inventories from a different machine are intentionally not a release dependency.
The environment audits now compare against the selected B baseline directory's
`evaluation_packages.json`; comparisons still reject version drift. G reads asset
hashes from that same baseline's `provenance.json`.

I adds 50% offline augmentation and training-only 2D bounding-box supervision.
Its accepted cache must contain the projected labels, validity masks, paired
augmentation lineage, and independent admission records. The `i_replay`,
`i_collect_shard`, `i_labels`, `i_dataset`, and `audit_i_*` modules implement those
checks. `run_i_training` also requires the root's `runtime.data_accepted.json`,
initialization pin, and baseline paths. These generated artifacts are not bundled.
Once those prerequisites are present, the final low-level commands are:

```bash
# LOW_RANK_ROBOTWIN_CONFIG must select the accepted I runtime configuration.
python -m experiments.robotwin.scripts.i_train \
    --cache "$RUN/data/cache" --output "$RUN/runs/I_seed42" \
    --checkpoint-dir "$RUN/checkpoints" \
    --admission "$RUN/reports/preflight_batch64_v1/admission.json"
python -m experiments.robotwin.scripts.i_evaluate \
    --scenes "$RUN/initial_states.json" --checkpoint "$RUN/checkpoints/final.pt" \
    --output "$RUN/evaluation_20" --gpus 0
python -m experiments.robotwin.scripts.i_report --root "$RUN"
```

The final report requires completed supervisor, training, and I/H/B paired-audit
records. The three commands alone do not create those upstream records. Refer to
`run_i_training.py` and `run_i_evaluation.py` for the guarded orchestration and
`audit_i_pairs.py` for paired-report acceptance. This source release does not
claim a fresh I pipeline has been executed.

## Artifacts and videos

Store each run as `results/robotwin/<method>/<run>/`, with separate `data`, `runs`,
`evaluation`, and `reports` folders. The evaluators retain `policy_input.mp4` and
associated traces. Preserve at least five episode videos per task when publishing
sampled large evaluations; keep all videos referenced by an acceptance manifest.
A training smoke run may use `train --smoke-steps`, with output under
`results/smoke/<run>/`. After it passes, summarize its checks in Markdown and delete
its disposable artifacts. Admission evidence consumed by formal training must
remain attached to that formal run.
