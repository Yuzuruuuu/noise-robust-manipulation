#!/usr/bin/env bash
set -euo pipefail
PUSHT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PUSHT_ROOT"
export HF_HOME="$PUSHT_ROOT/cache/huggingface-lerobot"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export DINOV3_LOCAL_FILES_ONLY=1 WANDB_MODE=disabled
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
# Isolated Python ignores any inherited PYTHONPATH inherited from the shell.
exec .venv/bin/python -I -m lerobot.scripts.lerobot_train \
  --config_path="$PUSHT_ROOT/configs/pusht_dinoact.json" "$@"
