#!/usr/bin/env bash
# Compatibility entry point; setup_env.sh owns environment installation.
set -euo pipefail
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/setup_env.sh" "$@"
