#!/usr/bin/env bash
# Project RoboOrchard
# Copyright (c) 2026 Horizon Robotics. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
set -euo pipefail

if [[ $# == 1 && ( "$1" == -h || "$1" == --help ) ]]; then
    printf '%s\n' \
        'Start the impolicyhub PI05 server; no installation or updates.' \
        'Usage: bash start.sh --checkpoint DIR [options]' \
        'Options: --host, --port, --logging_tag, --model-yaml, --config-name,' \
        '         --config-module, --action-steps, --supervisor-uri,' \
        '         --team-id, --evaluation-id.' \
        'Defaults: DROID joint-position config, 15 steps, 0.0.0.0:8765.' \
        'See README.md for options and ROBO_ORCHARD_PI05_RUNTIME_DIR.'
    exit 0
fi
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime_common.sh"
if [[ ! -x "$PI05_PYTHON" || ! -f "$PI05_MARKER" ]]; then
    printf 'PI05 environment is missing. Run bash "%s/install.sh" --runtime-dir "%s" first.\n' \
        "$PI05_PACKAGE_DIR" "$PI05_RUNTIME_DIR" >&2
    exit 1
fi
pi05_installation "$PI05_PYTHON" check
export OPENPI_DATA_HOME="$PI05_RUNTIME_DIR/cache/openpi"
export XDG_CACHE_HOME="$PI05_RUNTIME_DIR/cache"
export HF_HOME="$PI05_RUNTIME_DIR/cache/huggingface"
export JAX_COMPILATION_CACHE_DIR="$PI05_RUNTIME_DIR/cache/jax"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# Do not let an editable install from another checkout select the code.
exec "$PI05_PYTHON" -I -B -u -c '
import runpy
import sys

sys.path.insert(0, sys.argv.pop(1))
runpy.run_module("impolicyhub.policy.pi05.main", run_name="__main__", alter_sys=True)
' "$PI05_PROJECT_DIR" "$@"
