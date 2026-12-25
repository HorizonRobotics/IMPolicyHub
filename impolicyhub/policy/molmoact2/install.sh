#!/usr/bin/env bash
# Project IMPolicyHub
#
# Copyright (c) 2026 Horizon Robotics. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

set -euo pipefail

model_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
model_env="$model_dir/.venv"
install_marker="$model_env/.impolicyhub-installed"

if [[ ! -f "$model_dir/../../../pyproject.toml" ]]; then
    echo "Run install.sh from the impolicyhub source checkout." >&2
    exit 1
fi
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
    echo "The locked MolmoAct2 DROID environment requires Linux x86_64." >&2
    exit 1
fi
if ! command -v uv >/dev/null 2>&1; then
    echo "Install uv and add it to PATH before running bash install.sh." >&2
    exit 1
fi

unset VIRTUAL_ENV
rm -f -- "$install_marker"
UV_PROJECT_ENVIRONMENT="$model_env" uv sync --project "$model_dir" \
    --locked --python 3.12 --no-dev
uv pip check --python "$model_env/bin/python"
"$model_env/bin/python" -m impolicyhub.policy.molmoact2.main \
    --help >/dev/null
touch "$install_marker"
