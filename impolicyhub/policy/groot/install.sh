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

groot_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
groot_project="$(cd -- "$groot_dir/../../.." && pwd)"
groot_runtime="$groot_dir/.venv"
groot_upstream="$groot_runtime/upstream"
groot_revision=23ace64f17aa5015259b8609d371eb61a357c776

if [[ ! -f "$groot_project/pyproject.toml" ]]; then
    echo "Run install.sh from the impolicyhub source checkout." >&2
    exit 1
fi

mkdir -p "$groot_runtime"
if [[ ! -x "$groot_runtime/server/bin/python" ]]; then
    uv venv --python 3.11 "$groot_runtime/server"
fi
groot_server_python="$groot_runtime/server/bin/python"
uv pip install --python "$groot_server_python" \
    "numpy==2.2.6" "websockets==15.0.1" "PyYAML==6.0.2" "setuptools==80.9.0"
uv pip install --python "$groot_server_python" --no-build-isolation \
    --no-deps -e "$groot_project"
touch "$groot_runtime/server/.impolicyhub-installed"

if [[ ! -d "$groot_upstream/.git" ]]; then
    git init --quiet "$groot_upstream"
fi
if [[ "$(git -C "$groot_upstream" rev-parse --verify HEAD 2>/dev/null || true)" != "$groot_revision" ]]; then
    git -C "$groot_upstream" fetch --no-tags --depth=1 \
        https://github.com/NVIDIA/Isaac-GR00T.git "$groot_revision"
    git -C "$groot_upstream" checkout --quiet --detach "$groot_revision"
fi

# Use NVIDIA's lock file and indexes, independent of the server environment.
unset UV_PROJECT_ENVIRONMENT VIRTUAL_ENV
uv sync --project "$groot_upstream" --python 3.10 --locked
