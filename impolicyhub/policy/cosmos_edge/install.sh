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

edge_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
edge_project="$(cd -- "$edge_dir/../../.." && pwd)"
edge_runtime="$edge_dir/.venv"
edge_source="$edge_runtime/upstream"
edge_env="$edge_runtime/model"
edge_hf_env="$edge_runtime/hf-cli"
edge_revision=62532c775c801084860f18402a1181c4bc4914a7
edge_uv_version=0.11.29
edge_group="${COSMOS_EDGE_CUDA_GROUP:-cu128-train}"

if [[ ! -f "$edge_project/pyproject.toml" ]]; then
    echo "Run install.sh from the impolicyhub source checkout." >&2
    exit 1
fi
case "$edge_group" in
    cu128-train|cu130-train) ;;
    *)
        echo "COSMOS_EDGE_CUDA_GROUP must be cu128-train or cu130-train." >&2
        exit 1
        ;;
esac
if ! command -v uv >/dev/null; then
    echo "Install uv $edge_uv_version before running install.sh." >&2
    exit 1
fi
edge_uv=(uv)
if [[ "$(uv --version)" != "uv $edge_uv_version"* ]]; then
    edge_uv=(uv tool run --from "uv==$edge_uv_version" uv)
fi
"${edge_uv[@]}" --version

mkdir -p "$edge_runtime"
if [[ ! -d "$edge_source/.git" ]]; then
    git init --quiet "$edge_source"
fi
if [[ "$(git -C "$edge_source" rev-parse --verify HEAD 2>/dev/null || true)" != "$edge_revision" ]]; then
    if ! git -C "$edge_source" cat-file -e "$edge_revision^{commit}" 2>/dev/null; then
        git -C "$edge_source" -c http.lowSpeedLimit=100 -c http.lowSpeedTime=30 \
            fetch --no-tags --depth=1 \
            https://github.com/NVIDIA/cosmos-framework.git "$edge_revision"
    fi
    # Upstream LFS media are examples, not model runtime dependencies.
    GIT_LFS_SKIP_SMUDGE=1 git -C "$edge_source" checkout --quiet --detach \
        "$edge_revision"
fi

# Install from NVIDIA's lock without including its separate OpenPI transport.
unset VIRTUAL_ENV UV_NO_SYNC
rm -f -- "$edge_env/.impolicyhub-installed"
UV_PROJECT_ENVIRONMENT="$edge_env" "${edge_uv[@]}" sync \
    --project "$edge_source" --locked --python 3.13 --no-dev \
    --all-extras --group "$edge_group"
UV_PROJECT_ENVIRONMENT="$edge_hf_env" "${edge_uv[@]}" sync \
    --project "$edge_source/cosmos_framework/utils/hf_cli" \
    --locked --python 3.13 --no-default-groups
"${edge_uv[@]}" pip install --python "$edge_env/bin/python" --no-deps \
    --no-build-isolation -e "$edge_project"
"${edge_uv[@]}" pip check --python "$edge_env/bin/python"
touch "$edge_env/.impolicyhub-installed"
