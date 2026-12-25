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
edge_env="$edge_dir/.venv/model"
edge_hf_env="$edge_dir/.venv/hf-cli"
if [[ ! -x "$edge_env/bin/python" || ! -x "$edge_env/bin/uv" ||
      ! -x "$edge_hf_env/bin/hf" || ! -f "$edge_env/.impolicyhub-installed" ]]; then
    echo "Cosmos Edge environment is missing; run bash install.sh." >&2
    exit 1
fi
export PATH="$edge_env/bin:$PATH"
export IMAGINAIRE_HF_CLI_ENVIRONMENT="$edge_hf_env"
export UV_NO_SYNC=1
export UV_PYTHON_DOWNLOADS=never
exec "$edge_env/bin/python" -m impolicyhub.policy.cosmos_edge.main "$@"
