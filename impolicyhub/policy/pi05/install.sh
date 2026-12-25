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

PI05_BOOTSTRAP_PYTHON=python3.11
PI05_UV_WHEEL=
PI05_CHECK_GPU=true
while (($#)); do
    case "$1" in
        --runtime-dir|--python|--uv-wheel)
            if (($# < 2)) || [[ -z "$2" ]]; then
                printf '%s requires a value\n' "$1" >&2
                exit 2
            fi
            case "$1" in
                --runtime-dir) export ROBO_ORCHARD_PI05_RUNTIME_DIR="$2" ;;
                --python) PI05_BOOTSTRAP_PYTHON="$2" ;;
                --uv-wheel) PI05_UV_WHEEL="$(realpath -- "$2")" ;;
            esac
            shift 2
            ;;
        --skip-gpu-check) PI05_CHECK_GPU=false; shift ;;
        -h|--help)
            printf '%s\n' \
                'Install an isolated OpenPI environment for PI05.' \
                'Usage: bash install.sh [--runtime-dir DIR]' \
                '       [--python PYTHON3.11] [--uv-wheel FILE.whl] [--skip-gpu-check]' \
                'No system Python, shell profile, driver or CUDA changes.'
            exit 0
            ;;
        *) printf 'Unknown installer option: %s\n' "$1" >&2; exit 2 ;;
    esac
done
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime_common.sh"
trap 'printf "PI05 installation stopped (line %s). Existing environments were not removed.\n" "$LINENO" >&2' ERR

if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
    printf 'This pinned installer supports Linux x86_64.\n' >&2
    exit 1
fi
for PI05_TOOL in curl git sha256sum flock; do
    if ! command -v "$PI05_TOOL" >/dev/null; then
        printf 'Required tool is missing: %s\n' "$PI05_TOOL" >&2
        exit 1
    fi
done
PI05_BOOTSTRAP_PYTHON="$(command -v "$PI05_BOOTSTRAP_PYTHON")"
"$PI05_BOOTSTRAP_PYTHON" -I -c \
    'import sys; assert sys.version_info[:2] == (3, 11), "Python 3.11 is required"'
if [[ -n "$PI05_UV_WHEEL" && ! -f "$PI05_UV_WHEEL" ]]; then
    printf 'uv wheel does not exist.\n' >&2
    exit 1
fi
mkdir -p -- "$PI05_RUNTIME_DIR"
exec 9>"$PI05_RUNTIME_DIR/install.lock"
flock -n 9 || { printf 'Another PI05 installation is running.\n' >&2; exit 1; }
if [[ -e "$PI05_VENV_DIR" ]]; then
    if [[ ! -f "$PI05_MARKER" ]]; then
        printf 'An unrecognized environment exists at %s. Choose a new --runtime-dir.\n' \
            "$PI05_VENV_DIR" >&2
        exit 1
    fi
    "$PI05_PYTHON" -I -c \
        'import sys; assert sys.version_info[:2] == (3, 11), "Existing environment is not Python 3.11"'
fi
pi05_installation "$PI05_BOOTSTRAP_PYTHON" begin
printf 'PI05 runtime: %s\n' "$PI05_RUNTIME_DIR"
export UV_CACHE_DIR="$PI05_RUNTIME_DIR/cache/uv"
export UV_PYTHON_INSTALL_DIR="$PI05_RUNTIME_DIR/python"
export UV_LINK_MODE=copy
export UV_PROJECT_ENVIRONMENT="$PI05_VENV_DIR"
export GIT_LFS_SKIP_SMUDGE=1
export GIT_TERMINAL_PROMPT=0
export OPENPI_DATA_HOME="$PI05_RUNTIME_DIR/cache/openpi"
export XDG_CACHE_HOME="$PI05_RUNTIME_DIR/cache"
export HF_HOME="$PI05_RUNTIME_DIR/cache/huggingface"
export JAX_COMPILATION_CACHE_DIR="$PI05_RUNTIME_DIR/cache/jax"
export XLA_PYTHON_CLIENT_PREALLOCATE=false

if [[ ! -e "$PI05_UV" ]]; then
    mkdir -p -- "$PI05_RUNTIME_DIR/bin" "$PI05_RUNTIME_DIR/downloads"
    PI05_ARCHIVE="$PI05_RUNTIME_DIR/downloads/uv-$PI05_UV_VERSION.whl"
    if [[ -n "$PI05_UV_WHEEL" ]]; then
        cp -- "$PI05_UV_WHEEL" "$PI05_ARCHIVE.part"
    elif [[ -f "$PI05_ARCHIVE" ]]; then
        cp -- "$PI05_ARCHIVE" "$PI05_ARCHIVE.part"
    else
        curl --fail --location --retry 2 --connect-timeout 15 --max-time 120 \
            "${ROBO_ORCHARD_PI05_UV_URL:-$PI05_UV_URL}" \
            --output "$PI05_ARCHIVE.part"
    fi
    printf '%s  %s\n' "$PI05_UV_SHA256" "$PI05_ARCHIVE.part" | sha256sum --check -
    mv -- "$PI05_ARCHIVE.part" "$PI05_ARCHIVE"
    "$PI05_BOOTSTRAP_PYTHON" -I - "$PI05_ARCHIVE" "$PI05_UV" \
        "$PI05_UV_VERSION" <<'PY'
import sys
import zipfile
from pathlib import Path

with zipfile.ZipFile(sys.argv[1]) as archive:
    binary = archive.read(f"uv-{sys.argv[3]}.data/scripts/uv")
target = Path(sys.argv[2])
target.write_bytes(binary)
target.chmod(0o755)
PY
fi
read -r PI05_UV_NAME PI05_INSTALLED_UV_VERSION _ <<< "$("$PI05_UV" --version)"
if [[ "$PI05_UV_NAME" != uv || "$PI05_INSTALLED_UV_VERSION" != "$PI05_UV_VERSION" ]]; then
    printf 'Unexpected uv version; choose a new --runtime-dir.\n' >&2
    exit 1
fi
if [[ ! -e "$PI05_OPENPI_DIR" ]]; then
    git init "$PI05_OPENPI_DIR"
    git -C "$PI05_OPENPI_DIR" remote add origin \
        https://github.com/Physical-Intelligence/openpi.git
fi
if [[ ! -d "$PI05_OPENPI_DIR/.git" ||
      "$(git -C "$PI05_OPENPI_DIR" remote get-url origin)" != \
      https://github.com/Physical-Intelligence/openpi.git ]]; then
    printf 'Unrecognized OpenPI checkout; choose a new --runtime-dir.\n' >&2
    exit 1
fi
if git -C "$PI05_OPENPI_DIR" rev-parse --verify HEAD >/dev/null 2>&1; then
    if [[ "$(git -C "$PI05_OPENPI_DIR" rev-parse HEAD)" != "$PI05_OPENPI_COMMIT" ||
          -n "$(git -C "$PI05_OPENPI_DIR" status --porcelain)" ]]; then
        printf 'OpenPI checkout differs or contains edits; it will not be overwritten.\n' >&2
        exit 1
    fi
else
    git -C "$PI05_OPENPI_DIR" fetch --depth 1 origin "$PI05_OPENPI_COMMIT"
    git -C "$PI05_OPENPI_DIR" checkout --detach FETCH_HEAD
fi
git -C "$PI05_OPENPI_DIR" submodule update --init --recursive
"$PI05_UV" sync --project "$PI05_OPENPI_DIR" --frozen --no-dev \
    --python "$PI05_BOOTSTRAP_PYTHON"
# The frozen OpenPI environment already provides NumPy, websockets and PyYAML.
"$PI05_UV" pip install --no-deps --python "$PI05_PYTHON" -e "$PI05_PROJECT_DIR"
"$PI05_UV" pip check --python "$PI05_PYTHON"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
    "$PI05_PYTHON" -I - "$PI05_CHECK_GPU" <<'PY'
import sys
from importlib import import_module

from impolicyhub.policy.pi05.droid_jointpos_config import get_config

import_module("yaml")
import_module("impolicyhub.policy.pi05.main")
get_config("pi05_droid_jointpos")
if sys.argv[1] == "true":
    import jax
    import jax.numpy as jnp

    gpu = next((d for d in jax.devices() if d.platform == "gpu"), None)
    if gpu is None:
        raise SystemExit("JAX did not detect a GPU.")
    values = jax.device_put(jnp.ones((128, 128)), gpu)
    result = jax.jit(lambda x: x @ x)(values).block_until_ready()
    print(f"GPU computation passed: {result.shape}")
else:
    print("GPU validation skipped; GPU readiness is not verified.")
PY
pi05_installation "$PI05_PYTHON" finish
printf 'Ready. Start with: ROBO_ORCHARD_PI05_RUNTIME_DIR=%q bash %q --checkpoint /path/to/checkpoint\n' \
    "$PI05_RUNTIME_DIR" "$PI05_PACKAGE_DIR/start.sh"
