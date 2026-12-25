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

# Shared paths and installation state for the source checkout.
PI05_PACKAGE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PI05_PROJECT_DIR="$(cd -- "$PI05_PACKAGE_DIR/../../.." && pwd)"
PI05_OPENPI_COMMIT=215abfb217dbac7d5f1273282331b9b1866c0479
PI05_UV_VERSION=0.13.4
PI05_UV_SHA256=05e4332791b4d55b6dde8695b7fa6079b26991519f44760887c5dfbd5ca4fe53
PI05_UV_URL=https://files.pythonhosted.org/packages/4b/a1/de02c0913726728eca56ee258875cbba9c7b0572c63f494fd9f55c7852e3/uv-0.13.4-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
if [[ ! -f "$PI05_PROJECT_DIR/pyproject.toml" ||
      ! -d "$PI05_PROJECT_DIR/impolicyhub" ]]; then
    printf 'Run the PI05 scripts from a impolicyhub source checkout.\n' >&2
    exit 1
fi
if [[ -n "${ROBO_ORCHARD_PI05_RUNTIME_DIR:-}" ]]; then
    PI05_RUNTIME_DIR="$ROBO_ORCHARD_PI05_RUNTIME_DIR"
elif [[ -w "$PI05_PACKAGE_DIR" ]]; then
    PI05_RUNTIME_DIR="$PI05_PACKAGE_DIR/.runtime"
else
    PI05_RUNTIME_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/impolicyhub/pi05"
fi
PI05_RUNTIME_DIR="$(realpath -m -- "$PI05_RUNTIME_DIR")"
if [[ "$PI05_RUNTIME_DIR" == / || "$PI05_RUNTIME_DIR" == "$HOME" ||
      "$PI05_RUNTIME_DIR" == "$PI05_PACKAGE_DIR" ||
      "$PI05_RUNTIME_DIR" == "$PI05_PROJECT_DIR" ]]; then
    printf 'Refusing an overly broad runtime directory: %s\n' \
        "$PI05_RUNTIME_DIR" >&2
    exit 1
fi
PI05_OPENPI_DIR="$PI05_RUNTIME_DIR/openpi"
PI05_VENV_DIR="$PI05_RUNTIME_DIR/.venv"
PI05_PYTHON="$PI05_VENV_DIR/bin/python"
PI05_UV="$PI05_RUNTIME_DIR/bin/uv"
PI05_MARKER="$PI05_RUNTIME_DIR/installation.json"

pi05_installation() {
    "$1" -I - "$PI05_MARKER" "$PI05_OPENPI_COMMIT" "$PI05_UV_VERSION" "$2" <<'PY'
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

path = Path(sys.argv[1])
expected = {
    "owner": "impolicyhub.pi05",
    "openpi_commit": sys.argv[2],
    "uv_version": sys.argv[3],
}
operation = sys.argv[4]
if path.exists() or operation != "begin":
    try:
        state = json.loads(path.read_text())
    except (OSError, ValueError):
        raise SystemExit(
            "Cannot read PI05 installation state. Run bash install.sh."
        ) from None
    if isinstance(state, dict) and state.get("server_install") == "wheel":
        raise SystemExit(
            "PI05 wheel runtime is no longer supported. "
            "Install from source in a new runtime directory."
        )
    if not isinstance(state, dict) or any(
        state.get(key) != value for key, value in expected.items()
    ):
        raise SystemExit(
            "PI05 runtime version differs. Use a new runtime directory."
        )
    if operation == "check" and state.get("complete") is not True:
        raise SystemExit("PI05 environment is incomplete. Run bash install.sh.")

if operation != "check":
    # A failed write must not leave a partially written launch marker.
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as pending:
        temporary = Path(pending.name)
        try:
            state = dict(expected, complete=operation == "finish")
            json.dump(state, pending, indent=2)
            pending.write("\n")
            pending.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
PY
}
