# Project RoboOrchard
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

"""PI05 input conversion and isolated installer/launcher behavior."""

from __future__ import annotations
import dataclasses
import fcntl
import json
import os
import shlex
import struct
import subprocess
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from threading import Thread

import numpy as np
import pytest
import yaml
from websockets.sync.client import connect
from websockets.sync.server import serve

from impolicyhub.policy.pi05 import droid_jointpos_config, main
from impolicyhub.policy.pi05.adapter import Pi05Adapter
from impolicyhub.policy.pi05.droid_jointpos_config import (
    DroidJointposInputs,
    get_config,
)
from impolicyhub.server import policy_server

PI05_DIR = Path(droid_jointpos_config.__file__).parent
OPENPI_COMMIT = "215abfb217dbac7d5f1273282331b9b1866c0479"


def raw_observation():
    return {
        "state": np.arange(8, dtype=np.float32) / 10,
        "external": np.full((4, 5, 3), 10, dtype=np.uint8),
        "wrist": np.full((4, 5, 3), 20, dtype=np.uint8),
        "prompt": "Place the marker in the mug",
    }


def run_script(name, runtime, *arguments, extra_env=None):
    env = dict(os.environ)
    env["ROBO_ORCHARD_PI05_RUNTIME_DIR"] = str(runtime)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        ["bash", str(PI05_DIR / name), *map(str, arguments)],
        cwd=runtime.parent,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )


def write_marker(
    runtime, *, complete=True, commit=OPENPI_COMMIT, server_install=None
):
    runtime.mkdir(parents=True, exist_ok=True)
    mode = {} if server_install is None else {"server_install": server_install}
    (runtime / "installation.json").write_text(
        json.dumps(
            {
                "owner": "impolicyhub.pi05",
                "openpi_commit": commit,
                "uv_version": "0.13.4",
                "complete": complete,
                **mode,
            }
        )
    )


def fake_runtime_python(runtime):
    """Replace the subprocess boundary, retaining real marker validation."""
    interpreter = runtime / ".venv/bin/python"
    interpreter.parent.mkdir(parents=True)
    python = shlex.quote(sys.executable)
    interpreter.write_text(
        "#!/bin/sh\n"
        f'if [ "$2" = "-" ]; then exec {python} "$@"; fi\n'
        f"exec {python} -c "
        "'import json, sys; print(json.dumps(sys.argv[1:]))' "
        '"$@"\n'
    )
    interpreter.chmod(0o755)


def test_droid_jointpos_inputs_valid_observation_preserves_camera_and_state():
    raw = raw_observation()
    actual = DroidJointposInputs()(raw)
    expected = {
        "observation/joint_position": raw["state"][:7].tolist(),
        "observation/gripper_position": raw["state"][7:].tolist(),
        "observation/exterior_image_1_left": raw["external"].tolist(),
        "observation/wrist_image_left": raw["wrist"].tolist(),
        "prompt": raw["prompt"],
    }
    serializable = {
        key: value.tolist() if isinstance(value, np.ndarray) else value
        for key, value in actual.items()
    }
    assert serializable == expected


@pytest.mark.parametrize(
    "state", [np.zeros(7), np.zeros((1, 8)), np.full(8, np.nan)]
)
def test_droid_jointpos_inputs_invalid_state_raises(state):
    raw = raw_observation()
    raw["state"] = state
    with pytest.raises(ValueError, match="8-dimensional state"):
        DroidJointposInputs()(raw)


@pytest.mark.parametrize("prompt", ["", "  ", None])
def test_droid_jointpos_inputs_empty_prompt_raises(prompt):
    raw = raw_observation()
    raw["prompt"] = prompt
    with pytest.raises(ValueError, match="nonempty prompt"):
        DroidJointposInputs()(raw)


def test_droid_jointpos_config_unknown_name_raises_without_openpi():
    with pytest.raises(ValueError, match="Unknown DROID jointpos"):
        get_config("another-model")


def test_droid_jointpos_config_official_factory_restores_only_arm_dimensions(
    monkeypatch,
):
    """OpenPI is an external dependency, replaced by its config contract."""

    @dataclasses.dataclass
    class Model:
        action_dim: int = 32
        action_horizon: int = 50
        max_token_len: int = 200
        paligemma_variant: str = "gemma_2b"
        action_expert_variant: str = "gemma_300m"
        model_type: str = "PI05"

    @dataclasses.dataclass
    class Data:
        data_transforms: object = None

    @dataclasses.dataclass
    class Config:
        model: Model
        data: Data

    @dataclasses.dataclass
    class Group:
        inputs: list
        outputs: list

    @dataclasses.dataclass
    class ActionTransform:
        mask: tuple

    @dataclasses.dataclass
    class DroidInputs:
        model_type: str

    class DroidOutputs:
        pass

    transforms = types.ModuleType("openpi.transforms")
    transforms.Group = Group
    transforms.make_bool_mask = lambda *_: (True,) * 7 + (False,)
    transforms.DeltaActions = ActionTransform
    transforms.AbsoluteActions = ActionTransform
    droid_policy = types.ModuleType("openpi.policies.droid_policy")
    droid_policy.DroidInputs = DroidInputs
    droid_policy.DroidOutputs = DroidOutputs
    config = types.ModuleType("openpi.training.config")
    config.get_config = lambda name: Config(Model(), Data())
    packages = {
        "openpi": types.ModuleType("openpi"),
        "openpi.policies": types.ModuleType("openpi.policies"),
        "openpi.training": types.ModuleType("openpi.training"),
        "openpi.transforms": transforms,
        "openpi.policies.droid_policy": droid_policy,
        "openpi.training.config": config,
    }
    for name, module in packages.items():
        monkeypatch.setitem(sys.modules, name, module)
    configured = get_config("pi05_droid_jointpos")
    group = configured.data.data_transforms(configured.model)
    assert (
        configured.model.action_horizon,
        configured.model.max_token_len,
        group.inputs[-1].mask,
        group.outputs[0].mask,
    ) == (15, 128, (True,) * 7 + (False,), (True,) * 7 + (False,))


def test_droid_jointpos_mapping_packaged_yaml_matches_input_contract():
    mapping = yaml.safe_load(
        (PI05_DIR / "configs/droid_jointpos.yaml").read_text()
    )
    assert mapping == {
        "state_path": ["state"],
        "prompt_path": ["prompt"],
        "camera_paths": {
            "ext2_camera": ["external"],
            "wrist_camera": ["wrist"],
        },
    }


def test_droid_jointpos_mapping_ext2_and_wrist_selects_requested_images():
    mapping = yaml.safe_load(
        (PI05_DIR / "configs/droid_jointpos.yaml").read_text()
    )
    external = np.full((1, 4, 5, 3), 30, dtype=np.uint8)
    wrist = np.full((1, 4, 5, 3), 20, dtype=np.uint8)
    layout = {
        "arm_joint_names": [f"panda_joint{i}" for i in range(1, 8)],
        "gripper_joint_names": ["finger_joint"],
        "gripper_policy_representation": "first_joint",
        "gripper_decode_coupling": "symmetric",
        "gripper_policy_scale": 4.0 / np.pi,
    }
    # There is deliberately no ext1 camera in this observation.
    observation = {
        "instruction": "Place the marker in the mug",
        "action_layout": {
            "embodiment_type": "panda_droid",
            "manipulator_order": ["single_arm"],
            "manipulators": {"single_arm": layout},
        },
        "manipulators": {
            "single_arm": {
                "joint_position": np.zeros((1, 7), dtype=np.float32),
                "gripper_position": np.zeros((1, 1), dtype=np.float32),
            },
        },
        "cameras": {
            "ext2_camera": {"rgb": external},
            "wrist_camera": {"rgb": wrist},
        },
    }
    adapter = Pi05Adapter(
        mapping["camera_paths"], mapping["state_path"], mapping["prompt_path"]
    )
    model_input = DroidJointposInputs()(adapter.build_model_input(observation))
    assert (
        model_input["observation/exterior_image_1_left"].tolist(),
        model_input["observation/wrist_image_left"].tolist(),
    ) == (external[0].tolist(), wrist[0].tolist())


@pytest.mark.parametrize("name", ["install.sh", "start.sh"])
def test_pi05_script_help_without_environment_does_not_create_runtime(
    tmp_path, name
):
    runtime = tmp_path / "unused runtime"
    result = run_script(name, runtime, "--help")
    assert (result.returncode, runtime.exists()) == (0, False)


def test_pi05_start_help_without_environment_lists_connection_options(
    tmp_path,
):
    result = run_script("start.sh", tmp_path / "unused", "--help")
    assert {"--host", "--port", "--logging_tag"} <= set(
        result.stdout.replace(",", " ").split()
    )


def test_pi05_launcher_missing_environment_reports_install_instruction(
    tmp_path,
):
    result = run_script("start.sh", tmp_path / "missing")
    assert result.returncode != 0 and "install.sh" in result.stderr


@pytest.mark.parametrize(
    ("complete", "commit", "message"),
    [(False, OPENPI_COMMIT, "incomplete"), (True, "wrong", "version differs")],
)
def test_pi05_launcher_incomplete_or_wrong_version_refuses_start(
    tmp_path, complete, commit, message
):
    runtime = tmp_path / "runtime"
    write_marker(runtime, complete=complete, commit=commit)
    fake_runtime_python(runtime)
    result = run_script("start.sh", runtime, "--checkpoint", "/model")
    assert result.returncode != 0 and message in result.stderr


@pytest.mark.parametrize("server_install", [None, "source"])
def test_pi05_launcher_valid_runtime_forwards_overrides_and_spaced_paths(
    tmp_path,
    server_install,
):
    runtime = tmp_path / "runtime with spaces"
    write_marker(runtime, server_install=server_install)
    fake_runtime_python(runtime)
    options = [
        "--checkpoint",
        "/models/a checkpoint",
        "--host",
        "127.0.0.1",
        "--port",
        "9123",
        "--logging_tag",
        "pi05 on GPU",
        "--action-steps",
        "8",
    ]
    result = run_script("start.sh", runtime, *options)
    assert json.loads(result.stdout)[-len(options) :] == options


def test_pi05_launcher_wheel_runtime_reports_source_install_requirement(
    tmp_path,
):
    runtime = tmp_path / "runtime"
    write_marker(runtime, server_install="wheel")
    fake_runtime_python(runtime)
    result = run_script("start.sh", runtime, "--checkpoint", "/model")
    assert result.returncode != 0 and "Install from source" in result.stderr


def test_pi05_launcher_corrupt_marker_reports_install_instruction(tmp_path):
    runtime = tmp_path / "runtime"
    fake_runtime_python(runtime)
    (runtime / "installation.json").write_text("{")
    result = run_script("start.sh", runtime, "--checkpoint", "/model")
    assert result.returncode != 0 and "Run bash install.sh" in result.stderr


def model_yaml_with_tag(tmp_path, tag):
    cfg = yaml.safe_load(
        (PI05_DIR / "configs/droid_jointpos.yaml").read_text()
    )
    path = tmp_path / "model input.yaml"
    path.write_text(yaml.safe_dump(dict(cfg, logging_tag=tag)))
    return path


@pytest.mark.parametrize(
    ("options", "yaml_tag", "expected"),
    [
        ([], None, ("0.0.0.0", 8765, "pi05")),
        (["--host", "127.0.0.1"], None, ("127.0.0.1", 8765, "pi05")),
        (["--port", "9123"], None, ("0.0.0.0", 9123, "pi05")),
        (["--logging_tag", "cli"], None, ("0.0.0.0", 8765, "cli")),
        ([], "model", ("0.0.0.0", 8765, "model")),
        ([], "", ("0.0.0.0", 8765, "pi05")),
        (["--logging_tag", "cli"], 123, ("0.0.0.0", 8765, "cli")),
        (
            ["--host", "127.0.0.1", "--port", "9123", "--logging_tag", "cli"],
            "model",
            ("127.0.0.1", 9123, "cli"),
        ),
    ],
)
def test_pi05_cli_listen_options_control_bind_and_reply_tag(
    tmp_path, monkeypatch, options, yaml_tag, expected
):
    policy_config = types.ModuleType("openpi.policies.policy_config")
    policy_config.create_trained_policy = lambda *_: object()
    monkeypatch.setitem(sys.modules, policy_config.__name__, policy_config)
    test_config = types.ModuleType("test_openpi_config")
    test_config.get_config = lambda name: name
    monkeypatch.setitem(sys.modules, test_config.__name__, test_config)
    argv = [
        "--checkpoint",
        str(tmp_path / "checkpoint"),
        "--config-module",
        test_config.__name__,
        *options,
    ]
    if yaml_tag is not None:
        argv.extend(
            ["--model-yaml", str(model_yaml_with_tag(tmp_path, yaml_tag))]
        )
    observed = None

    @contextmanager
    def probe_listener(handler, host, port, **kwargs):
        nonlocal observed
        # Exercise the protocol on a private port regardless of global binds.
        with serve(handler, "127.0.0.1", 0, **kwargs) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                uri = f"ws://127.0.0.1:{server.socket.getsockname()[1]}"
                with connect(uri, open_timeout=5) as ws:
                    request = b'{"type":"reset"}'
                    ws.send(struct.pack("!Q", len(request)) + request)
                    response = ws.recv(timeout=5)
                size = struct.unpack_from("!Q", response)[0]
                observed = (host, port, json.loads(response[8 : 8 + size]))
                yield types.SimpleNamespace(serve_forever=lambda: None)
            finally:
                server.shutdown()
                thread.join(timeout=5)

    monkeypatch.setattr(policy_server, "serve", probe_listener)
    main.main(argv)
    assert observed == (
        *expected[:2],
        {"ok": True, "logging_tag": expected[2]},
    )


@pytest.mark.parametrize("tag", [123, 0, False, ["pi05"]])
def test_pi05_cli_nonstring_yaml_tag_reports_argument_error(
    tmp_path, capsys, tag
):
    path = model_yaml_with_tag(tmp_path, tag)
    with pytest.raises(SystemExit, match="2"):
        main.main(["--checkpoint", "/unused", "--model-yaml", str(path)])
    assert "YAML logging_tag must be a string" in capsys.readouterr().err


def test_pi05_installer_foreign_environment_preserves_existing_files(
    tmp_path,
):
    runtime = tmp_path / "foreign runtime"
    venv = runtime / ".venv"
    venv.mkdir(parents=True)
    original = venv / "pyvenv.cfg"
    original.write_text("existing environment\n")
    result = run_script("install.sh", runtime, "--python", sys.executable)
    assert (result.returncode != 0, original.read_text()) == (
        True,
        "existing environment\n",
    )


def test_pi05_installer_bad_download_checksum_does_not_install_uv(tmp_path):
    runtime = tmp_path / "runtime"
    fake_bin = tmp_path / "fake bin"
    fake_bin.mkdir()
    curl = fake_bin / "curl"
    curl.write_text(
        "#!/bin/sh\n"
        'while [ "$#" -gt 0 ]; do\n'
        '  if [ "$1" = "--output" ]; then printf corrupt > "$2"; exit 0; fi\n'
        "  shift\n"
        "done\n"
        "exit 2\n"
    )
    curl.chmod(0o755)
    result = run_script(
        "install.sh",
        runtime,
        "--python",
        sys.executable,
        extra_env={"PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}"},
    )
    assert (result.returncode != 0, (runtime / "bin/uv").exists()) == (
        True,
        False,
    )


def test_pi05_installer_bad_local_wheel_checksum_does_not_install_uv(
    tmp_path,
):
    runtime = tmp_path / "runtime"
    wheel = tmp_path / "uv.whl"
    wheel.write_bytes(b"corrupt local wheel")
    result = run_script(
        "install.sh",
        runtime,
        "--python",
        sys.executable,
        "--uv-wheel",
        wheel,
    )
    assert (result.returncode != 0, (runtime / "bin/uv").exists()) == (
        True,
        False,
    )


def test_pi05_installer_failed_reinstall_leaves_runtime_unlaunchable(tmp_path):
    runtime = tmp_path / "runtime"
    write_marker(runtime)
    (runtime / "openpi").mkdir()

    # The installer must fail before syncing an unrecognized checkout.
    uv = runtime / "bin/uv"
    uv.parent.mkdir()
    uv.write_text("#!/bin/sh\nprintf 'uv 0.13.4\\n'\n")
    uv.chmod(0o755)
    install = run_script("install.sh", runtime, "--python", sys.executable)
    assert install.returncode != 0 and "Unrecognized OpenPI" in install.stderr

    fake_runtime_python(runtime)
    start = run_script("start.sh", runtime, "--checkpoint", "/model")
    assert start.returncode != 0 and "incomplete" in start.stderr


def test_pi05_installer_concurrent_runtime_lock_reports_conflict(tmp_path):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    with (runtime / "install.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = run_script("install.sh", runtime, "--python", sys.executable)
    assert (
        result.returncode != 0 and "Another PI05 installation" in result.stderr
    )
