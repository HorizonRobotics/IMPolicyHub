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
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""GR00T adapters and session behavior without model weights."""

import logging
import os
import random
import shlex
import shutil
import subprocess
import sys
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from protocol_fixture import (
    PolicyClient,
    build_observation as canonical_observation,
    frame,
    header,
    negotiate,
    running_server as running_server,
    supervisor_endpoint,
    wire_message,
)

from impolicyhub.policy import groot
from impolicyhub.policy.groot.adapter import GrootAdapter, GrootConfig
from impolicyhub.policy.groot.main import main
from impolicyhub.policy.groot.policy import GrootPolicy
from impolicyhub.policy.groot.runtime import GrootWorker
from impolicyhub.policy.groot.worker import SessionSampler
from impolicyhub.server import PolicyWebsocketServer
from impolicyhub.server.multiplex import unwrap, wrap

CONFIG_DIR = Path(groot.__file__).parent / "configs"
DROID_TAG = "OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT"


@pytest.fixture
def worker_python(tmp_path):
    """Use a separate interpreter process with a substitute NVIDIA SDK."""
    pytest.importorskip("torch")
    script = Path(__file__).with_name("groot_worker_fixture.py")
    launcher = tmp_path / "groot-python"
    python = os.environ.get("TEST_GROOT_WORKER_PYTHON", sys.executable)
    if not shutil.which(python):
        pytest.skip(f"Test GR00T worker Python not found: {python}")
    command = shlex.join([python, "-u", str(script)])
    launcher.write_text(f'#!/bin/sh\nexec {command} "$@"\n', encoding="utf-8")
    launcher.chmod(0o755)
    return launcher


@pytest.fixture
def worker(worker_python, tmp_path):
    with GrootWorker.launch(
        worker_python, tmp_path, DROID_TAG, "cpu", "test"
    ) as model:
        yield model


def build_adapter(profile="panda_droid"):
    config = yaml.safe_load(
        (CONFIG_DIR / f"{profile}.yaml").read_text(encoding="utf-8")
    )
    return GrootAdapter(GrootConfig.from_mapping(config))


def build_observation(adapter, fill=0):
    config = adapter.config
    camera = np.full((1, 2, 3, 3), fill, dtype=np.uint8)
    dual = config.embodiment_type == "dualarm_piper"
    droid = config.embodiment_type == "panda_droid"
    arm_width = 6 if dual else 7
    gripper_width = 1 if droid else 2
    layouts = {
        arm.manipulator_slot: {
            "slot": arm.manipulator_slot,
            "arm_joint_names": [
                f"{arm.manipulator_slot}_joint_{i}" for i in range(arm_width)
            ],
            "gripper_joint_names": [
                f"{arm.manipulator_slot}_grip_{i}"
                for i in range(gripper_width)
            ],
            "gripper_policy_representation": "first_joint",
            "gripper_decode_coupling": "mirrored" if dual else "symmetric",
            "gripper_policy_scale": 4 / np.pi if droid else 2.0,
        }
        for arm in config.arms
    }
    return {
        "instruction": "stack two blocks",
        "cameras": {s: {"rgb": camera} for s in config.video_map.values()},
        "manipulators": {
            slot: {
                "joint_position": np.full(
                    (1, arm_width + gripper_width), 0.2, dtype=np.float32
                )
            }
            for slot in layouts
        },
        "action_layout": {
            "embodiment_type": config.embodiment_type,
            "schema_version": "1",
            "manipulator_order": list(reversed(layouts)),
            "manipulators": layouts,
        },
    }


def build_actions(adapter, obs, steps=32):
    actions = {}
    for index, arm in enumerate(adapter.config.arms):
        spec = obs["action_layout"]["manipulators"][arm.manipulator_slot]
        actions[arm.arm_key] = np.full(
            (1, steps, len(spec["arm_joint_names"])), index + 3.0
        )
        actions[arm.gripper_key] = np.full((steps, 1), 0.4)
    return actions


@pytest.mark.parametrize(
    ("profile", "horizon", "values"),
    [
        ("panda_droid", 15, [3] * 7 + [0.1 * np.pi]),
        ("franka_panda", 32, [3] * 7 + [0.2, 0.2]),
        ("dualarm_piper", 30, [4] * 6 + [0.2, -0.2] + [3] * 6 + [0.2, -0.2]),
    ],
)
def test_groot_profile_model_chunk_returns_ordered_physical_targets(
    profile, horizon, values
):
    adapter = build_adapter(profile)
    obs = build_observation(adapter)
    chunk = adapter.build_action_sequence(build_actions(adapter, obs), obs)
    layout = obs["action_layout"]
    names = [
        name
        for slot in layout["manipulator_order"]
        for group in ("arm_joint_names", "gripper_joint_names")
        for name in layout["manipulators"][slot][group]
    ]
    assert (len(chunk), chunk[0]["joint_names"]) == (horizon, names)
    np.testing.assert_array_equal(
        np.stack([action["values"] for action in chunk]),
        np.tile(np.array([[values]], dtype=np.float32), (horizon, 1, 1)),
        strict=True,
    )


@pytest.mark.parametrize(
    ("with_pose", "use_profile_correction", "expected"),
    [
        (False, True, [0, 0, 0, 1, 0, 0, 0, 1, 0]),
        (True, False, [2, 0, 0.1, 0, 1, 0, -1, 0, 0]),
        (True, True, [2, 0, 0.1, -1, 0, 0, 0, 0, 1]),
    ],
    ids=["missing-pose", "uncorrected-axes", "droid-axes"],
)
def test_groot_droid_model_input_pose_encodes_expected_frame(
    with_pose, use_profile_correction, expected
):
    adapter = build_adapter()
    if not use_profile_correction:
        adapter = GrootAdapter(
            replace(adapter.config, eef_droid_rotation_correction=False)
        )
    obs = build_observation(adapter, fill=12)
    if with_pose:
        quat = [np.sqrt(0.5), 0, 0, np.sqrt(0.5)]
        measured = obs["manipulators"]["single_arm"]
        measured["base_pose"] = np.array([[1, 1, 0, *quat]])
        measured["ee_pose"] = np.array([[[1, 3, 0.1, 1, 0, 0, 0]]])
    model_input = adapter.build_model_input(obs)
    np.testing.assert_allclose(
        model_input["state"]["eef_9d"], [[expected]], atol=1e-6
    )


def test_groot_model_input_camera_returns_batched_rgb():
    adapter = build_adapter()
    obs = build_observation(adapter, fill=12)
    model_input = adapter.build_model_input(obs)
    np.testing.assert_array_equal(
        model_input["video"]["wrist_image_left"],
        np.full((1, 1, 2, 3, 3), 12, dtype=np.uint8),
        strict=True,
    )


def test_groot_model_input_separate_gripper_takes_precedence():
    adapter = build_adapter()
    obs = build_observation(adapter)
    obs["manipulators"]["single_arm"]["gripper_position"] = np.array([[0.5]])
    model_input = adapter.build_model_input(obs)
    np.testing.assert_allclose(
        model_input["state"]["gripper_position"], [[[2 / np.pi]]]
    )


@pytest.mark.parametrize(
    ("instruction", "expected"),
    [("stack two blocks", "stack two blocks"), (None, "fallback"), ("", "")],
)
def test_groot_model_input_instruction_only_falls_back_when_missing(
    instruction, expected
):
    adapter = build_adapter()
    config = GrootConfig(
        embodiment_type=adapter.config.embodiment_type,
        video_map=adapter.config.video_map,
        arms=adapter.config.arms,
        language_key=adapter.config.language_key,
        instruction="fallback",
    )
    obs = build_observation(adapter)
    obs["instruction"] = instruction
    assert GrootAdapter(config).build_model_input(obs)["language"] == {
        "annotation.language.language_instruction": [[expected]]
    }


@pytest.mark.parametrize(
    ("invalid", "error"),
    [
        ("camera", "requires RGB camera"),
        ("batch", "one environment"),
        ("slots", "manipulator slots"),
    ],
)
def test_groot_model_input_invalid_observation_reports_reason(invalid, error):
    adapter = build_adapter()
    obs = build_observation(adapter)
    if invalid == "camera":
        del obs["cameras"]["wrist_camera"]
    elif invalid == "batch":
        obs["manipulators"]["single_arm"]["joint_position"] = np.zeros((2, 8))
    else:
        obs["action_layout"]["manipulator_order"].clear()
    with pytest.raises(ValueError, match=error):
        adapter.build_model_input(obs)


@pytest.mark.parametrize(
    ("bad_action", "error"),
    [
        (np.empty((1, 0, 7)), "nonempty shape"),
        (np.ones((2, 32, 7)), "nonempty shape"),
        (np.ones((1, 31, 7)), "same horizon"),
        (np.full((1, 32, 7), np.nan), "finite"),
    ],
)
def test_groot_action_sequence_invalid_chunk_reports_reason(bad_action, error):
    adapter = build_adapter()
    obs = build_observation(adapter)
    actions = build_actions(adapter, obs)
    actions["joint_position"] = bad_action
    with pytest.raises(ValueError, match=error):
        adapter.build_action_sequence(actions, obs)


def test_groot_worker_droid_checkpoint_accepts_joint_and_ee_outputs(worker):
    build_adapter().validate_checkpoint(worker.modalities)
    with pytest.raises(ValueError, match="checkpoint video keys"):
        build_adapter("franka_panda").validate_checkpoint(worker.modalities)


def test_groot_policy_interleaved_reset_preserves_other_sessions_chunk(worker):
    adapter = build_adapter()
    first = GrootPolicy(adapter, worker)
    second = GrootPolicy(adapter, worker)
    try:
        initial = first.act(build_observation(adapter, 10))["values"][0, 0]
        other = second.act(build_observation(adapter, 40))["values"][0, 0]
        first.reset()
        fresh = first.act(build_observation(adapter, 20))["values"][0, 0]
        pending = second.act(build_observation(adapter, 80))["values"][0, 0]
        assert (initial, other, fresh, pending) == (10, 40, 20, 41)
    finally:
        first.close()
        second.close()


def test_groot_worker_child_exit_returns_terminal_error(worker):
    adapter = build_adapter()
    policy = GrootPolicy(adapter, worker)
    try:
        obs = build_observation(adapter)
        obs["instruction"] = "worker dies"
        with pytest.raises(RuntimeError, match="disconnected during infer"):
            policy.act_sequence(obs)
        with pytest.raises(RuntimeError, match="restart the server"):
            policy.act_sequence(obs)
    finally:
        policy.close()


def test_groot_sampler_interleaved_sessions_keep_independent_rng(monkeypatch):
    torch = pytest.importorskip("torch")
    seeds = iter((12, 34))
    monkeypatch.setattr("secrets.randbits", lambda _: next(seeds))

    class Draw:
        def get_action(self, _obs):
            return {
                "arm": np.array(
                    [
                        torch.rand(()).item(),
                        np.random.random(),
                        random.random(),
                    ]
                )
            }, {}

    sampler = SessionSampler("cpu")
    sampler.open("first")
    sampler.open("second")
    model = Draw()
    sampler.infer("first", model, {})
    sampler.infer("second", model, {})
    sampler.close("second")
    python_rng = random.Random(12)
    python_rng.random()
    expected = [
        torch.rand(2, generator=torch.Generator().manual_seed(12))[1].item(),
        np.random.RandomState(12).random(2)[1],
        python_rng.random(),
    ]
    np.testing.assert_array_equal(
        sampler.infer("first", model, {})["arm"], expected
    )


def test_groot_cli_help_without_installed_model_lists_connection_flags(
    tmp_path,
):
    # Stage only the server interpreter; help must not start a worker.
    launcher = tmp_path / "start.sh"
    shutil.copyfile(CONFIG_DIR.parent / "start.sh", launcher)
    venv = tmp_path / ".venv" / "server"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").symlink_to(sys.executable)
    (venv / ".impolicyhub-installed").touch()
    result = subprocess.run(
        ["bash", str(launcher), "--help"],
        cwd=CONFIG_DIR.parents[3],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    assert all(
        option in result.stdout
        for option in (
            "--host",
            "--port",
            "--logging_tag",
            "--supervisor-uri",
            "ROBO_ORCHARD_GROOT_CHECKPOINT",
            "ROBO_ORCHARD_GROOT_BACKBONE",
        )
    )


@pytest.mark.parametrize("cli_override", [False, True])
def test_groot_cli_checkpoint_environment_selects_requested_directory(
    cli_override, worker_python, tmp_path, monkeypatch, caplog
):
    env_path = tmp_path / "checkpoint from environment"
    env_path.mkdir()
    cli_path = tmp_path / "checkpoint from CLI"
    cli_path.mkdir()
    expected = cli_path if cli_override else env_path

    monkeypatch.setenv("ROBO_ORCHARD_GROOT_PYTHON", str(worker_python))
    monkeypatch.setenv("ROBO_ORCHARD_GROOT_CHECKPOINT", str(env_path))
    monkeypatch.setenv("TEST_GROOT_EXPECT_CHECKPOINT", str(expected))
    monkeypatch.delenv("ROBO_ORCHARD_GROOT_BACKBONE", raising=False)
    monkeypatch.setattr(
        "impolicyhub.server.policy_server.serve",
        lambda *_args, **_kwargs: nullcontext(
            SimpleNamespace(serve_forever=lambda: None)
        ),
    )
    args = [
        "--embodiment-tag",
        DROID_TAG,
        "--model-yaml",
        str(CONFIG_DIR / "panda_droid.yaml"),
        "--device",
        "cpu",
    ]
    if cli_override:
        args += ["--checkpoint", str(cli_path)]
    with caplog.at_level(logging.INFO):
        main(args)
    assert "[groot] GR00T worker ready on cpu" in caplog.messages


@pytest.mark.parametrize("separate_processor", [False, True])
def test_groot_cli_local_backbone_is_available_offline_in_worker(
    separate_processor, worker_python, tmp_path, monkeypatch, caplog
):
    backbone = tmp_path / "local Cosmos"
    backbone.mkdir()
    (backbone / "config.json").write_text("{}", encoding="utf-8")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    model = '{"model_name": "nvidia/Cosmos-Reason2-2B"}'
    (checkpoint / "config.json").write_text(model, encoding="utf-8")
    processor = checkpoint
    if separate_processor:
        processor = checkpoint / "processor"
        processor.mkdir()
    processor_cfg = processor / "processor_config.json"
    processor_cfg.write_text('{"processor_kwargs": {}}', encoding="utf-8")
    monkeypatch.setenv("ROBO_ORCHARD_GROOT_PYTHON", str(worker_python))
    monkeypatch.setenv("ROBO_ORCHARD_GROOT_BACKBONE", str(backbone))
    monkeypatch.setenv("TEST_GROOT_EXPECT_BACKBONE", str(backbone))
    monkeypatch.setattr(
        "impolicyhub.server.policy_server.serve",
        lambda *_args, **_kwargs: nullcontext(
            SimpleNamespace(serve_forever=lambda: None)
        ),
    )
    with caplog.at_level(logging.INFO):
        main(
            [
                "--checkpoint",
                str(checkpoint),
                "--embodiment-tag",
                DROID_TAG,
                "--model-yaml",
                str(CONFIG_DIR / "panda_droid.yaml"),
                "--device",
                "cpu",
            ]
        )
    assert "[groot] GR00T worker ready on cpu" in caplog.messages
    assert (
        processor_cfg.read_text(encoding="utf-8") == '{"processor_kwargs": {}}'
    )


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ([], ("0.0.0.0:8765", "from-yaml")),
        (["--host", "127.0.0.1"], ("127.0.0.1:8765", "from-yaml")),
        (["--port", "9876"], ("0.0.0.0:9876", "from-yaml")),
        (["--logging_tag", "cli"], ("0.0.0.0:8765", "cli")),
        (
            ["--host", "127.0.0.1", "--port", "9876", "--logging_tag", "cli"],
            ("127.0.0.1:9876", "cli"),
        ),
    ],
)
def test_groot_cli_listen_flags_apply_independent_overrides(
    flags, expected, worker_python, tmp_path, monkeypatch, caplog
):
    profile = tmp_path / "model.yaml"
    config = (CONFIG_DIR / "panda_droid.yaml").read_text(encoding="utf-8")
    profile.write_text(config + "\nlogging_tag: from-yaml\n", encoding="utf-8")
    monkeypatch.setenv("ROBO_ORCHARD_GROOT_PYTHON", str(worker_python))
    monkeypatch.delenv("ROBO_ORCHARD_GROOT_BACKBONE", raising=False)

    def listen(_handler, host, port, **_kwargs):
        if f"{host}:{port}" != expected[0]:
            raise ValueError(f"Unexpected listen address: {host}:{port}")
        return nullcontext(SimpleNamespace(serve_forever=lambda: None))

    # Avoid binding the fixed default port on hosts running another service.
    monkeypatch.setattr("impolicyhub.server.policy_server.serve", listen)
    with caplog.at_level(logging.INFO):
        main(
            [
                "--checkpoint",
                str(tmp_path),
                "--embodiment-tag",
                DROID_TAG,
                "--model-yaml",
                str(profile),
                "--device",
                "cpu",
                *flags,
            ]
        )
    assert f"[{expected[1]}] GR00T worker ready on cpu" in caplog.messages


def test_groot_server_direct_droid_returns_fresh_named_chunks(
    worker, running_server
):
    obs = canonical_observation("panda_droid", batch=1)
    obs["instruction"] = "stack two blocks"
    arm = obs["manipulators"]["single_arm"]
    arm["joint_position"].fill(0)
    for key in ("ee_pose", "base_pose"):
        arm[key][...] = [0, 0, 0, 1, 0, 0, 0]
    factory = partial(GrootPolicy, build_adapter(), worker)
    with (
        running_server(policy_factory=factory) as port,
        PolicyClient(port) as client,
    ):
        client.reset_remote_policy()
        for fill in (10, 40):
            for camera in obs["cameras"].values():
                camera["rgb"].fill(fill)
            chunk = client.request_action_sequence(obs)
            names = [f"panda_joint{i}" for i in range(1, 8)] + ["finger_joint"]
            assert [step["joint_names"] for step in chunk] == [names] * 15
            np.testing.assert_allclose(
                np.concatenate([step["values"] for step in chunk]),
                [[fill + i] * 7 + [np.pi / 8] for i in range(15)],
            )


def test_groot_server_reverse_supervisor_receives_named_chunk(worker):
    adapter = build_adapter()
    obs = build_observation(adapter, fill=17)
    request = wire_message(
        {"type": "act_sequence", "obs_data": {"format": "canonical", **obs}}
    )

    def supervisor(connection):
        negotiate(connection)
        connection.send(wrap(frame({"type": "reset"}), "droid", "reset"))
        reset = unwrap(connection.recv(timeout=5))[2]
        connection.send(wrap(request, "droid", "action"))
        sequence = unwrap(connection.recv(timeout=5))[2]
        return header(reset), header(sequence)

    service = PolicyWebsocketServer(
        policy_factory=partial(GrootPolicy, adapter, worker),
        logging_tag="groot-droid",
    )
    with supervisor_endpoint(supervisor) as (uri, done):
        service.run_reverse(uri)
        reset, sequence = done.result(timeout=5)
    actions = sequence["actions"]
    joint_command = actions[0]["__joint_command__"]
    assert (reset["ok"], sequence["logging_tag"], len(actions)) == (
        True,
        "groot-droid",
        15,
    )
    assert joint_command["joint_names"][-1] == "single_arm_grip_0"
