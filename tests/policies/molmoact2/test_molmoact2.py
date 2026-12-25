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

"""Verify model inputs and physical outputs for both MolmoAct2 backends."""

import json
import logging
import math
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from impolicyhub.policy.molmoact2.droid import (
    DroidHFModel,
    validate_droid_checkpoint,
)
from impolicyhub.policy.molmoact2.main import main
from impolicyhub.policy.molmoact2.policy import (
    build_batch,
    build_droid_inputs,
    joint_commands,
)

JOINTS = [*(f"panda_joint{i}" for i in range(1, 8)), "finger_joint"]


@pytest.fixture
def panda_observation():
    joints = np.array([[0, -0.5, 0, 0, 0, 0, 0.1, math.pi / 8]], np.float32)
    return {
        "instruction": "Pick up the red cup.",
        "action_layout": {
            "embodiment_type": "panda_droid",
            "manipulator_order": ["single_arm"],
            "manipulators": {
                "single_arm": {
                    "arm_joint_names": JOINTS[:7],
                    "gripper_joint_names": ["finger_joint"],
                    "gripper_policy_representation": "first_joint",
                    "gripper_decode_coupling": "symmetric",
                    "gripper_policy_scale": 4 / math.pi,
                }
            },
        },
        "manipulators": {"single_arm": {"joint_position": joints}},
        "cameras": {
            "ext1_camera": {"rgb": np.full((1, 2, 4, 3), 255, np.uint8)},
            "wrist_camera": {"rgb": np.zeros((1, 4, 2, 4), np.uint8)},
        },
    }


@pytest.mark.parametrize("separate_gripper", [False, True])
def test_build_batch_panda_rgb_and_state_match_training_units(
    panda_observation, separate_gripper
):
    torch = pytest.importorskip("torch")
    if separate_gripper:
        panda_observation["manipulators"]["single_arm"]["gripper_position"] = (
            np.array([[math.pi / 4]], np.float32)
        )
    batch, _ = build_batch(panda_observation)
    assert batch.pop("task") == ["Pick up the red cup."]
    torch.testing.assert_close(
        batch,
        {
            "observation.state": torch.tensor(
                [
                    [
                        0,
                        -0.5,
                        0,
                        0,
                        0,
                        0,
                        0.1,
                        1.0 if separate_gripper else 0.5,
                    ],
                ]
            ),
            "observation.images.ext1_camera": torch.ones((1, 3, 2, 4)),
            "observation.images.wrist_camera": torch.zeros((1, 3, 4, 2)),
        },
    )


@pytest.mark.parametrize("has_ext2", [False, True])
def test_build_droid_inputs_camera_slots_return_ordered_rgb(
    panda_observation, has_ext2
):
    cameras = panda_observation["cameras"]
    if has_ext2:
        cameras["ext2_camera"] = {"rgb": np.full((1, 2, 4, 4), 17, np.uint8)}
    inputs, _ = build_droid_inputs(panda_observation)
    expected_slots = [
        "ext1_camera",
        "ext2_camera" if has_ext2 else "ext1_camera",
        "wrist_camera",
    ]
    for image, slot in zip(inputs["images"], expected_slots, strict=True):
        np.testing.assert_array_equal(image, cameras[slot]["rgb"][0, ..., :3])


def test_build_droid_inputs_panda_state_uses_training_units(panda_observation):
    inputs, _ = build_droid_inputs(panda_observation)
    np.testing.assert_allclose(
        inputs["state"], np.array([0, -0.5, 0, 0, 0, 0, 0.1, 0.5], np.float32)
    )


@pytest.mark.parametrize("horizon", [16, 15])
@pytest.mark.parametrize("prefix", [1, 5, None])
def test_joint_commands_prediction_returns_named_physical_prefix(
    horizon, prefix
):
    steps = horizon if prefix is None else prefix
    action = np.zeros((horizon, 8), np.float32)
    action[:, 0] = np.arange(horizon) / horizon
    action[:, 7] = 0.5
    commands = joint_commands(
        action, 4 / math.pi, steps, prediction_steps=horizon
    )
    assert [command["joint_names"] for command in commands] == [JOINTS] * steps
    expected = np.array(
        [[i / horizon, 0, 0, 0, 0, 0, 0, math.pi / 8] for i in range(steps)],
        np.float32,
    )
    np.testing.assert_allclose(
        np.concatenate([command["values"] for command in commands]),
        expected,
    )


def test_joint_commands_wrong_droid_horizon_reports_shape():
    with pytest.raises(ValueError, match=r"\[15, 8\]"):
        joint_commands(
            np.zeros((16, 8), np.float32), 1.0, 5, prediction_steps=15
        )


def test_validate_droid_checkpoint_missing_shard_reports_name(tmp_path):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "norm_stats.json").write_text(
        json.dumps(
            {
                "metadata_by_tag": {
                    "franka_droid": {
                        "action_horizon": 15,
                        "n_action_steps": 15,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"weight": "model-00001.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError, match="Missing safetensors shards: model-00001"
    ):
        validate_droid_checkpoint(tmp_path)


def test_main_droid_execution_steps_above_horizon_reports_limit(
    tmp_path, capsys
):
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "--backend",
                "droid-hf",
                "--checkpoint",
                str(tmp_path),
                "--execution-steps",
                "16",
            ]
        )
    assert exc.value.code == 2
    assert "supports at most 15 execution steps" in capsys.readouterr().err


def test_start_script_without_installed_environment_reports_install(tmp_path):
    script = (
        Path(__file__).resolve().parents[3]
        / "impolicyhub/policy/molmoact2/start.sh"
    )
    copied_script = tmp_path / script.name
    shutil.copyfile(script, copied_script)
    result = subprocess.run(
        ["bash", str(copied_script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert (result.returncode, result.stderr.strip()) == (
        1,
        "MolmoAct2 environment is missing; run bash install.sh.",
    )


def test_main_help_without_checkpoint_lists_connection_options(capsys):
    with pytest.raises(SystemExit, match="^0$"):
        main(["--help"])
    output = capsys.readouterr().out
    assert {"--host", "--port", "--logging_tag"} <= set(output.split())


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([], ("0.0.0.0", 8765, "molmoact2")),
        (["--host", "127.0.0.1"], ("127.0.0.1", 8765, "molmoact2")),
        (["--port", "18882"], ("0.0.0.0", 18882, "molmoact2")),
        (["--logging_tag", "droid-test"], ("0.0.0.0", 8765, "droid-test")),
        (
            [
                "--host",
                "127.0.0.1",
                "--port",
                "18882",
                "--logging_tag",
                "droid",
            ],
            ("127.0.0.1", 18882, "droid"),
        ),
    ],
)
def test_main_connection_options_select_bind_address_and_log_tag(
    args, expected, tmp_path, monkeypatch, caplog
):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "norm_stats.json").write_text(
        json.dumps(
            {
                "metadata_by_tag": {
                    "franka_droid": {
                        "action_horizon": 15,
                        "n_action_steps": 15,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "model.safetensors").touch()
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        DroidHFModel, "__init__", lambda self, checkpoint, device: None
    )
    bind = []

    class Listener:
        def serve_forever(self):
            pass

    @contextmanager
    def listen(handler, host, port, **kwargs):
        bind.extend([host, port])
        yield Listener()

    monkeypatch.setattr("impolicyhub.server.policy_server.serve", listen)
    with caplog.at_level(logging.INFO):
        main(["--backend", "droid-hf", "--checkpoint", str(tmp_path), *args])

    host, port, tag = expected
    assert tuple(bind) == (host, port)
    assert f"[{tag}] Loaded MolmoAct2 (droid-hf)" in caplog.text
