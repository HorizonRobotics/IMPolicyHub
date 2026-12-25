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

"""Single-environment image, joint-name and gripper conversion checks."""

import base64
import copy
import logging
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from impolicyhub.policy.dream1.adapter import Dream1Adapter
from impolicyhub.policy.dream1.kinematics import (
    JOINT_NAMES,
    PiperKinematics,
    TrajectoryValidationError,
)


@pytest.fixture
def model(tmp_path):
    """Use a synthetic chain for offline bounds, timing and transport tests."""
    joints = []
    for side in ("left", "right"):
        parent = f"{side}_base_link"
        for i in range(1, 9):
            kind = "revolute" if i <= 6 else "prismatic"
            lower, upper, speed = (-3, 3, 3)
            if i == 3:
                upper = 0  # The elbow cannot extend past straight.
            if i >= 7:
                lower, upper, speed = (0, 0.05, 1) if i == 7 else (-0.05, 0, 1)
            child = f"{side}_link{i}"
            joints.append(
                f'<joint name="{side}_joint{i}" type="{kind}">'
                f'<parent link="{parent}"/><child link="{child}"/>'
                '<axis xyz="0 0 1"/>'
                f'<limit lower="{lower}" upper="{upper}" velocity="{speed}"/>'
                "</joint>"
            )
            if i <= 6:
                parent = child
        joints.append(
            f'<joint name="{side}_link6_tcp_joint" type="fixed">'
            f'<parent link="{parent}"/><child link="{side}_link6_tcp"/>'
            '<origin xyz="0 0 0.14"/></joint>'
        )
    path = tmp_path / "offline.urdf"
    path.write_text("<robot>" + "".join(joints) + "</robot>")
    return PiperKinematics(path)


def observation(*, stamp=0.0, dt=0.02, opening=0.4):
    """Build physical simulator input with no depth, intrinsics or poses."""
    manipulators, specs = {}, {}
    for side in ("left", "right"):
        manipulators[side] = {
            "joint_position": np.array(
                [
                    [
                        0.1,
                        1.4,
                        -1.2,
                        0.2,
                        0.1,
                        -0.3,
                        opening * 0.05,
                        -opening * 0.05,
                    ]
                ],
                dtype=np.float32,
            ),
        }
        specs[side] = {
            "slot": side,
            "arm_joint_names": [f"{side}_joint{i}" for i in range(1, 7)],
            "gripper_joint_names": [f"{side}_joint7", f"{side}_joint8"],
            "gripper_policy_representation": "first_joint",
            "gripper_decode_coupling": "mirrored",
            "gripper_policy_scale": 2.0,
        }
    return {
        "instruction": "Pick the apple",
        "timestamp_s": stamp,
        "control_dt_s": dt,
        "action_layout": {
            "embodiment_type": "dualarm_piperx",
            "schema_version": "1",
            "manipulator_order": ["left", "right"],
            "manipulators": specs,
        },
        "manipulators": manipulators,
        "cameras": {
            slot: {"rgb": np.full((1, 30, 40, 3), color, dtype=np.uint8)}
            for slot, color in (
                ("base", [255, 0, 0]),
                ("left_wrist", [0, 255, 0]),
                ("right_wrist", [0, 0, 255]),
            )
        },
    }


def hold_output(decoded, count=48):
    return {
        key: np.tile(
            decoded.state[f"state.{side}_arm"]
            + decoded.state[f"state.{side}_grip"],
            (count, 1),
        )
        for side, key in (("left", "q_l_chunk"), ("right", "q_r_chunk"))
    }


@pytest.mark.parametrize(
    ("role", "channel"), [("overhead", 0), ("wrist_l", 1), ("wrist_r", 2)]
)
def test_dream1_rgb_primary_colors_preserve_channels(model, role, channel):
    decoded = Dream1Adapter(model).decode(observation())
    jpeg = Image.open(
        BytesIO(base64.b64decode(decoded.frames[f"video.{role}"]))
    )
    pixels = np.asarray(jpeg).mean(axis=(0, 1))
    assert (jpeg.size, int(pixels.argmax())) == ((320, 176), channel)
    assert pixels[channel] > 250


@pytest.mark.parametrize("opening", [0.0, 0.3, 1.0])
def test_dream1_gripper_roundtrip_preserves_physical_opening(model, opening):
    adapter = Dream1Adapter(model)
    decoded = adapter.decode(observation(opening=opening))
    result = adapter.actions(hold_output(decoded), decoded, 1.0)
    np.testing.assert_allclose(
        result[-1]["values"][0, [6, 7, 14, 15]],
        [opening * 0.05, -opening * 0.05] * 2,
        atol=1e-8,
    )


@pytest.mark.parametrize("dt,count", [(1 / 30, 48), (0.02, 80), (0.04, 40)])
def test_dream1_actions_full_chunk_preserves_all_control_rate_targets(
    model, dt, count
):
    adapter = Dream1Adapter(model)
    decoded = adapter.decode(observation(dt=dt))
    actions = adapter.actions(hold_output(decoded), decoded)
    assert len(actions) == count
    model.validate_trajectory(
        np.concatenate([a["values"] for a in actions]), decoded.measured, dt
    )


def test_dream1_layout_shuffled_columns_preserve_joint_identity(model):
    adapter = Dream1Adapter(model)
    original = observation()
    shuffled = copy.deepcopy(original)
    shuffled["action_layout"]["manipulator_order"].reverse()
    for side in ("left", "right"):
        spec = shuffled["action_layout"]["manipulators"][side]
        spec["arm_joint_names"].reverse()
        spec["gripper_joint_names"].reverse()
        joints = shuffled["manipulators"][side]["joint_position"]
        shuffled["manipulators"][side]["joint_position"] = joints[
            :, [5, 4, 3, 2, 1, 0, 7, 6]
        ]
    decoded = adapter.decode(shuffled)
    result = adapter.actions(hold_output(decoded), decoded, 1.0)
    assert result[0]["joint_names"] == list(JOINT_NAMES)
    np.testing.assert_array_equal(
        result[0]["values"][0],
        adapter.decode(original).measured.astype(np.float32),
    )


@pytest.mark.parametrize("field", ["timestamp_s", "control_dt_s"])
@pytest.mark.parametrize("value", [None, True, float("nan"), -0.1])
def test_dream1_timing_missing_or_invalid_rejects(model, field, value):
    obs = observation()
    obs[field] = value
    with pytest.raises(ValueError, match="timestamp/control dt"):
        Dream1Adapter(model).decode(obs)


@pytest.mark.parametrize("kind", ["batch", "missing_finger", "wrong_robot"])
def test_dream1_observation_incompatible_layout_rejects(model, kind):
    obs = observation()
    if kind == "batch":
        obs["manipulators"]["left"]["joint_position"] = np.zeros((2, 8))
    elif kind == "missing_finger":
        obs["manipulators"]["left"]["joint_position"] = np.zeros((1, 6))
    else:
        obs["action_layout"]["embodiment_type"] = "dualarm_piper"
    with pytest.raises(ValueError):
        Dream1Adapter(model).decode(obs)


@pytest.mark.parametrize("kind", ["nan", "width", "speed", "limit", "length"])
def test_dream1_output_invalid_chunk_rejects(model, kind):
    adapter = Dream1Adapter(model)
    decoded = adapter.decode(observation())
    output = hold_output(decoded)
    if kind == "nan":
        output["q_l_chunk"][0, 0] = np.nan
    elif kind == "width":
        output["q_l_chunk"] = np.zeros((48, 6))
    elif kind == "speed":
        output["q_l_chunk"][0, 0] += 0.2
    elif kind == "limit":
        output["q_l_chunk"][:, 2] = 0.1
    else:
        output["q_r_chunk"] = output["q_r_chunk"][:-1]
    with pytest.raises(ValueError):
        adapter.actions(output, decoded, 1.0)


@pytest.mark.parametrize("chunk", ["q_l_chunk", "q_r_chunk"])
@pytest.mark.parametrize("dt", [0.005, 1 / 30, 0.07])
@pytest.mark.parametrize(
    "opening", [-0.015628231689333916, 1.1, -1e100, 1e100]
)
def test_dream1_gripper_outside_range_returns_saturated_safe_trajectory(
    model, chunk, dt, opening
):
    adapter = Dream1Adapter(model)
    decoded = adapter.decode(
        observation(opening=1 if opening < 0 else 0, dt=dt)
    )
    output = hold_output(decoded)
    output[chunk][:, 6] = opening
    bounded = copy.deepcopy(output)
    bounded[chunk][:, 6] = np.clip(opening, 0, 1)

    actions = adapter.actions(output, decoded, 1.0)
    expected = adapter.actions(bounded, decoded, 1.0)
    values = np.concatenate([a["values"] for a in actions])
    model.validate_trajectory(values, decoded.measured, dt)
    np.testing.assert_array_equal(
        values, np.concatenate([a["values"] for a in expected])
    )
    np.testing.assert_array_equal(output[chunk][:, 6], opening)


@pytest.mark.parametrize("chunk", ["q_l_chunk", "q_r_chunk"])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_dream1_gripper_nonfinite_opening_rejects(model, chunk, value):
    adapter = Dream1Adapter(model)
    decoded = adapter.decode(observation())
    output = hold_output(decoded)
    output[chunk][3, 6] = value
    with pytest.raises(TrajectoryValidationError) as caught:
        adapter.actions(output, decoded, 1.0)
    assert (caught.value.reason, caught.value.details) == (
        "nonfinite_chunk",
        {"chunk": chunk, "row": 3, "column": 6},
    )


@pytest.mark.parametrize("chunk", ["q_l_chunk", "q_r_chunk"])
@pytest.mark.parametrize(
    "column,value,reason",
    [
        (0, np.nan, "nonfinite_chunk"),
        (0, 0.3, "velocity_limit"),
        (2, 0.1, "position_bounds"),
    ],
)
def test_dream1_gripper_clipping_with_invalid_arm_rejects(
    model, chunk, column, value, reason
):
    adapter = Dream1Adapter(model)
    decoded = adapter.decode(observation())
    output = hold_output(decoded)
    output[chunk][:, 6] = -0.015628231689333916
    output[chunk][0, column] = value
    with pytest.raises(TrajectoryValidationError) as caught:
        adapter.actions(output, decoded, 1.0)
    assert caught.value.reason == reason


@pytest.mark.parametrize(
    "side,chunk", [("left", "q_l_chunk"), ("right", "q_r_chunk")]
)
def test_dream1_gripper_clipping_logs_bounded_diagnostics(
    model, caplog, side, chunk
):
    adapter = Dream1Adapter(model)
    decoded = adapter.decode(observation(stamp=2.5))
    output = hold_output(decoded)
    output[chunk][:2, 6] = [-0.25, 1.5]
    with caplog.at_level(logging.WARNING):
        adapter.actions(output, decoded, 1.0)
    assert (
        f"Dream1 gripper opening clipped side={side} chunk={chunk} "
        "timestamp_s=2.500000 adjusted_rows=2 "
        "raw_min=-0.25 raw_max=1.5 max_adjustment=0.5"
    ) in caplog.text


@pytest.mark.parametrize("dt", [0.005, 0.02, 1 / 30, 0.04, 0.07])
@pytest.mark.parametrize(
    ("left_start", "right_start", "left_goal", "right_goal"),
    [(1, 0, 0, 1), (0, 1, 1, 0), (1, 1, 0, 0), (0, 0, 1, 1)],
)
def test_dream1_dual_gripper_steps_resample_within_physical_speed_bounds(
    model, dt, left_start, right_start, left_goal, right_goal
):
    adapter = Dream1Adapter(model)
    obs = observation(opening=left_start, dt=dt)
    obs["manipulators"]["right"]["joint_position"][0, 6:] = [
        right_start * 0.05,
        -right_start * 0.05,
    ]
    decoded = adapter.decode(obs)
    output = hold_output(decoded)
    output["q_l_chunk"][:, 6] = left_goal
    output["q_r_chunk"][:, 6] = right_goal
    actions = adapter.actions(output, decoded, 1.0)
    values = np.concatenate([a["values"] for a in actions])
    model.validate_trajectory(values, decoded.measured, dt)
    np.testing.assert_array_equal(values[:, [7, 15]], -values[:, [6, 14]])
    np.testing.assert_allclose(
        values[-1, [6, 14]], [left_goal * 0.05, right_goal * 0.05], atol=1e-8
    )


@pytest.mark.parametrize("side,positive", [("left", 6), ("right", 14)])
@pytest.mark.parametrize("dt", [0.005, 0.02, 1 / 30, 0.04, 0.07])
def test_dream1_actual_gripper_failure_returns_a_rate_limited_action(
    model, side, positive, dt
):
    adapter = Dream1Adapter(model)
    obs = observation(dt=dt)
    obs["manipulators"][side]["joint_position"][0, 6:] = [
        0.04999285191297531,
        -0.05,
    ]
    decoded = adapter.decode(obs)
    output = hold_output(decoded)
    chunk = "q_l_chunk" if side == "left" else "q_r_chunk"
    output[chunk][:, 6] = 0.015139849483966829 / 0.05
    actions = adapter.actions(output, decoded, 1.0)
    values = np.concatenate([a["values"] for a in actions])
    model.validate_trajectory(values, decoded.measured, dt)
    first_native = max(
        decoded.measured[positive] - 1 / 30,
        -decoded.measured[positive + 1] - 1 / 30,
    )
    expected = np.interp(
        np.arange(1, 3) * dt,
        [0, 1 / 30, 2 / 30],
        [decoded.measured[positive], first_native, 0.015139849483966829],
    )
    np.testing.assert_allclose(values[:2, positive], expected, atol=1e-8)
