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

"""URDF-derived TCP and measured-anchor timing checks; no SDK required."""

import numpy as np
import pytest
from test_dream1_adapter import (
    model as model,
    observation,
)

from impolicyhub.policy.dream1.adapter import Dream1Adapter
from impolicyhub.policy.dream1.kinematics import (
    JOINT_NAMES,
    PiperKinematics,
    TrajectoryValidationError,
    limit_gripper_positions,
    resample_positions,
)
from impolicyhub.policy.dream1.main import load_policy_config, main
from impolicyhub.policy.dream1.policy import Dream1PolicyCfg


def test_dream1_tcp_urdf_origin_derives_identity_tool(model):
    description = model.arm_description()
    np.testing.assert_allclose(model.tool[:3, 3], [0, 0, 0.14])
    np.testing.assert_array_equal(model.tool[:3, :3], np.eye(3))
    assert (description["approach"], description["jaw"]) == (
        [0, 0, 1],
        [1, 0, 0],
    )


def test_dream1_policyhub_tool_frame_preserves_physical_tcp_rotates_sdk(model):
    other = PiperKinematics(model.urdf, tool_frame="policyhub")
    q = np.array([0.1, 1.4, -1.2, 0.2, 0.1, -0.3])
    np.testing.assert_allclose(other.fk(q), model.fk(q))
    np.testing.assert_allclose(
        other.sdk_fk(q), model.fk(q) @ np.diag([-1, -1, 1, 1])
    )
    assert other.arm_description()["jaw"] == [-1, 0, 0]


@pytest.mark.parametrize("source", ["python", "custom"])
def test_dream1_tool_frame_omitted_configuration_generates_policyhub_axes(
    model, tmp_path, source
):
    if source == "python":
        cfg = Dream1PolicyCfg(urdf=str(model.urdf))
    else:
        config = tmp_path / "config.yaml"
        config.write_text(f"policy: dream1\nurdf: {model.urdf}\n")
        cfg = load_policy_config(config)
    description = PiperKinematics(
        cfg.urdf, tool_frame=cfg.tool_frame
    ).arm_description()
    assert (
        description["tcp"],
        description["approach"],
        description["jaw"],
    ) == (
        [0, 0, 0.14],
        [0, 0, 1],
        [-1, 0, 0],
    )


def test_dream1_tool_frame_explicit_urdf_configuration_preserves_urdf_axes(
    model, tmp_path
):
    config = tmp_path / "config.yaml"
    config.write_text(
        f"policy: dream1\nurdf: {model.urdf}\ntool_frame: urdf\n"
    )
    cfg = load_policy_config(config)
    description = PiperKinematics(
        cfg.urdf, tool_frame=cfg.tool_frame
    ).arm_description()
    assert description["jaw"] == [1, 0, 0]


@pytest.mark.parametrize("mode", [None, True, "unknown"])
def test_dream1_tool_frame_invalid_convention_rejects_configuration(mode):
    with pytest.raises(ValueError, match="tool_frame"):
        Dream1PolicyCfg(tool_frame=mode)


@pytest.mark.parametrize("dt", [0.005, 0.02, 1 / 30, 0.04, 0.07])
def test_dream1_resampling_actual_dt_returns_one_second_prefix(model, dt):
    measured = Dream1Adapter(model).decode(observation()).measured
    native = np.tile(measured, (48, 1))
    native[:, 0] += np.arange(1, 49) * 0.001
    result = resample_positions(native, measured, dt, 1.0, model)
    expected_time = np.arange(1, len(result) + 1) * dt
    assert (result.dtype, result.shape) == (
        np.float32,
        (int(1 / dt + 1e-9), 16),
    )
    np.testing.assert_allclose(
        result[:, 0], measured[0] + expected_time * 0.03, atol=1e-7
    )


def test_dream1_resampling_changed_measurement_starts_from_latest(model):
    measured = Dream1Adapter(model).decode(observation()).measured
    target = measured.copy()
    target[0] += 0.02
    result = resample_positions(target[None], measured, 0.01, 1.0, model)
    assert result[0, 0] == pytest.approx(measured[0] + 0.006, abs=1e-7)


def test_dream1_resampling_short_native_horizon_never_pads_old_actions(model):
    measured = Dream1Adapter(model).decode(observation()).measured
    result = resample_positions(
        np.tile(measured, (6, 1)), measured, 0.02, 1.0, model
    )
    assert result.shape == (10, 16)


def test_dream1_resampling_first_transition_speed_violation_rejects(model):
    measured = Dream1Adapter(model).decode(observation()).measured
    target = measured.copy()
    target[6:8] = [0.05, -0.05]
    target[0] += 0.2
    with pytest.raises(ValueError, match="velocity"):
        resample_positions(target[None], measured, 0.02, 1.0, model)


@pytest.mark.parametrize("column", [0, 6, 8, 14])
@pytest.mark.parametrize("row", [0, 2])
def test_dream1_velocity_violation_identifies_joint_row_and_speed(
    model, column, row
):
    measured = Dream1Adapter(model).decode(observation(opening=1)).measured
    native = np.tile(measured, (4, 1))
    native[row:, column] = 0.0 if column % 8 == 6 else measured[column] + 0.2
    with pytest.raises(TrajectoryValidationError) as error:
        resample_positions(native, measured, 0.02, 1.0, model)
    details = error.value.details
    assert {
        key: details[key]
        for key in (
            "row",
            "joint",
            "trajectory",
            "speed",
            "limit",
            "unit",
            "origin",
        )
    } == {
        "row": row,
        "joint": JOINT_NAMES[column],
        "trajectory": "native_30hz",
        "speed": pytest.approx(1.5 if column % 8 == 6 else 6.0),
        "limit": 1.0 if column % 8 == 6 else 3.0,
        "unit": "m/s" if column % 8 == 6 else "rad/s",
        "origin": "measured" if row == 0 else "previous_target",
    }


@pytest.mark.parametrize("nonfinite", [False, True])
def test_dream1_position_violation_identifies_joint_and_bounds(
    model, nonfinite
):
    measured = Dream1Adapter(model).decode(observation()).measured
    native = np.tile(measured, (4, 1))
    native[2, 8] = np.nan if nonfinite else model.upper[8] + 0.01
    with pytest.raises(TrajectoryValidationError) as error:
        resample_positions(native, measured, 0.02, 1.0, model)
    assert (
        error.value.reason,
        error.value.details["row"],
        error.value.details["joint"],
        error.value.details["upper"],
    ) == (
        "nonfinite_position" if nonfinite else "position_bounds",
        2,
        "right_joint1",
        model.upper[8],
    )


@pytest.mark.parametrize("positive", [6, 14])
@pytest.mark.parametrize("initial_opening", [0.0, 1.0])
def test_dream1_gripper_limiter_open_close_is_bounded_and_mirrored(
    model, positive, initial_opening
):
    measured = (
        Dream1Adapter(model)
        .decode(observation(opening=initial_opening))
        .measured
    )
    native = np.tile(measured, (4, 1))
    target = (1 - initial_opening) * 0.05
    native[:, positive : positive + 2] = [target, -target]
    result = limit_gripper_positions(native, measured, model)
    model.validate_trajectory(result, measured, 1 / 30)
    np.testing.assert_array_equal(
        result[:, positive + 1], -result[:, positive]
    )
    assert result[1, positive] == pytest.approx(target)


def test_dream1_gripper_limiter_safe_goals_remain_unchanged(model):
    measured = Dream1Adapter(model).decode(observation()).measured
    native = np.tile(measured, (4, 1))
    native[:, 6] += np.arange(1, 5) * 0.001
    native[:, 7] = -native[:, 6]
    np.testing.assert_array_equal(
        limit_gripper_positions(native, measured, model), native
    )


def test_dream1_gripper_limiter_arm_targets_remain_unchanged(model):
    measured = Dream1Adapter(model).decode(observation(opening=1)).measured
    native = np.tile(measured, (4, 1))
    arms = [*range(6), *range(8, 14)]
    native[:, arms] += np.arange(1, 5)[:, None] * 0.001
    native[:, [6, 7, 14, 15]] = 0
    result = limit_gripper_positions(native, measured, model)
    np.testing.assert_array_equal(result[:, arms], native[:, arms])


def test_dream1_gripper_limiter_input_arrays_are_not_mutated(model):
    measured = Dream1Adapter(model).decode(observation(opening=1)).measured
    native = np.tile(measured, (4, 1))
    native[:, [6, 7, 14, 15]] = 0
    original_native, original_measured = native.copy(), measured.copy()
    limit_gripper_positions(native, measured, model)
    np.testing.assert_array_equal(native, original_native)
    np.testing.assert_array_equal(measured, original_measured)


@pytest.mark.parametrize("positive", [6, 14])
def test_dream1_gripper_limiter_actual_failure_uses_both_measured_fingers(
    model, positive
):
    measured = Dream1Adapter(model).decode(observation()).measured
    measured[positive : positive + 2] = [0.04999285191297531, -0.05]
    native = np.tile(measured, (4, 1))
    target = 0.015139849483966829
    native[:, positive : positive + 2] = [target, -target]
    result = limit_gripper_positions(native, measured, model)
    model.validate_trajectory(result, measured, 1 / 30)
    np.testing.assert_allclose(result[:2, positive], [0.05 - 1 / 30, target])


@pytest.mark.parametrize("positive", [6, 14])
def test_dream1_gripper_limiter_disjoint_finger_intervals_rejects(
    model, positive
):
    measured = Dream1Adapter(model).decode(observation()).measured
    measured[positive : positive + 2] = [0.05, -0.01]
    native = np.tile(measured, (4, 1))
    native[:, positive : positive + 2] = [0.02, -0.02]
    with pytest.raises(TrajectoryValidationError) as error:
        limit_gripper_positions(native, measured, model, native_dt_s=0.001)
    assert (
        error.value.reason,
        error.value.details["side"],
        error.value.details["row"],
    ) == ("gripper_interval_empty", "left" if positive == 6 else "right", 0)


@pytest.mark.parametrize("kind", ["nonfinite", "bounds", "coupling"])
def test_dream1_gripper_limiter_invalid_goals_rejects_without_repair(
    model, kind
):
    measured = Dream1Adapter(model).decode(observation()).measured
    native = np.tile(measured, (4, 1))
    if kind == "nonfinite":
        native[0, 6] = np.nan
    elif kind == "bounds":
        native[:, 6:8] = [0.06, -0.06]
    else:
        native[:, 6:8] = [0.02, -0.03]
    with pytest.raises(TrajectoryValidationError):
        limit_gripper_positions(native, measured, model)


def test_dream1_relative_urdf_resolves_from_yaml_directory(model, tmp_path):
    folder = tmp_path / "configs"
    folder.mkdir()
    config = folder / "model.yaml"
    config.write_text("urdf: ../offline.urdf")
    assert load_policy_config(config).urdf == str(model.urdf)


def test_dream1_yaml_and_cli_overrides_preserve_other_defaults(tmp_path):
    config = tmp_path / "model.yaml"
    config.write_text(
        "urdf: robot.urdf\nreplan_mode: every_request\ncheckpoint: custom\n"
    )
    cfg = load_policy_config(config, checkpoint="cli")
    assert cfg.replan_mode == "every_request"
    assert cfg.checkpoint == "cli"
    assert load_policy_config(config).checkpoint == "custom"


@pytest.mark.parametrize("value", ["null", "''", "'  '", "42"])
def test_dream1_invalid_yaml_urdf_explains_configuration(
    tmp_path, capsys, value
):
    config = tmp_path / "model.yaml"
    config.write_text(f"urdf: {value}\n")
    with pytest.raises(SystemExit) as error:
        main(["--model-yaml", str(config), "--check-kinematics"])
    assert error.value.code == 2
    assert "urdf" in capsys.readouterr().err


@pytest.mark.parametrize("content", ["policy: dummy", "- dream1"])
def test_dream1_invalid_yaml_rejects_incompatible_config(tmp_path, content):
    config = tmp_path / "model.yaml"
    config.write_text(content)
    with pytest.raises(ValueError, match="Dream1 config"):
        load_policy_config(config)


def test_dream1_nonexistent_urdf_reports_resolved_file(tmp_path):
    config = tmp_path / "model.yaml"
    config.write_text("urdf: missing.urdf")
    with pytest.raises(FileNotFoundError) as error:
        PiperKinematics(load_policy_config(config).urdf)
    assert str(tmp_path / "missing.urdf") in str(error.value)
