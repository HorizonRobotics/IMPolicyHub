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

"""Public feedback guard checks with no cloud, SDK or simulator dependency."""

import numpy as np
import pytest

from impolicyhub.policy.dream1.kinematics import (
    TrajectoryValidationError,
)
from impolicyhub.policy.dream1.tracking import TrackingGuard


def guard():
    return TrackingGuard(stall_s=1, arm_error_rad=0.5, finger_error_m=0.04)


@pytest.mark.parametrize("index", [4, 12])
@pytest.mark.parametrize("error_rad", [0.01, 0.029, 0.03])
def test_dream1_tracking_small_sustained_error_does_not_stall(
    index, error_rad
):
    tracker = guard()
    actual, target = np.zeros(16), np.zeros(16)
    target[index] = error_rad
    tracker.record(actual, target, 0)
    for step in range(1, 11):
        time_s = step * 0.2
        metrics = tracker.check(actual, time_s)
        tracker.record(actual, target, time_s)
    assert metrics["no_progress_s"] == 0


@pytest.mark.parametrize("error_rad", [0.031, 0.1])
@pytest.mark.parametrize("motion", [0, 0.00001, -0.002, "jitter"])
def test_dream1_tracking_unresolved_target_without_progress_stops(
    motion, error_rad
):
    tracker = guard()
    actual, target = np.zeros(16), np.zeros(16)
    target[0] = error_rad
    tracker.record(actual, target, 0)
    for step in range(1, 6):
        actual[0] = (
            (-1) ** step * 0.00001
            if motion == "jitter"
            else float(motion) * step
        )
        if step == 5:
            with pytest.raises(TrajectoryValidationError) as raised:
                tracker.check(actual, step * 0.2)
            assert raised.value.reason == "tracking_stall"
        else:
            tracker.check(actual, step * 0.2)
            tracker.record(actual, target, step * 0.2)


@pytest.mark.parametrize("direction", [-1, 1])
def test_dream1_tracking_slow_continuous_progress_does_not_stop(direction):
    tracker = guard()
    actual, target = np.zeros(16), np.zeros(16)
    target[0] = direction * 0.1
    tracker.record(actual, target, 0)
    for step in range(1, 31):
        actual[0] = direction * 0.002 * step
        metrics = tracker.check(actual, step * 0.2)
        tracker.record(actual, target, step * 0.2)
    assert metrics["no_progress_s"] == 0


def test_dream1_tracking_blocked_arm_joint_is_not_hidden_by_other_motion():
    tracker = guard()
    actual, target = np.zeros(16), np.zeros(16)
    target[0], target[2] = 0.3, 0.1
    tracker.record(actual, target, 0)
    for step in range(1, 5):
        actual[0] += 0.02
        tracker.check(actual, step * 0.2)
        tracker.record(actual, target, step * 0.2)
    actual[0] += 0.02
    with pytest.raises(TrajectoryValidationError) as raised:
        tracker.check(actual, 1)
    assert raised.value.details["joint"] == "left_joint3"


def test_dream1_tracking_finger_short_of_close_target_does_not_stall():
    tracker = guard()
    actual, target = np.zeros(16), np.zeros(16)
    actual[6], actual[7] = 0.02, -0.02
    tracker.record(actual, target, 0)
    for step in range(1, 21):
        metrics = tracker.check(actual, step * 0.2)
        tracker.record(actual, target, step * 0.2)
    assert metrics["no_progress_s"] == 0


def test_dream1_tracking_arrival_clears_previous_stall_window():
    tracker = guard()
    actual, target = np.zeros(16), np.zeros(16)
    target[0] = 0.1
    tracker.record(actual, target, 0)
    tracker.check(actual, 0.6)
    tracker.record(actual, target, 0.6)
    actual[0] = 0.1
    tracker.check(actual, 0.8)
    target[0] = 0.2
    tracker.record(actual, target, 0.8)
    assert tracker.check(actual, 1.4)["no_progress_s"] == pytest.approx(0.6)


@pytest.mark.parametrize("index,error", [(0, 0.501), (6, 0.041)])
def test_dream1_tracking_excess_error_rejects_before_stall_deadline(
    index, error
):
    tracker = guard()
    actual, target = np.zeros(16), np.zeros(16)
    tracker.record(actual, target, 0)
    actual[index] = error
    with pytest.raises(TrajectoryValidationError) as raised:
        tracker.check(actual, 0.02)
    assert raised.value.reason == "tracking_error"


def test_dream1_tracking_reset_discards_previous_feedback():
    tracker = guard()
    actual, target = np.zeros(16), np.zeros(16)
    target[0] = 0.1
    tracker.record(actual, target, 0)
    tracker.check(actual, 0.8)
    tracker.reset()
    tracker.record(actual, target, 0)
    assert tracker.check(actual, 0.4)["no_progress_s"] == pytest.approx(0.4)


@pytest.mark.parametrize("timestamp", [0, -0.1, float("nan")])
def test_dream1_tracking_invalid_feedback_time_rejects(timestamp):
    tracker = guard()
    tracker.record(np.zeros(16), np.zeros(16), 0)
    with pytest.raises(ValueError):
        tracker.check(np.zeros(16), timestamp)
