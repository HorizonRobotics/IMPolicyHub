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

"""Measured progress guards, independent of cloud and plan replacement."""

from __future__ import annotations
from dataclasses import dataclass

import numpy as np

from impolicyhub.policy.dream1.adapter import finite_time
from impolicyhub.policy.dream1.kinematics import (
    JOINT_NAMES,
    TrajectoryValidationError,
)

_ARM_STALL_ERROR_RAD = 0.03
_ARM_MIN_PROGRESS_RAD_S = 0.005


@dataclass
class _TrackingSample:
    measured: np.ndarray
    target: np.ndarray
    timestamp_s: float


class TrackingGuard:
    """Stop excessive error or sustained lack of measured joint progress.

    Check against the previously delivered batch endpoint, never a new model
    prediction. State persists across plan replacements, until episode reset.
    Arm stall tolerance is 0.03 rad; minimum error reduction is 0.005 rad/s,
    using simulator seconds, not wall time. Fingers may legitimately stop
    short of a closing target during grasping, so only arms get stall timers.
    """

    def __init__(
        self, *, stall_s: float, arm_error_rad: float, finger_error_m: float
    ):
        for value in (stall_s, arm_error_rad, finger_error_m):
            finite_time(value, positive=True)
        self.stall_s = stall_s
        self.error_limit = np.tile(
            [arm_error_rad] * 6 + [finger_error_m] * 2, 2
        )
        self.stall_mask = np.tile([True] * 6 + [False] * 2, 2)
        self.reset()

    def reset(self) -> None:
        """Forget the last commands and per-joint stall windows."""
        self._sample: _TrackingSample | None = None
        self._no_progress_s = np.zeros(16, dtype=np.float64)

    @staticmethod
    def _vector(value) -> np.ndarray:
        vector = np.asarray(value, dtype=np.float64)
        if vector.shape != (16,) or not np.isfinite(vector).all():
            raise ValueError("Tracking requires sixteen finite joint values")
        return vector

    def validate_error(self, measured, target, *, origin: str) -> np.ndarray:
        """Bound the discrepancy from a delivered or retained target."""
        measured, target = self._vector(measured), self._vector(target)
        error = np.abs(target - measured)
        outside = error > self.error_limit + 1e-6
        if np.any(outside):
            index = int(np.flatnonzero(outside)[0])
            raise TrajectoryValidationError(
                "Dream1 measured tracking error exceeds configured bound",
                reason="tracking_error",
                joint=JOINT_NAMES[index],
                measured=float(measured[index]),
                target=float(target[index]),
                error=float(error[index]),
                limit=float(self.error_limit[index]),
                unit="m" if index % 8 >= 6 else "rad",
                origin=origin,
            )
        return error

    def check(self, measured, timestamp_s: float) -> dict[str, float]:
        """Evaluate new feedback before accepting another cloud request."""
        measured = self._vector(measured)
        timestamp_s = finite_time(timestamp_s)
        previous = self._sample
        if previous is None:
            return {
                "arm_error_rad": 0.0,
                "finger_error_m": 0.0,
                "no_progress_s": 0.0,
            }
        dt_s = timestamp_s - previous.timestamp_s
        if dt_s <= 0:
            raise ValueError("Tracking requires newer simulator feedback")
        error = self.validate_error(
            measured, previous.target, origin="last_delivered_target"
        )
        before = np.abs(previous.target - previous.measured)
        reduction = before - error
        stalled = (
            self.stall_mask
            & (before > _ARM_STALL_ERROR_RAD)
            & (error > _ARM_STALL_ERROR_RAD)
            & (reduction < _ARM_MIN_PROGRESS_RAD_S * dt_s)
        )
        self._no_progress_s = np.where(
            stalled, self._no_progress_s + dt_s, 0.0
        )
        stopped = self._no_progress_s >= self.stall_s - 1e-9
        if np.any(stopped):
            index = int(np.flatnonzero(stopped)[0])
            raise TrajectoryValidationError(
                "Dream1 joint has not made sufficient measured progress",
                reason="tracking_stall",
                joint=JOINT_NAMES[index],
                measured=float(measured[index]),
                target=float(previous.target[index]),
                error=float(error[index]),
                reduction=float(reduction[index]),
                no_progress_s=float(self._no_progress_s[index]),
                stall_limit_s=self.stall_s,
                unit="m" if index % 8 >= 6 else "rad",
            )
        return {
            "arm_error_rad": float(np.max(error.reshape(2, 8)[:, :6])),
            "finger_error_m": float(np.max(error.reshape(2, 8)[:, 6:])),
            "no_progress_s": float(np.max(self._no_progress_s)),
        }

    def record(self, measured, target, timestamp_s: float) -> None:
        """Remember an actually dispatched endpoint without clearing stalls."""
        self._sample = _TrackingSample(
            self._vector(measured).copy(),
            self._vector(target).copy(),
            finite_time(timestamp_s),
        )
