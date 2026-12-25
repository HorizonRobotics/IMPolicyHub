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

"""Convert canonical single-environment RGB/state to the Dream1 SDK wire."""

from __future__ import annotations
import base64
import logging
from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image

from impolicyhub.policy.dream1.kinematics import (
    JOINT_NAMES,
    MODEL_HZ,
    SIDES,
    PiperKinematics,
    TrajectoryValidationError,
    limit_gripper_positions,
    resample_positions,
)
from impolicyhub.server.types import JointAction, Observation

LOGGER = logging.getLogger(__name__)

CAMERAS = {
    "base": "overhead",
    "left_wrist": "wrist_l",
    "right_wrist": "wrist_r",
}


def finite_time(value, *, positive: bool = False) -> float:
    """Reject absent, boolean, nonfinite and negative simulator timing."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not np.isfinite(value)
        or (value <= 0 if positive else value < 0)
    ):
        raise ValueError(
            "Dream1 requires finite simulator timestamp/control dt"
        )
    return float(value)


def encode_rgb(value) -> str:
    """Encode simulator RGB (never BGR) as a 320x176 quality-85 JPEG."""
    rgb = np.asarray(value)
    if (
        rgb.ndim != 4
        or rgb.shape[0] != 1
        or rgb.shape[-1] != 3
        or min(rgb.shape[1:3]) < 1
        or rgb.dtype != np.uint8
    ):
        raise ValueError("Dream1 requires uint8 RGB [1,H,W,3]")
    image = Image.fromarray(rgb[0]).resize((320, 176), Image.Resampling.BOX)
    stream = BytesIO()
    image.save(stream, format="JPEG", quality=85)
    return base64.b64encode(stream.getvalue()).decode("ascii")


@dataclass(frozen=True)
class DreamObservation:
    """A fully validated observation, before any session state is changed."""

    frames: dict[str, str]
    state: dict
    measured: np.ndarray
    timestamp_s: float
    control_dt_s: float


class Dream1Adapter:
    """Map named physical arm/finger positions without model-layout scales."""

    def __init__(self, kinematics: PiperKinematics):
        self.kinematics = kinematics

    def decode(self, obs: Observation) -> DreamObservation:
        """Validate complete PiperX layout, timing, instruction and RGB."""
        stamp = finite_time(obs.get("timestamp_s"))
        dt_s = finite_time(obs.get("control_dt_s"), positive=True)
        prompt = obs.get("instruction")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Dream1 requires a nonempty instruction")
        layout = obs["action_layout"]
        order = layout["manipulator_order"]
        if (
            layout["embodiment_type"] != "dualarm_piperx"
            or len(order) != 2
            or len(set(order)) != 2
            or set(order) != set(layout["manipulators"])
            or set(order) != set(obs["manipulators"])
        ):
            raise ValueError("Dream1 requires the dualarm_piperx layout")
        named = {}
        for slot in order:
            spec = layout["manipulators"][slot]
            arms, fingers = (
                spec["arm_joint_names"],
                spec["gripper_joint_names"],
            )
            side = next(
                (
                    s
                    for s in SIDES
                    if set(arms) == {f"{s}_joint{i}" for i in range(1, 7)}
                ),
                None,
            )
            if (
                side is None
                or len(arms) != 6
                or (
                    len(fingers) != 2
                    or set(fingers) != {f"{side}_joint7", f"{side}_joint8"}
                )
            ):
                raise ValueError("Dream1 needs six arm and two finger joints")
            manip = obs["manipulators"][slot]
            joints = np.asarray(manip["joint_position"], dtype=np.float64)
            if joints.shape not in ((1, 6), (1, 8)):
                raise ValueError(
                    "Dream1 supports only one measured environment"
                )
            grip = np.asarray(
                manip.get("gripper_position", joints[:, 6:]), dtype=np.float64
            )
            if grip.shape != (1, 2):
                raise ValueError("Dream1 needs both measured finger positions")
            names = arms + fingers
            if set(named).intersection(names):
                raise ValueError("Duplicate physical joints in Dream1 layout")
            named.update(
                zip(names, np.r_[joints[0, :6], grip[0]], strict=True)
            )
        if set(named) != set(JOINT_NAMES):
            raise ValueError(
                "Dream1 layout must cover all sixteen PiperX joints"
            )
        measured = self.kinematics.validate_positions(
            [named[n] for n in JOINT_NAMES]
        )
        state: dict = {"prompt": prompt}
        for side, offset in zip(SIDES, (0, 8), strict=True):
            arm = measured[offset : offset + 8]
            state[f"state.{side}_arm"] = arm[:6].tolist()
            # Full opening = positive finger - negative finger; 0.1 m = 1.
            state[f"state.{side}_grip"] = [
                # Validated physical float32 endpoints can round above 1.
                float(np.clip((arm[6] - arm[7]) / 0.1, 0, 1))
            ]
        frames = {
            f"video.{role}": encode_rgb(obs["cameras"][slot].get("rgb"))
            for slot, role in CAMERAS.items()
        }
        return DreamObservation(frames, state, measured, stamp, dt_s)

    def actions(
        self,
        output: dict,
        obs: DreamObservation,
        execution_s: float | None = None,
    ) -> list[JointAction]:
        """Return guarded absolute targets; None retains the full chunk."""
        if not isinstance(output, dict):
            raise TrajectoryValidationError(
                "Dream1 output must contain paired joint chunks",
                reason="output_mapping",
            )
        physical, count = [], None
        for key in ("q_l_chunk", "q_r_chunk"):
            if key not in output:
                raise TrajectoryValidationError(
                    "Dream1 output is missing a joint chunk",
                    reason="missing_chunk",
                    chunk=key,
                )
            try:
                rows = np.asarray(output[key], dtype=np.float64)
            except (ValueError, TypeError, OverflowError):
                raise TrajectoryValidationError(
                    "Dream1 joint chunk must be numeric",
                    reason="chunk_conversion",
                    chunk=key,
                ) from None
            if (
                rows.ndim != 2
                or rows.shape[1] != 7
                or not 1 <= len(rows) <= 10000
            ):
                raise TrajectoryValidationError(
                    "Dream1 must return paired finite [T,7] chunks",
                    reason="chunk_shape",
                    chunk=key,
                    shape=rows.shape,
                )
            nonfinite = ~np.isfinite(rows)
            if np.any(nonfinite):
                row, column = map(int, np.argwhere(nonfinite)[0])
                raise TrajectoryValidationError(
                    "Dream1 joint chunk must be finite",
                    reason="nonfinite_chunk",
                    chunk=key,
                    row=row,
                    column=column,
                )
            opening = np.clip(rows[:, 6], 0.0, 1.0)
            outside = (rows[:, 6] < 0) | (rows[:, 6] > 1)
            if np.any(outside):
                LOGGER.warning(
                    "Dream1 gripper opening clipped side=%s chunk=%s "
                    "timestamp_s=%.6f adjusted_rows=%d "
                    "raw_min=%.9g raw_max=%.9g max_adjustment=%.9g",
                    "left" if key == "q_l_chunk" else "right",
                    key,
                    obs.timestamp_s,
                    int(np.count_nonzero(outside)),
                    float(np.min(rows[:, 6])),
                    float(np.max(rows[:, 6])),
                    float(np.max(np.abs(rows[:, 6] - opening))),
                )
            if count is not None and count != len(rows):
                raise TrajectoryValidationError(
                    "Dream1 arm chunks must have matching lengths",
                    reason="chunk_lengths",
                    left_steps=count,
                    right_steps=len(rows),
                )
            count = len(rows)
            finger = opening[:, None] * 0.05
            physical.append(
                np.concatenate([rows[:, :6], finger, -finger], axis=1)
            )
        native = np.concatenate(physical, axis=1)
        try:
            limited = limit_gripper_positions(
                native, obs.measured, self.kinematics
            )
        except TrajectoryValidationError as error:
            error.details["trajectory"] = "native_30hz"
            raise
        for side, columns in (("left", [6, 7]), ("right", [14, 15])):
            adjustment = np.abs(limited[:, columns] - native[:, columns])
            adjusted_rows = int(
                np.count_nonzero(np.any(adjustment > 0, axis=1))
            )
            if adjusted_rows:
                LOGGER.info(
                    "Dream1 gripper rate limited side=%s timestamp_s=%.6f "
                    "adjusted_rows=%d max_adjustment_m=%.9g native_dt_s=%.9g",
                    side,
                    obs.timestamp_s,
                    adjusted_rows,
                    float(np.max(adjustment)),
                    1 / MODEL_HZ,
                )
        result = resample_positions(
            limited,
            obs.measured,
            obs.control_dt_s,
            len(native) / MODEL_HZ if execution_s is None else execution_s,
            self.kinematics,
        )
        return [
            {"joint_names": list(JOINT_NAMES), "values": row[None].copy()}
            for row in result
        ]
