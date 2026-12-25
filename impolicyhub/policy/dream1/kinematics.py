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

"""Read the external PiperX model and guard physical absolute trajectories."""

from __future__ import annotations
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

SIDES = ("left", "right")
MODEL_HZ = 30.0
JOINT_NAMES = tuple(f"{side}_joint{i}" for side in SIDES for i in range(1, 9))


class TrajectoryValidationError(ValueError):
    """A local validation failure with safe numeric diagnostic fields only."""

    def __init__(self, message: str, *, reason: str, **details):
        super().__init__(message)
        self.reason = reason
        self.details = details


def transform(origin: ET.Element | None) -> np.ndarray:
    """Convert a URDF origin to a homogeneous transform."""
    result = np.eye(4)
    if origin is not None:
        xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
        if (
            xyz.shape != (3,)
            or rpy.shape != (3,)
            or not np.isfinite(np.r_[xyz, rpy]).all()
        ):
            raise ValueError("Invalid URDF origin")
        result[:3, 3] = xyz
        result[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    return result


def required_element(node: ET.Element, tag: str) -> ET.Element:
    """Read mandatory URDF structure with a clear configuration error."""
    child = node.find(tag)
    if child is None:
        raise ValueError(f"URDF is missing required element {tag}")
    return child


def arm_chain(root: ET.Element, side: str) -> list[ET.Element]:
    """Find one base-to-flange chain, excluding the fixed world mount."""
    parents = {
        required_element(j, "child").attrib["link"]: j
        for j in root.findall("joint")
    }
    link, chain, visited = f"{side}_link6", [], set()
    while link != f"{side}_base_link":
        if link in visited or link not in parents:
            raise ValueError("Invalid PiperX base-to-flange chain")
        visited.add(link)
        joint = parents[link]
        chain.append(joint)
        link = required_element(joint, "parent").attrib["link"]
    return chain[::-1]


class PiperKinematics:
    """Keep physical URDF bounds/TCP and select canonical SDK tool axes.

    Official Dream FK/IK is used for inference. The independent FK here is
    solely a validation/reference surface, always in each arm's own base.
    """

    def __init__(
        self, urdf: str | Path | None = None, *, tool_frame: str = "urdf"
    ):
        if tool_frame not in ("urdf", "policyhub"):
            raise ValueError("Dream1 tool_frame must be urdf or policyhub")
        self.tool_frame = tool_frame
        if not urdf or not str(urdf).strip():
            raise ValueError("Set urdf in Dream1 config.yaml or --model-yaml")
        self.urdf = Path(urdf).expanduser().resolve()
        if not self.urdf.is_file():
            raise FileNotFoundError(f"Dream1 URDF not found: {self.urdf}")
        root = ET.parse(self.urdf).getroot()
        self.chains = {side: arm_chain(root, side) for side in SIDES}
        tools = []
        lower, upper, velocity = [], [], []
        for side in SIDES:
            chain = self.chains[side]
            moving = [j for j in chain if j.get("type") != "fixed"]
            expected = [f"{side}_joint{i}" for i in range(1, 7)]
            if [j.get("name") for j in moving] != expected or any(
                j.get("type") != "revolute" for j in moving
            ):
                raise ValueError("Expected six ordered PiperX revolute joints")
            tcp = root.find(f"joint[@name='{side}_link6_tcp_joint']")
            if (
                tcp is None
                or tcp.get("type") != "fixed"
                or required_element(tcp, "parent").attrib["link"]
                != f"{side}_link6"
                or required_element(tcp, "child").attrib["link"]
                != f"{side}_link6_tcp"
            ):
                raise ValueError("Missing fixed PiperX link6 TCP")
            tools.append(transform(tcp.find("origin")))
            for i in range(1, 9):
                joint = root.find(f"joint[@name='{side}_joint{i}']")
                if joint is None or joint.find("mimic") is not None:
                    raise ValueError("Missing or coupled PiperX joint")
                expected_type = "revolute" if i <= 6 else "prismatic"
                if joint.get("type") != expected_type:
                    raise ValueError("Unexpected PiperX joint type")
                limit = required_element(joint, "limit")
                lower.append(float(limit.attrib["lower"]))
                upper.append(float(limit.attrib["upper"]))
                speed = float(limit.attrib["velocity"])
                velocity.append(min(speed, 3.0) if i <= 6 else speed)
        left, right = (self.chains[s] for s in SIDES)
        if len(left) != len(right):
            raise ValueError("PiperX arm chains differ")
        for a, b in zip(left, right, strict=True):
            if a.get("type") != b.get("type"):
                raise ValueError("PiperX arm joint types differ")
            for tag in ("origin", "axis", "limit"):
                aa, bb = a.find(tag), b.find(tag)
                if (None if aa is None else aa.attrib) != (
                    None if bb is None else bb.attrib
                ):
                    raise ValueError("PiperX arm geometry or limits differ")
        if not np.allclose(tools[0], tools[1], atol=1e-12, rtol=0):
            raise ValueError("PiperX TCP transforms differ")
        self.tool = tools[0]
        # Preserve the physical URDF TCP. The model/IK may instead use the
        # deployed PolicyHub tool convention, rotated pi about approach +Z.
        self.sdk_tool = self.tool.copy()
        if tool_frame == "policyhub":
            self.sdk_tool[:3, :3] = self.tool[:3, :3] @ np.diag([-1, -1, 1])
        self.lower = np.asarray(lower)
        self.upper = np.asarray(upper)
        self.velocity = np.asarray(velocity)
        if (
            not np.isfinite(np.r_[self.lower, self.upper, self.velocity]).all()
            or np.any(self.lower >= self.upper)
            or np.any(self.velocity <= 0)
        ):
            raise ValueError("Invalid PiperX physical bounds")
        # This adapter's opening codec is for mirrored 50 mm finger travel.
        for offset in (0, 8):
            if not np.allclose(
                np.r_[
                    self.lower[offset + 6 : offset + 8],
                    self.upper[offset + 6 : offset + 8],
                ],
                [0, -0.05, 0.05, 0],
            ):
                raise ValueError("Unsupported PiperX finger limits")

    def arm_description(self) -> dict:
        """Describe the shared arm without copying or editing the URDF."""
        return {
            "urdf": str(self.urdf),
            "base": "left_base_link",
            "flange": "left_link6",
            "tcp": self.sdk_tool[:3, 3].tolist(),
            "approach": self.sdk_tool[:3, 2].tolist(),
            "jaw": self.sdk_tool[:3, 0].tolist(),
            "rest": ((self.lower[:6] + self.upper[:6]) / 2).tolist(),
        }

    def validate_positions(self, values) -> np.ndarray:
        """Require finite positions with only float32 round-off tolerance."""
        try:
            values = np.asarray(values, dtype=np.float64)
        except (ValueError, TypeError, OverflowError):
            raise TrajectoryValidationError(
                "PiperX positions must be numeric",
                reason="position_conversion",
            ) from None
        if values.ndim not in (1, 2) or values.shape[-1] != 16:
            raise TrajectoryValidationError(
                "PiperX positions must have sixteen joint columns",
                reason="position_shape",
                shape=values.shape,
            )
        nonfinite = ~np.isfinite(values)
        outside = (values < self.lower - 1e-6) | (values > self.upper + 1e-6)
        if np.any(nonfinite) or np.any(outside):
            invalid = nonfinite if np.any(nonfinite) else outside
            index = np.argwhere(invalid)[0]
            column = int(index[-1])
            row = int(index[0]) if values.ndim == 2 else -1
            raise TrajectoryValidationError(
                "PiperX positions violate URDF bounds",
                reason="nonfinite_position"
                if np.any(nonfinite)
                else "position_bounds",
                row=row,
                joint=JOINT_NAMES[column],
                value=float(values[tuple(index)]),
                lower=float(self.lower[column]),
                upper=float(self.upper[column]),
                unit="m" if column % 8 >= 6 else "rad",
                violation_count=int(np.count_nonzero(invalid)),
            )
        return values

    def validate_trajectory(self, rows, observed, dt_s: float) -> None:
        """Check every joint, including the first transition from measured."""
        if isinstance(dt_s, bool) or not np.isfinite(dt_s) or dt_s <= 0:
            raise TrajectoryValidationError(
                "Trajectory control interval must be positive",
                reason="control_interval",
            )
        rows = self.validate_positions(rows)
        observed = self.validate_positions(observed)
        if rows.ndim != 2 or not len(rows) or observed.shape != (16,):
            raise TrajectoryValidationError(
                "Expected trajectory [T,16] and measured [16]",
                reason="trajectory_shape",
                shape=rows.shape,
                measured_shape=observed.shape,
            )
        path = np.vstack([observed, rows])
        speed = np.abs(np.diff(path, axis=0)) / dt_s
        outside = speed > self.velocity + 1e-5
        if np.any(outside):
            row, column = map(int, np.argwhere(outside)[0])
            raise TrajectoryValidationError(
                "PiperX trajectory exceeds joint velocity bounds",
                reason="velocity_limit",
                row=row,
                joint=JOINT_NAMES[column],
                previous=float(path[row, column]),
                target=float(path[row + 1, column]),
                speed=float(speed[row, column]),
                limit=float(self.velocity[column]),
                dt_s=float(dt_s),
                unit="m/s" if column % 8 >= 6 else "rad/s",
                origin="measured" if row == 0 else "previous_target",
                violation_count=int(np.count_nonzero(outside)),
            )

    def fk(self, joints, side: str = "left") -> np.ndarray:
        """Compute independent TCP FK for offline comparison to official FK."""
        joints = np.asarray(joints, dtype=np.float64)
        if joints.shape != (6,) or not np.isfinite(joints).all():
            raise ValueError("Expected six finite arm joints")
        pose, index = np.eye(4), 0
        for joint in self.chains[side]:
            pose = pose @ transform(joint.find("origin"))
            if joint.get("type") == "fixed":
                continue
            axis = np.fromstring(
                required_element(joint, "axis").attrib["xyz"], sep=" "
            )
            turn = np.eye(4)
            turn[:3, :3] = Rotation.from_rotvec(
                axis / np.linalg.norm(axis) * joints[index]
            ).as_matrix()
            pose = pose @ turn
            index += 1
        return pose @ self.tool

    def sdk_fk(self, joints, side: str = "left") -> np.ndarray:
        """Compute the canonical tool pose shared by SDK observation and IK."""
        physical_to_sdk = np.linalg.inv(self.tool) @ self.sdk_tool
        return self.fk(joints, side) @ physical_to_sdk


def limit_gripper_positions(
    native,
    observed,
    model: PiperKinematics,
    *,
    native_dt_s: float = 1 / MODEL_HZ,
) -> np.ndarray:
    """Rate-limit both mirrored finger pairs from the actual measured state.

    Only valid physical gripper goals may be limited. Arm targets are copied
    unchanged. Each native row keeps q8=-q7 and satisfies BOTH fingers' speed
    and position bounds, including an asymmetric measured starting state.
    """
    if (
        isinstance(native_dt_s, bool)
        or not np.isfinite(native_dt_s)
        or native_dt_s <= 0
    ):
        raise TrajectoryValidationError(
            "Native gripper control interval must be positive",
            reason="control_interval",
        )
    native = model.validate_positions(native)
    observed = model.validate_positions(observed)
    if native.ndim != 2 or not len(native) or observed.shape != (16,):
        raise TrajectoryValidationError(
            "Expected trajectory [T,16] and measured [16]",
            reason="trajectory_shape",
            shape=native.shape,
            measured_shape=observed.shape,
        )
    result = native.copy()
    for side, positive, negative in (("left", 6, 7), ("right", 14, 15)):
        if not np.array_equal(native[:, positive], -native[:, negative]):
            raise TrajectoryValidationError(
                "Native finger goals must be mirrored",
                reason="gripper_coupling",
                side=side,
            )
        previous_positive = float(observed[positive])
        previous_negative = float(observed[negative])
        positive_step = float(model.velocity[positive] * native_dt_s)
        negative_step = float(model.velocity[negative] * native_dt_s)
        for row in range(len(native)):
            # q_positive=s, q_negative=-s. Intersect both fingers' feasible
            # intervals in s, rather than clipping the fingers independently.
            lower = max(
                model.lower[positive],
                -model.upper[negative],
                previous_positive - positive_step,
                -previous_negative - negative_step,
            )
            upper = min(
                model.upper[positive],
                -model.lower[negative],
                previous_positive + positive_step,
                -previous_negative + negative_step,
            )
            if lower > upper:
                raise TrajectoryValidationError(
                    "No mirrored finger target satisfies both speed bounds",
                    reason="gripper_interval_empty",
                    side=side,
                    row=row,
                    lower=float(lower),
                    upper=float(upper),
                    previous_positive=previous_positive,
                    previous_negative=previous_negative,
                    dt_s=float(native_dt_s),
                )
            opening = float(np.clip(native[row, positive], lower, upper))
            result[row, positive] = opening
            result[row, negative] = -opening
            previous_positive, previous_negative = opening, -opening
    return result


def resample_positions(
    native, observed, dt_s: float, execution_s: float, model: PiperKinematics
) -> np.ndarray:
    """Interpolate 30 Hz absolute knots from the latest measured state."""
    if (
        not np.isfinite([dt_s, execution_s]).all()
        or min(dt_s, execution_s) <= 0
    ):
        raise ValueError(
            "Control interval and execution horizon must be positive"
        )
    native = np.asarray(native, dtype=np.float64)
    try:
        model.validate_trajectory(native, observed, 1 / MODEL_HZ)
    except TrajectoryValidationError as error:
        error.details["trajectory"] = "native_30hz"
        raise
    duration = min(len(native) / MODEL_HZ, execution_s)
    count = int(np.floor(duration / dt_s + 1e-9))
    if not 1 <= count <= 10000:
        raise TrajectoryValidationError(
            "Execution horizon must contain 1..10000 control steps",
            reason="execution_horizon",
            steps=count,
            dt_s=float(dt_s),
            native_steps=len(native),
            execution_s=float(execution_s),
        )
    knots = np.vstack([observed, native])
    source = np.arange(len(knots)) / MODEL_HZ
    target = np.arange(1, count + 1) * dt_s
    result = np.column_stack(
        [np.interp(target, source, knots[:, j]) for j in range(16)]
    ).astype(np.float32)
    try:
        model.validate_trajectory(result, observed, dt_s)
    except TrajectoryValidationError as error:
        error.details["trajectory"] = "resampled_control"
        raise
    return result
