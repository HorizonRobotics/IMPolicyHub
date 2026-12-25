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

"""Translate canonical Panda DROID data to and from NVIDIA RoboLab."""

import math
from typing import Any

import numpy as np

from impolicyhub.server import JointAction, Observation

ACTION_STEPS = 32
_ARM_NAMES = tuple(f"panda_joint{i}" for i in range(1, 8))
_JOINT_NAMES = (*_ARM_NAMES, "finger_joint")
_CAMERA_KEYS = {
    "wrist_camera": "observation/wrist_image_left",
    "ext1_camera": "observation/exterior_image_1_left",
    "ext2_camera": "observation/exterior_image_2_left",
}


def build_request(obs: Observation) -> tuple[dict[str, Any], float]:
    """Pack one Panda DROID observation and return its gripper scale."""
    layout = obs["action_layout"]
    if (
        layout["embodiment_type"] != "panda_droid"
        or layout["manipulator_order"] != ["single_arm"]
        or set(layout["manipulators"]) != {"single_arm"}
        or set(obs["manipulators"]) != {"single_arm"}
    ):
        raise ValueError("Cosmos Edge requires a single-arm panda_droid")
    spec = layout["manipulators"]["single_arm"]
    if (
        spec["arm_joint_names"] != list(_ARM_NAMES)
        or spec["gripper_joint_names"] != ["finger_joint"]
        or spec["gripper_policy_representation"] != "first_joint"
        or spec["gripper_decode_coupling"] != "symmetric"
    ):
        raise ValueError("Cosmos Edge requires the Panda DROID joint layout")
    scale = spec["gripper_policy_scale"]
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Gripper scale must be finite and positive")

    arm = obs["manipulators"]["single_arm"]
    joints = np.asarray(arm["joint_position"], dtype=np.float32)
    if joints.shape != (1, 8) or not np.isfinite(joints).all():
        raise ValueError("Expected finite Panda DROID joints of shape [1, 8]")
    gripper = np.asarray(
        arm.get("gripper_position", joints[:, 7:]), dtype=np.float32
    )
    if gripper.shape != (1, 1) or not np.isfinite(gripper).all():
        raise ValueError("Expected a finite gripper position of shape [1, 1]")
    model_gripper = gripper[0] * scale
    if not np.isfinite(model_gripper).all():
        raise ValueError("Scaled gripper position must be finite")

    instruction = obs["instruction"]
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Cosmos Edge requires a nonempty instruction")
    request = {
        "prompt": instruction,
        "observation/joint_position": joints[0, :7],
        "observation/gripper_position": model_gripper,
    }
    for slot, key in _CAMERA_KEYS.items():
        camera = obs["cameras"].get(slot, {})
        rgb = camera.get("rgb")
        if (
            rgb is None
            or rgb.dtype != np.uint8
            or rgb.ndim != 4
            or rgb.shape[0] != 1
            or min(rgb.shape[1:3]) < 2
            or rgb.shape[-1] not in (3, 4)
        ):
            raise ValueError(f"Expected batch-one uint8 RGB(A) for {slot}")
        # The upstream flat-camera path handles composition and resizing.
        request[key] = rgb[0, ..., :3].copy(order="C")
    return request, scale


def decode_actions(
    response: dict[str, Any], scale: float, steps: int
) -> list[JointAction]:
    """Restore named position targets from the upstream 32-step chunk."""
    if "action" not in response:
        raise ValueError("Cosmos Edge response is missing 'action'")
    chunk = np.asarray(response["action"], dtype=np.float32)
    if (
        chunk.shape != (ACTION_STEPS, len(_JOINT_NAMES))
        or not np.isfinite(chunk).all()
    ):
        raise ValueError("Expected a finite Cosmos Edge action chunk [32, 8]")
    values = chunk[:steps].copy()
    # The upstream service already flips internal polarity back to DROID.
    # RoboLab opens at <= 0.5 and closes at > 0.5.
    values[:, -1] = (values[:, -1] > 0.5) / scale
    if not np.isfinite(values).all():
        raise ValueError("Decoded joint targets must be finite")
    return [
        {"joint_names": list(_JOINT_NAMES), "values": row[None, :]}
        for row in values
    ]
