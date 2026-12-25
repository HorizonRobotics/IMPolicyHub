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

"""Translate canonical RoboOrchard data to and from GR00T N1.7."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from impolicyhub.server.types import (
    JointAction,
    ManipulatorLayout,
    Observation,
)

_IDENTITY_EEF = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0], dtype=np.float32)
# NVIDIA Isaac-GR00T's DROID example: flange axes to training axes.
_DROID_EEF_ROTATION_CORRECT = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])


@dataclass(frozen=True)
class ArmMapping:
    """Names used by the checkpoint for one canonical manipulator slot."""

    manipulator_slot: str
    arm_key: str
    gripper_key: str
    eef_key: str | None = None


@dataclass(frozen=True)
class GrootConfig:
    """Checkpoint-specific input mapping and action horizon."""

    embodiment_type: str
    video_map: dict[str, str]
    arms: tuple[ArmMapping, ...]
    language_key: str
    open_loop_horizon: int | None = None
    instruction: str | None = None
    eef_ee_to_tcp_offset: tuple[float, ...] | None = None
    logging_tag: str | None = None
    eef_droid_rotation_correction: bool = False

    @classmethod
    def from_mapping(cls, config: dict[str, Any]) -> "GrootConfig":
        """Parse a model YAML mapping without importing any model code."""
        config = dict(config)
        config["arms"] = tuple(ArmMapping(**arm) for arm in config["arms"])
        offset = config.get("eef_ee_to_tcp_offset")
        if offset is not None:
            config["eef_ee_to_tcp_offset"] = tuple(offset)
        return cls(**config)


class GrootAdapter:
    """Convert one environment's observations and absolute model actions."""

    def __init__(self, config: GrootConfig) -> None:
        self.config = config
        self._arms = {arm.manipulator_slot: arm for arm in config.arms}
        if not self._arms or len(self._arms) != len(config.arms):
            raise ValueError("GR00T requires unique manipulator slots")
        if not config.video_map:
            raise ValueError("GR00T requires at least one camera mapping")
        horizon = config.open_loop_horizon
        if horizon is not None and (type(horizon) is not int or horizon < 1):
            raise ValueError("open_loop_horizon must be a positive integer")
        offset = config.eef_ee_to_tcp_offset
        self._offset = None if offset is None else np.asarray(offset)
        if self._offset is not None and (
            self._offset.shape != (3,) or not np.isfinite(self._offset).all()
        ):
            raise ValueError(
                "eef_ee_to_tcp_offset must be a finite XYZ vector"
            )
        if type(config.eef_droid_rotation_correction) is not bool:
            raise ValueError("eef_droid_rotation_correction must be a boolean")
        state_keys = [
            key
            for arm in config.arms
            for key in (arm.arm_key, arm.gripper_key, arm.eef_key)
            if key is not None
        ]
        if len(state_keys) != len(set(state_keys)):
            raise ValueError("GR00T state keys must be unique")

    def validate_checkpoint(self, modalities: dict[str, Any]) -> None:
        """Check model keys and temporal offsets before serving clients."""
        action_keys = {
            key
            for arm in self._arms.values()
            for key in (arm.arm_key, arm.gripper_key)
        }
        eef_keys = {arm.eef_key for arm in self._arms.values() if arm.eef_key}
        expected = {
            "video": set(self.config.video_map),
            "state": action_keys | eef_keys,
            "language": {self.config.language_key},
            "action": action_keys,
        }
        for name, keys in expected.items():
            spec = modalities.get(name, {})
            actual_keys = set(spec.get("keys", []))
            if name == "action":
                # DROID also predicts EE targets, but the client executes
                # the checkpoint's decoded joint targets, not EE targets.
                actual_keys -= eef_keys
            if actual_keys != keys:
                raise ValueError(
                    f"GR00T checkpoint {name} keys: expected {sorted(keys)}, "
                    f"got {sorted(actual_keys)}"
                )
            if name != "action" and spec.get("indices") != [0]:
                raise ValueError(
                    f"GR00T {name} must use a single current observation "
                    f"(delta_indices=[0]), got {spec.get('indices')!r}"
                )

    def validate_layout(self, obs: Observation) -> None:
        """Check that the robot and its batched slots fit the mapping."""
        layout = obs["action_layout"]
        if layout["embodiment_type"] != self.config.embodiment_type:
            raise ValueError(
                f"GR00T mapping needs {self.config.embodiment_type!r}, "
                f"got {layout['embodiment_type']!r}"
            )
        order = layout["manipulator_order"]
        slots = set(order)
        if (
            len(order) != len(slots)
            or slots != set(self._arms)
            or slots != set(layout["manipulators"])
            or slots != set(obs["manipulators"])
        ):
            raise ValueError("GR00T manipulator slots do not match the layout")
        for slot in order:
            arm = obs["manipulators"][slot]["joint_position"]
            names = layout["manipulators"][slot]["arm_joint_names"]
            if arm.ndim != 2 or arm.shape[0] != 1:
                raise ValueError("GR00T supports one environment (B=1)")
            if not names or arm.shape[1] < len(names):
                raise ValueError(
                    f"GR00T missing arm joint positions for {slot}"
                )

    def _ordered_arms(
        self, obs: Observation
    ) -> Iterator[tuple[str, ArmMapping, ManipulatorLayout]]:
        layout = obs["action_layout"]
        for slot in layout["manipulator_order"]:
            yield slot, self._arms[slot], layout["manipulators"][slot]

    def build_model_input(self, obs: Observation) -> dict[str, Any]:
        """Produce native video, state and language with B=T=1."""
        self.validate_layout(obs)
        instruction = obs["instruction"]
        if instruction is None:
            instruction = self.config.instruction
        if instruction is None:
            raise ValueError("GR00T requires an instruction")
        video = {}
        for key, slot in self.config.video_map.items():
            rgb = obs["cameras"].get(slot, {}).get("rgb")
            if rgb is None:
                raise ValueError(f"GR00T requires RGB camera slot {slot!r}")
            if rgb.ndim != 4 or rgb.shape[0] != 1 or rgb.shape[-1] != 3:
                raise ValueError(f"GR00T RGB {slot!r} must be [1, H, W, 3]")
            video[key] = (
                rgb
                if rgb.dtype == np.uint8
                else np.clip(rgb, 0, 255).astype(np.uint8)
            )[:, None]

        state = {}
        for slot, arm, layout in self._ordered_arms(obs):
            measured = obs["manipulators"][slot]
            joints = measured["joint_position"].astype(np.float32)
            width = len(layout["arm_joint_names"])
            state[arm.arm_key] = joints[:, None, :width]
            gripper = measured.get("gripper_position", joints[:, width:])
            if gripper.ndim != 2 or gripper.shape[0] != 1:
                raise ValueError(
                    f"GR00T gripper state for {slot!r} must be [1, G]"
                )
            dim, scale = _gripper_spec(layout)
            if gripper.shape[1] < dim:
                raise ValueError(
                    f"GR00T missing gripper positions for {slot!r}"
                )
            state[arm.gripper_key] = np.asarray(
                gripper[:, None, :dim] * scale, dtype=np.float32
            )
            if arm.eef_key is not None:
                state[arm.eef_key] = _eef_state(
                    measured.get("ee_pose"),
                    measured.get("base_pose"),
                    self._offset,
                    droid_rotation_correction=(
                        self.config.eef_droid_rotation_correction
                    ),
                )[None, None]
        if not all(np.isfinite(values).all() for values in state.values()):
            raise ValueError("GR00T state values must be finite")
        return {
            "video": video,
            "state": state,
            "language": {self.config.language_key: [[instruction]]},
        }

    def build_action_sequence(
        self, actions: dict[str, np.ndarray], obs: Observation
    ) -> list[JointAction]:
        """Decode absolute model commands using layout order and units."""
        self.validate_layout(obs)
        names: list[str] = []
        targets = []
        for _, arm, layout in self._ordered_arms(obs):
            joint_names = layout["arm_joint_names"]
            grip_names = layout["gripper_joint_names"]
            dim, scale = _gripper_spec(layout)
            joint_targets = _action_chunk(
                actions, arm.arm_key, len(joint_names)
            )
            grip = _action_chunk(actions, arm.gripper_key, dim) / scale
            coupling = layout["gripper_decode_coupling"]
            if coupling != "identity":
                grip = np.repeat(grip, len(grip_names), axis=1)
                if coupling == "mirrored":
                    grip[:, 1:] *= -1
            names.extend(joint_names + grip_names)
            targets.extend((joint_targets, grip))
        if len(names) != len(set(names)):
            raise ValueError("GR00T layout joint names must be unique")
        horizons = {target.shape[0] for target in targets}
        if len(horizons) != 1:
            raise ValueError("GR00T action chunks must have the same horizon")
        horizon = self.config.open_loop_horizon
        values = np.concatenate(
            [target[:horizon] for target in targets], axis=1, dtype=np.float32
        )
        if not np.isfinite(values).all():
            raise ValueError("GR00T action targets must be finite")
        return [{"joint_names": names, "values": row[None]} for row in values]


def _gripper_spec(layout: ManipulatorLayout) -> tuple[int, float]:
    count = len(layout["gripper_joint_names"])
    representation = layout["gripper_policy_representation"]
    coupling = layout["gripper_decode_coupling"]
    scale = layout["gripper_policy_scale"]
    if not count or not np.isfinite(scale) or scale == 0:
        raise ValueError(
            "GR00T gripper needs joints and a finite nonzero scale"
        )
    if representation == "all_joints" and coupling == "identity":
        return count, scale
    if representation == "first_joint" and (
        coupling in {"symmetric", "mirrored"}
        or (coupling == "identity" and count == 1)
    ):
        return 1, scale
    raise ValueError(
        f"Invalid GR00T gripper encoding: {representation}/{coupling}"
    )


def _action_chunk(
    actions: dict[str, np.ndarray], key: str, width: int
) -> np.ndarray:
    if key not in actions:
        raise ValueError(f"GR00T action is missing {key!r}")
    chunk = np.asarray(actions[key], dtype=np.float32)
    if chunk.ndim == 3 and chunk.shape[0] == 1:
        chunk = chunk[0]
    if chunk.ndim != 2 or chunk.shape[0] == 0 or chunk.shape[1] != width:
        raise ValueError(
            f"GR00T {key!r} must have nonempty shape [1, T, {width}] "
            f"or [T, {width}], got {chunk.shape}"
        )
    return chunk


def _rotation(quaternion: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(quaternion)
    if norm == 0 or not np.isfinite(norm):
        raise ValueError("GR00T pose must have a finite nonzero quaternion")
    w, x, y, z = quaternion / norm
    return np.array(
        [
            [
                1 - 2 * (y * y + z * z),
                2 * (x * y - z * w),
                2 * (x * z + y * w),
            ],
            [
                2 * (x * y + z * w),
                1 - 2 * (x * x + z * z),
                2 * (y * z - x * w),
            ],
            [
                2 * (x * z - y * w),
                2 * (y * z + x * w),
                1 - 2 * (x * x + y * y),
            ],
        ]
    )


def _eef_state(
    ee: np.ndarray | None,
    base: np.ndarray | None,
    offset: np.ndarray | None,
    *,
    droid_rotation_correction: bool,
) -> np.ndarray:
    if ee is None or base is None:
        return _IDENTITY_EEF.copy()
    if ee.shape not in {(1, 7), (1, 1, 7)} or base.shape not in {
        (1, 7),
        (1, 1, 7),
    }:
        raise ValueError("GR00T needs one batched EE/base pose (XYZ + WXYZ)")
    ee, base = ee.reshape(7), base.reshape(7)
    ee_xyz, base_xyz = ee[:3], base[:3]
    ee_rot, base_rot = _rotation(ee[3:]), _rotation(base[3:])
    if offset is not None:
        ee_xyz = ee_xyz + ee_rot @ offset
    xyz = base_rot.T @ (ee_xyz - base_xyz)
    rotation = base_rot.T @ ee_rot
    if droid_rotation_correction:
        rotation = rotation @ _DROID_EEF_ROTATION_CORRECT
    rot6d = rotation[:2].reshape(-1)
    return np.concatenate((xyz, rot6d)).astype(np.float32)
