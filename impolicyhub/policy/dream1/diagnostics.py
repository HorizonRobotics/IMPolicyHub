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

"""Allowlisted numeric motion evidence, without images or SDK reply dumps."""

from __future__ import annotations

import numpy as np

from impolicyhub.policy.dream1.adapter import DreamObservation
from impolicyhub.policy.dream1.kinematics import PiperKinematics
from impolicyhub.server.types import JointAction


def _rows(value, width: int):
    try:
        rows = np.asarray(value, dtype=np.float64)
    except (ValueError, TypeError, OverflowError):
        return None
    if (
        rows.ndim != 2
        or rows.shape[1] != width
        or not 1 <= len(rows) <= 10000
        or not np.isfinite(rows).all()
    ):
        return None
    return rows.tolist()


def _poses(model: PiperKinematics, joints, side: str) -> dict:
    poses = np.stack([model.sdk_fk(q, side) for q in joints])
    return {
        "xyz_m": poses[:, :3, 3].tolist(),
        # Official rotation_6d convention: column 1, then column 2.
        "rot6": np.concatenate(
            [poses[:, :3, 0], poses[:, :3, 1]], axis=1
        ).tolist(),
    }


def motion_evidence(
    output: dict,
    observed: DreamObservation,
    dispatched: list[JointAction],
    model: PiperKinematics,
) -> dict:
    """Compare raw EEF head, solved joints and dispatched targets by side.

    Only explicitly named finite numeric fields can enter the returned dict.
    Missing raw head fields stay None, never reconstructed from IK. All TCPs
    are in the corresponding arm's own base, not world/camera coordinates.
    """
    raw = output.get("per_key")
    raw = raw if isinstance(raw, dict) else {}
    commanded = np.concatenate([a["values"] for a in dispatched])
    evidence = {
        "timestamp_s": observed.timestamp_s,
        "control_dt_s": observed.control_dt_s,
        "native_dt_s": 1 / 30,
        "frame": "each_arm_base",
        "tool_frame": model.tool_frame,
        "physical_to_sdk_rotation": (
            model.tool[:3, :3].T @ model.sdk_tool[:3, :3]
        ).tolist(),
        "tcp_offset_m": model.tool[:3, 3].tolist(),
        "sides": {},
    }
    for side, offset, key in (
        ("left", 0, "q_l_chunk"),
        ("right", 8, "q_r_chunk"),
    ):
        sdk = np.asarray(output[key], dtype=np.float64)
        measured = observed.measured[offset : offset + 8]
        sent = commanded[:, offset : offset + 8]
        evidence["sides"][side] = {
            "cloud_raw": {
                "xyz_m": _rows(raw.get(f"action.{side}_eef_xyz"), 3),
                "rot6": _rows(raw.get(f"action.{side}_eef_rot6"), 6),
                "grip": _rows(raw.get(f"action.{side}_grip"), 1),
            },
            "measured": {
                "joints_rad": measured[:6].tolist(),
                "fingers_m": measured[6:].tolist(),
                "tcp": _poses(model, [measured[:6]], side),
            },
            "sdk_solved": {
                "joints_rad": sdk[:, :6].tolist(),
                "grip": sdk[:, 6:].tolist(),
                "tcp": _poses(model, sdk[:, :6], side),
            },
            "dispatched": {
                "joints_rad": sent[:, :6].tolist(),
                "fingers_m": sent[:, 6:].tolist(),
                "tcp": _poses(model, sent[:, :6], side),
            },
        }
    return evidence
