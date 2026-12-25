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

"""Adapt canonical Panda Droid observations to the trained MolmoAct2 policy."""

import copy
import logging
from collections.abc import Callable

import numpy as np

from impolicyhub.server.policy import BasePolicy
from impolicyhub.server.types import JointAction, Observation

CAMERAS = ("ext1_camera", "wrist_camera")
ARM_NAMES = [f"panda_joint{i}" for i in range(1, 8)]
JOINT_NAMES = [*ARM_NAMES, "finger_joint"]
PREDICTION_STEPS = 16
LOGGER = logging.getLogger(__name__)


def _policy_inputs(obs: Observation) -> tuple[np.ndarray, str, float]:
    """Keep arm radians and map the physical gripper to training units."""
    layout = obs["action_layout"]
    spec = layout["manipulators"]["single_arm"]
    if (
        layout["embodiment_type"] != "panda_droid"
        or layout["manipulator_order"] != ["single_arm"]
        or spec["arm_joint_names"] != ARM_NAMES
        or spec["gripper_joint_names"] != ["finger_joint"]
        or spec["gripper_policy_representation"] != "first_joint"
        or spec["gripper_decode_coupling"] != "symmetric"
    ):
        raise ValueError("Expected the MolmoAct2 Panda Droid joint layout")
    robot = obs["manipulators"]["single_arm"]
    joints = robot["joint_position"]
    if joints.shape != (1, 8) or not np.isfinite(joints).all():
        raise ValueError("Expected finite Panda Droid joint positions [1, 8]")
    scale = spec["gripper_policy_scale"]
    gripper = robot.get("gripper_position", joints[:, 7:8]).item()
    if not np.isfinite(gripper) or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Expected finite gripper position and positive scale")
    state = joints.astype(np.float32, copy=True)
    state[0, 7] = gripper * scale
    instruction = obs["instruction"]
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Expected a nonempty MolmoAct2 instruction")
    return state, instruction, scale


def _camera_rgb(obs: Observation, slot: str) -> np.ndarray:
    rgb = obs["cameras"].get(slot, {}).get("rgb")
    if (
        rgb is None
        or rgb.ndim != 4
        or rgb.shape[0] != 1
        or rgb.shape[-1] not in (3, 4)
        or rgb.dtype != np.uint8
    ):
        raise ValueError(f"Expected batch-one uint8 RGB(A) for {slot}")
    return rgb[..., :3].copy()


def build_batch(obs: Observation) -> tuple[dict, float]:
    """Prepare the native LeRobot batch in its original tensor format."""
    import torch

    state, instruction, scale = _policy_inputs(obs)
    batch = {
        "observation.state": torch.from_numpy(state),
        "task": [instruction],
    }
    for slot in CAMERAS:
        tensor = torch.from_numpy(_camera_rgb(obs, slot))
        batch[f"observation.images.{slot}"] = (
            tensor.permute(0, 3, 1, 2).float() / 255
        )
    return batch, scale


def build_droid_inputs(obs: Observation) -> tuple[dict, float]:
    """Prepare raw RGB and state for the DROID Hugging Face processor."""
    state, instruction, scale = _policy_inputs(obs)
    ext1 = _camera_rgb(obs, "ext1_camera")[0]
    ext2 = (
        _camera_rgb(obs, "ext2_camera")[0]
        if "rgb" in obs["cameras"].get("ext2_camera", {})
        else ext1
    )
    return {
        "images": [ext1, ext2, _camera_rgb(obs, "wrist_camera")[0]],
        "state": state[0],
        "task": instruction,
    }, scale


def joint_commands(
    prediction: np.ndarray,
    scale: float,
    steps: int,
    *,
    prediction_steps: int = PREDICTION_STEPS,
) -> list[JointAction]:
    """Return the execution prefix as absolute physical joint targets."""
    if (
        prediction.shape != (prediction_steps, 8)
        or not np.isfinite(prediction).all()
    ):
        raise ValueError(
            f"Expected a finite MolmoAct2 prediction [{prediction_steps}, 8]"
        )
    values = prediction[:steps].astype(np.float32, copy=True)
    values[:, 7] /= scale
    return [
        {"values": row[None], "joint_names": JOINT_NAMES} for row in values
    ]


class MolmoAct2Policy(BasePolicy):
    """Share checkpoint weights with a separate history and RNG per session."""

    def __init__(
        self,
        model,
        cuda_device: int,
        steps: int,
        *,
        prediction_steps: int = PREDICTION_STEPS,
        build_inputs: Callable[
            [Observation], tuple[dict, float]
        ] = build_batch,
        logging_tag: str = "molmoact2",
    ):
        if not 1 <= steps <= prediction_steps:
            raise ValueError(
                f"Execution steps must be between 1 and {prediction_steps}"
            )
        # Native local-checkpoint reset replaces history and action queues.
        # The server serializes all session calls that use the shared weights.
        self.model = copy.copy(model)
        self.device = cuda_device
        self.steps = steps
        self.prediction_steps = prediction_steps
        self.build_inputs = build_inputs
        self.logging_tag = logging_tag
        self.reset()

    def reset(self) -> None:
        """Restore the episode seed without changing other sessions."""
        import torch

        self.model.reset()
        with torch.random.fork_rng(devices=[self.device]):
            torch.random.default_generator.manual_seed(42)
            with torch.cuda.device(self.device):
                torch.cuda.manual_seed(42)
            self.cpu_rng = torch.get_rng_state()
            self.cuda_rng = torch.cuda.get_rng_state(self.device)

    def act(self, obs: Observation) -> JointAction:
        return self._predict(obs, 1)[0]

    def act_sequence(self, obs: Observation) -> list[JointAction]:
        return self._predict(obs, self.steps)

    def _predict(self, obs: Observation, steps: int) -> list[JointAction]:
        import torch

        batch, scale = self.build_inputs(obs)
        with torch.random.fork_rng(devices=[self.device]):
            torch.set_rng_state(self.cpu_rng)
            torch.cuda.set_rng_state(self.cuda_rng, self.device)
            with (
                torch.inference_mode(),
                torch.autocast("cuda", dtype=torch.bfloat16),
            ):
                action = (
                    self.model.predict_action_chunk(
                        batch, n_action_steps=self.prediction_steps
                    )[0]
                    .float()
                    .cpu()
                    .numpy()
                )
            self.cpu_rng = torch.get_rng_state()
            self.cuda_rng = torch.cuda.get_rng_state(self.device)
        commands = joint_commands(
            action, scale, steps, prediction_steps=self.prediction_steps
        )
        LOGGER.info(
            "[%s] instruction=%r prediction=%s returned=%d joints=%s",
            self.logging_tag,
            obs["instruction"],
            action.shape,
            len(commands),
            JOINT_NAMES,
        )
        return commands
