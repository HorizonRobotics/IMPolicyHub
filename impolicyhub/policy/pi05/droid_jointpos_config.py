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

"""Official OpenPI configuration for merged DROID joint-position weights."""

from __future__ import annotations
import dataclasses

import numpy as np

from impolicyhub.policy.pi05.adapter import parse_image


@dataclasses.dataclass(frozen=True)
class DroidJointposInputs:
    """Split the canonical seven-joint plus normalized-closure state."""

    def __call__(self, data: dict) -> dict:
        state = np.asarray(data["state"], dtype=np.float32)
        if state.shape != (8,) or not np.isfinite(state).all():
            raise ValueError("DROID requires a finite 8-dimensional state")
        prompt = data["prompt"]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("DROID requires a nonempty prompt")
        result = {
            "observation/joint_position": state[:7].copy(),
            "observation/gripper_position": state[7:].copy(),
            "observation/exterior_image_1_left": parse_image(data["external"]),
            "observation/wrist_image_left": parse_image(data["wrist"]),
            "prompt": prompt,
        }
        if "actions" in data:
            result["actions"] = data["actions"]
        return result


def get_config(name: str):
    """Adapt pi05_droid without PolicyHub or dataset metadata dependencies."""
    if name != "pi05_droid_jointpos":
        raise ValueError(f"Unknown DROID jointpos configuration: {name}")

    from openpi import transforms
    from openpi.policies import droid_policy
    from openpi.training import config

    base = config.get_config("pi05_droid")
    model = dataclasses.replace(
        base.model,
        action_dim=32,
        action_horizon=15,
        max_token_len=128,
        paligemma_variant="gemma_2b",
        action_expert_variant="gemma_300m",
    )
    mask = transforms.make_bool_mask(7, -1)

    def data_transforms(model_config):
        return transforms.Group(
            inputs=[
                DroidJointposInputs(),
                droid_policy.DroidInputs(model_type=model_config.model_type),
                transforms.DeltaActions(mask),
            ],
            outputs=[
                transforms.AbsoluteActions(mask),
                droid_policy.DroidOutputs(),
            ],
        )

    data = dataclasses.replace(base.data, data_transforms=data_transforms)
    return dataclasses.replace(base, model=model, data=data)
