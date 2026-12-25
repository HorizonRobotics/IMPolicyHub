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

"""Stand-in NVIDIA SDK for tests that run the real worker subprocess."""

import json
import os
import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np


class FixtureModel:
    """Emit joint targets dependent on this request's camera payload."""

    def __init__(self, *, embodiment_tag, model_path, device):
        if embodiment_tag != "OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT":
            raise ValueError(f"Unsupported fixture tag: {embodiment_tag}")
        expected = os.environ.get("TEST_GROOT_EXPECT_CHECKPOINT")
        if expected and Path(model_path) != Path(expected):
            raise ValueError(f"Unexpected checkpoint: {model_path}")
        expected = os.environ.get("TEST_GROOT_EXPECT_BACKBONE")
        if expected:
            checkpoint = Path(model_path)
            model = json.loads(
                (checkpoint / "config.json").read_text(encoding="utf-8")
            )
            processor_file = checkpoint / "processor_config.json"
            if not processor_file.is_file():
                processor_file = checkpoint / "processor" / processor_file.name
            processor = json.loads(processor_file.read_text(encoding="utf-8"))
            for config in (model, processor["processor_kwargs"]):
                path = Path(config["model_name"])
                if not path.samefile(expected):
                    raise ValueError(f"Unexpected local backbone: {path}")
                if "nvidia/Cosmos-Reason2-2B" not in str(path):
                    raise ValueError("Local path cannot select Cosmos model")
            if os.environ.get("HF_HUB_OFFLINE") != "1":
                raise ValueError("Local backbone must be used offline")

    def get_modality_config(self):
        """Describe the N1.7 DROID checkpoint's modality keys."""
        state = ["eef_9d", "joint_position", "gripper_position"]
        keys = {
            "video": ["exterior_image_1_left", "wrist_image_left"],
            "language": ["annotation.language.language_instruction"],
            "state": state,
            "action": state,
        }
        return {
            name: SimpleNamespace(
                modality_keys=names,
                delta_indices=list(range(40)) if name == "action" else [0],
            )
            for name, names in keys.items()
        }

    def get_action(self, observation):
        """Return distinct actions or simulate external process death."""
        text = observation["language"][
            "annotation.language.language_instruction"
        ][0][0]
        if text == "worker dies":
            os._exit(4)
        value = observation["video"]["wrist_image_left"][0, 0, 0, 0, 0]
        steps = np.arange(40, dtype=np.float32)[None, :, None] + value
        return {
            "joint_position": np.repeat(steps, 7, axis=2),
            "gripper_position": np.full((1, 40, 1), 0.5, dtype=np.float32),
            "eef_9d": np.zeros((1, 40, 9), dtype=np.float32),
        }, {}


if __name__ == "__main__":
    for package in (
        "gr00t",
        "gr00t.data",
        "gr00t.policy",
        "gr00t.data.embodiment_tags",
        "gr00t.policy.gr00t_policy",
    ):
        sys.modules[package] = ModuleType(package)
    sys.modules["gr00t.data.embodiment_tags"].EmbodimentTag = SimpleNamespace(
        resolve=str.upper
    )
    sys.modules["gr00t.policy.gr00t_policy"].Gr00tPolicy = FixtureModel
    _, unbuffered, script, *args = sys.argv
    if unbuffered != "-u":
        raise ValueError("Expected -u before the worker script path")
    sys.argv = [script, *args]
    runpy.run_path(script, run_name="__main__")
