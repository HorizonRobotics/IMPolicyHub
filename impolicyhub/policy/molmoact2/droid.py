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

"""Read and predict with the local MolmoAct2-DROID Hugging Face export."""

from __future__ import annotations
import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

DROID_PREDICTION_STEPS = 15
DROID_NORM_TAG = "franka_droid"
DROID_TRANSFORMERS_VERSION = "5.3.0"


def validate_droid_checkpoint(checkpoint: Path) -> None:
    """Reject wrong exports and incomplete copies before loading the model."""
    config = checkpoint / "config.json"
    stats = checkpoint / "norm_stats.json"
    if not config.is_file() or not stats.is_file():
        raise ValueError(
            "Expected --checkpoint with config.json and norm_stats.json"
        )
    try:
        metadata = json.loads(stats.read_text(encoding="utf-8"))[
            "metadata_by_tag"
        ][DROID_NORM_TAG]
        if (
            metadata["action_horizon"] != DROID_PREDICTION_STEPS
            or metadata["n_action_steps"] != DROID_PREDICTION_STEPS
        ):
            raise ValueError("Unexpected DROID action horizon")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Expected {DROID_NORM_TAG} normalization with a "
            f"{DROID_PREDICTION_STEPS}-step horizon in {stats.name}"
        ) from exc

    index = checkpoint / "model.safetensors.index.json"
    if index.is_file():
        try:
            weight_map = json.loads(index.read_text(encoding="utf-8"))[
                "weight_map"
            ]
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError("Expected a nonempty weight map")
            shards = set(weight_map.values())
            if any(not isinstance(name, str) for name in shards):
                raise ValueError("Expected safetensors shard names")
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid safetensors index: {index}") from exc
        missing = sorted(
            name for name in shards if not (checkpoint / name).is_file()
        )
        if missing:
            raise ValueError(
                f"Missing safetensors shards: {', '.join(missing)}"
            )
    elif not (checkpoint / "model.safetensors").is_file():
        raise ValueError("Expected model.safetensors or a safetensors index")


class DroidHFModel:
    """Use the DROID processor and model in-process without an HTTP server."""

    def __init__(self, checkpoint: Path, device: str):
        import torch
        import transformers

        # Match the export's cache API. Newer Transformers can load these
        # weights but drop the KV cache needed by the action expert.
        if transformers.__version__ != DROID_TRANSFORMERS_VERSION:
            raise RuntimeError(
                f"The DROID HF backend requires Transformers "
                f"{DROID_TRANSFORMERS_VERSION}; found "
                f"{transformers.__version__}. Run with "
                "bash install.sh from the MolmoAct2 policy directory."
            )

        path = str(checkpoint.resolve())
        self.processor = transformers.AutoProcessor.from_pretrained(
            path,
            trust_remote_code=True,
            local_files_only=True,
            extra_special_tokens={},
        )
        self.model = (
            transformers.AutoModelForImageTextToText.from_pretrained(
                path,
                trust_remote_code=True,
                local_files_only=True,
                use_safetensors=True,
                dtype=torch.bfloat16,
            )
            .to(device)
            .eval()
        )

    def reset(self) -> None:
        """Keep the shared weights; each DROID prediction is stateless."""

    def predict_action_chunk(
        self, batch: dict, *, n_action_steps: int
    ) -> torch.Tensor:
        """Return denormalized joint targets with an explicit batch axis."""
        actions = self.model.predict_action(
            processor=self.processor,
            **batch,
            norm_tag=DROID_NORM_TAG,
            inference_action_mode="continuous",
            num_steps=10,
            n_action_steps=n_action_steps,
            enable_cuda_graph=False,
            return_dict=False,
        )
        return actions.unsqueeze(0) if actions.ndim == 2 else actions
