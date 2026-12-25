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

"""Serve a native or DROID MolmoAct2 checkpoint over WebSocket."""

import argparse
import logging
from functools import partial
from pathlib import Path

from impolicyhub.policy.molmoact2.droid import (
    DROID_PREDICTION_STEPS,
    DroidHFModel,
    validate_droid_checkpoint,
)
from impolicyhub.server import PolicyWebsocketServer
from impolicyhub.server.cli import (
    add_connection_arguments,
    run_connection,
    validate_connection_arguments,
)


def _load_native(checkpoint: Path, device: str):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.molmoact2.configuration_molmoact2 import (
        MolmoAct2Config,
    )
    from lerobot.policies.molmoact2.modeling_molmoact2 import MolmoAct2Policy

    return MolmoAct2Policy(
        MolmoAct2Config(
            checkpoint_path=str(checkpoint),
            device=device,
            norm_tag="instructmove_panda",
            num_steps=10,
            enable_inference_cuda_graph=False,
            output_features={
                "action": PolicyFeature(type=FeatureType.ACTION, shape=(8,)),
            },
        )
    )


def main(argv: list[str] | None = None) -> None:
    """Load model weights once and serve independent client sessions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--backend",
        choices=("native", "droid-hf"),
        default="native",
        help="Native InstructMove checkpoint or local DROID HF export",
    )
    parser.add_argument(
        "--execution-steps", type=int, default=5, choices=range(1, 17)
    )
    parser.add_argument(
        "--logging_tag", default="molmoact2", help="Policy log and reply label"
    )
    add_connection_arguments(parser)
    args = parser.parse_args(argv)
    validate_connection_arguments(parser, args)
    if args.backend == "droid-hf":
        if args.execution_steps > DROID_PREDICTION_STEPS:
            parser.error(
                f"--backend droid-hf supports at most "
                f"{DROID_PREDICTION_STEPS} execution steps"
            )
        try:
            validate_droid_checkpoint(args.checkpoint)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        required = ("config.yaml", "model.pt")
        if not all((args.checkpoint / name).is_file() for name in required):
            parser.error("Expected --checkpoint with config.yaml and model.pt")

    import torch

    from impolicyhub.policy.molmoact2.policy import (
        MolmoAct2Policy as MolmoAct2Session,
        build_droid_inputs,
    )

    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(2)
    device = torch.cuda.current_device()
    if args.backend == "droid-hf":
        model = DroidHFModel(args.checkpoint, f"cuda:{device}")
        policy_factory = partial(
            MolmoAct2Session,
            model,
            device,
            args.execution_steps,
            prediction_steps=DROID_PREDICTION_STEPS,
            build_inputs=build_droid_inputs,
            logging_tag=args.logging_tag,
        )
    else:
        native_model = _load_native(args.checkpoint, f"cuda:{device}")
        policy_factory = partial(
            MolmoAct2Session,
            native_model,
            device,
            args.execution_steps,
            logging_tag=args.logging_tag,
        )
    logging.info(
        "[%s] Loaded MolmoAct2 (%s) checkpoint %s on cuda:%d",
        args.logging_tag,
        args.backend,
        args.checkpoint,
        device,
    )
    server = PolicyWebsocketServer(
        policy_factory=policy_factory,
        host=args.host,
        port=args.port,
        logging_tag=args.logging_tag,
    )
    run_connection(server, args)


if __name__ == "__main__":
    main()
