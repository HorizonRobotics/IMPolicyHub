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

"""Serve Cosmos3-Edge-Policy-DROID over the canonical WebSocket protocol."""

import argparse
import json
import logging
import os
from functools import partial
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

from impolicyhub.policy.cosmos_edge.adapter import ACTION_STEPS
from impolicyhub.policy.cosmos_edge.policy import (
    CosmosEdgeBackend,
    CosmosEdgePolicy,
)
from impolicyhub.server import PolicyWebsocketServer
from impolicyhub.server.cli import (
    add_connection_arguments,
    run_connection,
    validate_connection_arguments,
)

_CHECKPOINT = "nvidia/Cosmos3-Edge-Policy-DROID"
_CHECKPOINT_REVISION = "3ea407af3e156c0af3b4bb6edd85842cc9a58777"
_LOG = logging.getLogger(__name__)


def load_backend(checkpoint: str, output_dir: Path) -> CosmosEdgeBackend:
    """Load a single GPU model using NVIDIA's pinned RoboLab backend."""
    try:
        nvidia = import_module(
            "cosmos_framework.scripts.action_policy_server_robolab"
        )
    except ModuleNotFoundError as exc:
        if exc.name == "cosmos_framework":
            raise RuntimeError(
                "Missing Cosmos Framework; run bash install.sh and start.sh"
            ) from exc
        raise

    return nvidia.RobolabPolicyService(
        nvidia.RobolabServerArgs(
            checkpoint_path=checkpoint,
            hf_revision=_CHECKPOINT_REVISION,
            output_dir=output_dir,
            format_prompt_as_json=True,
            guidance_interval=(960, 1001),
            deterministic_seed=True,
            seed=0,
            conditioning_fps=15.0,
            action_chunk_size=ACTION_STEPS,
        )
    )


def _validate_local_checkpoint(path: Path) -> None:
    if not path.is_dir():
        raise ValueError(f"checkpoint directory not found: {path}")
    model = path / "model" if (path / "model").is_dir() else path
    try:
        config = json.loads(
            (model / "config.json").read_text(encoding="utf-8")
        )
        manifest = json.loads(
            (model / "checkpoint.json").read_text(encoding="utf-8")
        )
        model_type = config["text_config"]["model_type"]
        domain = manifest["policy"]["domain_name"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(
            f"Missing Edge DROID checkpoint metadata: {model}"
        ) from exc
    if model_type != "cosmos3_edge_text" or domain != "droid_lerobot":
        raise ValueError(
            f"Expected a Cosmos3-Edge-Policy-DROID checkpoint: {model}"
        )


def main(argv: list[str] | None = None) -> None:
    """Validate CLI options before loading weights and start the server."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_connection_arguments(parser)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help=f"Local checkpoint directory (default: {_CHECKPOINT} on HF Hub)",
    )
    parser.add_argument(
        "--action-steps",
        type=int,
        default=ACTION_STEPS,
        help=f"Execution prefix, 1–{ACTION_STEPS} (default: {ACTION_STEPS})",
    )
    parser.add_argument(
        "--logging_tag", default="cosmos-edge", help="Policy log and reply tag"
    )
    args = parser.parse_args(argv)
    validate_connection_arguments(parser, args)
    if not 1 <= args.action_steps <= ACTION_STEPS:
        parser.error(f"--action-steps must be between 1 and {ACTION_STEPS}")
    if os.environ.get("WORLD_SIZE", "1") != "1":
        parser.error(
            "Cosmos Edge requires a single process; do not use torchrun"
        )
    checkpoint = _CHECKPOINT
    if args.checkpoint is not None:
        local = args.checkpoint.expanduser().absolute()
        try:
            _validate_local_checkpoint(local)
        except ValueError as exc:
            parser.error(str(exc))
        checkpoint = str(local)
    logging.basicConfig(level=logging.INFO)
    try:
        with TemporaryDirectory(prefix="robo-orchard-cosmos-edge-") as output:
            _LOG.info("[%s] Loading model %s", args.logging_tag, checkpoint)
            backend = load_backend(checkpoint, Path(output))
            _LOG.info("[%s] Cosmos Edge ready", args.logging_tag)
            server = PolicyWebsocketServer(
                policy_factory=partial(
                    CosmosEdgePolicy, backend, args.action_steps
                ),
                host=args.host,
                port=args.port,
                logging_tag=args.logging_tag,
            )
            run_connection(server, args)
    except KeyboardInterrupt:
        _LOG.info("[%s] Stopped Cosmos Edge", args.logging_tag)


if __name__ == "__main__":
    main()
