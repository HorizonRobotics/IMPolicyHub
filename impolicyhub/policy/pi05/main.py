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

"""Serve OpenPI pi0.5 through the canonical joint-action protocol."""

import argparse
import logging
from importlib import import_module
from pathlib import Path

from impolicyhub.server import PolicyWebsocketServer
from impolicyhub.server.cli import (
    add_connection_arguments,
    run_connection,
    validate_connection_arguments,
)

_DROID_CONFIG = "pi05_droid_jointpos"
_DROID_MODULE = "impolicyhub.policy.pi05.droid_jointpos_config"
_DROID_YAML = Path(__file__).with_name("configs") / "droid_jointpos.yaml"
_LOG = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    """Load model once, then create independent policies for each client."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--model-yaml",
        type=Path,
        default=_DROID_YAML,
        help="Model input mapping (default: bundled DROID joint-position)",
    )
    parser.add_argument(
        "--config-name",
        default=_DROID_CONFIG,
        help="OpenPI configuration name (default: %(default)s)",
    )
    parser.add_argument(
        "--config-module",
        help="Module exposing get_config (defaults to DROID or OpenPI)",
    )
    parser.add_argument(
        "--action-steps",
        type=int,
        default=15,
        help="Number of actions to return per chunk (default: %(default)s)",
    )
    parser.add_argument("--logging_tag", help="Policy log and reply label")
    add_connection_arguments(parser)
    args = parser.parse_args(argv)
    validate_connection_arguments(parser, args)
    if args.action_steps < 1:
        parser.error("--action-steps must be positive")

    import yaml

    from impolicyhub.policy.pi05.adapter import Pi05Adapter
    from impolicyhub.policy.pi05.policy import Pi05Policy

    cfg = yaml.safe_load(args.model_yaml.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("Model input mapping must be a YAML mapping")
    tag = args.logging_tag
    if tag is None:
        yaml_tag = cfg.get("logging_tag")
        if yaml_tag is not None and not isinstance(yaml_tag, str):
            parser.error("YAML logging_tag must be a string")
        tag = yaml_tag or "pi05"
    adapter = Pi05Adapter(
        cfg["camera_paths"],
        cfg["state_path"],
        cfg.get("prompt_path", ["prompt"]),
    )
    module = args.config_module
    if module is None:
        module = (
            _DROID_MODULE
            if args.config_name == _DROID_CONFIG
            else "openpi.training.config"
        )
    logging.basicConfig(level=logging.INFO)
    _LOG.info("[%s] Loading checkpoint %s", tag, args.checkpoint)
    from openpi.policies.policy_config import create_trained_policy

    model_config = import_module(module).get_config(args.config_name)
    pipeline = create_trained_policy(model_config, args.checkpoint)
    _LOG.info("[%s] Model ready", tag)
    shared = Pi05Policy(pipeline, adapter, steps=args.action_steps)
    server = PolicyWebsocketServer(
        policy_factory=shared.new_session,
        host=args.host,
        port=args.port,
        logging_tag=tag,
    )
    run_connection(server, args)


if __name__ == "__main__":
    main()
