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

"""Listen for evaluators or reverse-connect to the existing supervisor."""

import argparse
import logging
from dataclasses import replace
from functools import partial
from importlib.resources import files
from pathlib import Path

import yaml

from impolicyhub.policy.dream1.kinematics import PiperKinematics
from impolicyhub.policy.dream1.policy import (
    Dream1Policy,
    Dream1PolicyCfg,
)
from impolicyhub.server import PolicyWebsocketServer
from impolicyhub.server.cli import (
    add_connection_arguments,
    run_connection,
    validate_connection_arguments,
)


def load_policy_config(
    path: Path | None = None, *, checkpoint=None
) -> Dream1PolicyCfg:
    """Apply model YAML overrides to the packaged Dream1 defaults."""
    defaults = files("impolicyhub.policy.dream1").joinpath("config.yaml")
    sources = [defaults]
    if path is not None:
        sources.append(path)
    config = {}
    for source in sources:
        values = yaml.safe_load(source.read_text(encoding="utf-8"))
        if (
            not isinstance(values, dict)
            or values.pop("policy", "dream1") != "dream1"
        ):
            raise ValueError(f"Expected a Dream1 config mapping in {source}")
        urdf = values.get("urdf")
        if urdf is not None:
            if not isinstance(urdf, str) or not urdf.strip():
                raise ValueError("Expected a nonempty Dream1 urdf path")
            base = Path(str(source)).parent
            values["urdf"] = str((base / Path(urdf).expanduser()).resolve())
        config.update(values)
    if checkpoint is not None:
        config["checkpoint"] = checkpoint
    return Dream1PolicyCfg(**config)


def main(argv: list[str] | None = None) -> None:
    """Run independent SDK sessions over the common binary protocol."""
    parser = argparse.ArgumentParser(
        description="Serve Dream1 for single-env PiperX"
    )
    parser.add_argument(
        "--model-yaml",
        type=Path,
        help="Override Dream1 defaults; urdf is relative to its YAML file",
    )
    parser.add_argument("--checkpoint")
    parser.add_argument("--tool-frame", choices=("urdf", "policyhub"))
    parser.add_argument(
        "--motion-diagnostics",
        action="store_true",
        help="Log numeric raw EEF, solved TCP and dispatched motion only",
    )
    parser.add_argument(
        "--check-kinematics",
        action="store_true",
        help="Local URDF check only; no cloud requests",
    )
    add_connection_arguments(parser)
    args = parser.parse_args(argv)
    validate_connection_arguments(parser, args)
    logging.basicConfig(level=logging.INFO)
    try:
        cfg = load_policy_config(args.model_yaml, checkpoint=args.checkpoint)
        if args.tool_frame is not None:
            cfg = replace(cfg, tool_frame=args.tool_frame)
        if args.motion_diagnostics:
            cfg = replace(cfg, motion_diagnostics=True)
        model = PiperKinematics(cfg.urdf, tool_frame=cfg.tool_frame)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if args.check_kinematics:
        print(model.arm_description())
        return
    server = PolicyWebsocketServer(
        policy_factory=partial(Dream1Policy, cfg),
        host=args.host,
        port=args.port,
    )
    try:
        run_connection(server, args)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
