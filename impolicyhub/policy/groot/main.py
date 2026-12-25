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

"""Serve GR00T N1.7 with canonical RoboOrchard observations."""

import argparse
import logging
import os
import signal
from functools import partial
from pathlib import Path
from types import FrameType

from impolicyhub.policy.groot.adapter import GrootAdapter, GrootConfig
from impolicyhub.policy.groot.policy import GrootPolicy
from impolicyhub.policy.groot.runtime import (
    GrootWorker,
    local_checkpoint,
)
from impolicyhub.server import PolicyWebsocketServer
from impolicyhub.server.cli import (
    add_connection_arguments,
    run_connection,
    validate_connection_arguments,
)

_LOG = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    """Load the selected checkpoint, then run in direct or reverse mode."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Set ROBO_ORCHARD_GROOT_BACKBONE to use a local "
            "Cosmos-Reason2-2B snapshot."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Local checkpoint; overrides ROBO_ORCHARD_GROOT_CHECKPOINT",
    )
    parser.add_argument("--embodiment-tag", required=True)
    parser.add_argument("--model-yaml", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--logging_tag", help="Policy log and reply label")
    add_connection_arguments(parser)
    args = parser.parse_args(argv)
    validate_connection_arguments(parser, args)
    checkpoint = args.checkpoint
    if checkpoint is None:
        configured = os.environ.get("ROBO_ORCHARD_GROOT_CHECKPOINT")
        if not configured:
            parser.error("set --checkpoint or ROBO_ORCHARD_GROOT_CHECKPOINT")
        checkpoint = Path(configured)
    checkpoint = checkpoint.expanduser()
    if not checkpoint.is_dir():
        parser.error(f"GR00T checkpoint directory not found: {checkpoint}")
    configured_backbone = os.environ.get("ROBO_ORCHARD_GROOT_BACKBONE")
    backbone = (
        Path(configured_backbone).expanduser() if configured_backbone else None
    )
    if backbone is not None and not (backbone / "config.json").is_file():
        parser.error(
            "ROBO_ORCHARD_GROOT_BACKBONE must point to a local "
            f"Cosmos-Reason2-2B snapshot containing config.json: {backbone}"
        )
    if not args.model_yaml.is_file():
        parser.error("--model-yaml must be a GR00T mapping file")

    import yaml

    try:
        data = yaml.safe_load(args.model_yaml.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("expected a model YAML mapping")
        config = GrootConfig.from_mapping(data)
        adapter = GrootAdapter(config)
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        parser.error(f"{args.model_yaml}: {exc}")

    default_python = (
        Path(__file__).parent / ".venv" / "upstream" / ".venv/bin/python"
    )
    python = Path(os.environ.get("ROBO_ORCHARD_GROOT_PYTHON", default_python))
    if not python.is_file() or not os.access(python, os.X_OK):
        parser.error(
            f"GR00T worker environment missing at {python}; "
            "run bash install.sh"
        )
    # Keep the venv path (resolve() would follow its symlink to system Python).
    python = python.absolute()
    tag = (
        args.logging_tag
        if args.logging_tag is not None
        else (config.logging_tag or "groot")
    )
    logging.basicConfig(level=logging.INFO)
    _LOG.info("[%s] Loading checkpoint %s", tag, checkpoint)
    if backbone is not None:
        _LOG.info("[%s] Using local Cosmos backbone %s", tag, backbone)
    environment = {"HF_HUB_OFFLINE": "1"} if backbone is not None else None
    try:
        with (
            local_checkpoint(checkpoint, backbone) as model_dir,
            GrootWorker.launch(
                python,
                model_dir,
                args.embodiment_tag,
                args.device,
                tag,
                environment=environment,
            ) as worker,
        ):
            adapter.validate_checkpoint(worker.modalities)
            _LOG.info("[%s] GR00T worker ready on %s", tag, args.device)
            server = PolicyWebsocketServer(
                policy_factory=partial(GrootPolicy, adapter, worker),
                host=args.host,
                port=args.port,
                logging_tag=tag,
            )
            run_connection(server, args)
    except KeyboardInterrupt:
        _LOG.info("[%s] Stopped GR00T server", tag)


def _interrupt(_signum: int, _frame: FrameType | None) -> None:
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _interrupt)
    main()
