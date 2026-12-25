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

"""Run and supervise a single private GR00T worker process."""

import json
import os
import socket
import subprocess
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import TracebackType
from typing import Any
from zipfile import BadZipFile

import numpy as np

from impolicyhub.policy.groot.worker import (
    receive_message,
    send_message,
)

_COSMOS_REPO = "nvidia/Cosmos-Reason2-2B"


def _link_files(source: Path, destination: Path, *, skip: set[str]) -> None:
    destination.mkdir()
    for path in source.iterdir():
        if path.name not in skip:
            (destination / path.name).symlink_to(
                path.absolute(), target_is_directory=path.is_dir()
            )


def _point_at_backbone(config: dict[str, Any], alias: Path) -> None:
    model_name = config.get("model_name", _COSMOS_REPO)
    if model_name != _COSMOS_REPO:
        raise ValueError(
            f"The local Cosmos override requires {_COSMOS_REPO!r}, "
            f"but the checkpoint specifies {model_name!r}"
        )
    config["model_name"] = str(alias)


@contextmanager
def local_checkpoint(
    checkpoint: Path, backbone: Path | None
) -> Iterator[Path]:
    """Provide an offline view of the checkpoint without copying weights."""
    if backbone is None:
        yield checkpoint
        return

    model_file = "config.json"
    processor_file = "processor_config.json"
    processor_dir = (
        checkpoint
        if (checkpoint / processor_file).is_file()
        else checkpoint / "processor"
    )
    model = json.loads((checkpoint / model_file).read_text(encoding="utf-8"))
    processor = json.loads(
        (processor_dir / processor_file).read_text(encoding="utf-8")
    )
    with TemporaryDirectory(prefix="robo-orchard-groot-") as directory:
        root = Path(directory)
        # N1.7 selects the Cosmos model class by the repository-name substring.
        # A local path also stops Transformers querying tokenizer Hub metadata.
        alias = root / _COSMOS_REPO
        alias.parent.mkdir()
        alias.symlink_to(backbone.resolve(), target_is_directory=True)
        _point_at_backbone(model, alias)
        _point_at_backbone(processor["processor_kwargs"], alias)
        view = root / "checkpoint"
        separate_processor = processor_dir != checkpoint
        _link_files(
            checkpoint,
            view,
            skip={
                model_file,
                "processor" if separate_processor else processor_file,
            },
        )
        processor_view = view
        if separate_processor:
            processor_view = view / "processor"
            _link_files(processor_dir, processor_view, skip={processor_file})
        (view / model_file).write_text(json.dumps(model), encoding="utf-8")
        (processor_view / processor_file).write_text(
            json.dumps(processor), encoding="utf-8"
        )
        yield view


class GrootWorker:
    """Synchronous IPC, serialized by the shared policy server."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        environment: Mapping[str, str] | None = None,
        startup_timeout: float = 900,
        request_timeout: float = 120,
    ) -> None:
        self._socket, child = socket.socketpair()
        try:
            env = dict(os.environ)
            if environment is not None:
                env.update(environment)
            env.pop("PYTHONPATH", None)
            with child:
                fd = child.fileno()
                self._process = subprocess.Popen(
                    [*command, "--fd", str(fd)],
                    pass_fds=(fd,),
                    start_new_session=True,
                    env=env,
                )
        except BaseException:
            self._socket.close()
            raise
        self._closed = False
        try:
            self._socket.settimeout(startup_timeout)
            self.modalities = self._receive("startup")["modalities"]
            self._socket.settimeout(request_timeout)
        except BaseException:
            self.close()
            raise

    @classmethod
    def launch(
        cls,
        python: Path,
        checkpoint: Path,
        tag: str,
        device: str,
        log_tag: str,
        *,
        environment: Mapping[str, str] | None = None,
    ) -> "GrootWorker":
        """Start the installed model interpreter on a local checkpoint."""
        return cls(
            [
                str(python),
                "-u",
                str(Path(__file__).with_name("worker.py")),
                "--checkpoint",
                str(checkpoint),
                "--embodiment-tag",
                tag,
                "--device",
                device,
                "--logging-tag",
                log_tag,
            ],
            environment=environment,
        )

    def _receive(self, operation: str) -> dict[str, Any]:
        try:
            result = receive_message(self._socket)
        except TimeoutError as exc:
            self.close()
            raise RuntimeError(f"GR00T worker {operation} timed out") from exc
        except (EOFError, OSError, ValueError, BadZipFile, KeyError) as exc:
            self.close()
            raise RuntimeError(
                f"GR00T worker disconnected during {operation}"
            ) from exc
        if "error" in result:
            raise RuntimeError(f"GR00T worker {operation}: {result['error']}")
        return result

    def _call(self, op: str, session: str, **payload: Any) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError(
                "GR00T worker is unavailable; restart the server"
            )
        try:
            send_message(
                self._socket, {"op": op, "session": session, **payload}
            )
        except TimeoutError as exc:
            self.close()
            raise RuntimeError(f"GR00T worker {op} timed out") from exc
        except OSError as exc:
            self.close()
            raise RuntimeError(
                f"GR00T worker disconnected during {op}"
            ) from exc
        return self._receive(op)

    def open_session(self, session: str) -> None:
        """Allocate worker state before serving a new session."""
        self._call("open", session)

    def infer(
        self, session: str, observation: dict[str, Any]
    ) -> dict[str, np.ndarray]:
        """Run one inference for the supplied session."""
        return self._call("infer", session, observation=observation)["actions"]

    def close_session(self, session: str) -> None:
        """Release session state if the worker is still alive."""
        if not self._closed:
            self._call("close", session)

    def close(self) -> None:
        """Close the socket and reap the child even if it is unresponsive."""
        if self._closed:
            return
        self._closed = True
        self._socket.close()
        try:
            self._process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self._process.terminate()
            try:
                self._process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()

    def __enter__(self) -> "GrootWorker":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
