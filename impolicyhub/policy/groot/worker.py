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

"""Private subprocess entry point; also importable without GR00T or Torch."""

import argparse
import io
import json
import logging
import random
import secrets
import socket
import struct
from dataclasses import dataclass
from typing import Any

import numpy as np

_HEADER = struct.Struct("!Q")
_MAX_FRAME = 200 * 1024 * 1024
_LOG = logging.getLogger(__name__)


def send_message(sock: socket.socket, msg: dict[str, Any]) -> None:
    """Write keyed JSON/NumPy data to the inherited private socket."""
    arrays: dict[str, np.ndarray] = {}

    def encode(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            if value.dtype.kind not in "buif":
                raise ValueError(f"Unsupported worker dtype: {value.dtype}")
            name = f"array{len(arrays)}"
            arrays[name] = value
            return {"__array__": name}
        if isinstance(value, dict):
            return {key: encode(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [encode(item) for item in value]
        return value

    metadata = json.dumps(encode(msg)).encode("utf-8")
    stream = io.BytesIO()
    np.savez(
        stream, metadata=np.frombuffer(metadata, dtype=np.uint8), **arrays
    )
    frame = stream.getbuffer()
    if len(frame) > _MAX_FRAME:
        raise ValueError("GR00T worker message exceeds the frame limit")
    sock.sendall(_HEADER.pack(len(frame)))
    sock.sendall(frame)


def _read(sock: socket.socket, size: int) -> bytearray:
    buffer = bytearray(size)
    view = memoryview(buffer)
    while view:
        count = sock.recv_into(view)
        if count == 0:
            raise EOFError("GR00T worker connection closed")
        view = view[count:]
    return buffer


def receive_message(sock: socket.socket) -> dict[str, Any]:
    """Read one bounded frame without deserializing Python objects."""
    size = _HEADER.unpack(_read(sock, _HEADER.size))[0]
    if not 0 < size <= _MAX_FRAME:
        raise ValueError(f"Invalid GR00T worker frame size: {size}")
    stream = io.BytesIO(_read(sock, size))
    with np.load(stream, allow_pickle=False) as archive:

        def decode(value: Any) -> Any:
            if isinstance(value, dict):
                if value.keys() == {"__array__"}:
                    return archive[value["__array__"]]
                return {key: decode(item) for key, item in value.items()}
            if isinstance(value, list):
                return [decode(item) for item in value]
            return value

        return decode(json.loads(archive["metadata"].tobytes()))


@dataclass
class _RandomState:
    python: Any
    numpy: Any
    torch_cpu: Any
    torch_cuda: Any


class SessionSampler:
    """Use one model while keeping RNG progression per connection."""

    def __init__(self, device: str) -> None:
        import torch

        self._device = torch.device(device)
        if self._device.type not in {"cpu", "cuda"}:
            raise ValueError("GR00T device must be cpu or cuda")
        self._cuda_devices: list[int] = []
        if self._device.type == "cuda":
            index = self._device.index
            self._cuda_devices = [
                torch.cuda.current_device() if index is None else index
            ]
        self._sessions: dict[str, _RandomState] = {}

    def open(self, session: str) -> None:
        """Create private CPU and (if used) CUDA RNG states."""
        import torch

        seed = secrets.randbits(63)
        cpu = torch.Generator(device="cpu").manual_seed(seed).get_state()
        cuda = None
        if self._cuda_devices:
            cuda = (
                torch.Generator(device=self._device)
                .manual_seed(seed)
                .get_state()
            )
        self._sessions[session] = _RandomState(
            random.Random(seed).getstate(),
            np.random.RandomState(seed % 2**32).get_state(),
            cpu,
            cuda,
        )

    def infer(self, session: str, model: Any, observation: dict) -> dict:
        """Run NVIDIA inference and retain only this session's RNG state."""
        import torch

        state = self._sessions[session]
        python_rng, numpy_rng = random.getstate(), np.random.get_state()
        try:
            with torch.random.fork_rng(devices=self._cuda_devices):
                random.setstate(state.python)
                np.random.set_state(state.numpy)
                torch.set_rng_state(state.torch_cpu)
                if state.torch_cuda is not None:
                    torch.cuda.set_rng_state(state.torch_cuda, self._device)
                actions, _ = model.get_action(observation)
                state.python = random.getstate()
                state.numpy = np.random.get_state()
                state.torch_cpu = torch.get_rng_state()
                if state.torch_cuda is not None:
                    state.torch_cuda = torch.cuda.get_rng_state(self._device)
            return actions
        finally:
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)

    def close(self, session: str) -> None:
        """Release one session without changing another session's state."""
        self._sessions.pop(session, None)


def _serve(sock: socket.socket, args: argparse.Namespace) -> None:
    try:
        # These imports are provided only by the Python 3.10 model runtime.
        from gr00t.data.embodiment_tags import EmbodimentTag  # type: ignore
        from gr00t.policy.gr00t_policy import Gr00tPolicy  # type: ignore

        model = Gr00tPolicy(
            embodiment_tag=EmbodimentTag.resolve(args.embodiment_tag),
            model_path=args.checkpoint,
            device=args.device,
        )
        sampler = SessionSampler(args.device)
        modalities = {
            name: {
                "keys": list(spec.modality_keys),
                "indices": list(spec.delta_indices),
            }
            for name, spec in model.get_modality_config().items()
        }
    except Exception as exc:
        _LOG.exception("[%s] Loading checkpoint failed", args.logging_tag)
        send_message(sock, {"error": f"{type(exc).__name__}: {exc}"})
        return

    send_message(sock, {"modalities": modalities})
    while True:
        try:
            request = receive_message(sock)
        except (EOFError, ConnectionError):
            return
        op = request["op"]
        session = request["session"]
        try:
            reply: dict[str, Any] = {}
            if op == "open":
                sampler.open(session)
            elif op == "close":
                sampler.close(session)
            elif op == "infer":
                reply["actions"] = sampler.infer(
                    session, model, request["observation"]
                )
            else:
                raise ValueError(f"Unknown GR00T worker operation: {op!r}")
            send_message(sock, reply)
        except (EOFError, ConnectionError):
            return
        except Exception as exc:
            _LOG.exception("[%s] GR00T %s failed", args.logging_tag, op)
            send_message(sock, {"error": f"{type(exc).__name__}: {exc}"})


def main() -> None:
    """Load NVIDIA GR00T and serve the one inherited socket until EOF."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fd", type=int, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--embodiment-tag", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--logging-tag", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    with socket.socket(fileno=args.fd) as sock:
        _serve(sock, args)


if __name__ == "__main__":
    main()
