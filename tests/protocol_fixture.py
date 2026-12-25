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

"""Independent binary WebSocket peer and canonical NumPy observations."""

import json
import struct
import threading
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager
from io import BytesIO

import numpy as np
import pytest
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect
from websockets.sync.server import ServerConnection, serve

from impolicyhub.server import PolicyWebsocketServer
from impolicyhub.server.multiplex import PROTOCOL


def frame(header):
    """Encode a JSON header as a single length-prefixed frame."""
    data = json.dumps(header).encode()
    return struct.pack("!Q", len(data)) + data


def header(payload):
    """Read the JSON header without decoding the remaining frames."""
    size = struct.unpack_from("!Q", payload)[0]
    return json.loads(payload[8 : 8 + size])


@contextmanager
def supervisor_endpoint(handler):
    """Run a local WebSocket endpoint and capture the handler result."""
    result = Future()

    def handle(ws):
        try:
            result.set_result(handler(ws))
        except BaseException as exc:
            result.set_exception(exc)

    with serve(handle, "127.0.0.1", 0, close_timeout=1) as endpoint:
        thread = threading.Thread(target=endpoint.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"ws://127.0.0.1:{endpoint.socket.getsockname()[1]}", result
        finally:
            endpoint.shutdown()
            thread.join(timeout=2)


def negotiate(ws):
    """Negotiate multiplexed policy traffic with a reverse connection."""
    ws.send(json.dumps({"type": "policy_protocol", "protocol": PROTOCOL}))
    assert json.loads(ws.recv(timeout=2)) == {
        "type": "policy_protocol_ready",
        "protocol": PROTOCOL,
    }


def wire_message(payload):
    """Use camera byte references and state tensor references on the wire."""
    blocks = []

    def encode(value, camera=False):
        if isinstance(value, dict):
            return {
                k: encode(v, camera or k == "cameras")
                for k, v in value.items()
            }
        if not isinstance(value, np.ndarray):
            return value
        index = len(blocks)
        blocks.append(value.tobytes())
        spec = {"shape": value.shape, "dtype": value.dtype.name}
        if camera:
            return {**spec, "data": {"__bytes_idx__": index}}
        return {"__tensor__": spec, "__tensor_idx__": index}

    header = json.dumps(encode(payload)).encode()
    return b"".join(struct.pack("!Q", len(b)) + b for b in [header, *blocks])


def receive_header(client):
    """Decode a binary reply including named action tensors."""
    message = client.recv(timeout=10)
    assert isinstance(message, bytes)
    stream = BytesIO(message)
    blocks = []
    while prefix := stream.read(8):
        (size,) = struct.unpack("!Q", prefix)
        block = stream.read(size)
        assert len(block) == size
        blocks.append(block)
    header = blocks.pop(0)

    def restore(obj):
        if "__tensor__" not in obj:
            return obj
        spec = obj["__tensor__"]
        index = obj["__tensor_idx__"]
        assert 0 <= index < len(blocks)
        return np.frombuffer(blocks[index], spec["dtype"]).reshape(
            spec["shape"]
        )

    return json.loads(header, object_hook=restore)


class PolicyClient:
    """Send one request per operation, reconnecting after close."""

    def __init__(self, port, host="127.0.0.1"):
        self.uri = f"ws://{host}:{port}"
        self.connections = ExitStack()
        self.socket = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.socket is not None:
            self.connections.close()
            self.socket = None

    def request(self, **payload):
        if self.socket is None:
            self.socket = self.connections.enter_context(
                connect(self.uri, max_size=None, compression=None)
            )
        try:
            self.socket.send(wire_message(payload))
        except ConnectionClosed:
            # A rejected session can send its error and close before our
            # first send. Only a queued error can explain a failed send.
            reply = receive_header(self.socket)
            if "error" not in reply:
                raise
        else:
            reply = receive_header(self.socket)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply

    def reset_remote_policy(self):
        assert self.request(type="reset")["ok"] is True

    def request_action(self, obs, instruction=None):
        reply = self.request(
            type="act",
            obs_data={"format": "canonical", **obs},
            instruction=instruction,
        )
        return reply["actions"]["__joint_command__"]

    def request_action_sequence(self, obs, instruction=None):
        reply = self.request(
            type="act_sequence",
            obs_data={"format": "canonical", **obs},
            instruction=instruction,
        )
        return [item["__joint_command__"] for item in reply["actions"]]


@pytest.fixture
def running_server():
    @contextmanager
    def start(
        policy=None, received=None, *, policy_factory=None, connected=None
    ):
        class ObservedConnection(ServerConnection):
            def recv(self, *args, **kwargs):
                message = super().recv(*args, **kwargs)
                if received is not None:
                    received.put(message)
                return message

        service = (
            PolicyWebsocketServer(policy_factory=policy_factory)
            if policy_factory is not None
            else PolicyWebsocketServer(policy)
        )

        def handle(websocket):
            if connected is not None:
                connected.put(websocket.id)
            service.handle_client(websocket)

        with serve(
            handle,
            "127.0.0.1",
            0,
            max_size=200 * 1024 * 1024,
            compression=None,
            create_connection=ObservedConnection,
        ) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                yield server.socket.getsockname()[1]
            finally:
                server.shutdown()
                thread.join(timeout=5)

    return start


def build_observation(embodiment="franka_panda", batch=2):
    """Build representative layouts without importing robot implementations."""
    dual = embodiment == "dualarm_piperx"
    droid = embodiment == "panda_droid"
    if not (dual or droid or embodiment == "franka_panda"):
        raise ValueError(embodiment)
    views = (
        ("left_wrist", "right_wrist", "base")
        if dual
        else ("wrist_camera", "ext1_camera", "ext2_camera")
    )
    cameras = {}
    for i, view in enumerate(views):
        cameras[view] = {
            "rgb": np.arange(batch * 36, dtype=np.uint8)
            .reshape(batch, 3, 4, 3)
            .swapaxes(1, 2),
            "depth": np.full((batch, 4, 3, 1), i + 0.25, np.float32),
            "intrinsic_matrices": np.tile(np.eye(3), (batch, 1, 1)),
            "pose": {
                "xyz": np.arange(batch * 3, dtype=np.float32).reshape(
                    batch, 3
                ),
                "quat": np.tile(
                    np.array([1, 0, 0, 0], np.float32), (batch, 1)
                ),
            },
        }

    specs = {}
    arms = {}
    for i, side in enumerate(("left", "right") if dual else ("single",)):
        slot = f"{side}_arm"
        prefix = side if dual else "panda"
        joints = [f"{prefix}_joint{j}" for j in range(1, 7 if dual else 8)]
        if dual:
            fingers = [f"{side}_joint7", f"{side}_joint8"]
        elif droid:
            fingers = ["finger_joint"]
        else:
            fingers = ["panda_finger_joint1", "panda_finger_joint2"]
        specs[slot] = {
            "slot": slot,
            "arm_joint_names": joints,
            "gripper_joint_names": fingers,
            "gripper_policy_representation": "first_joint",
            "gripper_decode_coupling": "mirrored" if dual else "symmetric",
            "gripper_policy_scale": 4 / np.pi if droid else 2.0,
        }
        width = len(joints) + len(fingers)
        q = (
            np.arange(batch * width, dtype=np.float32).reshape(batch, width)
            / 10
            + i
        )
        arms[slot] = {
            "joint_position": q,
            "gripper_position": q[:, len(joints) :],
            "ee_pose": np.arange(batch * 7, dtype=np.float64).reshape(
                batch, 1, 7
            ),
            "base_pose": np.zeros((batch, 7), np.float32),
        }
    return {
        "instruction": "拿起苹果",
        "cameras": cameras,
        "manipulators": arms,
        "action_layout": {
            "embodiment_type": embodiment,
            "schema_version": "1",
            "manipulator_order": list(specs),
            "manipulators": specs,
        },
    }
