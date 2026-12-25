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

"""Actual binary WebSocket traffic with offline cloud clients in both modes."""

import copy
import json
import struct
import threading
from contextlib import contextmanager
from functools import partial

import numpy as np
import pytest
from protocol_fixture import (
    PolicyClient,
    build_observation,
    running_server as running_server,
)
from test_dream1_adapter import (
    model as model,
    observation,
)
from test_dream1_policy import OfflineClient
from websockets.sync.client import connect
from websockets.sync.server import serve

from impolicyhub.policy.dream1.policy import (
    Dream1Policy,
    Dream1PolicyCfg,
)
from impolicyhub.server import PolicyWebsocketServer
from impolicyhub.server.multiplex import PROTOCOL, unwrap, wrap


def frame(request):
    blocks = []

    def encode(value):
        if isinstance(value, np.ndarray):
            index = len(blocks)
            blocks.append(value.tobytes())
            return {
                "__tensor__": {
                    "dtype": value.dtype.name,
                    "shape": list(value.shape),
                },
                "__tensor_idx__": index,
            }
        if isinstance(value, dict):
            return {k: encode(v) for k, v in value.items()}
        return value

    header = json.dumps(encode(request)).encode()
    return b"".join(struct.pack("!Q", len(b)) + b for b in [header, *blocks])


def read_header(message):
    length = struct.unpack_from("!Q", message)[0]
    return json.loads(message[8 : 8 + length])


@contextmanager
def endpoint(handler):
    with serve(handler, "127.0.0.1", 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"ws://127.0.0.1:{server.socket.getsockname()[1]}"
        finally:
            server.shutdown()
            thread.join(timeout=3)


def request_sequence(obs):
    payload = copy.deepcopy(obs)
    payload["format"] = "canonical"
    return frame({"type": "act_sequence", "obs_data": payload})


@pytest.mark.parametrize("reverse", [False, True])
def test_dream1_websocket_connection_modes_return_named_float32_horizon(
    model, reverse
):
    cfg = Dream1PolicyCfg(urdf=str(model.urdf))
    clients = []

    def client_factory(_):
        client = OfflineClient()
        clients.append(client)
        return client

    service = PolicyWebsocketServer(
        policy_factory=partial(
            Dream1Policy, cfg, client_factory=client_factory
        )
    )
    replies = []

    def exchange(ws):
        def send_receive(payload, request_id):
            ws.send(
                wrap(payload, "offline", request_id) if reverse else payload
            )
            reply = ws.recv(timeout=10)
            return unwrap(reply)[2] if reverse else reply

        send_receive(frame({"type": "reset"}), "0")
        replies.append(
            send_receive(
                request_sequence(observation(stamp=2.5, dt=0.04)), "1"
            )
        )
        reset = send_receive(frame({"type": "reset"}), "2")
        if not read_header(reset)["ok"]:
            raise RuntimeError("Network reset failed")
        replies.append(send_receive(request_sequence(observation()), "3"))

    if reverse:

        def supervisor(ws):
            ws.send(json.dumps({"type": "authenticate"}))
            ws.recv(timeout=5)
            ws.send(json.dumps({"type": "authenticated"}))
            ws.send(
                json.dumps({"type": "policy_protocol", "protocol": PROTOCOL})
            )
            ws.recv(timeout=5)
            exchange(ws)

        with endpoint(supervisor) as uri:
            service.run_reverse(
                uri, team_id="offline", evaluation_id="offline"
            )
    else:
        with endpoint(service.handle_client) as uri:
            with connect(uri) as ws:
                exchange(ws)
    actions = read_header(replies[0])["actions"]
    command = actions[0]["__joint_command__"]
    assert (len(actions), len(command["joint_names"])) == (5, 16)
    assert command["values"]["__tensor__"] == {
        "dtype": "float32",
        "shape": [1, 16],
    }


def test_dream1_websocket_clients_are_independent_after_reset(model):
    cfg = Dream1PolicyCfg(urdf=str(model.urdf))
    service = PolicyWebsocketServer(
        policy_factory=partial(
            Dream1Policy, cfg, client_factory=lambda _: OfflineClient()
        )
    )
    with endpoint(service.handle_client) as uri:
        with connect(uri) as a, connect(uri) as b:
            a.send(request_sequence(observation()))
            a.recv(timeout=10)
            b.send(request_sequence(observation(stamp=10)))
            b.recv(timeout=10)
            a.send(frame({"type": "reset"}))
            a.recv(timeout=5)
            b.send(request_sequence(observation(stamp=11)))
            reply = read_header(b.recv(timeout=10))
    assert len(reply["actions"]) == 10


@pytest.mark.parametrize("tracking_lag", [False, True])
def test_dream1_websocket_full_chunk_keeps_pending_trajectory_across_requests(
    model, tracking_lag
):
    from test_dream1_full_chunk import PlanClient, after_actions

    service = PolicyWebsocketServer(
        policy_factory=partial(
            Dream1Policy,
            Dream1PolicyCfg(urdf=str(model.urdf), replan_mode="full_chunk"),
            client_factory=lambda _: PlanClient(),
        )
    )
    obs = observation(dt=1 / 30)
    targets = []
    with endpoint(service.handle_client) as uri:
        with connect(uri) as ws:
            for index in range(10 if tracking_lag else 9):
                if tracking_lag and index == 1:
                    obs["manipulators"]["right"]["joint_position"][0, 2] += (
                        0.105701804
                    )
                ws.send(request_sequence(obs))
                message = ws.recv(timeout=10)
                header = read_header(message)
                if "error" in header:
                    raise RuntimeError("Offline full-chunk request failed")
                offset = 8 + struct.unpack_from("!Q", message)[0]
                buffers = []
                while offset < len(message):
                    length = struct.unpack_from("!Q", message, offset)[0]
                    offset += 8
                    buffers.append(message[offset : offset + length])
                    offset += length
                actions = []
                for action in header["actions"]:
                    command = action["__joint_command__"]
                    tensor = command["values"]
                    values = np.frombuffer(
                        buffers[tensor["__tensor_idx__"]],
                        dtype=tensor["__tensor__"]["dtype"],
                    ).reshape(tensor["__tensor__"]["shape"])
                    actions.append(
                        {
                            "joint_names": command["joint_names"],
                            "values": values,
                        }
                    )
                targets.extend(a["values"][0, 0] for a in actions)
                obs = after_actions(obs, actions)
    if tracking_lag:
        targets = targets[:6] + targets[7:]
    np.testing.assert_allclose(
        targets[:48], 0.1 + 0.001 * np.arange(1, 49), atol=1e-7
    )
    np.testing.assert_allclose(
        targets[48:], 0.148 - 0.001 * np.arange(1, 7), atol=1e-7
    )


def test_dream1_piperx_arm_slots_preserves_named_targets(
    running_server,
    model,
):
    canonical = build_observation("dualarm_piperx", batch=1)
    physical = observation()
    for side in ("left", "right"):
        positions = physical["manipulators"][side]["joint_position"]
        canonical["manipulators"][f"{side}_arm"].update(
            joint_position=positions, gripper_position=positions[:, 6:]
        )
    canonical.update(timestamp_s=2.5, control_dt_s=0.04)
    cloud = OfflineClient()

    def factory():
        return Dream1Policy(
            Dream1PolicyCfg(urdf=str(model.urdf)),
            client_factory=lambda _: cloud,
        )

    with running_server(policy_factory=factory) as port:
        with PolicyClient(host="127.0.0.1", port=port) as client:
            actions = client.request_action_sequence(canonical)
    assert (len(actions), cloud.snapshots[0][0]) == (5, 2.5)
    expected = np.concatenate(
        [
            physical["manipulators"][side]["joint_position"]
            for side in ("left", "right")
        ],
        axis=1,
    )
    names = [
        f"{side}_joint{i}" for side in ("left", "right") for i in range(1, 9)
    ]
    columns = [actions[0]["joint_names"].index(n) for n in names]
    np.testing.assert_allclose(
        actions[0]["values"][:, columns], expected, atol=1e-6
    )
