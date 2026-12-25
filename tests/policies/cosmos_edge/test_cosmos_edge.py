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

"""Behavioral tests for the Cosmos Edge adapter and canonical transport."""

import json
import math
import struct
import subprocess
import sys
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
from protocol_fixture import (
    PolicyClient,
    build_observation,
    frame,
    header,
    negotiate,
    running_server as running_server,
    supervisor_endpoint,
)
from websockets.sync.client import connect

from impolicyhub.policy.cosmos_edge import main
from impolicyhub.policy.cosmos_edge.policy import CosmosEdgePolicy
from impolicyhub.server import PolicyWebsocketServer
from impolicyhub.server.multiplex import unwrap, wrap

ARM_NAMES = [f"panda_joint{i}" for i in range(1, 8)]
JOINT_NAMES = [*ARM_NAMES, "finger_joint"]


@pytest.fixture
def panda_observation():
    return {
        "instruction": "Place the red cube on the blue cube.",
        "cameras": {
            slot: {"rgb": np.full((1, 4, 6, 4), index, dtype=np.uint8)}
            for index, slot in enumerate(
                ("wrist_camera", "ext1_camera", "ext2_camera"), start=1
            )
        },
        "manipulators": {
            "single_arm": {
                "joint_position": np.array(
                    [[0.1, -0.5, 0.2, -2.0, 0.3, 1.8, 0.6, math.pi / 8]],
                    dtype=np.float32,
                )
            }
        },
        "action_layout": {
            "embodiment_type": "panda_droid",
            "schema_version": "1",
            "manipulator_order": ["single_arm"],
            "manipulators": {
                "single_arm": {
                    "slot": "single_arm",
                    "arm_joint_names": ARM_NAMES.copy(),
                    "gripper_joint_names": ["finger_joint"],
                    "gripper_policy_representation": "first_joint",
                    "gripper_decode_coupling": "symmetric",
                    "gripper_policy_scale": 4 / math.pi,
                }
            },
        },
    }


class EchoBackend:
    """Stand in for the NVIDIA backend and expose its inputs through output."""

    def infer(self, request):
        result = np.zeros((32, 8), dtype=np.float32)
        result[:, :7] = request["observation/joint_position"]
        result[:, 0] = len(request["prompt"])
        camera_keys = (
            "observation/wrist_image_left",
            "observation/exterior_image_1_left",
            "observation/exterior_image_2_left",
        )
        for index, key in enumerate(camera_keys, start=1):
            image = request[key]
            if image.shape != (4, 6, 3) or image.dtype != np.uint8:
                raise ValueError(f"Unexpected image format for {key}")
            result[:, index] = image[0, 0, 0]
        result[:, -1] = request["observation/gripper_position"][0]
        result[1:, -1] += 0.1
        return {"action": result}


def test_cosmos_edge_panda_droid_replans_on_new_request(running_server):
    canonical = build_observation("panda_droid", batch=1)
    arm = canonical["manipulators"]["single_arm"]
    arm["joint_position"] = np.zeros((1, 8), np.float32)

    class NvidiaBackend:
        def infer(self, request):
            position = request["observation/joint_position"]
            return {
                "action": np.tile([*position, 0.6], (32, 1)).astype(np.float32)
            }

    backend = NvidiaBackend()
    with running_server(
        policy_factory=lambda: CosmosEdgePolicy(backend)
    ) as port:
        with PolicyClient(port) as client:
            client.reset_remote_policy()
            chunk = client.request_action_sequence(canonical)
            arm["joint_position"].fill(1)
            fresh = client.request_action_sequence(canonical)
    assert (len(chunk), len(fresh)) == (32, 32)
    actions = [*chunk, fresh[0]]
    assert all(a["joint_names"] == JOINT_NAMES for a in actions)
    expected = np.zeros((33, 8))
    expected[:, -1] = np.pi / 4
    expected[-1, :7] = 1
    np.testing.assert_allclose(
        np.concatenate([a["values"] for a in actions]), expected
    )


def test_cosmos_edge_sequence_valid_observation_returns_named_targets(
    panda_observation,
):
    sequence = CosmosEdgePolicy(EchoBackend(), 2).act_sequence(
        panda_observation
    )
    expected_rows = [
        [36, 1, 2, 3, 0.3, 1.8, 0.6, 0.0],
        [36, 1, 2, 3, 0.3, 1.8, 0.6, math.pi / 4],
    ]
    assert [
        (step["joint_names"], step["values"].dtype) for step in sequence
    ] == [
        (JOINT_NAMES, np.float32),
        (JOINT_NAMES, np.float32),
    ]
    np.testing.assert_allclose(
        np.stack([step["values"] for step in sequence]),
        np.array(expected_rows, dtype=np.float32)[:, None, :],
    )


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("layout", "single-arm panda_droid"),
        ("joint_order", "Panda DROID joint layout"),
        ("batch", r"shape \[1, 8\]"),
        ("camera", "ext2_camera"),
        ("prompt", "nonempty instruction"),
        ("scale", "finite and positive"),
    ],
)
def test_cosmos_edge_observation_invalid_input_raises_value_error(
    panda_observation, case, message
):
    if case == "layout":
        panda_observation["action_layout"]["embodiment_type"] = "franka_panda"
    elif case == "joint_order":
        spec = panda_observation["action_layout"]["manipulators"]["single_arm"]
        spec["arm_joint_names"].reverse()
    elif case == "batch":
        arm = panda_observation["manipulators"]["single_arm"]
        arm["joint_position"] = np.repeat(arm["joint_position"], 2, axis=0)
    elif case == "camera":
        panda_observation["cameras"].pop("ext2_camera")
    elif case == "prompt":
        panda_observation["instruction"] = " "
    elif case == "scale":
        spec = panda_observation["action_layout"]["manipulators"]["single_arm"]
        spec["gripper_policy_scale"] = 0

    with pytest.raises(ValueError, match=message):
        CosmosEdgePolicy(EchoBackend()).act(panda_observation)


@pytest.mark.parametrize(
    "reply",
    [
        {},
        {"action": np.zeros((0, 8), dtype=np.float32)},
        {"action": np.zeros((32, 7), dtype=np.float32)},
        {"action": np.full((32, 8), np.nan, dtype=np.float32)},
    ],
)
def test_cosmos_edge_prediction_malformed_chunk_raises_value_error(
    panda_observation, reply
):
    class Backend:
        def infer(self, request):
            return reply

    with pytest.raises(ValueError, match="action"):
        CosmosEdgePolicy(Backend()).act_sequence(panda_observation)


def wire_observation(obs, request_type):
    blobs = []

    def encode_array(array):
        index = len(blobs)
        blobs.append(array.tobytes())
        return {
            "__tensor__": {"dtype": array.dtype.name, "shape": array.shape},
            "__tensor_idx__": index,
        }

    def encode_rgb(array):
        index = len(blobs)
        blobs.append(array.tobytes())
        return {
            "dtype": array.dtype.name,
            "shape": array.shape,
            "data": {"__bytes_idx__": index},
        }

    obs_data = {
        "format": "canonical",
        "instruction": obs["instruction"],
        "cameras": {
            slot: {"rgb": encode_rgb(value["rgb"])}
            for slot, value in obs["cameras"].items()
        },
        "manipulators": {
            "single_arm": {
                "joint_position": encode_array(
                    obs["manipulators"]["single_arm"]["joint_position"]
                )
            }
        },
        "action_layout": obs["action_layout"],
    }
    return frame({"type": request_type, "obs_data": obs_data}) + b"".join(
        struct.pack("!Q", len(blob)) + blob for blob in blobs
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_cosmos_edge_connection_reset_and_inference_return_canonical_actions(
    panda_observation, reverse
):
    server = PolicyWebsocketServer(
        policy_factory=partial(CosmosEdgePolicy, EchoBackend()),
        logging_tag="edge-test",
    )

    def exchange(ws):
        if reverse:
            negotiate(ws)
        replies = []
        for index, request in enumerate(
            (
                frame({"type": "reset"}),
                wire_observation(panda_observation, "act"),
                wire_observation(panda_observation, "act_sequence"),
                frame({"type": "reset"}),
            )
        ):
            ws.send(
                wrap(request, "client", str(index)) if reverse else request
            )
            response = ws.recv(timeout=2)
            replies.append(unwrap(response)[2] if reverse else response)
        return replies

    if reverse:
        with supervisor_endpoint(exchange) as (uri, result):
            server.run_reverse(uri)
            replies = result.result(timeout=2)
    else:
        with supervisor_endpoint(server.handle_client) as (uri, result):
            with connect(uri) as ws:
                replies = exchange(ws)
            result.result(timeout=2)

    action = header(replies[1])["actions"]["__joint_command__"]
    sequence = header(replies[2])["actions"]
    assert (
        header(replies[0]),
        action,
        len(sequence),
        header(replies[3]),
    ) == (
        {"ok": True, "logging_tag": "edge-test"},
        {
            "joint_names": JOINT_NAMES,
            "values": {
                "__tensor__": {"dtype": "float32", "shape": [1, 8]},
                "__tensor_idx__": 0,
            },
        },
        32,
        {"ok": True, "logging_tag": "edge-test"},
    )


def test_cosmos_edge_connection_invalid_input_returns_error(panda_observation):
    panda_observation["cameras"].pop("wrist_camera")
    server = PolicyWebsocketServer(
        policy_factory=partial(CosmosEdgePolicy, EchoBackend())
    )
    with supervisor_endpoint(server.handle_client) as (uri, result):
        with connect(uri) as ws:
            ws.send(wire_observation(panda_observation, "act"))
            response = header(ws.recv(timeout=2))
        result.result(timeout=2)
    assert response["error"] == (
        "ValueError: Expected batch-one uint8 RGB(A) for wrist_camera"
    )


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ([], ("0.0.0.0", 8765, "cosmos-edge")),
        (["--host", "127.0.0.2"], ("127.0.0.2", 8765, "cosmos-edge")),
        (["--port", "8877"], ("0.0.0.0", 8877, "cosmos-edge")),
        (["--logging_tag", "label"], ("0.0.0.0", 8765, "label")),
        (
            [
                "--host",
                "127.0.0.2",
                "--port",
                "8877",
                "--logging_tag",
                "label",
            ],
            ("127.0.0.2", 8877, "label"),
        ),
    ],
)
def test_cosmos_edge_cli_optional_flags_select_connection_settings(
    monkeypatch, argv, expected
):
    received = []

    def run(server):
        received.append((server.host, server.port, server.logging_tag))

    stub_nvidia_backend(monkeypatch)
    monkeypatch.setattr(PolicyWebsocketServer, "run", run)
    main.main(argv)

    assert received == [expected]


def stub_nvidia_backend(monkeypatch, service_factory=lambda _: EchoBackend()):
    monkeypatch.setitem(
        sys.modules,
        "cosmos_framework.scripts.action_policy_server_robolab",
        SimpleNamespace(
            RobolabServerArgs=SimpleNamespace,
            RobolabPolicyService=service_factory,
        ),
    )


def test_cosmos_edge_cli_default_checkpoint_uses_edge_inference_settings(
    monkeypatch,
):
    settings = []

    def nvidia_service(args):
        settings.append(
            (
                args.checkpoint_path,
                args.format_prompt_as_json,
                args.guidance_interval,
                args.conditioning_fps,
                args.deterministic_seed,
            )
        )
        return EchoBackend()

    stub_nvidia_backend(monkeypatch, nvidia_service)
    monkeypatch.setattr(PolicyWebsocketServer, "run", lambda _: None)
    main.main([])

    assert settings == [
        ("nvidia/Cosmos3-Edge-Policy-DROID", True, (960, 1001), 15.0, True)
    ]


@pytest.mark.parametrize(
    ("model_type", "domain"),
    [("qwen3_vl_text", "droid_lerobot"), ("cosmos3_edge_text", "libero")],
)
def test_cosmos_edge_cli_wrong_checkpoint_rejects_before_serving(
    tmp_path, capsys, model_type, domain
):
    (tmp_path / "config.json").write_text(
        json.dumps({"text_config": {"model_type": model_type}})
    )
    (tmp_path / "checkpoint.json").write_text(
        json.dumps({"policy": {"domain_name": domain}})
    )
    with pytest.raises(SystemExit, match="2"):
        main.main(["--checkpoint", str(tmp_path)])
    assert "Expected a Cosmos3-Edge-Policy-DROID checkpoint" in (
        capsys.readouterr().err
    )


def test_cosmos_edge_cli_help_prints_options_without_model_installation():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "impolicyhub.policy.cosmos_edge.main",
            "--help",
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    assert all(
        flag in result.stdout for flag in ("--host", "--port", "--logging_tag")
    )
