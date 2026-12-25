# ruff: noqa: E402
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

"""Pinned official CPU FK/IK with only cloud discovery/transport replaced."""

import json
import logging
import os
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
from test_dream1_adapter import observation

os.environ.setdefault("JAX_PLATFORMS", "cpu")
dream = pytest.importorskip("dream")

from dream.models import Model
from dream.transport import Transport

from impolicyhub.policy.dream1.policy import (
    Dream1Policy,
    Dream1PolicyCfg,
)
from impolicyhub.policy.dream1.sdk_sync import SyncIKSmoother


@pytest.fixture
def model():
    from impolicyhub.policy.dream1.kinematics import PiperKinematics
    from impolicyhub.policy.dream1.main import load_policy_config

    config = Path(".runtime/dream1.yaml")
    cfg = load_policy_config(config if config.is_file() else None)
    if cfg.urdf is None:
        pytest.skip("Set urdf in .runtime/dream1.yaml for SDK tests")
    return PiperKinematics(cfg.urdf)


def hold_reply(obs):
    parts = {}
    for side in ("left", "right"):
        parts[f"action.{side}_arm"] = None
        for key in ("eef_xyz", "eef_rot6", "grip"):
            parts[f"action.{side}_{key}"] = np.tile(
                obs[f"state.{side}_{key}"], (48, 1)
            ).tolist()
    return {
        "status": {"code": "DA-0000"},
        "session_id": "offline-session",
        "actions": {"per_key": parts},
    }


@pytest.fixture
def upstream(monkeypatch, tmp_path):
    monkeypatch.setenv("DREAM_CREDENTIALS", str(tmp_path / "no-credentials"))
    monkeypatch.setenv("DREAM_API_KEY", "offline-not-a-real-key")
    record = Model(
        "offline-dream1",
        "public",
        "offline-dream1",
        "yam",
        True,
        None,
        ["overhead", "wrist_l", "wrist_r"],
    )
    monkeypatch.setattr(dream.models, "list_models", lambda **kwargs: [record])
    received = []

    def exchange(
        self, data, headers, *, path="/v1/get_action", timeout_ms=None
    ):
        if path != "/v1/get_action":
            return {"status": {"code": "DA-0000"}}
        received.append(data)
        return hold_reply(data["observation"])

    monkeypatch.setattr(Transport, "request", exchange)
    return received


def test_dream1_official_fk_urdf_tcp_matches_independent_reference(
    model, tmp_path
):
    from dream.arm_file import register
    from dream_ik.solver import ChunkIK

    arm = tmp_path / "arm.json"
    arm.write_text(json.dumps(model.arm_description()))
    solver = ChunkIK(register(str(arm)), "tcp", 30.0)
    q = np.array([0.1, 1.4, -1.2, 0.2, 0.1, -0.3])
    poses = solver.fk(np.stack([q, q]))
    for side, actual in zip(solver.sides, poses, strict=True):
        np.testing.assert_allclose(actual, model.fk(q, side), atol=2e-6)


@pytest.mark.parametrize("mode", ["urdf", "policyhub"])
def test_dream1_official_tool_frame_hold_roundtrip_uses_same_fk_and_ik(
    model, upstream, mode
):
    from impolicyhub.policy.dream1.kinematics import PiperKinematics

    canonical = PiperKinematics(model.urdf, tool_frame=mode)
    obs = observation()
    policy = Dream1Policy(
        Dream1PolicyCfg(
            checkpoint="offline-dream1", urdf=str(model.urdf), tool_frame=mode
        )
    )
    try:
        result = policy.act_sequence(obs)
        pose = canonical.sdk_fk(
            obs["manipulators"]["right"]["joint_position"][0, :6]
        )
        np.testing.assert_allclose(
            upstream[0]["observation"]["state.right_eef_xyz"],
            pose[:3, 3],
            atol=2e-6,
        )
        np.testing.assert_allclose(
            upstream[0]["observation"]["state.right_eef_rot6"],
            np.r_[pose[:3, 0], pose[:3, 1]],
            atol=2e-6,
        )
        np.testing.assert_allclose(
            result[-1]["values"][0, :6],
            obs["manipulators"]["left"]["joint_position"][0, :6],
            atol=0.005,
        )
    finally:
        policy.close()


def test_dream1_official_ik_latest_measurement_anchors_each_new_chunk(
    model, upstream
):
    policy = Dream1Policy(
        Dream1PolicyCfg(checkpoint="offline-dream1", urdf=str(model.urdf))
    )
    try:
        for tick in range(3):
            obs = observation(stamp=float(tick))
            for side in ("left", "right"):
                obs["manipulators"][side]["joint_position"][0, 0] += (
                    tick * 0.02
                )
            result = policy.act_sequence(obs)
            expected = obs["manipulators"]["left"]["joint_position"][0, :6]
            np.testing.assert_allclose(
                result[0]["values"][0, :6], expected, atol=0.005
            )
    finally:
        policy.close()


def test_dream1_official_sdk_motion_log_retains_original_eef_head(
    model, upstream, caplog
):
    policy = Dream1Policy(
        Dream1PolicyCfg(
            checkpoint="offline-dream1",
            urdf=str(model.urdf),
            motion_diagnostics=True,
        )
    )
    try:
        with caplog.at_level(logging.INFO):
            policy.act_sequence(observation())
        message = next(
            r.getMessage()
            for r in caplog.records
            if r.getMessage().startswith("Dream1 motion ")
        )
        evidence = json.loads(message.split("evidence=", 1)[1])
        np.testing.assert_allclose(
            evidence["sides"]["right"]["cloud_raw"]["xyz_m"],
            np.tile(
                upstream[0]["observation"]["state.right_eef_xyz"], (48, 1)
            ),
        )
    finally:
        policy.close()


@pytest.mark.parametrize(
    ("timestamps", "lengths"),
    [
        ([0, 0.01, 0.2, 0.4], [1, 1, 2, 3]),
        (list(range(12)), [min(i + 1, 9) for i in range(12)]),
    ],
)
def test_dream1_sdk_image_history_only_uses_uploaded_frames_then_resets(
    model, upstream, timestamps, lengths
):
    policy = Dream1Policy(
        Dream1PolicyCfg(checkpoint="offline-dream1", urdf=str(model.urdf))
    )
    try:
        for stamp in timestamps:
            policy.act_sequence(observation(stamp=stamp))
        assert [
            len(r["observation"]["video.overhead"]) for r in upstream
        ] == lengths
        policy.reset()
        policy.act_sequence(observation())
        assert len(upstream[-1]["observation"]["video.overhead"]) == 1
    finally:
        policy.close()


def test_dream1_sync_smoother_raw_ik_and_measured_start_remain_unchanged():
    from dream.client_ik import POSE_KEYS

    smoother = SyncIKSmoother(30.0, pose_keys=POSE_KEYS)
    rows = {"q_l_chunk": np.arange(48 * 7).reshape(48, 7).tolist()}
    result = smoother.smooth({}, rows, 0, 10.0)
    assert result is rows
    assert (
        smoother.takeover_history(
            "q_l_chunk", (48, 7), np.zeros(6), 10.0, np.ones(6)
        )
        is None
    )


@pytest.fixture
def http_policy(model, monkeypatch, tmp_path):
    """Use official SDK transport against a local fault-injection gateway."""
    requests = []
    failures = {}

    class Gateway(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            data = json.loads(
                self.rfile.read(int(self.headers["Content-Length"]))
            )
            if self.path == "/v1/get_action":
                requests.append(data)
                fault = failures.get(len(requests))
                if fault == "partial_response":
                    self.send_response(200)
                    self.send_header("Content-Length", "100")
                    self.end_headers()
                    self.wfile.write(b"{")
                    self.wfile.flush()
                if fault in ("disconnect", "partial_response"):
                    self.connection.shutdown(socket.SHUT_RDWR)
                    self.connection.close()
                    self.close_connection = True
                    return
                response = (
                    fault
                    if fault is not None
                    else hold_reply(data["observation"])
                )
            else:
                response = {"status": {"code": "DA-0000"}}
            raw = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    with ThreadingHTTPServer(("127.0.0.1", 0), Gateway) as gateway:
        thread = threading.Thread(target=gateway.serve_forever, daemon=True)
        thread.start()
        monkeypatch.setenv("DREAM_CREDENTIALS", str(tmp_path / "absent"))
        monkeypatch.setenv("DREAM_API_KEY", "offline-only")
        monkeypatch.setenv(
            "DREAM_GATEWAY_URL", f"http://127.0.0.1:{gateway.server_port}"
        )
        record = Model(
            "offline-dream1",
            "public",
            "offline-dream1",
            "yam",
            True,
            None,
            ["overhead", "wrist_l", "wrist_r"],
        )
        monkeypatch.setattr(dream.models, "list_models", lambda **kw: [record])
        policy = Dream1Policy(
            Dream1PolicyCfg(checkpoint="offline-dream1", urdf=str(model.urdf))
        )
        try:
            yield policy, requests, failures
        finally:
            policy.close()
            gateway.shutdown()
            thread.join(timeout=3)


def test_dream1_sdk_reused_connection_disconnect_recovers_once(http_policy):
    policy, requests, failures = http_policy
    policy.act_sequence(observation())
    failures[2] = "disconnect"
    actions = policy.act_sequence(observation(stamp=1))
    assert len(actions) == 10
    assert len(requests) == 3
    assert requests[1] == requests[2]


def test_dream1_sdk_fresh_connection_disconnect_fails_without_retry(
    http_policy,
):
    policy, requests, failures = http_policy
    failures[1] = "disconnect"
    with pytest.raises(RuntimeError, match="reset required"):
        policy.act_sequence(observation())
    assert len(requests) == 1


def test_dream1_sdk_reconnection_failure_requires_reset_without_loop(
    http_policy,
):
    policy, requests, failures = http_policy
    policy.act_sequence(observation())
    failures.update({2: "disconnect", 3: "disconnect"})
    with pytest.raises(RuntimeError, match="reset required"):
        policy.act_sequence(observation(stamp=1))
    with pytest.raises(RuntimeError, match="reset or reconnect"):
        policy.act_sequence(observation(stamp=2))
    assert len(requests) == 3


def test_dream1_sdk_disconnect_after_response_status_fails_without_retry(
    http_policy,
):
    policy, requests, failures = http_policy
    policy.act_sequence(observation())
    failures[2] = "partial_response"
    with pytest.raises(RuntimeError, match="reset required"):
        policy.act_sequence(observation(stamp=1))
    assert len(requests) == 2


def replacement_reply(session_id, reason="expired"):
    return {
        "status": {"code": "DA-0001", "reason": reason},
        "session_id": session_id,
    }


@pytest.mark.parametrize("expiry_count", [1, 2])
def test_dream1_sdk_expired_session_replays_existing_observation(
    http_policy, expiry_count
):
    policy, requests, failures = http_policy
    policy.act_sequence(observation())
    replacements = [f"replacement-{i}" for i in range(expiry_count)]
    for request_index, session in enumerate(replacements, start=2):
        failures[request_index] = replacement_reply(session)

    actions = policy.act_sequence(observation(stamp=1))

    assert len(actions) == 10
    assert requests[2:] == [
        {**requests[1], "session_id": session} for session in replacements
    ]
    assert len(requests[2]["observation"]["video.overhead"]) == 2


@pytest.mark.parametrize(
    "reasons",
    [
        ("expired", "expired", "expired"),
        ("restarted",),
        ("expired", "restarted"),
    ],
)
def test_dream1_sdk_unrecoverable_session_replacement_requires_reset(
    http_policy, reasons
):
    policy, requests, failures = http_policy
    policy.act_sequence(observation())
    replacements = [f"replacement-{i}" for i in range(len(reasons))]
    for request_index, (session, reason) in enumerate(
        zip(replacements, reasons, strict=True), start=2
    ):
        failures[request_index] = replacement_reply(session, reason)

    with pytest.raises(RuntimeError, match="reset required"):
        policy.act_sequence(observation(stamp=1))
    with pytest.raises(RuntimeError, match="reset or reconnect"):
        policy.act_sequence(observation(stamp=2))
    assert [request["session_id"] for request in requests] == [
        None,
        "offline-session",
        *replacements[:-1],
    ]


@pytest.mark.parametrize("expired_first", [False, True])
def test_dream1_sdk_request_timeout_does_not_retry(
    model, upstream, monkeypatch, expired_first
):
    policy = Dream1Policy(
        Dream1PolicyCfg(checkpoint="offline-dream1", urdf=str(model.urdf))
    )

    def exchange(
        self, data, headers, *, path="/v1/get_action", timeout_ms=None
    ):
        if path != "/v1/get_action":
            return {"status": {"code": "DA-0000"}}
        upstream.append(data)
        if expired_first and data["session_id"] == "offline-session":
            return replacement_reply("replacement-session")
        raise dream.DreamTimeout("offline gateway timeout")

    try:
        policy.act_sequence(observation())
        monkeypatch.setattr(Transport, "request", exchange)
        with pytest.raises(RuntimeError, match="reset required"):
            policy.act_sequence(observation(stamp=1))
        expected_sessions = [None, "offline-session"]
        if expired_first:
            expected_sessions.append("replacement-session")
        sent_sessions = [request["session_id"] for request in upstream]
        assert sent_sessions == expected_sessions
    finally:
        policy.close()


def test_dream1_sdk_full_chunk_continuation_uploads_each_fresh_observation(
    model, upstream
):
    from test_dream1_full_chunk import after_actions

    policy = Dream1Policy(
        Dream1PolicyCfg(
            checkpoint="offline-dream1",
            urdf=str(model.urdf),
            replan_mode="full_chunk",
        )
    )
    obs = observation(dt=1 / 30)
    try:
        for _ in range(3):
            obs = after_actions(obs, policy.act_sequence(obs))
        assert [len(r["observation"]["video.overhead"]) for r in upstream] == [
            1,
            2,
            3,
        ]
        assert [r["session_id"] for r in upstream] == [
            None,
            "offline-session",
            "offline-session",
        ]
    finally:
        policy.close()
