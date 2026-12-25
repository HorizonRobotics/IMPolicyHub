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

"""Run the direct dummy entry point from outside the source directory."""

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from protocol_fixture import PolicyClient, build_observation


def test_dummy_cli_direct_connection_returns_named_action_chunk(tmp_path):
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    command = [
        sys.executable,
        "-m",
        "impolicyhub.policy.dummy.main",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--value",
        "0.25",
        "--action-steps",
        "3",
    ]
    project = Path(__file__).resolve().parents[2]
    with subprocess.Popen(
        command, cwd=tmp_path, env=dict(os.environ, PYTHONPATH=str(project))
    ) as process:
        try:
            deadline = time.monotonic() + 10
            with PolicyClient(port) as client:
                while True:
                    try:
                        client.reset_remote_policy()
                        break
                    except ConnectionRefusedError:
                        if (
                            process.poll() is not None
                            or time.monotonic() >= deadline
                        ):
                            raise
                        time.sleep(0.05)
                obs = build_observation("panda_droid", 1)
                chunk = client.request_action_sequence(obs)
                client.reset_remote_policy()
        finally:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                raise
    assert process.returncode == 0
    names = [f"panda_joint{i}" for i in range(1, 8)] + ["finger_joint"]
    assert [a["joint_names"] for a in chunk] == [names] * 3
    np.testing.assert_array_equal(
        np.stack([a["values"] for a in chunk]),
        np.full((3, 1, 8), 0.25, np.float32),
        strict=True,
    )
