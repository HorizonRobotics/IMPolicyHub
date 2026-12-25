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

"""Exercise the server against an independent binary WebSocket peer."""

import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from queue import Queue

import numpy as np
import pytest
from protocol_fixture import (
    PolicyClient,
    build_observation,
    receive_header,
    running_server as running_server,
    wire_message,
)
from websockets.sync.client import connect

from impolicyhub.policy.dummy.main import (
    DummyPolicy as FixedOutputPolicy,
)
from impolicyhub.server import BasePolicy


def assert_same_tree(actual, expected):
    if isinstance(expected, np.ndarray):
        assert isinstance(actual, np.ndarray)
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
    elif isinstance(expected, dict):
        assert isinstance(actual, dict)
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            assert_same_tree(actual[key], value)
    else:
        assert actual == expected


@pytest.mark.parametrize("embodiment", ["franka_panda", "dualarm_piperx"])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("timing", [False, True])
def test_server_transport_canonical_input_preserves_arrays_and_joint_names(
    running_server, embodiment, batch, timing
):
    observation = build_observation(embodiment, batch)
    expected = dict(observation)
    if timing:
        observation.update(timestamp_s=12.5, control_dt_s=0.04)
        expected.update(timestamp_s=12.5, control_dt_s=0.04)
    expected["instruction"] = "updated instruction"
    names = [
        name
        for spec in expected["action_layout"]["manipulators"].values()
        for name in spec["arm_joint_names"] + spec["gripper_joint_names"]
    ]
    values = np.arange(batch * len(names), dtype=np.float32).reshape(batch, -1)

    class Adapter(BasePolicy):
        def reset(self):
            pass

        def act(self, obs):
            assert_same_tree(obs, expected)
            # Reordered, noncontiguous output must retain column associations.
            return {"joint_names": names[::-1], "values": values[:, ::-1]}

    with running_server(Adapter()) as port:
        with PolicyClient(host="127.0.0.1", port=port) as client:
            action = client.request_action(
                observation, instruction="updated instruction"
            )
    assert action["joint_names"] == names[::-1]
    np.testing.assert_array_equal(
        action["values"], values[:, ::-1], strict=True
    )


@pytest.mark.parametrize("action_steps", [1, 15])
def test_dummy_server_sequence_returns_requested_horizon(
    running_server, action_steps
):
    policy = FixedOutputPolicy(value=0.5, action_steps=action_steps)
    with running_server(policy) as port, PolicyClient(port) as client:
        actions = client.request_action_sequence(build_observation())
    np.testing.assert_array_equal(
        np.stack([a["values"] for a in actions]),
        np.full((action_steps, 2, 9), 0.5, np.float32),
        strict=True,
    )


@pytest.mark.parametrize(
    "invalid, error",
    [
        ({}, "joint_names"),
        ({"joint_names": "panda_joint1"}, "joint_names"),
        ({"joint_names": []}, "every layout joint"),
        ({"joint_names": ["panda_joint1"] * 9}, "every layout joint"),
        ({"joint_names": ["unknown"]}, "every layout joint"),
        ({"values": np.zeros((2, 8), np.float32)}, "shape"),
        ({"values": np.zeros((1, 9), np.float32)}, "shape"),
        ({"values": np.zeros((2, 1, 9), np.float32)}, "shape"),
        ({"values": np.zeros((2, 9), np.float64)}, "float32"),
        ({"values": [[0.0] * 9] * 2}, "float32"),
        ({"values": np.full((2, 9), np.nan, np.float32)}, "finite"),
        ({"values": np.full((2, 9), np.inf, np.float32)}, "finite"),
        ([], "nonempty list"),
        (({},), "nonempty list"),
        ([None], "dictionary"),
    ],
    ids=[
        "missing-names",
        "names-string",
        "missing-joints",
        "duplicate-joints",
        "unknown-joint",
        "columns",
        "batch",
        "rank",
        "dtype",
        "list-values",
        "nan",
        "infinity",
        "empty-sequence",
        "tuple-sequence",
        "invalid-sequence-item",
    ],
)
def test_server_action_invalid_output_reports_error_and_recovers(
    running_server, invalid, error
):
    observation = build_observation()

    class InvalidPolicy(FixedOutputPolicy):
        def __init__(self):
            super().__init__()
            self.invalid = True

        def reset(self):
            self.invalid = False

        def act_sequence(self, obs):
            valid = self.act(obs)
            if not self.invalid:
                return [valid]
            if isinstance(invalid, (list, tuple)):
                return invalid
            if invalid == {}:
                return [invalid]
            return [{**valid, **invalid}]

    with running_server(InvalidPolicy()) as port:
        with PolicyClient(host="127.0.0.1", port=port) as client:
            with pytest.raises(RuntimeError, match=error):
                client.request_action_sequence(observation)
            client.reset_remote_policy()
            recovered = client.request_action_sequence(observation)
    np.testing.assert_array_equal(recovered[0]["values"], np.zeros((2, 9)))


@pytest.mark.parametrize("method", ["act", "reset"])
def test_server_policy_exception_reports_error_and_recovers(
    running_server, method
):
    observation = build_observation()

    class RaisingPolicy(FixedOutputPolicy):
        def __init__(self):
            super().__init__()
            self.should_raise = True

        def act(self, obs):
            if method == "act" and self.should_raise:
                self.should_raise = False
                raise RuntimeError("model failed")
            return super().act(obs)

        def reset(self):
            if method == "reset" and self.should_raise:
                self.should_raise = False
                raise RuntimeError("reset failed")

    with running_server(RaisingPolicy()) as port:
        with PolicyClient(host="127.0.0.1", port=port) as client:
            with pytest.raises(RuntimeError, match="failed"):
                if method == "act":
                    client.request_action(observation)
                else:
                    client.reset_remote_policy()
            recovered = client.request_action(observation)
    np.testing.assert_array_equal(recovered["values"], np.zeros((2, 9)))


@pytest.mark.parametrize(
    "message",
    [
        "text frame",
        b"short",
        struct.pack("!Q", 100) + b"{}",
        wire_message({}) + b"short",
        wire_message({"type": "unknown"}),
        wire_message({"type": "act", "obs_data": {"format": "full"}}),
        wire_message({"type": "act", "obs_data": {"format": "canonical"}}),
        wire_message({"__bytes_idx__": 0}),
    ],
)
def test_server_request_malformed_message_reports_error_and_recovers(
    running_server, message
):
    with running_server(FixedOutputPolicy()) as port:
        with connect(f"ws://127.0.0.1:{port}") as client:
            client.send(message)
            assert "error" in receive_header(client)
            client.send(wire_message({"type": "reset"}))
            assert receive_header(client)["ok"] is True


class ObservationPolicy(FixedOutputPolicy):
    def act(self, obs):
        action = super().act(obs)
        action["values"] = obs["manipulators"]["single_arm"]["joint_position"]
        return action


def test_server_sessions_concurrent_observations_return_matching_actions(
    running_server,
):
    observations = [build_observation() for _ in range(2)]
    observations[1]["manipulators"]["single_arm"]["joint_position"] += 5
    start = threading.Barrier(2)

    def request(client, observation):
        start.wait(timeout=5)
        return client.request_action(observation)["values"]

    with running_server(ObservationPolicy()) as port:
        with (
            PolicyClient(host="127.0.0.1", port=port) as first,
            PolicyClient(host="127.0.0.1", port=port) as second,
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            futures = [
                pool.submit(request, client, obs)
                for client, obs in zip(
                    (first, second), observations, strict=True
                )
            ]
            values = [future.result(timeout=5) for future in futures]
    np.testing.assert_array_equal(
        values,
        [
            obs["manipulators"]["single_arm"]["joint_position"]
            for obs in observations
        ],
    )


def request_policy(client, method, observation):
    if method == "reset":
        return client.reset_remote_policy()
    if method == "act_sequence":
        return client.request_action_sequence(observation)[0]["values"]
    return client.request_action(observation)["values"]


@pytest.mark.parametrize(
    "method", ["act", "act_sequence", "reset", "fallback"]
)
def test_server_policy_awaitable_result_reports_method_and_recovers(
    running_server, method
):
    observation = build_observation()

    async def deferred():
        raise AssertionError("Server must not execute asynchronous results")

    def result(self, *args):
        if self.fail:
            self.fail = False
            return deferred()
        if method == "reset":
            return None
        action = FixedOutputPolicy.act(self, *args)
        return [action] if method == "act_sequence" else action

    target = "act" if method == "fallback" else method
    request = "act_sequence" if method == "fallback" else method
    policy_type = type(
        "DeferredPolicy", (FixedOutputPolicy,), {target: result, "fail": True}
    )
    with running_server(policy_type()) as port:
        with PolicyClient(host="127.0.0.1", port=port) as client:
            with pytest.raises(RuntimeError, match="DeferredPolicy.*sync"):
                request_policy(client, request, observation)
            request_policy(client, request, observation)
            recovered = client.request_action(observation)
    np.testing.assert_array_equal(recovered["values"], np.zeros((2, 9)))


def test_server_reset_non_none_result_reports_error_and_recovers(
    running_server,
):
    observation = build_observation()

    class InvalidResetPolicy(FixedOutputPolicy):
        def reset(self):
            return 1

    with running_server(InvalidResetPolicy()) as port:
        with PolicyClient(host="127.0.0.1", port=port) as client:
            with pytest.raises(RuntimeError, match="reset.*return None"):
                client.reset_remote_policy()
            recovered = client.request_action(observation)
    np.testing.assert_array_equal(recovered["values"], np.zeros((2, 9)))


@pytest.mark.parametrize("stateful", [False, True])
@pytest.mark.parametrize("first_method", ["act", "act_sequence", "reset"])
@pytest.mark.parametrize("second_method", ["act", "act_sequence", "reset"])
@pytest.mark.parametrize(
    "has_sequence", [False, True], ids=["fallback", "sequence"]
)
def test_server_policy_concurrent_methods_run_serially(
    running_server, first_method, second_method, has_sequence, stateful
):
    observation = build_observation()
    entered = threading.Event()
    release = threading.Event()
    overlap = threading.Event()
    active = threading.Lock()
    received = Queue()

    @contextmanager
    def guard():
        if not active.acquire(blocking=False):
            overlap.set()
            raise RuntimeError("Concurrent policy call")
        try:
            entered.set()
            if not release.wait(timeout=5):
                raise TimeoutError("Policy was not released")
            yield
        finally:
            active.release()

    class GuardedPolicy(FixedOutputPolicy):
        def act(self, obs):
            with guard():
                return super().act(obs)

        def reset(self):
            with guard():
                pass

    class SequencePolicy(GuardedPolicy):
        def act_sequence(self, obs):
            with guard():
                return [FixedOutputPolicy.act(self, obs)]

    factory = SequencePolicy if has_sequence else GuardedPolicy
    options = (
        {"policy_factory": factory} if stateful else {"policy": factory()}
    )
    with running_server(received=received, **options) as port:
        with (
            PolicyClient(host="127.0.0.1", port=port) as first,
            PolicyClient(host="127.0.0.1", port=port) as second,
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            release.set()
            first.reset_remote_policy()
            second.reset_remote_policy()
            release.clear()
            entered.clear()
            received.get(timeout=5)
            received.get(timeout=5)
            pending = pool.submit(
                request_policy, first, first_method, observation
            )
            try:
                assert entered.wait(timeout=5), (
                    "First call never entered policy"
                )
                received.get(timeout=5)
                competing = pool.submit(
                    request_policy, second, second_method, observation
                )
                received.get(timeout=5)
                # Both messages reached the transport. Give a competing call
                # a bounded opportunity to expose reentry before releasing.
                overlap.wait(timeout=0.1)
            finally:
                release.set()
            outputs = [pending.result(timeout=5), competing.result(timeout=5)]
    for output, method in zip(
        outputs, (first_method, second_method), strict=True
    ):
        if method == "reset":
            assert output is None
        else:
            np.testing.assert_array_equal(output, np.zeros((2, 9)))


@pytest.mark.parametrize("failure", ["disconnect", "exception"])
def test_server_sessions_client_failure_preserves_other_and_new_clients(
    running_server, failure
):
    observation = build_observation()

    reset_called = threading.Event()

    class IsolatedPolicy(ObservationPolicy):
        def reset(self):
            reset_called.set()

        def close(self):
            reset_called.set()

        def act(self, obs):
            if reset_called.is_set():
                raise RuntimeError(
                    "Disconnect reset or closed the shared policy"
                )
            if obs["instruction"] == "fail":
                raise RuntimeError("Requested model failure")
            return super().act(obs)

    with running_server(IsolatedPolicy()) as port:
        with PolicyClient(host="127.0.0.1", port=port) as survivor:
            survivor.request_action(observation)
            with PolicyClient(host="127.0.0.1", port=port) as first:
                if failure == "exception":
                    with pytest.raises(
                        RuntimeError, match="Requested model failure"
                    ):
                        first.request_action(observation, instruction="fail")
                else:
                    first.request_action(observation)
            continued = survivor.request_action(observation)["values"]
            with PolicyClient(host="127.0.0.1", port=port) as newcomer:
                new = newcomer.request_action(observation)["values"]
    expected = observation["manipulators"]["single_arm"]["joint_position"]
    np.testing.assert_array_equal([continued, new], [expected, expected])


@pytest.mark.parametrize("stateful", [False, True])
@pytest.mark.parametrize("method", ["act", "act_sequence"])
def test_server_encoding_reused_output_preserves_each_response(
    running_server, method, stateful
):
    observations = [build_observation() for _ in range(2)]
    observations[1]["manipulators"]["single_arm"]["joint_position"] += 5
    encoding = threading.Event()
    release = threading.Event()
    overwritten = threading.Event()
    received = Queue()

    class GatedArray(np.ndarray):
        def tobytes(self, order="C"):
            encoding.set()
            if not release.wait(timeout=5):
                raise TimeoutError("Encoding was not released")
            return super().tobytes(order=order)

    buffer = np.zeros((2, 9), np.float32).view(GatedArray)

    class ReusingPolicy(ObservationPolicy):
        def __init__(self):
            super().__init__()
            self.buffer = buffer

        def act(self, obs):
            action = super().act(obs)
            if encoding.is_set():
                overwritten.set()
            self.buffer[:] = action["values"]
            return {**action, "values": self.buffer}

        def act_sequence(self, obs):
            return [self.act(obs)]

    options = (
        {"policy_factory": ReusingPolicy}
        if stateful
        else {"policy": ReusingPolicy()}
    )
    with running_server(received=received, **options) as port:
        with (
            PolicyClient(host="127.0.0.1", port=port) as first,
            PolicyClient(host="127.0.0.1", port=port) as second,
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            first.reset_remote_policy()
            second.reset_remote_policy()
            received.get(timeout=5)
            received.get(timeout=5)
            pending = pool.submit(
                request_policy, first, method, observations[0]
            )
            try:
                assert encoding.wait(timeout=5), "First action never encoded"
                received.get(timeout=5)
                competing = pool.submit(
                    request_policy, second, method, observations[1]
                )
                received.get(timeout=5)
                overwritten.wait(timeout=0.1)
            finally:
                release.set()
            values = [pending.result(timeout=5), competing.result(timeout=5)]
    np.testing.assert_array_equal(
        values,
        [
            obs["manipulators"]["single_arm"]["joint_position"]
            for obs in observations
        ],
    )


def test_server_policy_variable_horizons_execute_all_actions_in_order(
    running_server,
):
    observation = build_observation()

    class VariablePolicy(FixedOutputPolicy):
        def __init__(self):
            super().__init__()
            self.chunk = 0
            self.next_value = 0

        def act_sequence(self, obs):
            length = (1, 3, 2)[self.chunk % 3]
            self.chunk += 1
            actions = []
            for _ in range(length):
                self.next_value += 1
                self.value = self.next_value
                actions.append(self.act(obs))
            return actions

    with (
        running_server(VariablePolicy()) as port,
        PolicyClient(port) as client,
    ):
        chunks = [
            client.request_action_sequence(observation) for _ in range(5)
        ]
    assert [len(chunk) for chunk in chunks] == [1, 3, 2, 1, 3]
    values = [a["values"][0, 0] for chunk in chunks for a in chunk]
    assert values == list(range(1, 11))


@pytest.mark.parametrize(
    "shape, error",
    [((8,), "joint_position"), ((0, 8), "positive batch"), ((1, 8), "batch")],
)
def test_server_observation_invalid_batch_reports_error_and_recovers(
    running_server, shape, error
):
    obs = build_observation("dualarm_piperx")
    arm = obs["manipulators"]["left_arm"]
    original = arm["joint_position"]
    arm["joint_position"] = np.zeros(shape, np.float32)
    with (
        running_server(FixedOutputPolicy()) as port,
        PolicyClient(port) as client,
    ):
        with pytest.raises(RuntimeError, match=error):
            client.request_action(obs)
        arm["joint_position"] = original
        action = client.request_action(obs)
    assert action["values"].shape == (2, 16)
