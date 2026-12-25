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

"""Fail-closed sessions with the upstream integration substituted."""

import copy
import json
import logging
import time
import traceback

import numpy as np
import pytest
from test_dream1_adapter import (
    hold_output,
    model as model,
    observation,
)

from impolicyhub.policy.dream1.adapter import Dream1Adapter
from impolicyhub.policy.dream1.policy import (
    Dream1Policy,
    Dream1PolicyCfg,
)


class OfflineClient:
    """Upstream boundary double; public records support observable checks."""

    def __init__(self):
        self.snapshots = []
        self.failure = False
        self.closed = False
        self.state = None

    def set_observation(self, frames, state, *, timestamp):
        self.state = copy.deepcopy(state)
        self.snapshots.append((timestamp, frames, copy.deepcopy(state)))

    def get_action(self):
        if self.failure:
            raise RuntimeError("secret-token https://private-endpoint")
        return {
            key: np.tile(
                self.state[f"state.{side}_arm"]
                + self.state[f"state.{side}_grip"],
                (48, 1),
            )
            for side, key in (("left", "q_l_chunk"), ("right", "q_r_chunk"))
        }

    def reset_episode(self):
        self.snapshots.clear()

    def close(self):
        self.closed = True


def offline_policy(client, model):
    return Dream1Policy(
        Dream1PolicyCfg(urdf=str(model.urdf)), client_factory=lambda _: client
    )


@pytest.mark.parametrize("dt,count", [(0.02, 10), (1 / 30, 6), (0.04, 5)])
def test_dream1_policy_sim_time_is_forwarded_without_wall_time(
    model, dt, count
):
    client = OfflineClient()
    policy = offline_policy(client, model)
    try:
        result = policy.act_sequence(observation(stamp=12.4, dt=dt))
        assert (len(result), client.snapshots[0][0]) == (count, 12.4)
    finally:
        policy.close()


def test_dream1_policy_upstream_failure_requires_explicit_reset(model):
    client = OfflineClient()
    policy = offline_policy(client, model)
    try:
        policy.act_sequence(observation())
        client.failure = True
        with pytest.raises(RuntimeError, match="reset required") as error:
            policy.act_sequence(observation(stamp=1.0))
        assert "secret-token" not in str(error.value)
        client.failure = False
        with pytest.raises(RuntimeError, match="unavailable"):
            policy.act_sequence(observation(stamp=2.0))
        policy.reset()
        assert len(policy.act_sequence(observation())) == 10
    finally:
        policy.close()


def test_dream1_policy_independent_sessions_preserve_other_history(model):
    left, right = OfflineClient(), OfflineClient()
    a, b = offline_policy(left, model), offline_policy(right, model)
    try:
        a.act(observation())
        b.act(observation(stamp=10))
        a.reset()
        b.act(observation(stamp=11))
        assert [s[0] for s in right.snapshots] == [10, 11]
    finally:
        a.close()
        b.close()


def test_dream1_policy_close_idempotently_releases_upstream(model):
    client = OfflineClient()
    policy = offline_policy(client, model)
    policy.close()
    policy.close()
    assert client.closed
    with pytest.raises(RuntimeError, match="unavailable"):
        policy.act(observation())


@pytest.mark.parametrize("change", ["timestamp", "instruction", "layout"])
def test_dream1_policy_episode_contract_change_requires_reset(model, change):
    policy = offline_policy(OfflineClient(), model)
    try:
        policy.act(observation())
        obs = observation(stamp=1)
        if change == "timestamp":
            obs["timestamp_s"] = 0
        elif change == "instruction":
            obs["instruction"] = "A new episode"
        else:
            obs["action_layout"]["schema_version"] = "2"
        with pytest.raises(ValueError):
            policy.act(obs)
        policy.reset()
        assert policy.act(obs)["values"].shape == (1, 16)
    finally:
        policy.close()


def test_dream1_policy_invalid_trajectory_never_replays_previous_actions(
    model,
):
    adapter = Dream1Adapter(model)
    valid = hold_output(adapter.decode(observation()))
    bad = copy.deepcopy(valid)
    bad["q_l_chunk"][0, 0] = np.nan

    class InvalidClient(OfflineClient):
        def get_action(self):
            return bad if self.failure else valid

    client = InvalidClient()
    policy = offline_policy(client, model)
    try:
        policy.act(observation())
        client.failure = True
        with pytest.raises(RuntimeError, match="validation failed"):
            policy.act(observation(stamp=1))
        client.failure = False
        with pytest.raises(RuntimeError, match="unavailable"):
            policy.act(observation(stamp=2))
    finally:
        policy.close()


@pytest.mark.parametrize(
    "stage",
    [
        "observation_decode",
        "sdk_set_observation",
        "sdk_get_action",
        "action_conversion",
    ],
)
def test_dream1_policy_failure_logs_stage_without_sensitive_payload(
    model, caplog, stage
):
    sensitive = "secret-token https://private-endpoint private-prompt"

    class FailingClient(OfflineClient):
        def set_observation(self, frames, state, *, timestamp):
            if stage == "sdk_set_observation":
                raise RuntimeError(sensitive)
            super().set_observation(frames, state, timestamp=timestamp)

        def get_action(self):
            if stage == "sdk_get_action":
                raise RuntimeError(sensitive)
            output = super().get_action()
            if stage == "action_conversion":
                output["q_l_chunk"] = [[sensitive]]
            return output

    policy = offline_policy(FailingClient(), model)
    obs = observation()
    obs["instruction"] = sensitive
    if stage == "observation_decode":
        obs["manipulators"]["left"]["joint_position"] = [[sensitive] * 8]
    try:
        with caplog.at_level(logging.INFO):
            with pytest.raises((RuntimeError, ValueError)) as error:
                policy.act_sequence(obs)
        assert f"stage={stage}" in caplog.text
        rendered = "".join(traceback.format_exception(error.value))
        assert not any(
            value in caplog.text + rendered
            for value in ("secret-token", "private-endpoint", "private-prompt")
        )
    finally:
        policy.close()


def test_dream1_policy_arm_speed_failure_logs_numeric_diagnostics(
    model, caplog
):
    class FastArmClient(OfflineClient):
        def get_action(self):
            output = super().get_action()
            output["q_l_chunk"][0, 0] += 0.2
            return output

    policy = offline_policy(FastArmClient(), model)
    try:
        with caplog.at_level(logging.INFO):
            with pytest.raises(RuntimeError, match="reset required"):
                policy.act_sequence(observation(opening=1, dt=1 / 30))
        failure = next(
            r.getMessage()
            for r in caplog.records
            if "Dream1 failure" in r.getMessage()
        )
        details = json.loads(failure.partition("diagnostics=")[2])
        assert details == {
            "reason": "velocity_limit",
            "trajectory": "native_30hz",
            "row": 0,
            "joint": "left_joint1",
            "origin": "measured",
            "previous": pytest.approx(0.1),
            "target": pytest.approx(0.3),
            "speed": pytest.approx(6.0),
            "limit": 3.0,
            "unit": "rad/s",
            "dt_s": pytest.approx(1 / 30),
            "violation_count": 2,
        }
        assert "stage=action_conversion" in failure
    finally:
        policy.close()


def test_dream1_policy_success_logs_returned_control_horizon(model, caplog):
    policy = offline_policy(OfflineClient(), model)
    try:
        with caplog.at_level(logging.INFO):
            policy.act_sequence(observation(dt=0.04))
        completed = next(
            r.getMessage()
            for r in caplog.records
            if "stage=action_conversion completed" in r.getMessage()
        )
        assert "steps=5 execution_s=0.200000" in completed
    finally:
        policy.close()


def test_dream1_policy_dual_gripper_limiting_logs_each_adjusted_side(
    model, caplog
):
    class ClosingClient(OfflineClient):
        def get_action(self):
            output = super().get_action()
            output["q_l_chunk"][:, 6] = 0
            output["q_r_chunk"][:, 6] = 0
            return output

    policy = offline_policy(ClosingClient(), model)
    try:
        with caplog.at_level(logging.INFO):
            actions = policy.act_sequence(observation(opening=1, dt=1 / 30))
        assert len(actions) == 6
        assert {
            message.split("side=")[1].split()[0]
            for record in caplog.records
            if "gripper rate limited" in (message := record.getMessage())
        } == {"left", "right"}
    finally:
        policy.close()


def test_dream1_policy_gripper_refill_anchors_to_latest_measured_position(
    model,
):
    class ClosingClient(OfflineClient):
        def get_action(self):
            output = super().get_action()
            output["q_l_chunk"][:, 6] = 0
            return output

    policy = offline_policy(ClosingClient(), model)
    try:
        policy.act_sequence(observation(opening=1, dt=1 / 30))
        fresh = observation(stamp=1, opening=0.9, dt=1 / 30)
        actions = policy.act_sequence(fresh)
        expected = (
            float(fresh["manipulators"]["left"]["joint_position"][0, 6])
            - 1 / 30
        )
        assert actions[0]["values"][0, 6] == pytest.approx(expected)
    finally:
        policy.close()


@pytest.mark.parametrize("execution_s,count", [(0.1, 3), (0.2, 6), (1.0, 30)])
def test_dream1_policy_execution_override_returns_requested_prefix(
    model, execution_s, count
):
    policy = Dream1Policy(
        Dream1PolicyCfg(urdf=str(model.urdf), execution_s=execution_s),
        client_factory=lambda _: OfflineClient(),
    )
    try:
        assert len(policy.act_sequence(observation(dt=1 / 30))) == count
    finally:
        policy.close()


def test_dream1_urdf_only_yaml_returns_six_control_steps(model, tmp_path):
    from impolicyhub.policy.dream1.main import load_policy_config

    config = tmp_path / "model.yaml"
    config.write_text(f"urdf: {model.urdf.name}\n")
    policy = Dream1Policy(
        load_policy_config(config), client_factory=lambda _: OfflineClient()
    )
    try:
        assert len(policy.act_sequence(observation(dt=1 / 30))) == 6
    finally:
        policy.close()


def test_dream1_policy_request_gap_logs_wall_and_sim_time_separately(
    model, caplog, monkeypatch
):
    clock = {"now": 100.0}
    monkeypatch.setattr(time, "perf_counter", lambda: clock["now"])

    class TimedClient(OfflineClient):
        def get_action(self):
            clock["now"] += 2.0
            return super().get_action()

    policy = offline_policy(TimedClient(), model)
    try:
        with caplog.at_level(logging.INFO):
            policy.act_sequence(observation(dt=1 / 30))
            clock["now"] += 5.0
            policy.act_sequence(observation(stamp=0.2, dt=1 / 30))
        started = [
            r.getMessage()
            for r in caplog.records
            if "stage=sdk_get_action started" in r.getMessage()
        ]
        assert (
            "wall_gap_s=5.0 sim_gap_s=0.2 execution_limit_s=0.200000"
        ) in started[-1]
    finally:
        policy.close()


def test_dream1_policy_reset_starts_without_previous_request_gap(
    model, caplog, monkeypatch
):
    clock = {"now": 100.0}
    monkeypatch.setattr(time, "perf_counter", lambda: clock["now"])
    policy = offline_policy(OfflineClient(), model)
    try:
        policy.act_sequence(observation())
        policy.reset()
        clock["now"] += 25.0
        with caplog.at_level(logging.INFO):
            policy.act_sequence(observation())
        started = next(
            r.getMessage()
            for r in caplog.records
            if "stage=sdk_get_action started" in r.getMessage()
        )
        assert "wall_gap_s=None sim_gap_s=None" in started
    finally:
        policy.close()
