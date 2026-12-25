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

"""Full-plan segmented execution with fresh inference at every request."""

import copy
import logging
import re

import numpy as np
import pytest
from test_dream1_adapter import (
    model as model,
    observation,
)
from test_dream1_policy import OfflineClient

from impolicyhub.policy.dream1.policy import (
    Dream1Policy,
    Dream1PolicyCfg,
)


class PlanClient(OfflineClient):
    """Boundary double with an initial forward plan and later reverse plans."""

    def __init__(self, length=48, step_delta=0.001):
        super().__init__()
        self.length = length
        self.step_delta = step_delta
        self.invalid = None

    def get_action(self):
        held = super().get_action()
        direction = 1 if len(self.snapshots) == 1 else -1
        result = {
            key: np.tile(rows[0], (self.length, 1))
            for key, rows in held.items()
        }
        for rows in result.values():
            rows[:, 0] += (
                direction * self.step_delta * np.arange(1, self.length + 1)
            )
        if self.invalid == "nan":
            result["q_l_chunk"][0, 0] = np.nan
        elif self.invalid == "unsafe_tail":
            result["q_l_chunk"][-1, 0] += 0.5
        return result


def full_chunk_policy(client, model, **kwargs):
    return Dream1Policy(
        Dream1PolicyCfg(
            urdf=str(model.urdf), replan_mode="full_chunk", **kwargs
        ),
        client_factory=lambda _: client,
    )


def after_actions(obs, actions):
    """Report exact execution of all delivered targets at the boundary."""
    updated = copy.deepcopy(obs)
    updated["timestamp_s"] += len(actions) * obs["control_dt_s"]
    values = actions[-1]["values"][0]
    for side, offset in (("left", 0), ("right", 8)):
        updated["manipulators"][side]["joint_position"] = values[
            None, offset : offset + 8
        ].copy()
    return updated


def test_dream1_full_chunk_exhaustion_adopts_next_fresh_prediction(model):
    client = PlanClient()
    policy = full_chunk_policy(client, model)
    obs = observation(dt=1 / 30)
    returned = []
    try:
        for _ in range(9):
            actions = policy.act_sequence(obs)
            returned.extend(actions)
            obs = after_actions(obs, actions)
        values = np.concatenate([a["values"] for a in returned])
        np.testing.assert_allclose(
            values[:48, 0], 0.1 + 0.001 * np.arange(1, 49), atol=1e-7
        )
        np.testing.assert_allclose(
            values[48:, 0], 0.148 - 0.001 * np.arange(1, 7), atol=1e-7
        )
        np.testing.assert_allclose(
            [stamp for stamp, _, _ in client.snapshots], np.arange(9) * 0.2
        )
    finally:
        policy.close()


@pytest.mark.parametrize("length", [1, 13, 48])
def test_dream1_full_chunk_dynamic_length_returns_tail_without_padding(
    model, length
):
    policy = full_chunk_policy(PlanClient(length), model)
    obs = observation(dt=1 / 30)
    sizes = []
    try:
        while sum(sizes) < length:
            actions = policy.act_sequence(obs)
            sizes.append(len(actions))
            obs = after_actions(obs, actions)
        assert sizes == [6] * (length // 6) + (
            [length % 6] if length % 6 else []
        )
        following = policy.act_sequence(obs)
        assert following[0]["values"][0, 0] == pytest.approx(
            0.1 + length * 0.001 - 0.001
        )
    finally:
        policy.close()


@pytest.mark.parametrize("dt,count", [(0.02, 10), (1 / 30, 6), (0.04, 5)])
def test_dream1_full_chunk_control_rate_preserves_plan_duration(
    model, dt, count
):
    policy = full_chunk_policy(PlanClient(), model)
    obs = observation(dt=dt)
    returned = []
    try:
        for _ in range(8):
            actions = policy.act_sequence(obs)
            assert len(actions) == count
            returned.extend(actions)
            obs = after_actions(obs, actions)
        assert len(returned) * dt == pytest.approx(1.6)
        assert returned[-1]["values"][0, 0] == pytest.approx(0.148)
    finally:
        policy.close()


@pytest.mark.parametrize(
    "mode,second_target", [("every_request", 0.105), ("full_chunk", 0.107)]
)
def test_dream1_replan_mode_second_request_selects_expected_prediction(
    model, mode, second_target
):
    policy = Dream1Policy(
        Dream1PolicyCfg(urdf=str(model.urdf), replan_mode=mode),
        client_factory=lambda _: PlanClient(),
    )
    obs = observation(dt=1 / 30)
    try:
        obs = after_actions(obs, policy.act_sequence(obs))
        assert policy.act_sequence(obs)[0]["values"][0, 0] == pytest.approx(
            second_target
        )
    finally:
        policy.close()


def test_dream1_urdf_only_yaml_continues_original_plan(model, tmp_path):
    from impolicyhub.policy.dream1.main import load_policy_config

    config = tmp_path / "model.yaml"
    config.write_text(f"urdf: {model.urdf.name}\n")
    policy = Dream1Policy(
        load_policy_config(config), client_factory=lambda _: PlanClient()
    )
    obs = observation(dt=1 / 30)
    try:
        obs = after_actions(obs, policy.act_sequence(obs))
        assert policy.act_sequence(obs)[0]["values"][0, 0] == pytest.approx(
            0.107
        )
    finally:
        policy.close()


@pytest.mark.parametrize("failure", ["upstream", "nan", "unsafe_tail"])
def test_dream1_full_chunk_inference_failure_discards_plan_until_reset(
    model, failure
):
    client = PlanClient()
    policy = full_chunk_policy(client, model)
    obs = observation(dt=1 / 30)
    try:
        obs = after_actions(obs, policy.act_sequence(obs))
        client.failure = failure == "upstream"
        client.invalid = failure
        with pytest.raises(RuntimeError, match="reset required"):
            policy.act_sequence(obs)
        client.failure = False
        client.invalid = None
        with pytest.raises(RuntimeError, match="unavailable"):
            policy.act_sequence(obs)
        policy.reset()
        restarted = policy.act_sequence(observation(dt=1 / 30))
        assert restarted[0]["values"][0, 0] == pytest.approx(0.101)
    finally:
        policy.close()


@pytest.mark.parametrize("change", ["dt", "timestamp", "measured"])
def test_dream1_full_chunk_execution_mismatch_rejects_before_cloud(
    model, change
):
    client = PlanClient()
    policy = full_chunk_policy(client, model)
    obs = observation(dt=1 / 30)
    try:
        obs = after_actions(obs, policy.act_sequence(obs))
        if change == "dt":
            obs["control_dt_s"] = 0.02
        elif change == "timestamp":
            obs["timestamp_s"] += 0.1
        else:
            obs["manipulators"]["left"]["joint_position"][0, 0] += 1.2
        with pytest.raises(RuntimeError, match="reset required"):
            policy.act_sequence(obs)
        assert len(client.snapshots) == 1
    finally:
        policy.close()


def test_dream1_full_chunk_act_consumes_one_step_without_skipping(model):
    policy = full_chunk_policy(PlanClient(), model)
    obs = observation(dt=1 / 30)
    returned = []
    try:
        for single in (True, False, True):
            actions = [policy.act(obs)] if single else policy.act_sequence(obs)
            returned.extend(actions)
            obs = after_actions(obs, actions)
        np.testing.assert_allclose(
            [a["values"][0, 0] for a in returned],
            0.1 + 0.001 * np.arange(1, 9),
            atol=1e-7,
        )
    finally:
        policy.close()


def test_dream1_full_chunk_reset_preserves_other_session_plan(model):
    a = full_chunk_policy(PlanClient(), model)
    b = full_chunk_policy(PlanClient(), model)
    obs = observation(dt=1 / 30)
    try:
        a.act_sequence(obs)
        b_obs = after_actions(obs, b.act_sequence(obs))
        a.reset()
        assert a.act_sequence(obs)[0]["values"][0, 0] == pytest.approx(0.101)
        assert b.act_sequence(b_obs)[0]["values"][0, 0] == pytest.approx(0.107)
    finally:
        a.close()
        b.close()


def test_dream1_full_chunk_close_rejects_pending_plan_dispatch(model):
    client = PlanClient()
    policy = full_chunk_policy(client, model)
    obs = observation(dt=1 / 30)
    obs = after_actions(obs, policy.act_sequence(obs))
    policy.close()
    with pytest.raises(RuntimeError, match="unavailable"):
        policy.act_sequence(obs)
    assert client.closed


def test_dream1_full_chunk_returned_value_mutation_preserves_pending_plan(
    model,
):
    policy = full_chunk_policy(PlanClient(), model)
    obs = observation(dt=1 / 30)
    try:
        first = policy.act_sequence(obs)
        obs = after_actions(obs, first)
        first[-1]["values"][:] = 100
        first[-1]["joint_names"].clear()
        second = policy.act_sequence(obs)
        assert second[0]["values"][0, 0] == pytest.approx(0.107)
    finally:
        policy.close()


def test_dream1_full_chunk_continuation_logs_source_and_ignored_prediction(
    model, caplog
):
    policy = full_chunk_policy(PlanClient(), model)
    obs = observation(dt=1 / 30)
    try:
        obs = after_actions(obs, policy.act_sequence(obs))
        with caplog.at_level(logging.INFO):
            policy.act_sequence(obs)
        assert (
            "source_request=1 adopted=False ignored_prediction=True "
            "offset=6 steps=6 remaining_steps=36 total_steps=48"
        ) in caplog.text
    finally:
        policy.close()


@pytest.mark.parametrize("mode", [None, True, "unknown"])
def test_dream1_replan_mode_invalid_value_rejects_configuration(mode):
    with pytest.raises(ValueError, match="replan_mode"):
        Dream1PolicyCfg(replan_mode=mode)


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("column", range(8))
@pytest.mark.parametrize("direction", [-1, 1])
def test_dream1_full_chunk_tracking_lag_bridges_without_losing_waypoints(
    model, side, column, direction
):
    policy = full_chunk_policy(PlanClient(), model)
    opening = 0.4
    if column >= 6:
        # Leave enough legal travel for the finger's 1 m/s URDF limit.
        opening = 0.1 if direction * (1 if column == 6 else -1) > 0 else 0.9
    obs = observation(dt=1 / 30, opening=opening)
    try:
        first = policy.act_sequence(obs)
        obs = after_actions(obs, first)
        offset = 0 if side == "left" else 8
        target = first[-1]["values"][0, offset + column]
        if column == 0:
            target += 0.001
        # 1.057 times the allowed single-step displacement, matching the
        # real failure ratio, for every arm and finger joint in both arms.
        obs["manipulators"][side]["joint_position"][0, column] = (
            target
            + direction * model.velocity[offset + column] / 30 * 1.05701804
        )
        returned = list(first)
        while len(returned) < 49:
            measured = policy.adapter.decode(obs).measured
            actions = policy.act_sequence(obs)
            model.validate_trajectory(
                np.concatenate([a["values"] for a in actions]),
                measured,
                obs["control_dt_s"],
            )
            returned.extend(actions)
            obs = after_actions(obs, actions)
        original = returned[:6] + returned[7:]
        np.testing.assert_allclose(
            [a["values"][0, 0] for a in original],
            0.1 + 0.001 * np.arange(1, 49),
            atol=1e-7,
        )
        assert policy.act_sequence(obs)[0]["values"][0, 0] == pytest.approx(
            0.147
        )
    finally:
        policy.close()


@pytest.mark.parametrize("dt", [0.02, 1 / 30, 0.04])
def test_dream1_full_chunk_progressing_lag_exceeds_old_budget_without_stop(
    model, dt, caplog
):
    policy = full_chunk_policy(PlanClient(200), model)
    obs = observation(dt=dt)
    try:
        obs = after_actions(obs, policy.act_sequence(obs))
        for _ in range(12):
            obs["manipulators"]["left"]["joint_position"][0, 0] -= (
                model.velocity[0] * dt + 0.001
            )
            obs = after_actions(obs, policy.act_sequence(obs))
        inserted = sum(
            int(n) for n in re.findall(r"added_steps=(\d+)", caplog.text)
        )
        assert inserted * dt > 0.2
        assert "Dream1 failure" not in caplog.text
    finally:
        policy.close()


def test_dream1_full_chunk_excess_tracking_error_stops_before_cloud(model):
    client = PlanClient()
    policy = full_chunk_policy(client, model, tracking_max_error_rad=0.1)
    obs = observation(dt=1 / 30)
    try:
        obs = after_actions(obs, policy.act_sequence(obs))
        obs["manipulators"]["right"]["joint_position"][0, 2] += 0.106
        with pytest.raises(RuntimeError, match="reset required"):
            policy.act_sequence(obs)
        assert len(client.snapshots) == 1
    finally:
        policy.close()


@pytest.mark.parametrize(
    "field,maximum",
    [
        ("tracking_stall_s", 10),
        ("tracking_max_error_rad", 1),
        ("tracking_max_error_m", 0.05),
    ],
)
@pytest.mark.parametrize("bad", [True, 0, -0.1, float("nan"), "too_large"])
def test_dream1_tracking_invalid_value_rejects_configuration(
    field, maximum, bad
):
    with pytest.raises(ValueError):
        Dream1PolicyCfg(**{field: maximum + 1 if bad == "too_large" else bad})


@pytest.mark.parametrize("length", [6, 48])
def test_dream1_full_chunk_frozen_joint_stops_across_plan_replacements(
    model, length, caplog
):
    # A six-step batch requests more motion than the stall error threshold.
    client = PlanClient(length, step_delta=0.006)
    policy = full_chunk_policy(client, model, tracking_stall_s=0.6)
    obs = observation(dt=1 / 30)
    try:
        for _ in range(3):
            # Time advances but the measured robot does not follow commands.
            actions = policy.act_sequence(obs)
            obs["timestamp_s"] += len(actions) * obs["control_dt_s"]
        with pytest.raises(RuntimeError, match="reset required"):
            policy.act_sequence(obs)
        assert '"reason": "tracking_stall"' in caplog.text
        with pytest.raises(RuntimeError, match="unavailable"):
            policy.act_sequence(obs)
        policy.reset()
        assert policy.act_sequence(observation(dt=1 / 30))
    finally:
        policy.close()
