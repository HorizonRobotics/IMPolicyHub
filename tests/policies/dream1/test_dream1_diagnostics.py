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

"""Numeric-only evidence from public policy output and log boundaries."""

import json
import logging

import numpy as np
import pytest
from test_dream1_adapter import (
    hold_output,
    model as model,
    observation,
)
from test_dream1_full_chunk import PlanClient, after_actions

from impolicyhub.policy.dream1.adapter import Dream1Adapter
from impolicyhub.policy.dream1.diagnostics import motion_evidence
from impolicyhub.policy.dream1.policy import (
    Dream1Policy,
    Dream1PolicyCfg,
)


def test_dream1_motion_evidence_raw_head_stays_distinct_from_solved_tcp(model):
    adapter = Dream1Adapter(model)
    decoded = adapter.decode(observation())
    output = hold_output(decoded)
    output["per_key"] = {
        "action.left_eef_xyz": [[0.1, 0.2, 0.3]] * 48,
        "action.left_eef_rot6": [[1, 0, 0, 0, 1, 0]] * 48,
        "action.left_grip": [[0.4]] * 48,
        "unknown_secret": "never-log-this-secret",
    }
    output["credentials"] = "never-log-this-secret"
    evidence = motion_evidence(
        output, decoded, adapter.actions(output, decoded), model
    )
    assert evidence["sides"]["left"]["cloud_raw"]["xyz_m"] == (
        [[0.1, 0.2, 0.3]] * 48
    )
    np.testing.assert_allclose(
        evidence["sides"]["left"]["sdk_solved"]["tcp"]["xyz_m"][0],
        model.fk(decoded.measured[:6])[:3, 3],
    )
    assert "never-log-this-secret" not in json.dumps(evidence, allow_nan=False)


@pytest.mark.parametrize("bad", [None, "secret-value", [[float("nan")] * 3]])
def test_dream1_motion_evidence_invalid_raw_field_is_not_fabricated(
    model, bad
):
    adapter = Dream1Adapter(model)
    decoded = adapter.decode(observation())
    output = hold_output(decoded)
    output["per_key"] = {"action.left_eef_xyz": bad}
    evidence = motion_evidence(
        output, decoded, adapter.actions(output, decoded), model
    )
    assert evidence["sides"]["left"]["cloud_raw"]["xyz_m"] is None


@pytest.mark.parametrize("enabled", [False, True])
def test_dream1_policy_motion_logging_requires_explicit_opt_in(
    model, caplog, enabled
):
    policy = Dream1Policy(
        Dream1PolicyCfg(urdf=str(model.urdf), motion_diagnostics=enabled),
        client_factory=lambda _: PlanClient(),
    )
    try:
        with caplog.at_level(logging.INFO):
            policy.act_sequence(observation())
        assert ("Dream1 motion " in caplog.text) is enabled
    finally:
        policy.close()


def test_dream1_motion_logging_cached_plan_identifies_ignored_prediction(
    model, caplog
):
    policy = Dream1Policy(
        Dream1PolicyCfg(
            urdf=str(model.urdf),
            replan_mode="full_chunk",
            motion_diagnostics=True,
        ),
        client_factory=lambda _: PlanClient(),
    )
    obs = observation(dt=1 / 30)
    try:
        with caplog.at_level(logging.INFO):
            obs = after_actions(obs, policy.act_sequence(obs))
            policy.act_sequence(obs)
        messages = [
            r.getMessage()
            for r in caplog.records
            if r.getMessage().startswith("Dream1 motion ")
        ]
        evidence = json.loads(messages[-1].split("evidence=", 1)[1])
        assert (
            evidence["plan_source_request"],
            evidence["prediction_adopted"],
            evidence["plan_offset"],
        ) == (1, False, 6)
    finally:
        policy.close()
