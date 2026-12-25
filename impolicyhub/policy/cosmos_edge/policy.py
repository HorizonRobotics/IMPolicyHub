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

"""Session policy for the Cosmos3-Edge-Policy-DROID backend."""

from typing import Any, Protocol

from impolicyhub.policy.cosmos_edge.adapter import (
    ACTION_STEPS,
    build_request,
    decode_actions,
)
from impolicyhub.server import BasePolicy, JointAction, Observation


class CosmosEdgeBackend(Protocol):
    """Synchronous NVIDIA inference boundary."""

    def infer(self, obs: dict[str, Any], /) -> dict[str, Any]:
        """Predict the full Edge action chunk."""
        ...


class CosmosEdgePolicy(BasePolicy):
    """Share stateless inference while the simulator executes its own chunk."""

    def __init__(
        self, backend: CosmosEdgeBackend, action_steps: int = ACTION_STEPS
    ) -> None:
        if (
            type(action_steps) is not int
            or not 1 <= action_steps <= ACTION_STEPS
        ):
            raise ValueError(f"action_steps must be in [1, {ACTION_STEPS}]")
        self._backend = backend
        self._action_steps = action_steps

    def reset(self) -> None:
        """A fixed-seed, one-frame backend retains no episode state."""

    def act(self, obs: Observation) -> JointAction:
        """Predict one joint target from the supplied observation."""
        return self._predict(obs, steps=1)[0]

    def act_sequence(self, obs: Observation) -> list[JointAction]:
        """Predict a fresh action sequence from the supplied observation."""
        return self._predict(obs, steps=self._action_steps)

    def _predict(self, obs: Observation, steps: int) -> list[JointAction]:
        request, scale = build_request(obs)
        return decode_actions(self._backend.infer(request), scale, steps)
