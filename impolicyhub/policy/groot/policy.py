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
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""GR00T action chunks backed by a shared inference worker."""

from collections import deque
from copy import deepcopy
from typing import Any, Protocol
from uuid import uuid4

import numpy as np

from impolicyhub.policy.groot.adapter import GrootAdapter
from impolicyhub.server.policy import BasePolicy
from impolicyhub.server.types import (
    ActionLayout,
    JointAction,
    Observation,
)


class Backend(Protocol):
    """Worker operations needed by one inference session."""

    def open_session(self, session: str) -> None: ...

    def infer(
        self, session: str, observation: dict[str, Any]
    ) -> dict[str, np.ndarray]: ...

    def close_session(self, session: str) -> None: ...


class GrootPolicy(BasePolicy):
    """Serve absolute targets and keep any pending actions session-local."""

    def __init__(self, adapter: GrootAdapter, backend: Backend) -> None:
        self._adapter = adapter
        self._backend = backend
        self._session = uuid4().hex
        self._layout: ActionLayout | None = None
        self._pending: deque[JointAction] = deque()
        self._closed = False
        backend.open_session(self._session)

    def reset(self) -> None:
        """Clear pending actions without touching other sessions or weights."""
        self._layout = None
        self._pending.clear()

    def close(self) -> None:
        """Clear this policy and release its worker-side RNG state."""
        if not self._closed:
            self._closed = True
            self.reset()
            self._backend.close_session(self._session)

    def act(self, obs: Observation) -> JointAction:
        """Consume the next action or infer a new chunk if none is pending."""
        if not self._pending:
            self._pending.extend(self.act_sequence(obs))
        else:
            self._bind_layout(obs)
        return self._pending.popleft()

    def act_sequence(self, obs: Observation) -> list[JointAction]:
        """Discard cached actions and return a freshly inferred chunk."""
        self._pending.clear()
        self._bind_layout(obs)
        model_input = self._adapter.build_model_input(obs)
        targets = self._backend.infer(self._session, model_input)
        return self._adapter.build_action_sequence(targets, obs)

    def _bind_layout(self, obs: Observation) -> None:
        if self._closed:
            raise RuntimeError("GR00T session is closed")
        self._adapter.validate_layout(obs)
        layout = obs["action_layout"]
        if self._layout is None:
            self._layout = deepcopy(layout)
        elif self._layout != layout:
            raise ValueError("GR00T action layout changed within an episode")
