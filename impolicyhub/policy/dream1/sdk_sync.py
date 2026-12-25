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

"""Instance-local compatibility for exactly the pinned synchronous SDK.

All private SDK access is isolated here. Official FK, EEF filtering and bounded
IK remain intact. No site-packages edits or process-wide monkeypatches.
"""

from importlib.metadata import version

from dream import DreamClient
from dream.client import PolicyClient
from dream.client_ik import POSE_KEYS, ClientIK
from dream.smoothing import SeamSmoother
from dream.transport import Transport

SDK_VERSIONS = {"dreamlabs": "1.0.23", "dreamlabs-client": "1.0.14"}


def check_sdk_versions() -> None:
    """Refuse SDK changes before model discovery or inference."""
    for package, expected in SDK_VERSIONS.items():
        if version(package) != expected:
            raise RuntimeError(f"Dream1 requires {package}=={expected}")


class SyncIKSmoother(SeamSmoother):
    """No post-IK joint rewrite, RTT row skipping or old-plan takeover."""

    def takeover_history(self, key, shape, pose, rtt_s, commanded):
        return None

    def smooth(self, observation, action, sent_s, rtt_s, commanded=None):
        return action


def install_sync_ik(client: DreamClient) -> None:
    """Guard the expected pipeline and adapt only this unused client."""
    check_sdk_versions()
    if (
        type(client) is not DreamClient
        or type(client._policy) is not PolicyClient
    ):
        raise RuntimeError("Unexpected Dream1 client pipeline")
    policy = client._policy
    ik, source = policy._ik, policy._smoother
    if (
        type(ik) is not ClientIK
        or ik.head != "eef"
        or ik.joints != {"q_l_chunk": 6, "q_r_chunk": 6}
        or ik.reach
        or ik.region
        or policy._body is not None
        or ik._serve.seam_blend_ticks != 0
        or ik._serve.smooth_window != 0
        or type(source) is not SeamSmoother
        or source._pose_keys != POSE_KEYS
        or source._fence is not None
        or source._previous
        or policy._session_id is not None
        or type(policy._transport) is not Transport
        or client._recording is not None
    ):
        raise RuntimeError("Unexpected or already-running Dream1 IK pipeline")
    policy._smoother = SyncIKSmoother(source._action_hz, pose_keys=POSE_KEYS)
    # Leave Transport untouched: retain the pinned SDK's keep-alive reuse and
    # single reconnect/retry on _StaleConnectionError, not an outer retry loop.
