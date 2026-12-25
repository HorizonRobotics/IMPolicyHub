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

"""Connection-local DreamClient, image history and cloud session."""

from __future__ import annotations
import copy
import json
import logging
import math
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from uuid import uuid4

import numpy as np

from impolicyhub.policy.dream1.adapter import (
    Dream1Adapter,
    DreamObservation,
    finite_time,
)
from impolicyhub.policy.dream1.diagnostics import motion_evidence
from impolicyhub.policy.dream1.kinematics import (
    PiperKinematics,
    TrajectoryValidationError,
)
from impolicyhub.policy.dream1.tracking import TrackingGuard
from impolicyhub.server.policy import BasePolicy
from impolicyhub.server.types import JointAction, Observation

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Dream1PolicyCfg:
    """Local execution settings; credentials belong to the official SDK."""

    checkpoint: str = "dreamlabs/dream-1-beta"
    urdf: str | None = None
    execution_s: float = 0.2
    timeout_ms: int = 15000
    ik_solve: str = "tick"
    replan_mode: str = "every_request"
    tracking_stall_s: float = 1.0
    tracking_max_error_rad: float = 0.5
    tracking_max_error_m: float = 0.05
    motion_diagnostics: bool = False
    tool_frame: str = "policyhub"
    session_expiry_retries: int = 2

    def __post_init__(self):
        if self.tool_frame not in ("urdf", "policyhub"):
            raise ValueError("Dream1 tool_frame must be urdf or policyhub")
        if type(self.motion_diagnostics) is not bool:
            raise ValueError("Dream1 motion_diagnostics must be boolean")
        if not isinstance(self.checkpoint, str) or not self.checkpoint.strip():
            raise ValueError("Dream1 requires an explicit checkpoint ID")
        finite_time(self.execution_s, positive=True)
        for value, maximum in (
            (self.tracking_stall_s, 10.0),
            (self.tracking_max_error_rad, 1.0),
            (self.tracking_max_error_m, 0.05),
        ):
            finite_time(value, positive=True)
            if value > maximum:
                raise ValueError("Dream1 tracking guard bound is too large")
        if self.execution_s > 10:
            raise ValueError(
                "Dream1 execution horizon must not exceed 10 seconds"
            )
        if (
            type(self.timeout_ms) is not int
            or not 1 <= self.timeout_ms <= 25000
        ):
            raise ValueError("Dream1 timeout_ms must be in [1,25000]")
        if (
            type(self.session_expiry_retries) is not int
            or not 0 <= self.session_expiry_retries <= 2
        ):
            raise ValueError("Dream1 session_expiry_retries must be in [0,2]")
        if self.ik_solve not in ("tick", "traj"):
            raise ValueError("Dream1 ik_solve must be tick or traj")
        if self.replan_mode not in ("every_request", "full_chunk"):
            raise ValueError(
                "Dream1 replan_mode must be every_request or full_chunk"
            )


@dataclass
class _ActionPlan:
    """One validated control-rate trajectory owned by one connection."""

    actions: list[JointAction]
    timestamp_s: float
    control_dt_s: float
    source_request: int
    offset: int = 0
    bridge_steps: int = 0


def sdk_configuration(cfg: Dream1PolicyCfg, arm_file: Path) -> dict:
    """Build the pinned SDK's local strict shape contract."""
    parts, offset = {}, 0
    for side in ("right", "left"):
        for name, width in (
            ("arm", 6),
            ("grip", 1),
            ("eef_xyz", 3),
            ("eef_rot6", 6),
        ):
            parts[f"{side}_{name}"] = [offset, offset + width]
            offset += width
    return {
        "checkpoint": cfg.checkpoint,
        "robot": "other_embodiment",
        "strict": True,
        "embodiment": {
            "state": parts,
            "action": dict(parts),
            "video": {
                role: f"observation.images.{role}"
                for role in ("overhead", "wrist_l", "wrist_r")
            },
        },
        "ik": {"arm": str(arm_file), "head": "eef", "solve": cfg.ik_solve},
        "action_hz": 30.0,
        "obs_window": 9,
        "obs_fps": 5.0,
        "timeout_ms": cfg.timeout_ms,
        "_record": False,
    }


def create_dream_client(config: dict):
    """Create the official client with instance-local synchronous semantics."""
    from dream import DreamClient

    from impolicyhub.policy.dream1.sdk_sync import (
        check_sdk_versions,
        install_sync_ik,
    )

    check_sdk_versions()
    client = DreamClient()
    try:
        client.policy(config)
        install_sync_ik(client)
    except Exception:
        client.close()
        raise
    return client


def _is_expired_session(error: Exception) -> bool:
    # The SDK is optional when an offline client is injected.
    try:
        from dream.errors import DreamSessionExpired
    except ImportError:
        return False
    return isinstance(error, DreamSessionExpired) and error.reason == "expired"


class Dream1Policy(BasePolicy):
    """Synchronous inference with optional full-chunk segmented execution.

    Every accepted request performs fresh inference. Full-chunk mode keeps
    executing its adopted plan until exhausted, ignoring intermediate valid
    predictions. Unrecovered inference or safety failures require reset.
    """

    def __init__(self, cfg: Dream1PolicyCfg, *, client_factory=None):
        self.cfg = cfg
        self.adapter = Dream1Adapter(
            PiperKinematics(cfg.urdf, tool_frame=cfg.tool_frame)
        )
        self._temporary = TemporaryDirectory(prefix="orchard-dream1-")
        arm_file = Path(self._temporary.name) / "arm.json"
        arm_file.write_text(
            json.dumps(self.adapter.kinematics.arm_description()),
            encoding="utf-8",
        )
        self._lock = Lock()
        self._closed = False
        self._failed = False
        self._layout = None
        self._instruction = None
        self._timestamp = None
        self._last_inference_completed_at: float | None = None
        self._plan: _ActionPlan | None = None
        self._tracking = TrackingGuard(
            stall_s=cfg.tracking_stall_s,
            arm_error_rad=cfg.tracking_max_error_rad,
            finger_error_m=cfg.tracking_max_error_m,
        )
        self._session_tag = uuid4().hex[:12]
        self._request_index = 0
        started = time.perf_counter()
        try:
            self.client = (client_factory or create_dream_client)(
                sdk_configuration(cfg, arm_file)
            )
        except Exception as error:
            self._log_failure("initialize", error, started)
            self._temporary.cleanup()
            raise RuntimeError(
                "Dream1 initialization failed; check local SDK/config"
            ) from None

    def _log_failure(
        self,
        stage: str,
        error: Exception,
        started: float,
        decoded: DreamObservation | None = None,
    ) -> None:
        # Never log str(error), exc_info, source lines or frame locals: SDK
        # errors may contain credentials, endpoints, prompts or raw replies.
        # File/function/line locations still identify the failing SDK check.
        source = [
            f"{Path(frame.filename).name}:{frame.lineno}:{frame.name}"
            for frame in traceback.extract_tb(error.__traceback__)[-6:]
        ]
        diagnostics = {}
        if type(error) is TrajectoryValidationError:
            diagnostics = {"reason": error.reason, **error.details}
        LOGGER.error(
            "Dream1 failure session=%s request=%d stage=%s "
            "elapsed_s=%.3f timestamp_s=%s control_dt_s=%s "
            "error_type=%s source=%s diagnostics=%s",
            self._session_tag,
            self._request_index,
            stage,
            time.perf_counter() - started,
            decoded.timestamp_s if decoded is not None else None,
            decoded.control_dt_s if decoded is not None else None,
            type(error).__name__,
            json.dumps(source),
            json.dumps(diagnostics, sort_keys=True),
        )

    def act(self, obs: Observation) -> JointAction:
        return self._request_actions(obs, single_step=True)[0]

    def act_sequence(self, obs: Observation) -> list[JointAction]:
        return self._request_actions(obs)

    def _check_pending_plan(self, decoded: DreamObservation) -> None:
        plan = self._plan
        if plan is None or plan.offset >= len(plan.actions):
            return
        expected_stamp = plan.timestamp_s + plan.offset * plan.control_dt_s
        if not math.isclose(
            decoded.control_dt_s,
            plan.control_dt_s,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ) or not math.isclose(
            decoded.timestamp_s, expected_stamp, rel_tol=0, abs_tol=1e-6
        ):
            raise TrajectoryValidationError(
                "Cached plan requires unchanged dt and all delivered steps",
                reason="cached_plan_timing",
                expected_timestamp_s=expected_stamp,
                timestamp_s=decoded.timestamp_s,
                expected_control_dt_s=plan.control_dt_s,
                control_dt_s=decoded.control_dt_s,
            )
        self._tracking.validate_error(
            decoded.measured,
            plan.actions[plan.offset]["values"][0],
            origin="next_cached_target",
        )
        try:
            self.adapter.kinematics.validate_trajectory(
                [a["values"][0] for a in plan.actions[plan.offset :]],
                decoded.measured,
                decoded.control_dt_s,
            )
        except TrajectoryValidationError as error:
            error.details["trajectory"] = "cached_remaining"
            if error.reason != "velocity_limit" or error.details["row"] != 0:
                raise
            self._bridge_pending_plan(plan, decoded)

    def _bridge_pending_plan(
        self, plan: _ActionPlan, decoded: DreamObservation
    ) -> None:
        """Retime the retained first transition from latest measured state."""
        model = self.adapter.kinematics
        remaining = np.concatenate(
            [a["values"] for a in plan.actions[plan.offset :]]
        )
        # Only the measured-to-target boundary may be repaired. Never hide
        # an invalid cached waypoint or internal velocity violation.
        if len(remaining) > 1:
            model.validate_trajectory(
                remaining[1:], remaining[0], decoded.control_dt_s
            )
        error = self._tracking.validate_error(
            decoded.measured, remaining[0], origin="next_cached_target"
        )
        ratios = error / (model.velocity * decoded.control_dt_s)
        intervals = max(2, math.ceil(float(np.max(ratios))))
        extra_steps = intervals - 1
        if intervals > 10000:
            raise TrajectoryValidationError(
                "Cached transition exceeds maximum control-rate row count",
                reason="tracking_bridge_horizon",
                trajectory="cached_remaining",
                added_steps=extra_steps,
                dt_s=decoded.control_dt_s,
            )
        bridge = np.linspace(decoded.measured, remaining[0], intervals + 1)[
            1:-1
        ].astype(np.float32)
        model.validate_trajectory(
            np.concatenate([bridge, remaining]),
            decoded.measured,
            decoded.control_dt_s,
        )
        template = plan.actions[plan.offset]
        inserted: list[JointAction] = [
            {"joint_names": list(template["joint_names"]), "values": row[None]}
            for row in bridge
        ]
        plan.actions[plan.offset : plan.offset] = inserted
        plan.bridge_steps += extra_steps
        LOGGER.warning(
            "Dream1 plan bridge session=%s request=%d source_request=%d "
            "added_steps=%d cumulative_steps=%d delay_s=%.6f "
            "max_required_speed_ratio=%.6f",
            self._session_tag,
            self._request_index,
            plan.source_request,
            extra_steps,
            plan.bridge_steps,
            plan.bridge_steps * decoded.control_dt_s,
            float(np.max(ratios)),
        )

    def _select_plan_actions(
        self,
        predicted: list[JointAction],
        decoded: DreamObservation,
        *,
        single_step: bool,
    ) -> list[JointAction]:
        count = int(
            math.floor(self.cfg.execution_s / decoded.control_dt_s + 1e-9)
        )
        if not 1 <= count <= 10000:
            raise TrajectoryValidationError(
                "Dispatch horizon must contain 1..10000 control steps",
                reason="execution_horizon",
                steps=count,
                dt_s=decoded.control_dt_s,
                execution_s=self.cfg.execution_s,
            )
        plan = self._plan
        adopted = plan is None or plan.offset == len(plan.actions)
        if adopted:
            plan = _ActionPlan(
                predicted,
                decoded.timestamp_s,
                decoded.control_dt_s,
                self._request_index,
            )
        if plan is None:
            raise RuntimeError("Dream1 plan selection failed")
        offset = plan.offset
        stop = min(offset + (1 if single_step else count), len(plan.actions))
        actions = copy.deepcopy(plan.actions[offset:stop])
        self.adapter.kinematics.validate_trajectory(
            [a["values"][0] for a in actions],
            decoded.measured,
            decoded.control_dt_s,
        )
        LOGGER.info(
            "Dream1 plan session=%s request=%d mode=full_chunk "
            "source_request=%d adopted=%s ignored_prediction=%s "
            "offset=%d steps=%d remaining_steps=%d total_steps=%d",
            self._session_tag,
            self._request_index,
            plan.source_request,
            adopted,
            not adopted,
            offset,
            len(actions),
            len(plan.actions) - stop,
            len(plan.actions),
        )
        plan.offset = stop
        self._plan = plan
        return actions

    def _get_action_with_session_recovery(self, timestamp_s: float) -> dict:
        retry_limit = self.cfg.session_expiry_retries
        retries = 0
        while True:
            try:
                output = self.client.get_action()
            except Exception as error:
                if retries >= retry_limit or not _is_expired_session(error):
                    raise
                # The SDK has already adopted the replacement session.
                # Retry with the same window, without resetting the plan.
                retries += 1
                LOGGER.warning(
                    "Dream1 session expired session=%s request=%d "
                    "timestamp_s=%.6f retry=%d/%d; retrying on new session",
                    self._session_tag,
                    self._request_index,
                    timestamp_s,
                    retries,
                    retry_limit,
                )
            else:
                if retries:
                    LOGGER.info(
                        "Dream1 session recovery returned "
                        "session=%s request=%d retry=%d/%d",
                        self._session_tag,
                        self._request_index,
                        retries,
                        retry_limit,
                    )
                return output

    def _request_actions(
        self, obs: Observation, *, single_step: bool = False
    ) -> list[JointAction]:
        with self._lock:
            if self._closed or self._failed:
                raise RuntimeError(
                    "Dream1 session unavailable; reset or reconnect"
                )
            self._request_index += 1
            started = time.perf_counter()
            try:
                decoded = self.adapter.decode(obs)
            except Exception as error:
                self._log_failure("observation_decode", error, started)
                raise ValueError(
                    "Dream1 observation validation failed"
                ) from None
            if (
                self._layout is not None
                and self._layout != obs["action_layout"]
            ):
                raise ValueError(
                    "Dream1 action layout changed; reset required"
                )
            if (
                self._instruction is not None
                and self._instruction != obs["instruction"]
            ):
                raise ValueError("Dream1 instruction changed; reset required")
            if (
                self._timestamp is not None
                and decoded.timestamp_s <= self._timestamp
            ):
                raise ValueError("Dream1 needs a newer simulator observation")
            stage = "sdk_set_observation"
            started = time.perf_counter()
            try:
                if self.cfg.replan_mode == "full_chunk":
                    stage = "tracking_validation"
                    metrics = self._tracking.check(
                        decoded.measured, decoded.timestamp_s
                    )
                    LOGGER.info(
                        "Dream1 tracking session=%s request=%d metrics=%s",
                        self._session_tag,
                        self._request_index,
                        json.dumps(metrics, sort_keys=True),
                    )
                    stage = "cached_action_validation"
                    self._check_pending_plan(decoded)
                stage = "sdk_set_observation"
                self.client.set_observation(
                    decoded.frames,
                    decoded.state,
                    timestamp=decoded.timestamp_s,
                )
                stage = "sdk_get_action"
                started = time.perf_counter()
                wall_gap_s = (
                    started - self._last_inference_completed_at
                    if self._last_inference_completed_at is not None
                    else None
                )
                sim_gap_s = (
                    decoded.timestamp_s - self._timestamp
                    if self._timestamp is not None
                    else None
                )
                LOGGER.info(
                    "Dream1 request session=%s request=%d stage=%s started "
                    "timestamp_s=%.6f control_dt_s=%.9g "
                    "wall_gap_s=%s sim_gap_s=%s execution_limit_s=%.6f",
                    self._session_tag,
                    self._request_index,
                    stage,
                    decoded.timestamp_s,
                    decoded.control_dt_s,
                    round(wall_gap_s, 6) if wall_gap_s is not None else None,
                    round(sim_gap_s, 6) if sim_gap_s is not None else None,
                    self.cfg.execution_s,
                )
                output = self._get_action_with_session_recovery(
                    decoded.timestamp_s
                )
                inference_completed_at = time.perf_counter()
                LOGGER.info(
                    "Dream1 request session=%s request=%d stage=%s completed "
                    "elapsed_s=%.3f",
                    self._session_tag,
                    self._request_index,
                    stage,
                    inference_completed_at - started,
                )
                stage = "action_conversion"
                started = time.perf_counter()
                actions = self.adapter.actions(
                    output,
                    decoded,
                    None
                    if self.cfg.replan_mode == "full_chunk"
                    else self.cfg.execution_s,
                )
                if self.cfg.replan_mode == "full_chunk":
                    stage = "plan_dispatch"
                    actions = self._select_plan_actions(
                        actions, decoded, single_step=single_step
                    )
                    stage = "action_conversion"
                elif single_step:
                    actions = actions[:1]
                if self.cfg.motion_diagnostics:
                    stage = "motion_diagnostics"
                    evidence = motion_evidence(
                        output, decoded, actions, self.adapter.kinematics
                    )
                    source = (
                        self._plan.source_request
                        if self._plan is not None
                        else self._request_index
                    )
                    evidence.update(
                        plan_source_request=source,
                        prediction_adopted=source == self._request_index,
                        plan_offset=(
                            self._plan.offset - len(actions)
                            if self._plan is not None
                            else 0
                        ),
                    )
                    LOGGER.info(
                        "Dream1 motion session=%s request=%d evidence=%s",
                        self._session_tag,
                        self._request_index,
                        json.dumps(evidence, allow_nan=False),
                    )
                    stage = "action_conversion"
            except Exception as error:
                self._failed = True
                self._plan = None
                self._tracking.reset()
                self._log_failure(stage, error, started, decoded)
                raise RuntimeError(
                    "Dream1 inference or trajectory validation failed; "
                    "reset required"
                ) from None
            LOGGER.info(
                "Dream1 request session=%s request=%d stage=%s completed "
                "steps=%d execution_s=%.6f elapsed_s=%.3f",
                self._session_tag,
                self._request_index,
                stage,
                len(actions),
                len(actions) * decoded.control_dt_s,
                time.perf_counter() - started,
            )
            self._layout = copy.deepcopy(obs["action_layout"])
            self._instruction = obs["instruction"]
            self._timestamp = decoded.timestamp_s
            self._last_inference_completed_at = inference_completed_at
            if self.cfg.replan_mode == "full_chunk":
                self._tracking.record(
                    decoded.measured,
                    actions[-1]["values"][0],
                    decoded.timestamp_s,
                )
            return actions

    def reset(self) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("Dream1 session is closed")
            self._failed = True
            self._plan = None
            self._tracking.reset()
            started = time.perf_counter()
            try:
                self.client.reset_episode()
            except Exception as error:
                self._log_failure("reset", error, started)
                raise RuntimeError(
                    "Dream1 reset failed; reconnect required"
                ) from None
            self._layout = self._instruction = self._timestamp = None
            self._last_inference_completed_at = None
            self._failed = False

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._plan = None
            self._tracking.reset()
            started = time.perf_counter()
            try:
                self.client.close()
            except Exception as error:
                self._log_failure("close", error, started)
                raise RuntimeError("Dream1 close failed") from None
            finally:
                self._temporary.cleanup()
