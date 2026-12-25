# Dream1 / PiperX

Dream1 is a standalone model-side policy that uses RoboOrchard's binary
WebSocket protocol. Each connection, including each logical supervisor
session, has its own DreamClient, image history, and cloud session. This
integration supports one simulation environment with `dualarm_piperx`.
It does not use ROS, CAN, or hardware drivers, and does not modify the robot,
task, scene, or external URDF.

## Standalone installation

Run from the server project root. You need uv, access to the package index, and
read access to the external URDF. Create `.runtime/dream1.yaml` with your
PiperX path (the robot description is not bundled):

```yaml
urdf: /path/to/dualarm-piperx.urdf
```

Then install the policy and check the robot description locally:

```bash
dream1_dir=impolicyhub/policy/dream1
bash "$dream1_dir/setup.sh"
bash "$dream1_dir/start.sh" --model-yaml .runtime/dream1.yaml --check-kinematics
```

`setup.sh` uses `uv sync --python 3.12 --frozen` to create a local `.venv`
with `dreamlabs==1.0.23`, `dreamlabs-client==1.0.14`, their locked dependencies,
and an editable install of the local `impolicyhub` package. It does not
install the simulator package or change the Isaac environment. Do not commit
`.venv`. After changing dependencies, run `uv lock` and revalidate.
The lockfile uses the Alibaba Cloud PyPI mirror, and the build pins setuptools
to 80.9.0. If uv cannot download Python, provide a Python 3.12 interpreter
rather than using Isaac's Python. The startup script uses the local interpreter
and sets `JAX_PLATFORMS=cpu`; it does not install dependencies.

## Robot description and tool frame

Set `urdf` in the packaged `config.yaml` or pass an override file with
`--model-yaml`. The server resolves relative paths from the YAML file that
defines `urdf`. It does not read a URDF environment variable.

Overrides replace only the fields you specify. A file containing only `urdf`
keeps the packaged `replan_mode: full_chunk`. To replan on every request,
set `replan_mode: every_request` explicitly.

The two arms must have equivalent
six-joint kinematic chains and the same tool center point (TCP). The adapter
reads each arm's fixed `link6_tcp` joint. The current physical TCP has a
`[0, 0, 0.14]` m offset and identity rotation, distinct from the 0.10 m TCP
in the simulator profile.

The adapter generates a temporary SDK arm JSON that references the original
URDF and is removed when the session closes. It neither edits nor copies
the external URDF. The SDK generates its own mesh-free chain for solving.
This simulation description is not a hardware calibration certificate or
a collision safety guarantee.

Both `Dream1PolicyCfg()` and the packaged YAML default to `policyhub`, so
`--tool-frame policyhub` is not required. This convention rotates the SDK
tool X/Y axes by 180 degrees about the physical tool's approach axis (+Z).
For the current URDF, the SDK receives `approach=[0,0,1]` and
`jaw=[-1,0,0]`, matching the PolicyHub configuration on disk. The negative
X direction is an explicit convention, not a result inferred from the
finger joints. Use `--tool-frame urdf` or `tool_frame: urdf` in YAML to restore
the original URDF-based convention for comparison.

The chosen frame applies to both SDK input FK and output IK. It does not
change the physical `link6_tcp`, the 0.14 m offset, the joint limits, or the
URDF. Diagnostic TCP rotations use the chosen SDK frame and log
`tool_frame` and `physical_to_sdk_rotation` to distinguish it from the
physical link frame. This default is specific to the current PiperX
integration. It does not verify the deployed hardware configuration or
guarantee better task performance. Recheck the convention when replacing
the URDF.

## Cloud authorization and startup

The default tests and `--check-kinematics` do not contact the cloud. A normal
client connection triggers a read-only model metadata lookup. The first
action request uploads images, robot state, and the instruction and may
incur charges. Paid inference requires separate operator approval.

Use the SDK credentials file or the `DREAM_API_KEY` environment variable.
Do not place keys in YAML, command-line arguments, or Git. The SDK credentials
determine the Dream service URLs; these are separate from the local WebSocket
address. The default checkpoint is `dreamlabs/dream-1-beta`. Check which
models your account can run and override the checkpoint if needed.

Once authorized, start either a listener or a supervisor reverse connection:

```bash
bash "$dream1_dir/start.sh" --model-yaml .runtime/dream1.yaml \
  --host 0.0.0.0 --port 8765
bash "$dream1_dir/start.sh" --model-yaml .runtime/dream1.yaml \
  --supervisor-uri 'wss://GATEWAY/api/v1/sessions/SESSION/ws'
```

Older supervisors also require `--team-id` and `--evaluation-id` (or
`TEAM_ID` and `SESSION_ID`). Use `--checkpoint ID` to override the checkpoint
from YAML.

In addition to `checkpoint`, `urdf`, and `tool_frame`, the model accepts:

| Setting | Default and accepted values |
| --- | --- |
| `execution_s` | 0.2 s |
| `timeout_ms` | 15000 ms, at most 25000 ms |
| `session_expiry_retries` | `2`; integer from `0` (disabled) to `2` |
| `ik_solve` | `tick`; also accepts `traj` |
| `replan_mode` | `full_chunk` in the packaged YAML; `every_request` when constructing `Dream1PolicyCfg()` directly |
| `tracking_stall_s` | 1.0 s, in the range (0, 10] |
| `tracking_max_error_rad` | 0.5 rad, in the range (0, 1] |
| `tracking_max_error_m` | 0.05 m, in the range (0, 0.05] |

The adapter rejects SDK version or internal pipeline mismatches rather than
silently falling back.

Use the simulator's existing `ServerPolicy` with `remote_policy_type: null`
or `full`, the server's `host` and `port`, and a single-environment PiperX
task. No Dream-specific simulator policy class is needed. The evaluator
passes `timestamp_s=env.step_count * env.step_dt` and
`control_dt_s=env.step_dt` unchanged through the canonical input and
WebSocket. Custom clients must also provide both fields in seconds. Network
latency and wall-clock measurements are not substitutes.

## Observations and execution

- The camera mapping is `base` to `overhead`, `left_wrist` to `wrist_l`, and
  `right_wrist` to `wrist_r`. Each input is a uint8 RGB array of shape
  `[1,H,W,3]`, resized to 320 × 176 and encoded as JPEG at quality 85. There
  is no RGB/BGR swap, and depth, intrinsics, and camera poses are not needed.
- Each arm input includes six arm joint positions and two measured finger
  positions, which can be supplied separately in `gripper_position`.
  Joint values are ordered by name using the action layout. The model's
  gripper scale is not used as a physical opening. The Dream opening is
  `(joint7 - joint8) / 0.10`. A finite output opening `g` is clipped to
  `[0,1]` and decoded as `[0.05*g, -0.05*g]` m: negative values close the
  gripper and values above 1 open it fully. NaN and infinity are rejected.
  Clipping applies only to openings, not arm joints or the raw reply.
  Endpoint handling on input only corrects float32 normalization round-off.
- Each gripper is rate-limited independently, starting from the two
  measured finger positions. At each native 30 Hz step, the adapter
  intersects the position and velocity bounds for both fingers to produce
  a mirrored target (`joint8=-joint7`), then uses that target as the starting
  point for the next row. If there is no feasible intersection, it rejects
  the trajectory with `gripper_interval_empty` rather than clipping the
  fingers independently or relaxing URDF limits. This does not change the
  12 arm joint targets. Interpolation begins at the actual measured finger
  positions, even if slightly asymmetric, and transitions to the mirrored
  targets. The adapter does not extend the trajectory to make up for
  targets that the gripper could not reach within the allotted time.
- The adapter retains official FK, end-effector filtering, and bounded IK.
  It disables secondary post-IK joint filtering, RTT-based row skipping,
  and carryover from the previous SDK plan on this client instance only.
  It resamples the native 30 Hz trajectory from the latest measured state
  using `control_dt_s`. Each row contains named absolute targets as finite
  float32 values of shape `[1,16]`. Both the full native trajectory and the
  resampled prefix are checked against URDF position and velocity limits,
  including the transition from the measured state to the first row. Arm
  speeds are also capped at the SDK's 3 rad/s limit. Unsafe tails are not
  silently dropped.
- `act_sequence()` dispatches whole control steps up to the configured
  `execution_s` (0.2 s by default). It does not extend a short prediction
  or synthesize an action for a fraction of a control step. At
  `control_dt_s=1/30`, the usual batch is six steps; the client executes
  them before sending the next observation. In `every_request` mode, each
  request adopts the new prediction and dispatches its prefix. In
  `full_chunk` mode, the server dispatches the adopted trajectory in batches
  before adopting another prediction. `act()` also calls the SDK on each
  request, but consumes one control step without skipping the rest of the
  cached plan. Batch duration is configuration-driven, not adaptive, and
  does not guarantee that the cloud session will stay alive.
- The SDK image window holds up to nine frames per camera and samples at
  5 Hz from observations it actually receives. A request once per second
  does not provide a continuous 5 Hz image stream; frames captured between
  requests are not synthesized. There are no background keepalives or
  fallback to stale actions after errors.
  Additional record-only uploads are disabled. The pinned SDK still reuses
  its HTTP connection and can reconnect and resend once if the reused
  connection closes before an HTTP response status arrives. This does not
  reset the Dream session. A new-connection failure, timeout, or failed
  recovery is surfaced rather than retried in a loop.
- If the SDK reports `DreamSessionExpired(reason="expired")`, it has already
  adopted a replacement cloud session. The server can retry inference up to
  `session_expiry_retries` times using the same local image window and
  observation (at most three SDK calls with the default of two retries).
  It does not reset the episode or replace an active `full_chunk` plan.
  The old cloud context is not transferred. A timeout or any failure other
  than `expired` stops the attempt immediately without another retry.
- An unrecovered inference or trajectory validation failure locks the session
  until an explicit `reset()`. Reset clears the cached plan, image window, and
  timing, instruction, and layout history. Timestamps must increase within
  an episode; changing the instruction or layout requires a reset.
  Raw SDK errors are not sent to clients or exposed in application
  exceptions. `close()` clears the plan and releases the SDK session and
  temporary files.

## Full-chunk A/B comparison

Only change the model-side YAML; no simulator client or task changes are
needed:

```yaml
execution_s: 0.2
replan_mode: full_chunk  # Group B; use every_request for group A
tracking_stall_s: 1.0
tracking_max_error_rad: 0.5
tracking_max_error_m: 0.05
```

- Both modes pass fresh images and state to the SDK and run cloud inference
  on every request. Neither mode merely refreshes the cloud session with
  stale observations, a background heartbeat, or a call to the local server.
- Group B resamples and validates the full native prediction once when it
  adopts a plan. Later requests dispatch the next batch from the cached
  trajectory without reanchoring it or rewriting its tail. New predictions
  received while a plan is active are fully validated but are not adopted.
- If only the transition from the latest measured state to the first
  remaining target exceeds a velocity limit, the server inserts linear
  transition steps and shifts the remaining schedule. It preserves target
  values and order, does not relax limits or substitute the new prediction,
  and validates the entire remaining trajectory again after inserting the
  transition. The former cumulative delay limit, `max_plan_delay_s`, has
  been removed. `Dream1 plan bridge` still reports cumulative inserted
  steps and delay for diagnostics.
- The tracking reference is the last target actually sent in the preceding
  batch, not a new prediction. The server stops if any joint's error relative
  to that target or the next cached target exceeds its configured error
  bound. This position error bound is separate from the velocity limit.
- For each arm joint, the server accumulates simulator time without progress
  if the joint remains more than 0.03 rad from the preceding batch's final
  target and its error decreases by less than 0.005 rad/s. It stops and
  requires reset after `tracking_stall_s`. Entering that tolerance or making
  sufficient progress clears that joint's timer; a new prediction or plan
  does not. Episode reset or close clears all tracking state. Finger stalls
  do not accumulate because grasping an object can prevent full closure.
  Finger position, velocity, and tracking error bounds remain enforced,
  with a default error bound of 0.05 m (full travel of one finger).
  These checks operate at request boundaries. They neither detect contact
  or collisions nor guarantee that the robot reached every target.
- For a 48-step plan at 30 Hz with `control_dt_s=1/30` and no inserted
  transitions, requests 1–8 dispatch the six-step batches of the plan from
  request 1. Predictions from requests 2–8 are ignored after validation.
  Request 9 adopts a new plan from the observation taken after the first
  plan finishes. Plan length comes from the actual output, not a fixed 48.
  A short final batch returns only the remaining rows, without padding or
  an early switch to another prediction.
- Before dispatching each batch, the server checks position and velocity
  limits from the latest measured state through the remaining trajectory.
  The client must execute all rows returned in the previous batch. While
  the plan is active, simulator time must match the plan start plus the
  number of dispatched control steps times `control_dt_s`, within one
  microsecond. A timestep change or time jump clears the plan and requires
  reset. Invalid observations produce no actions. Failure in the SDK, a
  prediction that would be ignored, or the cached trajectory also clears
  the plan and locks the session rather than returning cached actions.
- Group B keeps roughly the same cloud request frequency as group A.
  Intermediate predictions may affect cloud context even though they are
  not executed. This is not equivalent to running one cloud request per
  48 steps on hardware. The comparison isolates how often a new prediction
  is adopted; it does not guarantee that the session will not expire.

## Diagnostics

Diagnostic logs go to the server terminal, not to the official SDK log at
`~/.dream/logs/dream.log`. Local `session` and `request` identifiers let you
correlate stages of the same request.

The `sdk_get_action started` log includes `wall_gap_s` (wall-clock seconds
from the previous successful SDK call's return to the start of this call),
`sim_gap_s` (the simulator-time difference from the previous successful
request), and `execution_limit_s` (the configured execution prefix limit).
The wall gap includes action conversion, simulation execution, and request
transport. Both gaps are `None` on the first request and after reset.
Wall-clock measurements are diagnostic only and never replace simulator
timestamps.

| Stage | What a failure indicates |
| --- | --- |
| `observation_decode` | Observation parsing failed before upload. |
| `sdk_set_observation` | The SDK could not accept the observation. |
| `sdk_get_action` | Official FK, the cloud request, or IK failed. Use the filenames, line numbers, and functions in `source` to narrow it down. Successful calls log their duration. |
| `action_conversion` | Action shape, opening, position, velocity, or interpolation validation failed. Successful dispatches report the returned step count and execution duration. |
| `tracking_validation` | A joint exceeded the error bound or failed to make sufficient progress. `diagnostics.reason` is `tracking_error` or `tracking_stall`, with joint, error, and threshold details. `Dream1 tracking` reports errors and the longest stall time. |
| `cached_action_validation` / `plan_dispatch` | Cached execution timing, timestep, measured start, or dispatch boundary was invalid. The cache is cleared and reset is required. |

In group B, `Dream1 plan` logs `source_request`, `adopted`,
`ignored_prediction`, `offset`, `steps`, `remaining_steps`, and `total_steps`.
For a six-step batch, the offsets for a 48-step plan from request 1 are
0, 6, …, 42, followed by the new plan from request 9. These counts are
control-rate rows, not necessarily native model steps. Gripper conversion
logs can also come from an ignored prediction; check the plan log to find
the actual source of dispatched commands.

`Dream1 gripper rate limited` reports the arm side, simulator time, number of
adjusted rows, and maximum position adjustment in meters.
`Dream1 gripper opening clipped` is a warning that reports the side, chunk
name, simulator time, number of clipped rows, raw opening range, and largest
dimensionless adjustment. Clipping does not bypass finger rate limits,
physical bounds, or full trajectory validation, and does not trigger a retry.

Failure lines begin with `Dream1 failure`. The `error_type` field names the
exception class; `diagnostics` contains structured local validation details.
Session-expiry warnings include `retry=1/2`, `retry=2/2`, or the configured
limit. A warning alone is not terminal; successful recovery is logged as
`Dream1 session recovery returned`. Stop on the terminal `Dream1 failure`
record, not on the retry warning.
For example:

```text
stage=action_conversion error_type=TrajectoryValidationError
diagnostics={"reason":"velocity_limit","trajectory":"native_30hz","joint":"left_joint1","row":0,"previous":0.1,"target":0.3,"speed":6.0,"limit":3.0,"unit":"rad/s","origin":"measured"}
```

`row=0` is the first row in the trajectory at that stage, and
`origin=measured` denotes a transition from the measured state.
`native_30hz` and `resampled_control` distinguish the native and resampled
trajectories. A position check with `row=-1` refers to the measured state.
The log counts violations but reports details for only the first one.

Motion diagnostics are disabled by default. To enable them, pass
`--motion-diagnostics` to `start.sh` or set `motion_diagnostics: true` in
the model YAML. The allowlisted fields in `Dream1 motion` include raw cloud
`per_key` end-effector xyz/rot6/grip, measured state, TCP from SDK-solved
joints, TCP of dispatched targets, and plan source and adoption markers.
TCP poses are expressed in each arm's own base frame. Positions are in
meters, and rot6 concatenates the first two columns of the rotation matrix.
Missing or invalid raw fields are logged as `null`, never reconstructed
from the IK output. Full native predictions and short dispatched batches
are logged separately. Differences between raw and SDK TCP poses can come
from filtering, reachability, orientation constraints, or rate limits;
they do not by themselves establish an IK bug. This option adds local FK
and logging work without changing actions or making extra cloud calls.

The application does not print raw SDK exception text, full SDK tracebacks,
locals, images, instructions, or replies. Clients receive sanitized errors.
Unrecovered inference or action conversion failures still require an explicit
reset.

## Offline validation

From the server project root:

```bash
python -m pytest -q tests/policies/dream1
```

Offline tests use a synthetic joint chain for trajectory and protocol checks.
The SDK tests read `.runtime/dream1.yaml` from the server project root if
present, otherwise they use the packaged YAML. Set `urdf` to the real PiperX
description and run with the Dream1 environment:

```bash
JAX_PLATFORMS=cpu "$dream1_dir/.venv/bin/python" -m pytest \
  tests/policies/dream1/test_dream1_sdk.py
```

The SDK suite substitutes cloud transport while retaining official CPU FK
and IK. It skips when the SDK or URDF setting is absent.

These tests do not replace a physical simulation run on a GPU and do not
establish cloud model availability, latency, or success rate. Live simulation
requires working CUDA and Isaac, the necessary assets, and explicit
authorization for cloud inference. Without authorization, use an offline
cloud substitute to test transport and execution.
