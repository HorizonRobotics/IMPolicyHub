# impolicyhub Policy Data Format

This reference describes the standalone server's canonical inference
protocol. It distinguishes the Python objects a policy sees from the binary
WebSocket messages a client sends and receives. Legacy observation formats
and connection-management messages are outside its scope.

## Client requests

| `type` | Other request fields | Behavior |
| --- | --- | --- |
| `act` | `obs_data`, optional `instruction` | Predict one action step. |
| `act_sequence` | `obs_data`, optional `instruction` | Predict a nonempty sequence of action steps. |
| `reset` | None | Reset the policy's episode state without sending an observation. |

For inference requests, set `obs_data.format` to `"canonical"` and put the
observation fields below in `obs_data`. The server does not pass `format`
or the request envelope to the policy. A top-level `instruction` other than
`null` overrides `obs_data.instruction`, even if it is an empty string.
Omitting the override or setting it to `null` uses the observation's
instruction. Individual policies may require a nonempty instruction.

## Decoded observation

The policy receives an `Observation` dictionary. Arrays are NumPy arrays;
the transport preserves their source shape and dtype. `B` is the number of
simulation environments in the observation, not the number of arms or action
steps. A policy may support only `B = 1` even though the protocol can carry
larger batches.

| Field | Type | Meaning |
| --- | --- | --- |
| `instruction` | `str` or `None` | Task text. Defaults to `None` if neither instruction field is supplied. |
| `cameras` | `dict[str, CameraObservation]` | Camera observations keyed by embodiment-defined slots. Defaults to `{}` when omitted. |
| `manipulators` | `dict[str, ManipulatorObservation]` | Required. Measured robot state keyed by manipulator slot. |
| `action_layout` | `ActionLayout` dictionary | Required. Describes the embodiment, manipulator order, and expected output joints. |
| `timestamp_s` | optional `float` | Simulation time of the observation, in seconds. |
| `control_dt_s` | optional `float` | Duration of one simulation control step, in seconds. |

### Camera observations

Camera fields are optional at the protocol level; a model may require a
particular camera or modality. RGB and depth below show common simulator
shapes, not universal wire requirements.

| Field | Type and shape | Meaning |
| --- | --- | --- |
| `rgb` | NumPy array, commonly `uint8 [B, H, W, 3]` | Color image in RGB order. `H` and `W` are image height and width. |
| `depth` | NumPy array, commonly floating-point `[B, H, W, 1]` | Per-pixel depth. The producing sensor determines its units and depth convention; the transport does not rescale it. |
| `intrinsic_matrices` | NumPy array, typically `[B, 3, 3]` | Camera calibration matrix per environment; focal lengths and principal points are expressed in pixels. |
| `pose.xyz` | NumPy array `[B, 3]` | Camera position. For standard simulated cameras, this is in world coordinates in meters. |
| `pose.quat` | NumPy array `[B, 4]` | Camera orientation as a scalar-first quaternion `(w, x, y, z)`. Standard simulated cameras use the ROS camera convention for this world pose. |

If present, `pose` is a dictionary containing both `xyz` and `quat`. It is
not a ready-made world-to-camera matrix.

### Manipulator observations

| Field | Type and shape | Meaning |
| --- | --- | --- |
| `joint_position` | required NumPy array `[B, N]` | Measured joint positions. `N` is the width of the slot's bound observation and may include gripper joints. Rotational positions use radians and linear positions use meters. |
| `gripper_position` | optional NumPy array, commonly `[B, G]` | Separately supplied measured gripper joint positions; `G` is the number of measured gripper joints. Uses the corresponding joint units. |
| `ee_pose` | optional NumPy array | End-effector pose; shape and reference frame follow the embodiment's observation binding. |
| `base_pose` | optional NumPy array | Robot base pose; shape and reference frame follow the embodiment's observation binding. |

All manipulator slots must share the same positive `B`. The observation's
slots, the keys in `action_layout.manipulators`, and the entries in
`action_layout.manipulator_order` must match. Do not treat the width of
`joint_position` as the required action width.

### Action layout

| Field | Type | Meaning |
| --- | --- | --- |
| `embodiment_type` | `str` | Identifier for the robot configuration, such as `franka_panda`. |
| `schema_version` | `str` | Version of the embodiment's binding schema, not the WebSocket framing version. |
| `manipulator_order` | `list[str]` | Ordered unique slot names. Use this list, not dictionary key order, when interpreting a model vector that follows the layout. |
| `manipulators` | `dict[str, ManipulatorLayout]` | Per-slot joint and gripper metadata. |

Each `ManipulatorLayout` has a `slot` string, ordered `arm_joint_names`
and `gripper_joint_names` lists, and the following gripper metadata:

| Field | Meaning |
| --- | --- |
| `gripper_policy_representation` | `first_joint` represents a gripper using one value; `all_joints` represents every gripper joint separately. |
| `gripper_decode_coupling` | `identity` keeps each value in its own joint, `symmetric` repeats a single value, and `mirrored` gives the remaining joints the opposite sign of the first value. |
| `gripper_policy_scale` | Numeric scale between physical and policy space: multiply when encoding measured positions and divide when decoding policy targets under this convention. |

The server passes the metadata through. The policy or its adapter must
decode any model-space gripper values before returning physical targets.

## Server actions and responses

At the Python policy boundary, `act()` returns a `JointAction` dictionary
and `act_sequence()` returns a nonempty list of such dictionaries in
execution order. The default `act_sequence()` wraps a single `act()` result.

| `JointAction` field | Requirement |
| --- | --- |
| `joint_names` | A `list[str]` containing every arm and gripper joint in `action_layout` exactly once. The list can be reordered if the array columns are reordered with it. |
| `values` | A finite NumPy `float32` array of shape `[B, J]`, where `J = len(joint_names)`. Column `j` is the physical position target for `joint_names[j]`. Use radians for revolute joints and meters for prismatic joints. |

An action is a position target, not a velocity, delta, or normalized model
output. For `act_sequence`, time is represented by the outer list, not an
extra dimension in each `[B, J]` array. Clients can consume the named NumPy targets
directly or convert them to their own control representation. Action caching
and execution of the returned sequence belong to the client.

On the wire, the server wraps each `JointAction` as
`{"__joint_command__": {"joint_names": ..., "values": ...}}`.
Do not add this wrapper yourself in `act()` or `act_sequence()`.

| Reply | Fields, in addition to the server's `logging_tag` string |
| --- | --- |
| `act` success | `actions`: one wrapped command, not a list. |
| `act_sequence` success | `actions`: a nonempty list of wrapped commands in execution order. |
| `reset` success | `ok: true`. |
| Request or policy error | `error`: a string containing the exception type and message, instead of an action. |

### Single- and dual-arm examples

These are example layouts for `B = 1`, not fixed requirements for all robots.

| Embodiment | Observation `joint_position` by slot | Physical output per step |
| --- | --- | --- |
| `franka_panda` | `single_arm: [1, 9]` | `[1, 9]`: seven arm joints and two finger joints. |
| `dualarm_piperx` | `left_arm: [1, 8]`, `right_arm: [1, 8]` | `[1, 16]`: six arm joints and two finger joints per arm. |

For example, PiperX uses `first_joint` and `mirrored` coupling: if the model
produces one gripper target `g` for an arm, the policy must undo the scale
and emit two named targets, `g / scale` and `-g / scale`. The two arms are
separate slots in one environment, not two batch rows.

## Binary WebSocket representation

Send each request or response as one binary WebSocket message, not as JSON
text. Its payload is:

```text
[header length][UTF-8 JSON header][block length][raw block]...
```

Every length is an unsigned 64-bit big-endian byte count. The header comes
first, followed by zero or more length-prefixed raw byte blocks. Block
indices are zero-based and do not count the header. Array bytes are contiguous
in row-major order; the header supplies the dtype and shape. For example,
an action's `values` field for one Franka in one environment is represented
in the JSON header as:

```json
{"__tensor__": {"dtype": "float32", "shape": [1, 9]}, "__tensor_idx__": 0}
```

Manipulator arrays use the same tensor marker in requests. The standard
client encodes camera arrays as `{"dtype": ..., "shape": ..., "data":
{"__bytes_idx__": ...}}`; the server also restores that form to NumPy.
For a reset request there are no array blocks: the header is
`{"type": "reset"}`.

## Offline examples

The [standalone peer](../../tests/protocol_fixture.py) builds representative
Franka, Panda DROID and dual-arm PiperX observations, encodes camera and
robot arrays, and decodes named actions. Run
`python -m pytest -q tests/core/test_server_interop.py` from the server project
root for success, error recovery and concurrency examples.
