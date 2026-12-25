# GR00T N1.7

This server adapter runs NVIDIA Isaac-GR00T N1.7 in a private local worker
and serves the canonical RoboOrchard WebSocket protocol. The simulation
machine only needs the generic `server` policy client. A single worker owns
the weights, and each connection has independent sampling and action state.

## Install

From this directory in a RoboOrchard source checkout:

```bash
bash install.sh
bash start.sh --help
```

Use Linux, Git, Bash, uv, Python 3.11 for the server, and an NVIDIA GPU and
driver compatible with the pinned NVIDIA runtime. uv sets up Python 3.10 for
inference. Installation needs access to GitHub and the package indexes in
the NVIDIA lock file. The worker uses Isaac-GR00T commit
`23ace64f17aa5015259b8609d371eb61a357c776` (`n1.7-release`).
The isolated environments are in this directory's ignored `.venv/`.
`start.sh` never installs dependencies.

## Prepare a checkpoint

Provide a local directory containing a complete N1.7 checkpoint, including
its model and processor configuration and weights. For Panda Droid, request
access to [NVIDIA GR00T-N1.7-DROID](https://huggingface.co/nvidia/GR00T-N1.7-DROID)
on Hugging Face and download it with your authenticated Hub CLI:

```bash
hf download nvidia/GR00T-N1.7-DROID --local-dir /models/gr00t-n1.7-droid
```

The pinned runtime also loads the checkpoint's backbone and processor.
For DROID, make `nvidia/Cosmos-Reason2-2B` reachable from the worker or
prefetch it into the worker's Hugging Face cache:

```bash
hf download nvidia/Cosmos-Reason2-2B
```

The other two YAML files preserve the previous model key mappings. They need
compatible N1.7 fine-tunes and their checkpoint-specific NVIDIA embodiment
tags. Do not use DROID weights for Franka or dual-arm Piper. The server checks
the checkpoint's modality keys and current-frame input contract before it
accepts clients.

## Launch

```bash
bash start.sh --checkpoint /models/gr00t-n1.7-droid \
  --embodiment-tag OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT \
  --model-yaml configs/panda_droid.yaml

bash start.sh --checkpoint /models/gr00t-n1.7-droid \
  --embodiment-tag OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT \
  --model-yaml configs/panda_droid.yaml \
  --host 127.0.0.1 --port 8765 --logging_tag groot-droid
```

Pass a local checkpoint with `--checkpoint` or
`ROBO_ORCHARD_GROOT_CHECKPOINT`. The other required arguments are
`--embodiment-tag` (the NVIDIA tag from that checkpoint) and
`--model-yaml` (a matching model mapping).

| Optional argument | Default and behavior |
| --- | --- |
| `--host` | `0.0.0.0`; bind address in direct mode. |
| `--port` | `8765`; WebSocket port in direct mode. |
| `--logging_tag` | YAML tag, or `groot` if unset. An explicit CLI tag wins. Used in logs and responses. |
| `--device` | `cuda:0`; one visible CUDA device. `cpu` selects CPU if the checkpoint and runtime support it. |
| `--supervisor-uri` | Unset. Specify a `ws://` or `wss://` URI to connect to a supervisor instead of listening. |
| `--team-id` | `TEAM_ID` if set; used only when a legacy supervisor requests authentication. |
| `--evaluation-id` | `SESSION_ID` if set; used only when a legacy supervisor requests authentication. |

To use local model files without Hugging Face downloads, set the directories
before launch:

```bash
export ROBO_ORCHARD_GROOT_CHECKPOINT=/models/gr00t-n1.7-droid
export ROBO_ORCHARD_GROOT_BACKBONE=/models/Cosmos-Reason2-2B
bash start.sh --embodiment-tag OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT \
  --model-yaml configs/panda_droid.yaml
```

- `ROBO_ORCHARD_GROOT_CHECKPOINT` is a local GR00T checkpoint directory.
  An explicit `--checkpoint` takes precedence. There is no default.
- `ROBO_ORCHARD_GROOT_BACKBONE` is an optional local
  `nvidia/Cosmos-Reason2-2B` snapshot directory containing the model,
  configuration, and tokenizer/processor files. If set, the GR00T worker
  loads the snapshot offline through a temporary checkpoint view. The
  original configurations and weights are not modified or copied.
  Unset it to use the normal Hugging Face cache and downloads.

The base `GR00T-N1.7-3B` DROID profile uses two temporal RGB frames
(`delta_indices: [-15, 0]`). The current adapter only supplies one frame;
use a DROID checkpoint whose video configuration is `delta_indices: [0]`.

`ROBO_ORCHARD_GROOT_PYTHON` optionally points to the executable of a
preinstalled N1.7 worker environment. It defaults to
`.venv/upstream/.venv/bin/python` beside this module. Standard CUDA variables
such as `CUDA_VISIBLE_DEVICES` apply to the worker. Startup and inference
timeouts are 900 and 120 seconds respectively; restart the server after a
worker disconnect or inference timeout.

## Model YAML

| Field | Meaning and default |
| --- | --- |
| `embodiment_type` | Required simulator robot identifier, not the NVIDIA tag. Must match the observation layout. |
| `video_map` | Required map from model video keys to canonical RGB slots. Each observation supplies one image per slot. |
| `arms` | Required list with one item per layout slot. Each item provides `manipulator_slot`, `arm_key`, `gripper_key`, and optionally `eef_key` for XYZ + rotation-6D state. |
| `language_key` | Required checkpoint language key. |
| `instruction` | Fallback string only for a missing observation instruction; unset by default. |
| `open_loop_horizon` | Positive maximum number of returned steps; omit or use `null` for the full chunk. DROID uses 15, Franka uses the full chunk, Piper uses 30. |
| `eef_ee_to_tcp_offset` | Optional XYZ translation in meters in the observed EE frame; no translation by default. The pose is expressed in the base frame, or uses identity when an EE/base pose is missing. |
| `eef_droid_rotation_correction` | Boolean, `false` by default and `true` for Panda DROID. Post-multiplies the observed base-frame EE rotation by NVIDIA's DROID training-frame correction before encoding rotation-6D. Does not change XYZ or the missing-pose fallback. |
| `logging_tag` | Optional default label, overridden by the CLI. |

DROID may also emit EE action targets; the adapter only executes its decoded
joint and gripper targets. The simulator layout supplies physical units,
gripper scale and coupling, and every output joint name.

## Verify

From the server project root, run:

```bash
python -m pytest -q tests/policies/groot
```

The direct WebSocket test sends two independent Panda DROID observations
and checks 15 steps of eight named joint targets per reply. The reverse
test exercises the supervisor protocol. Worker tests require CPU PyTorch
and use a substitute NVIDIA SDK; they need no simulator or model weights.
For real inference, launch the worker with your checkpoint as above and
send a canonical observation matching the selected profile.
