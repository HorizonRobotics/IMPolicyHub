# OpenPI π0.5 for Panda DROID

This server runs the merged `pi05_droid_jointpos` checkpoint with one Panda
DROID simulation environment per request. It consumes `ext2_camera` (the
right external camera) and `wrist_camera` RGB, seven arm joint positions,
one normalized gripper value, and a nonempty instruction. It returns named
physical position targets for the seven arm joints and `finger_joint`.
Other checkpoint and embodiment combinations are not verified here.

## Install

Run the examples from this directory in a impolicyhub source
checkout. The installer requires Linux x86_64,
Python 3.11, `curl`, `git`, `sha256sum`, and `flock`. Use an NVIDIA GPU and a
working driver for inference. Installation needs access to the pinned OpenPI
and package sources or to corresponding cached artifacts. It does not
change the system Python, driver, or shell configuration.

```bash
bash install.sh
```

The installer prepares its own pinned uv, checks out the pinned OpenPI
revision, and uses OpenPI's lockfile to create an isolated environment.
It installs this checkout in editable mode without resolving its
dependencies again, checks imports, and runs a small JAX GPU computation
by default. Server wheel deployment is not supported.

| Install option | Behavior when supplied |
| --- | --- |
| `--runtime-dir DIR` | Select a runtime directory, overriding `ROBO_ORCHARD_PI05_RUNTIME_DIR`. Set that variable to the same directory when launching. |
| `--python PATH` | Select a Python 3.11 executable. Defaults to `python3.11` on `PATH`. |
| `--uv-wheel FILE.whl` | Bootstrap the uv tool with a local copy of its pinned wheel, verified by checksum. Otherwise reuse installed uv, use its cached wheel, or download it. |
| `--skip-gpu-check` | Install without the GPU check. This does not verify CPU inference or GPU readiness. |

## Prepare the checkpoint and start

`--checkpoint DIR` is required. Pass the root of the merged Panda DROID
joint-position export, containing `params/` and `assets/droid/norm_stats.json`,
not the `params/` subdirectory. Do not substitute a base or Cartesian-action
checkpoint for the joint-position export. The first run may download the
PaliGemma tokenizer if it is not already in the OpenPI cache.

```bash
CHECKPOINT=/path/to/pi05_droid_jointpos
bash start.sh --checkpoint "$CHECKPOINT"

bash start.sh --checkpoint "$CHECKPOINT" \
  --host 127.0.0.1 --port 8767 --logging_tag pi05-droid-local
```

To connect out to a supervisor instead of listening, use:

```bash
bash start.sh --checkpoint "$CHECKPOINT" \
  --supervisor-uri 'wss://GATEWAY/api/v1/sessions/SESSION/ws'
```

`start.sh` does not install or update packages. To reuse an existing
source-installed environment at a different location, set
`ROBO_ORCHARD_PI05_RUNTIME_DIR` to that directory before running `start.sh`.
If the runtime was installed from a Server wheel, use `install.sh` with a
new runtime directory.

| Start option | Default and behavior |
| --- | --- |
| `--host HOST` | `0.0.0.0`; direct-listen bind address. Use `127.0.0.1` for local-only access. |
| `--port PORT` | `8765`; TCP port in direct-listen mode. |
| `--logging_tag TAG` | Use the YAML's `logging_tag` when set, otherwise `pi05`. An explicit CLI tag overrides both and labels model logs and replies. |
| `--model-yaml PATH` | Use the packaged `configs/droid_jointpos.yaml` observation mapping unless overridden. |
| `--config-name NAME` | `pi05_droid_jointpos`; the configuration passed to the selected module's `get_config`. |
| `--config-module MODULE` | Use the bundled joint-position module for `pi05_droid_jointpos` and `openpi.training.config` for other names, unless explicitly overridden. |
| `--action-steps N` | `15`; number of returned actions. Set a positive integer no greater than the model's chunk horizon. |
| `--supervisor-uri URI` | Unset by default; a `ws://` or `wss://` URI selects reverse mode. `--host` and `--port` apply only in direct mode. |
| `--team-id ID`, `--evaluation-id ID` | For reverse connections that require identification. Fall back to `TEAM_ID` and `SESSION_ID` respectively. |

Runtime environment variables:

- `ROBO_ORCHARD_PI05_RUNTIME_DIR` selects the installer and launcher runtime.
  By default it is `.runtime` beside the scripts in a writable source
  checkout, or `$XDG_CACHE_HOME/impolicyhub/pi05` (falling back to
  `~/.cache/impolicyhub/pi05`) for a read-only checkout.
- `CUDA_VISIBLE_DEVICES` selects the GPU by CUDA index or GPU UUID; the
  installer check and launcher default to `0` when unset or empty.
- `XLA_PYTHON_CLIENT_PREALLOCATE` controls JAX's GPU memory preallocation.
  The launcher defaults to `false`; the installer sets `false` for its check.
- `ROBO_ORCHARD_PI05_UV_URL` overrides the uv download URL for installation
  without changing the required wheel checksum.

OpenPI, Hugging Face, XDG, and JAX compilation caches are kept under the
selected runtime's `cache/` directory.

If you have a runtime installed before the move to impolicyhub, choose a
new directory with `bash install.sh --runtime-dir DIR` and set
`ROBO_ORCHARD_PI05_RUNTIME_DIR` to the same directory when running
`bash start.sh`. The installer leaves the previous runtime in place.

Model YAML fields:

| Field | Meaning |
| --- | --- |
| `camera_paths` | Required nonempty mapping from canonical camera slots to model input paths, each a list of nonempty keys. The bundled mapping routes `ext2_camera` to `[external]` and `wrist_camera` to `[wrist]`. |
| `state_path` | Required model input path for measured joint and gripper state. The bundled value is `[state]`. |
| `prompt_path` | Model input path for the instruction; defaults to `[prompt]`. |
| `logging_tag` | Optional string for replies and model logs. If unset or empty, use `pi05` unless overridden on the CLI. |

The input paths may not overlap. Changing the mapping does not change the
checkpoint's expected representation or make it compatible with other robots.

## Verify

`bash start.sh --help` checks that the launcher exposes its options without
requiring a checkpoint. `Listening on ws://...` indicates a successful
direct-mode bind, not a successful inference. With the Panda DROID checkpoint,
connect a simulation client with `model_type: server` and
`remote_policy_type: full`, or send a canonical Panda DROID `act_sequence`
request. With the default options, check for 15 actions, each containing the
eight named joints and finite `float32` values of shape `[1, 8]`. A synthetic
observation checks inference and protocol compatibility, not task success.

Verified on an NVIDIA GPU with the merged `pi05_droid_jointpos` checkpoint
and a synthetic Panda DROID observation sent over WebSocket. The reply
contained all 15 action steps with finite `float32` joint targets, and the
server acknowledged reset requests before and after inference.
