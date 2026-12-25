---
name: onboard-policy-model
description: Guide or implement the integration of a new policy model into impolicyhub, including the required model files, reproducible installation, launch options, and inference verification.
---

# Onboard a impolicyhub Policy Model

Use this guide for new models shipped in the server repository. If the user
asks only what is required, provide the checklist and workflow without making
changes. These are onboarding requirements, not files checked by the server
at runtime; do not retrofit existing models as part of a new integration.

## Choose a model and embodiment

Start with one model version, a compatible checkpoint, and a target simulation
embodiment. Check the camera inputs, joint and gripper conventions, and action
representation expected by the checkpoint. The simulation task chooses the
robot; the server's model settings choose the checkpoint and inference
options. An adapter translates data between them; it does not make a
single-arm checkpoint compatible with a dual-arm robot.

## Required model files

Create the following files in
`impolicyhub/policy/<model>/`, relative to the
standalone project root (beside `pyproject.toml`):

| File | Responsibility |
| --- | --- |
| `__init__.py` | Declare the package. Do not load weights or initialize the GPU at import time. |
| `main.py` | Provide the `python -m impolicyhub.policy.<model>.main` entry point. Reuse the shared connection helpers. |
| `policy.py` | Implement `BasePolicy.reset()` and `act()`. Implement `act_sequence()` for action chunks and `close()` for session-owned resources when needed. |
| `install.sh` | Prepare a dedicated model environment and install the server into it. Pin dependencies through a lockfile or fixed versions and use fixed revisions for upstream source checkouts. Choose the environment manager that fits the model. |
| `start.sh` | Start the model in the environment created by `install.sh` and forward the user's arguments unchanged to `main.py`. Do not install dependencies at startup. If the environment is missing, fail with a message telling the user to run `bash install.sh`. |
| `README.md` | Write in English. Document installation prerequisites, checkpoint preparation, launch commands, parameters, verification, and the checkpoint and embodiment combinations actually tested. |

Add `adapter.py` only if the model needs its own observation or action
conversion. Do not create an empty adapter for a model that already speaks the
server contract. Neither a `configs/` directory nor a YAML file is required.
Keep weights, credentials, caches, and virtual environments out of Git.

## Launch and parameter contract

`start.sh` must accept `--host`, `--port`, and `--logging_tag` with that exact
underscore spelling. All three are independently optional. Forward the
arguments with `"$@"` and let the Python entry point apply defaults:

| Option | Meaning | When omitted |
| --- | --- | --- |
| `--host` | Address to bind in direct-listen mode. | `0.0.0.0`, from the shared CLI. |
| `--port` | Port to bind in direct-listen mode. | `8765`, from the shared CLI. |
| `--logging_tag` | Identifier for the running policy. Pass the effective value to `PolicyWebsocketServer(logging_tag=...)` and use it to identify model logs. | The configured policy tag, if set; otherwise the model name. An explicit CLI value overrides both. |

Use the [shared CLI helpers](../../../impolicyhub/server/cli.py) for
connection arguments, validation, and mode selection. Parse `--logging_tag`
in the model entry point; the shared helper does not define it. Parse
`--help` before loading weights.

The English README must show both a launch using defaults and one overriding
all three options. Include any model-specific required arguments in both
examples, or document how to prepare them before running the examples:

```bash
bash start.sh
bash start.sh --host 127.0.0.1 --port 8765 --logging_tag my-model
```

Document each public optional CLI argument, environment variable, and model
configuration field. Explain what it controls and its default or behavior
when omitted. Include units, accepted values, and override precedence where
they affect usage. List required model inputs separately, such as a checkpoint
path with no default.

## Implement and verify the integration

1. Follow the [policy contract](../../../impolicyhub/server/policy.py)
   and [observation and action types](../../../impolicyhub/server/types.py).
   Use `action_layout` to interpret manipulator order and joint names. Return
   finite NumPy `float32` targets of shape `[B, J]`, with each layout joint
   named exactly once and the values in matching column order. Use radians
   for revolute joints and meters for prismatic joints. The
   [π0.5 policy](../../../impolicyhub/policy/pi05/policy.py) shows the
   conversion, inference, and action-decoding sequence.
2. Keep inference and episode state in the policy. Start the server with a
   `policy_factory` that returns a fresh session. Share model weights when
   appropriate, but do not share pending actions or mutable episode state.
3. Follow the README in a clean environment: run `bash install.sh`, then
   check that `bash start.sh --help` lists the three optional flags. Verify
   startup with all three omitted, one override at a time, and all three
   overridden. Supply model-specific required inputs for the startup checks.
4. Send one representative observation for the target embodiment through the
   server using the real checkpoint. Confirm the reply satisfies the joint
   action contract. Help output, a reachable port, and mocked requests do not
   verify real inference. If weights or required hardware are unavailable,
   report which checks passed and mark real inference as unverified.

## Standalone regression checks

Keep a focused `tests/policies/<model>/` suite for the adapter. Use
[the NumPy test peer](../../../tests/protocol_fixture.py) and a substitute
model boundary to verify the [canonical format](../../references/policy_data_format.md).
After installing the test extra, run `python -m pytest tests/policies/<model>/`
from the server project root. Keep any model-only dependencies in their
own environment. Resolve shipped resources relative to the module or with
`importlib.resources`, declare them in the server's `pyproject.toml` and
inspect the result of `python -m build --wheel`. Test launch commands from
another working directory as well as from the model directory.
