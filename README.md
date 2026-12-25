# impolicyhub

A standalone model-side policy server. Requires Python 3.11+, NumPy and
websockets; install your model dependencies separately.

## Install

Run commands from the standalone project root (the directory containing
this README and `pyproject.toml`). Use Python 3.11 or later. For the
transport and dummy policy, install the base package with `uv`:

```bash
uv sync --python 3.11
source .venv/bin/activate
```

The first sync creates a local `uv.lock` and `.venv`.
For a specific model, follow its setup guide in [Policies](#policies).

For development and local wheel builds, include the test dependencies:

```bash
uv sync --python 3.11 --extra test
source .venv/bin/activate
make test
python -m build --wheel
python -m impolicyhub.policy.dummy.main --help
```

The wheel includes policy modules, configuration files and launch resources.
Use the source checkout for model installers that build editable environments.

When upgrading from the original server package, install impolicyhub in a
fresh environment and replace the package prefix in Python imports and
`python -m` commands with `impolicyhub`. Rerun the model setup or install
script for each model environment you use. Existing client connection
settings and the WebSocket message format are unchanged.

Run `make test` for the server protocol, session lifecycle and Dummy smoke
tests in `tests/core/`. They use local sockets and NumPy observations and do
not need a simulator, GPU, credentials or model weights. Run
`make test-policies` for the adapter tests in `tests/policies/`, or
`python -m pytest tests` for both suites. Adapter tests that exercise PyTorch
or the Dream SDK skip when the relevant runtime is absent. See the model
guides for those checks.

## Start a dummy server

Client connects directly to the listening server:

```bash
python3 -m impolicyhub.policy.dummy.main \
  --host 0.0.0.0 --port 8765 --action-steps 15
```

`--action-steps` defaults to 1 and must be positive. A 15-step response lets the
Client execute 15 actions before sending another observation. Dummy returns
constant joint targets for communication benchmarks. Use 1 for the baseline.

## Connect a client

Point a canonical client at the reachable address of the listening server.
For an evaluator that reads a server policy YAML, save this as `server.yaml`
on the client machine and select it in the evaluator:

```yaml
policy: server
host: 127.0.0.1
port: 8765
remote_policy_type: full
```

Use the model machine's hostname instead of loopback for remote connections.
Send `reset` before an episode and request `act` or `act_sequence`. The
[wire format](.agents/references/policy_data_format.md) describes request
framing, arrays, calibration, layout and named joint targets. The
[standalone test peer](tests/protocol_fixture.py) demonstrates both action
requests without importing an evaluator.

## Policies

| Adapter | Setup and inputs |
| --- | --- |
| [Dummy](impolicyhub/policy/dummy/README.md) | Test transport with constant targets. |
| [GR00T](impolicyhub/policy/groot/README.md) | Select a worker checkpoint and embodiment profile. |
| [Dream1](impolicyhub/policy/dream1/README.md) | Set `urdf` in the Dream1 YAML or a `--model-yaml` override. |
| [Cosmos Edge](impolicyhub/policy/cosmos_edge/README.md) | Use a Panda DROID client at 15 Hz. |
| [MolmoAct2](impolicyhub/policy/molmoact2/README.md) | Select the DROID HF export or native backend. |
| [OpenPI π0.5](impolicyhub/policy/pi05/README.md) | Install the isolated Panda DROID joint-position runtime from source. |

## Custom models

Subclass [`BasePolicy`](impolicyhub/server/policy.py):

| Method | Contract |
| --- | --- |
| `reset()` | Clear this session's episode state. |
| `act(obs)` | Return one named joint-target action. |
| `act_sequence(obs)` | Optionally return multiple actions in time order. |
| `close()` | Optionally release session resources. |

Observations contain `instruction`, `cameras`, `manipulators` and `action_layout`.
Optional `timestamp_s` and `control_dt_s` describe simulator capture time and
the actual environment control interval, in seconds. Dream1 requires both;
existing adapters can ignore them. The evaluator supplies
`env.step_count * env.step_dt` and `env.step_dt`, respectively.
Each action supplies all layout `joint_names` exactly once and finite float32
`values` of shape `[B, J]`; use radians for revolute joints and meters for
prismatic joints. See [types](impolicyhub/server/types.py) and the
[dummy implementation](impolicyhub/policy/dummy/main.py).

Pass your factory to `PolicyWebsocketServer(policy_factory=create_policy)` and
call `run()` or `run_reverse(uri)`. Each Client session gets its own policy
state; model weights may be shared. Requests are processed serially.

## License and Third-Party Notices

Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd.

IMPolicyHub is licensed under the [Apache License 2.0](LICENSE).

This repository does not distribute third-party model weights.
Third-party models are subject to their providers' license terms and
usage policies, whether downloaded, loaded locally, or accessed via API.
