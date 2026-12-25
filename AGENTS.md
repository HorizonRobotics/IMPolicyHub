# impolicyhub Development Guide

These instructions apply to the server project. Run commands and resolve
paths from the directory containing this file and `pyproject.toml`.

## Where changes belong

- `impolicyhub/server/` owns the shared WebSocket transport, policy
  interface, observation and action types, and session lifecycle. Keep it
  independent of the simulator and of model-specific frameworks or weights.
- `impolicyhub/policy/<model>/` owns model loading, inference,
  observation and action conversion, and deployment. Keep each model's
  dependencies in its own environment, out of the server's base dependencies.
- Use `policy_factory` for policies with per-client state. Model weights may
  be shared, but mutable episode state and pending actions must be isolated
  by session. Reset must not clear another session's state.

## What to read first

- Adding a model: read `.agents/skills/onboard-policy-model/SKILL.md` for
  the required model files, installation, launch options, and verification.
- Changing observations, actions, or transport: read
  `.agents/references/policy_data_format.md` and check both the policy-facing
  types and the client-facing wire format before modifying either.
- Changing how users install or launch the server: update `README.md` if
  the documented workflow changes. Keep user-facing documentation in English.

Use Python 3.11 or newer, absolute imports, four-space indentation, and
the existing copyright header on new Python files. Keep Python lines within
79 characters.

## Local development and verification

Use a fresh Python environment at the server project root:

```bash
python -m pip install -e ".[test]"
make test
python -m build --wheel
python -m impolicyhub.policy.dummy.main --help
```

Run `make test` for core transport, session and Dummy checks. Run
`make test-policies` for all adapters, or select `tests/policies/<model>/`
for focused adapter development.
Use `tests/protocol_fixture.py` for local WebSocket tests and NumPy
observations. Keep client-side action caching tests with the client.
Do not depend on a simulator package, robot schema checkout, inherited
`PYTHONPATH` or mounted robot assets for the offline suite.

Keep optional SDK and PyTorch checks scoped to their dependencies. Add
launch resources to the appropriate package-data entry in `pyproject.toml`
and inspect the built wheel. When project metadata changes, check editable
runtime locks as well as the base install. Run `uv lock --check` in each
affected model directory using the model's Python and uv versions.

Put server behavior and Dummy smoke tests under `tests/core/` and
adapter-specific tests under `tests/policies/<model>/`. Assert public inputs
and observable results, not private state, helper call counts, or helper call
order. Mock external boundaries when needed. Report communication checks
separately from end-to-end model inference; if a checkpoint or GPU is missing,
mark real inference as unverified.
