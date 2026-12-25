# Dummy policy

From the standalone server project root, install the base package and start
a local WebSocket listener:

```bash
python -m pip install -e .
python -m impolicyhub.policy.dummy.main --host 127.0.0.1 --port 8765 --value 0.25 --action-steps 3
```

Send a canonical `act` request for one target, or `act_sequence` for three
targets. Every step contains all named joints in layout order and a
`float32` array filled with 0.25. A `reset` request returns `ok: true`.
This example checks connectivity without a GPU, model weights or simulator.

For an automated check, install the test extra and run
`python -m pytest -q tests/core/test_dummy.py`. The test launches its own
listener and shuts it down after the exchange.
