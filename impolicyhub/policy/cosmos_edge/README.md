# Cosmos3-Edge-Policy-DROID

This adapter runs NVIDIA's Cosmos3-Edge-Policy-DROID with the canonical
RoboOrchard WebSocket protocol. It supports one simulated `panda_droid`
environment per request. Franka Panda and dual-arm layouts are unsupported.

## Install

From the standalone server project root:

```bash
cd impolicyhub/policy/cosmos_edge
bash install.sh
bash start.sh --help
```

Use Linux (glibc 2.35+), Bash, Git, uv, FFmpeg and NVIDIA's required system
libraries, plus a GPU and driver compatible with the selected CUDA runtime.
See the [NVIDIA setup guide](https://github.com/NVIDIA/cosmos-framework/blob/62532c775c801084860f18402a1181c4bc4914a7/docs/setup.md).
The installer uses uv 0.11.29 (through `uv tool run` if needed), Python 3.13,
and the upstream lock at commit `62532c775c801084860f18402a1181c4bc4914a7`.
It installs into the ignored `.venv/` beside this guide, including NVIDIA's
separately locked Hugging Face CLI for checkpoint resolution. It does not
modify the simulator environment. GitHub and the package indexes in the
upstream locks must be reachable for a fresh install.

The default `COSMOS_EDGE_CUDA_GROUP=cu128-train` is the CUDA 12.8 build,
appropriate for driver 570. On a CUDA 13-compatible machine, install with
`COSMOS_EDGE_CUDA_GROUP=cu130-train bash install.sh`. Start does
not install, download Python, or change the selected CUDA build.

## Checkpoint and launch

By default the NVIDIA runtime resolves
`nvidia/Cosmos3-Edge-Policy-DROID` at revision
`3ea407af3e156c0af3b4bb6edd85842cc9a58777`. Accept the
[model terms](https://huggingface.co/nvidia/Cosmos3-Edge-Policy-DROID)
and authenticate to Hugging Face when required. For a local copy:

```bash
.venv/hf-cli/bin/hf download nvidia/Cosmos3-Edge-Policy-DROID \
  --revision 3ea407af3e156c0af3b4bb6edd85842cc9a58777 \
  --local-dir /models/cosmos3-edge-droid
.venv/hf-cli/bin/hf download Wan-AI/Wan2.2-TI2V-5B \
  --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e Wan2.2_VAE.pth
```

Pass the complete local checkpoint directory with `--checkpoint`. The
native NVIDIA runtime resolves the Wan2.2 VAE separately. For offline use,
populate the Hugging Face cache at the exact revision above before setting
`HF_HUB_OFFLINE=1`. Set `HF_HUB_CACHE` to the Hub cache directory when
reusing a shared cache. `--checkpoint` does not change the VAE cache lookup.
Standard Hugging Face settings such as `HF_HOME` and `HF_TOKEN` control
cache placement and authentication.

```bash
bash start.sh
bash start.sh --checkpoint /models/cosmos3-edge-droid \
  --host 127.0.0.1 --port 8765 --logging_tag edge-droid
```

For a direct connection, wait for `Cosmos Edge ready` and
`Listening on ws://127.0.0.1:8765` (or your configured address) before
connecting a client.

| Option | Default and behavior |
| --- | --- |
| `--host` | `0.0.0.0`; bind address for direct connections. |
| `--port` | `8765`; WebSocket port for direct connections. |
| `--logging_tag` | `cosmos-edge`; label for logs and replies. |
| `--checkpoint` | Official Hub checkpoint above; set a local path to override it. |
| `--action-steps` | `32`; return this many steps from each 32-step prediction, accepted range 1–32. |
| `--supervisor-uri` | Unset. Set a `ws://` or `wss://` address to connect in reverse mode. |
| `--team-id` | `TEAM_ID` if set; used when a legacy supervisor requests authentication. |
| `--evaluation-id` | `SESSION_ID` if set; used when a legacy supervisor requests authentication. |

Use `CUDA_VISIBLE_DEVICES` to select one GPU. Do not launch through
`torchrun`. The backend uses the official Edge JSON prompt and guidance
interval 960–1001, a fixed seed, and 15 Hz conditioning. It composes
`wrist_camera`, `ext1_camera`, and `ext2_camera` using NVIDIA's three-view
path. It returns absolute arm joint positions and open/closed finger
targets. Connect a canonical client to the configured host and port. Use
a 15 Hz control loop; the adapter does not resample actions for other rates.
Execute the returned steps in order before requesting another chunk.

From the server project root, run
`python -m pytest -q tests/policies/cosmos_edge` to check the adapter and
WebSocket behavior without GPU weights.
