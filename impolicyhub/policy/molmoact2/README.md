# MolmoAct2 over RoboOrchard WebSocket

## Install and start the official DROID backend

On the model machine, use the standalone server checkout, Linux x86_64, and
an NVIDIA GPU and driver compatible with CUDA 12.8. Install
[`uv`](https://docs.astral.sh/uv/); this setup was tested with uv 0.13.7.
Allow access to the public PyPI mirror configured in `pyproject.toml`
and enough disk space for the CUDA wheels and checkpoint. For DROID,
start with at least 16 GiB of free VRAM; usage depends on observations.

Obtain a trusted, complete local snapshot of
[`allenai/MolmoAct2-DROID`](https://huggingface.co/allenai/MolmoAct2-DROID).
It must include `config.json`, `norm_stats.json`, the model and processor
code, and all safetensors files. The server runs the checkpoint's model code
and reads it in place; it does not download or modify the weights.

From the server project root on the model machine:

```bash
cd impolicyhub/policy/molmoact2
bash install.sh
bash start.sh --help

export DROID_CHECKPOINT=/absolute/path/to/MolmoAct2-DROID
CUDA_VISIBLE_DEVICES=0 bash start.sh --backend droid-hf \
  --checkpoint "$DROID_CHECKPOINT"
```

Installation creates `.venv` beside the scripts, using Python 3.12, PyTorch
2.8 (CUDA 12.8), and Transformers 5.3.0. The Transformers pin matches the
export's KV-cache API. The lock records exact dependencies and artifact hashes.
Run `bash install.sh` again after changes to the lockfile. `start.sh` does
not install dependencies, and does not require uv on PATH after installation.

To override all three connection options and return the full action chunk:

```bash
CUDA_VISIBLE_DEVICES=0 bash start.sh --backend droid-hf \
  --checkpoint "$DROID_CHECKPOINT" --host 0.0.0.0 --port 18882 \
  --logging_tag molmoact2-droid --execution-steps 15
```

Wait for `Listening on ws://0.0.0.0:18882`. On the client, replace
`0.0.0.0` with the model machine's reachable IP or hostname. Expose the
direct-listen port only to trusted clients. Use `--host 127.0.0.1` for
local-only access.

## Parameters

`--checkpoint` is required and has no default. Supply an absolute path to
the local checkpoint directory matching the selected backend.

| Option | Default | Meaning |
| --- | --- | --- |
| `--backend` | `native` | Use `droid-hf` for the official HF export; use `native` for a compatible merged InstructMove checkpoint. |
| `--execution-steps` | `5` | Number of action targets returned per sequence request: 1–15 for DROID, 1–16 for native. Not an input history length. |
| `--host` | `0.0.0.0` | Bind address in direct-listen mode. |
| `--port` | `8765` | TCP port in direct-listen mode. |
| `--logging_tag` | `molmoact2` | Label for model logs and protocol replies. An explicit CLI value overrides the default. |
| `--supervisor-uri` | Unset | Opt into a reverse connection to a supervisor over `ws://` or `wss://` instead of listening locally. |
| `--team-id` | `TEAM_ID` if set | Optional identity for a legacy supervisor authentication challenge; CLI overrides the environment. |
| `--evaluation-id` | `SESSION_ID` if set | Optional evaluation identity for a legacy supervisor; CLI overrides the environment. |
| `--help` | Off | Show available options without loading weights. |

`CUDA_VISIBLE_DEVICES` restricts the GPUs visible to PyTorch; if unset,
CUDA uses its default device selection. `HF_HOME` can override the
Hugging Face cache directory; it does not point to the checkpoint.
The DROID backend uses local checkpoint files without any offline-mode
environment variables.

## Verify the adapter and connect a client

From the server project root, run:

```bash
python -m pytest -q tests/policies/molmoact2
python -m impolicyhub.policy.molmoact2.main --help
```

The NumPy adapter, checkpoint validation and CLI help work without PyTorch.
Tests for native batches and CUDA device selection require PyTorch. These
offline checks do not load real weights.

Point a canonical WebSocket client at the server's hostname and port.
For the example above use port 18882. Send a reset, then an `act_sequence`
request with one Panda Droid environment. With `--execution-steps 15`, the
server should report `prediction=(15, 8) returned=15`. DROID
consumes RGB in ext1, ext2, wrist order (ext1 is reused if ext2 is missing),
plus 8D joint state and the instruction. It uses `franka_droid`
normalization, and returns named physical joint-position targets.

## Native InstructMove checkpoints

The DROID installer does not install the native training stack. For a
compatible merged checkpoint, use a separate CUDA environment with the
native MolmoAct2 source and vendored LeRobot from the revision used to
produce the checkpoint. Install their dependencies from that revision's
training or inference instructions. The environment must expose `olmo`
and `lerobot.policies.molmoact2` (the source directories are
`experiments/` and `experiments/lerobot/src/` respectively).

With that environment active, run from the server project root:

```bash
python -m pip install -e .
CUDA_VISIBLE_DEVICES=0 python -m impolicyhub.policy.molmoact2.main \
  --backend native --checkpoint /absolute/path/to/stepX-merged \
  --host 127.0.0.1 --port 18882
```

The directory must contain `config.yaml` and `model.pt` with the
`instructmove_panda` normalization tag. Native uses ext1 and wrist RGB
and predicts 16 named 8D targets before selecting the execution prefix.
The native adapter is covered by unit tests; it has not been verified
end to end with a real InstructMove checkpoint in this deployment workflow.
