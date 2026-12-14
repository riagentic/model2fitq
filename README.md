# model2fitq

One command, one parameter: a 16-bit model in, a FITQ pack the TensorFold engine serves out.

```sh
model2fitq ukisai/Swift-Qwen4-35B-A3B
```

The model is a Hugging Face repo (`owner/name`, or its link) or a folder that has the files.
A stopped run continues: give the same command again.

## What it does

1. Picks the GPU with the most free memory, never one with a display (that would freeze the desktop), and the newest CUDA toolkit that knows this GPU.
2. Installs the [FITQ converter](https://github.com/Morrowmake/fitq) on first use: one fixed version, in a folder of its own (`~/.local/share/model2fitq`, about 6 GB).
3. Plans the pack, and checks disk, RAM and GPU memory *before* the download. No room: it stops and gives the numbers.
4. Compiles the GPU code (up to 10 minutes the first time, then seconds), so that a broken compiler shows now and not hours later.
5. Downloads the 16-bit files: one revision, resumable, each large file checked against its checksum.
6. Converts at low priority, with the rotation blocks capped at 4096: the engine refuses larger ones.
7. The converter verifies the pack, then deletes its scratch.

The pack goes to `/opt/models/fitq` when that exists, else to `~/.local/share/fitq`.
The 16-bit files are kept in `src` beside it: delete them when the pack is good.

## Which models

The converter takes most 16-bit language models. The TensorFold engine serves fewer from a FITQ pack (December 2026): Qwen4 MoE, Qwen3.8 Flash Next, Inkling 2 Loop and Nanbeige4.3-33B. For any other model the tool says so before the work starts, and converts it all the same.

## Options

None is needed. `model2fitq --help` lists them all; the useful ones:

| Option | Does |
|---|---|
| `--bpw 3.5` | a smaller pack (default 4.0 bits per weight) |
| `--quality fast` | a shorter run, a lesser pack (default `max`) |
| `--dry-run` | the plan and the checks only |
| `--download-only` | fetch now, convert later |
| `--rate 1500k` | cap the download's speed |
| `--eval` | measure the pack against the original (also on a finished pack) |
| `-- --calib-bs 16` | what follows `--` goes to the converter: here, smaller GPU batches |

`MODEL2FITQ_FITQ=dep/fitq` runs another converter, such as your own checkout. Keep that folder where it is until a run ends: the converter refuses to continue a run begun from another place.

## Needs

- Linux, and an NVIDIA GPU (Ampere or newer) without a display,
- a CUDA toolkit that knows the GPU (RTX 50 and PRO Blackwell: 12.8 or newer), and `g++`,
- [`uv`](https://docs.astral.sh/uv) and `curl`,
- the full 16-bit model in safetensors: a GGUF or another compressed file cannot be converted.

## Build

```sh
cargo install --path .    # puts model2fitq on your PATH
cargo test
```
