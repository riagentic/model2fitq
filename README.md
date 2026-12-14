# model2fitq

One command, one parameter: a 16-bit model in, a FITQ pack out.

```sh
cargo install --git https://github.com/riagentic/model2fitq
model2fitq Qwen/Qwen4-35B-A3B
```

[FITQ](https://github.com/Morrowmake/fitq) is an open format that packs a model's weights into about 4 bits each, so that it fits a smaller GPU: the model above goes from 114 GB to 40 GB. Its converter does the packing; model2fitq does everything around it.

The model is a Hugging Face repo (`owner/name`, or its link) or a folder that has the files.
A stopped run continues: give the same command again.

## What it does

1. Picks the GPU with the most free memory, never one with a display (that would freeze the desktop), and the newest CUDA toolkit that knows this GPU.
2. Installs the FITQ converter on first use: one fixed version, in a folder of its own (`~/.local/share/model2fitq`, about 6 GB).
3. Plans the pack, and checks disk, RAM and GPU memory *before* the download. No room: it stops and gives the numbers.
4. Compiles the GPU code (up to 10 minutes the first time, then seconds), so that a broken compiler shows now and not hours later.
5. Downloads the 16-bit files: one revision, also when continued later, each large file checked against its checksum.
6. Converts at low priority, with the rotation blocks capped at 4096: the engine refuses larger ones.
7. The converter verifies the pack, then deletes its scratch.

The pack goes to `/opt/models/fitq` when that exists, else to `~/.local/share/fitq`.
The 16-bit files are kept in `src` beside it: delete them when the pack is good.

## Which models

There is no fixed list: the converter takes most 16-bit language models. `model2fitq <model> --dry-run` tells for any model, without downloading its weights.
These were planned at 4 bits (checked up to the plan, not all converted):

| Model | 16-bit or FP8 | Pack |
|---|---|---|
| Qwen4-35B-A3B * | 113.7 GB | 39.8 GB |
| Qwen3.8-Flash-Next * | 360.0 GB | 117.4 GB |
| Inkling-2-Mini * | 20.2 GB | 13.9 GB |
| Nanbeige4.3-33B * | 66.3 GB | 17.8 GB |
| Qwen3.8-27B | 55.6 GB | 15.4 GB |
| Qwen3.6-35B-A3B | 71.9 GB | 18.8 GB |
| Llama-3.3-70B | 141.1 GB | 36.3 GB |
| Gemma-4-31B | 62.6 GB | 18.1 GB |
| Muse-Glimmer-30B | 59.6 GB | 17.2 GB |
| GLM-5.3-Flash | 328.4 GB | 162.1 GB |
| DeepSeek-V3 | 688.6 GB | 345.6 GB |

Also planned: Qwen 2.5, 3 and 3.5, Gemma 2 and 3, Mistral 7B, Mixtral 8x7B, Phi-4-mini, OLMoE, gpt-oss-20b. Models that are already small for their size gain little.

\* The TensorFold engine runs these from a FITQ pack (December 2026), and no others yet. For any other model the tool says so before the work starts, and converts it all the same.

## Options

None is needed. `model2fitq --help` lists them all; the useful ones:

| Option | Does |
|---|---|
| `--bpw 3.5` | a smaller pack (default 4.0 bits per weight) |
| `--quality fast` | a shorter run, a lesser pack (default `max`) |
| `--dry-run` | the plan and the checks only |
| `--download-only` | fetch now, convert later |
| `--rate 1500k` | cap the download's speed |
| `--eval` | measure the pack against the original (also on a finished pack); the report goes beside it, `<pack>.eval.json` |
| `-- --calib-bs 16` | what follows `--` goes to the converter: here, smaller GPU batches |

`MODEL2FITQ_FITQ=dep/fitq` runs another converter, such as your own checkout. Keep that folder where it is until a run ends: the converter refuses to continue a run begun from another place.

## Needs

- Linux, and an NVIDIA GPU (RTX 30 / Ampere or newer) with no display on it: a PC whose only GPU drives the screen cannot convert,
- a CUDA toolkit that knows the GPU (RTX 50 and PRO Blackwell: 12.8 or newer), and `g++`,
- [`uv`](https://docs.astral.sh/uv) and `curl`,
- the original model in safetensors, 16-bit (or FP8, when it was published so): a GGUF or GPTQ file cannot be converted,
- [Rust](https://rustup.rs), to build this tool.

## License

[Apache-2.0](LICENSE), the same as the FITQ converter. A model keeps its own license, and so does the pack made from it.
