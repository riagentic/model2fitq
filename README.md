# model2fitq

One command from a 16-bit model to a FITQ pack the TensorFold engine serves.

```sh
model2fitq ukisai/Swift-Qwen4-35B-A3B --gpu 1 --work /home/me/scratch/swift.work
```

It drives the [FITQ converter](https://github.com/Morrowmake/fitq) and adds the path around it:

1. downloads the model's 16-bit files (a repo), or takes a folder that has them,
2. asks the converter for its plan: the pack's size, and the disk, RAM and GPU memory the run needs,
3. checks the machine has that room, and refuses with the numbers when it does not,
4. converts on one GPU: the one `--gpu` names, else the one with the most free memory. Never one with a display: that would freeze the desktop,
5. with `--eval`, measures the pack against the original.

A stopped run continues where it was: give the same command again. `--dry-run` does steps 2 and 3 only. `--force` goes on when step 3 says there is not enough room (its numbers are estimates). What follows `--` goes to the converter as it is (`-- --calib-bs 16` makes its GPU batches smaller).
`model2fitq --help` lists every option.

The converter comes from its GitHub repository. To run your own copy: `MODEL2FITQ_FITQ=dep/fitq model2fitq …`.
Keep that folder where it is until a run ends: the converter refuses to continue a run begun from another place.

A Qwen4 pack for the TensorFold engine needs its rotation blocks capped at 4096, or the engine refuses it: `-- --model-settings settings/qwen4_exp-tensorfold.json` does that.

## Needs

- `uv` (it runs the converter from its source; nothing is installed into your Python),
- `curl` (the download: resumable, and `--rate 1500k` caps its speed),
- an NVIDIA GPU, `nvidia-smi`, and a CUDA toolkit with `nvcc` (`CUDA_HOME` names one that is not on `PATH`),
- the source must be the full 16-bit model (safetensors): a GGUF or another quantized file cannot be converted.

## Build

```sh
cargo build --release     # target/release/model2fitq
cargo test
```
