# Changelog

## 1.0.0 - 2026-12-13

One parameter is enough: `model2fitq owner/name`.

- The settings the TensorFold engine needs (rotation blocks of at most 4096) are made for every model; `--model-settings` is no longer needed for Qwen4.
- The newest CUDA toolkit that knows the GPU is found by itself; before, an old `nvcc` on `PATH` won.
- The converter is installed once at a fixed version, so a run always resumes with the code it began with.
- The room check comes before the download and counts it. When only the home disk has room for the scratch, it goes there.
- The GPU code is compiled before the download, not hours into the run.
- Downloads are of one revision, checked against the Hub's checksums, and skip files a conversion does not read.
- A model the TensorFold engine does not serve is named as such before the work starts.
- Private and gated models work with `HF_TOKEN` or the saved Hugging Face login.
- The conversion runs at the lowest processor and disk priority.
- A finished pack is not converted again, and two runs cannot write the same pack.
- A model can be named by its Hugging Face link. `--version` is new.

## 0.1.0 - 2026-12-12

- First version: download, plan, check, convert, measure.
