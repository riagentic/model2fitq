# Changelog

## 1.0.3 - 2026-12-14

- `--eval` no longer crashes on a large model when GPU memory runs short.
- `--eval` writes its report beside the pack, `<pack>.eval.json`: it names your folders, and a pack is there to be shared.
- `--eval --dry-run` on a finished pack measures nothing.
- `--eval` after the 16-bit files were deleted says how to get them back, and `--download-only` then fetches the revision the pack was made from.
- A model's `NOTICE` file goes into the pack, as its license asks.

## 1.0.2 - 2026-12-14

- A Hugging Face login made in the browser (`hf auth login`) is used for private and gated models; before, only a pasted token was.

## 1.0.1 - 2026-12-14

- `--bpw` below 3 works for large models; the converter refused it after the download.
- A folder without a model, or one that cannot be written to, is named before any work.
- A model in Hugging Face's own cache folder gives the pack its name, not its revision.
- A run that ends before the conversion starts leaves no files behind.
- `--download-only --dry-run` tells the size.
- Two models of one name from different owners are no longer taken for each other: files and packs tell which repo they are of.
- A download continued later stays at the revision it began with.
- Two runs cannot download into the same folder at once.
- A gated model whose terms are not accepted is named before any work, also when a token is there.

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
