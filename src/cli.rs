//! The command line: what was asked for, or why it cannot be. Pure.
use std::path::{Path, PathBuf};

pub const USAGE: &str = "\
model2fitq <model>

  <model>          a Hugging Face repo (owner/name, or its link) or a folder
                   holding the model's 16-bit safetensors

That is all it needs. A stopped run continues: give the same command again.

options:
  --bpw <n>        bits per weight of the pack, 2 to 8 (default 4.0)
  --quality <q>    max | standard | fast (default max: the best pack, the longest run)
  --gpu <n>        the one GPU to convert on (default: the one with the most free memory;
                   never one with a display)
  --out <dir>      the pack's folder (default <packs>/<name>-FITQ-<bpw>bpw)
  --work <dir>     scratch space, deleted when the pack verifies (default <out>.work,
                   or ~/.cache/model2fitq when only that disk has the room)
  --src <dir>      where a repo's 16-bit files are kept (default <packs>/src/<name>)
  --rate <n>       cap the download's speed: 1500k, 5m (default: none)
  --eval           measure the pack against the original when it is done;
                   the report goes to <out>.eval.json
  --download-only  fetch the 16-bit files and stop
  --dry-run        check everything and print the plan; download and convert nothing
  --force          go on even when the check says there is not enough room
  -- <options>     the rest goes to the converter as it is: -- --calib-bs 16
  -h, --help       this text
  -V, --version    the version

  <packs> is /opt/models/fitq when it exists, else ~/.local/share/fitq.

environment:
  HF_TOKEN         your Hugging Face token, for a private or gated model
                   (default: the one `hf auth login` saved)
  CUDA_HOME        the CUDA toolkit to use (default: the newest one that knows the GPU)
  MODEL2FITQ_FITQ  another converter: a checkout's folder or a git URL";

#[derive(Debug, Default, PartialEq)]
pub struct Args {
    pub model: String,
    pub bpw: String,
    pub quality: String,
    pub gpu: Option<u32>,
    pub src: Option<PathBuf>,
    pub rate: Option<String>,
    pub out: Option<PathBuf>,
    pub work: Option<PathBuf>,
    pub eval: bool,
    pub download_only: bool,
    pub dry_run: bool,
    pub force: bool,
    pub extra: Vec<String>,
}

pub fn parse_args(argv: &[String]) -> Result<Args, String> {
    let mut args = Args { bpw: "4.0".into(), quality: "max".into(), ..Args::default() };
    let mut it = argv.iter();
    while let Some(a) = it.next() {
        let mut value = || it.next().cloned().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--bpw" => args.bpw = value()?,
            "--quality" => args.quality = value()?,
            "--gpu" => args.gpu = Some(value()?.parse().map_err(|_| "--gpu takes a GPU's number")?),
            "--src" => args.src = Some(value()?.into()),
            "--rate" => args.rate = Some(value()?),
            "--out" => args.out = Some(value()?.into()),
            "--work" => args.work = Some(value()?.into()),
            "--eval" => args.eval = true,
            "--download-only" => args.download_only = true,
            "--dry-run" => args.dry_run = true,
            "--force" => args.force = true,
            "--" => {
                args.extra = it.cloned().collect();
                break;
            }
            flag if flag.starts_with('-') => return Err(format!("unknown option {flag}")),
            model if args.model.is_empty() => args.model = model.into(),
            extra => return Err(format!("one model at a time: {extra} is a second")),
        }
    }
    if args.model.is_empty() {
        return Err("which model?".into());
    }
    if args.bpw.parse::<f64>().map_or(true, |b| !(2.0..=8.0).contains(&b)) {
        return Err(format!("--bpw {} is not a number from 2 to 8", args.bpw));
    }
    if let Some(rate) = args.rate.as_deref().filter(|r| !is_rate(r)) {
        return Err(format!("--rate {rate} is not a speed like 1500k or 5m"));
    }
    if !["max", "standard", "fast"].contains(&args.quality.as_str()) {
        return Err(format!("--quality {} is not max, standard or fast", args.quality));
    }
    Ok(args)
}

/// A speed as curl takes it: digits, then an optional k, m or g.
fn is_rate(rate: &str) -> bool {
    let digits = rate.strip_suffix(['k', 'K', 'm', 'M', 'g', 'G']).unwrap_or(rate);
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

/// The repo a model names: "owner/name", or the link to its page.
pub fn repo(model: &str) -> Option<String> {
    let path = ["https://huggingface.co/", "http://huggingface.co/", "huggingface.co/"]
        .iter()
        .find_map(|p| model.strip_prefix(p))
        .map(|p| p.split(['?', '#']).next().unwrap_or(p));
    let mut parts = path.unwrap_or(model).trim_end_matches('/').split('/');
    let (owner, name) = (parts.next()?, parts.next()?);
    // Beyond owner/name only a link may go on: /tree/main, /blob/main/…
    let ends = parts.next().is_none() || path.is_some();
    let word = |s: &str| {
        !s.is_empty() && !s.starts_with(['.', '-']) && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
    };
    (ends && word(owner) && word(name)).then(|| format!("{owner}/{name}"))
}

/// The model's name from its folder. Hugging Face's own cache keeps it two
/// folders up: models--owner--name/snapshots/<revision>.
pub fn folder_name(dir: &Path) -> String {
    let name = |p: &Path| p.file_name().unwrap_or_default().to_string_lossy().into_owned();
    let cached = dir.parent().filter(|p| name(p) == "snapshots").and_then(Path::parent).map(name);
    let cached = cached.as_deref().and_then(|n| n.strip_prefix("models--")?.rsplit("--").next().map(String::from));
    cached.unwrap_or_else(|| name(dir))
}

/// The pack's folder name: "Swift-Qwen4-35B-A3B-FITQ-4.00bpw".
pub fn pack_name(model: &str, bpw: &str) -> String {
    format!("{model}-FITQ-{:.2}bpw", bpw.parse::<f64>().unwrap_or(4.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(s: &str) -> Result<Args, String> {
        parse_args(&s.split_whitespace().map(String::from).collect::<Vec<_>>())
    }

    #[test]
    fn one_model_is_enough() {
        let a = parse("a/b").unwrap();
        assert_eq!(a, Args { model: "a/b".into(), bpw: "4.0".into(), quality: "max".into(), ..Args::default() });
    }

    #[test]
    fn the_command_line_reads_and_refuses() {
        let a = parse("a/b --gpu 1 --quality fast --work /w --eval --rate 1500k --src /s -- --calib-bs 16").unwrap();
        assert_eq!((a.gpu, a.quality.as_str(), a.work, a.eval), (Some(1), "fast", Some("/w".into()), true));
        assert_eq!((a.rate.as_deref(), a.src), (Some("1500k"), Some("/s".into())));
        assert_eq!(a.extra, ["--calib-bs", "16"]);
        assert_eq!(parse("a/b --gpu").unwrap_err(), "--gpu needs a value");
        for bad in ["--gpu 1", "a/b c/d", "a/b --bpw 12", "a/b --bpw x", "a/b --quality best", "a/b --fast", "a/b --rate fast"] {
            assert!(parse(bad).is_err(), "{bad}");
        }
        assert!(is_rate("5m") && is_rate("200000") && !is_rate("k") && !is_rate("5mk") && !is_rate("1.5m"));
    }

    #[test]
    fn a_repo_is_a_name_or_a_link() {
        for ok in ["Qwen/Qwen3-0.6B", "https://huggingface.co/Qwen/Qwen3-0.6B", "huggingface.co/Qwen/Qwen3-0.6B/tree/main?x=1"] {
            assert_eq!(repo(ok).as_deref(), Some("Qwen/Qwen3-0.6B"), "{ok}");
        }
        for bad in ["Qwen3", "./models/x", "../x", "/opt/models/x", "a/b/c", "a/b c", "a/..", "https://example.com/a/b", ""] {
            assert_eq!(repo(bad), None, "{bad}");
        }
    }

    #[test]
    fn the_pack_is_named_after_the_model() {
        assert_eq!(pack_name("Swift-Qwen4-35B-A3B", "4.0"), "Swift-Qwen4-35B-A3B-FITQ-4.00bpw");
        assert_eq!(folder_name(Path::new("/m/Swift-Qwen4")), "Swift-Qwen4");
        assert_eq!(folder_name(Path::new("/c/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de")), "Qwen3-0.6B");
        assert_eq!(pack_name("Y", "3.5"), "Y-FITQ-3.50bpw");
    }
}
