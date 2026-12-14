//! model2fitq: one command from a 16-bit model to a FITQ pack the TensorFold
//! engine serves.
//!
//! It drives the FITQ converter (github.com/Morrowmake/fitq) rather than
//! replacing it: the converter's trellis search already runs as CUDA kernels,
//! and its quality is its method. What this adds is the path around it — the
//! download, a check that the disk, the RAM and the one GPU it may use have
//! room *before* hours of work start, the conversion on that GPU alone, and
//! the pack's quality measured at the end.
//!
//! Everything that decides is a pure function of text and numbers (tested
//! below); `main` is the only place that touches the world.
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};

const USAGE: &str = "\
model2fitq <model> [options]

  <model>          a Hugging Face repo (owner/name) or a folder holding the
                   model's 16-bit safetensors

  --bpw <n>        bits per weight of the pack (default 4.0)
  --quality <q>    max | standard | fast (default max: the best pack, the longest run)
  --gpu <n>        the one GPU to convert on (default: the one with the most free memory;
                   never one with a display)
  --src <dir>      where a repo's 16-bit files are kept (default <packs>/src/<name>)
  --rate <n>       cap the download's speed, as curl writes it: 1500k, 5m (default: none)
  --download-only  fetch the 16-bit files and stop
  --out <dir>      the pack's folder (default <packs>/<name>-FITQ-<bpw>bpw)
  --work <dir>     scratch space, deleted when the pack verifies (default <out>.work)
  --eval           measure the pack against the original when it is done
  --dry-run        check everything and print the plan; start nothing
  --force          go on even when the check says there is not enough room
  -- <options>     the rest goes to the converter as it is: -- --calib-bs 16

  <packs> is /opt/models/fitq when it exists, else ~/.local/share/fitq.
  A repo's download resumes where it stopped, file by file.
  A run that was stopped continues where it was: give the same command again.

environment:
  MODEL2FITQ_FITQ  the converter: a checkout's folder or a git URL
                   (default git+https://github.com/Morrowmake/fitq.git)
  CUDA_HOME        the CUDA toolkit whose nvcc compiles the converter's kernels";

/// The converter, when the environment names none.
const FITQ_GIT: &str = "git+https://github.com/Morrowmake/fitq.git";

/// GPU memory kept free beyond what the converter says it peaks at.
const GPU_MARGIN_GIB: f64 = 0.5;

/// What the command line asked for.
#[derive(Debug, PartialEq)]
struct Args {
    model: String,
    bpw: String,
    quality: String,
    gpu: Option<u32>,
    src: Option<PathBuf>,
    rate: Option<String>,
    out: Option<PathBuf>,
    work: Option<PathBuf>,
    eval: bool,
    download_only: bool,
    dry_run: bool,
    force: bool,
    extra: Vec<String>,
}

/// The command line into `Args`, or why not. Pure.
fn parse_args(argv: &[String]) -> Result<Args, String> {
    let mut args = Args {
        model: String::new(),
        bpw: "4.0".into(),
        quality: "max".into(),
        gpu: None,
        src: None,
        rate: None,
        out: None,
        work: None,
        eval: false,
        download_only: false,
        dry_run: false,
        force: false,
        extra: Vec::new(),
    };
    let mut it = argv.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or(format!("{name} needs a value"));
        match a.as_str() {
            "--bpw" => args.bpw = value("--bpw")?,
            "--quality" => args.quality = value("--quality")?,
            "--gpu" => args.gpu = Some(value("--gpu")?.parse().map_err(|_| "--gpu takes a GPU's number")?),
            "--src" => args.src = Some(value("--src")?.into()),
            "--rate" => args.rate = Some(value("--rate")?),
            "--out" => args.out = Some(value("--out")?.into()),
            "--work" => args.work = Some(value("--work")?.into()),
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
    if args.rate.as_deref().is_some_and(|r| !is_rate(r)) {
        return Err(format!("--rate {} is not a speed like 1500k or 5m", args.rate.as_deref().unwrap_or_default()));
    }
    if !["max", "standard", "fast"].contains(&args.quality.as_str()) {
        return Err(format!("--quality {} is not max, standard or fast", args.quality));
    }
    Ok(args)
}

/// A speed as curl takes it: digits, then an optional k, m or g.
fn is_rate(rate: &str) -> bool {
    let digits = rate.trim_end_matches(['k', 'K', 'm', 'M', 'g', 'G']);
    !digits.is_empty() && digits.len() + 1 >= rate.len() && digits.bytes().all(|b| b.is_ascii_digit())
}

/// A repo's files and their sizes, from the Hub's listing
/// (`/api/models/<repo>?blobs=true`): each entry's "rfilename", then the
/// first "size" after it. The listing is flat enough to read without a JSON
/// library: a name never holds a quote, and its own size comes before the
/// nested "lfs" one.
fn parse_files(listing: &str) -> Vec<(String, u64)> {
    listing
        .split("\"rfilename\":\"")
        .skip(1)
        .filter_map(|entry| {
            let (name, rest) = entry.split_once('"')?;
            let size = rest.split_once("\"size\":")?.1;
            let digits: String = size.chars().take_while(char::is_ascii_digit).collect();
            Some((name.to_string(), digits.parse().ok()?))
        })
        .collect()
}

/// The model's own name: the last part of a repo or of a folder.
fn model_name(model: &str) -> &str {
    model.trim_end_matches('/').rsplit('/').next().unwrap_or(model)
}

/// The pack's folder name: "Swift-Qwen4-35B-A3B-FITQ-4.00bpw".
fn pack_name(model: &str, bpw: &str) -> String {
    format!("{}-FITQ-{:.2}bpw", model_name(model), bpw.parse::<f64>().unwrap_or(4.0))
}

/// What the converter's plan says the run needs, in bytes.
#[derive(Debug, Default, PartialEq)]
struct Needs {
    pack: u64,
    ram: u64,
    vram: u64,
    scratch: u64,
}

/// The number after `label` on its line of the plan, in bytes: "~276.4 GB"
/// is decimal, "~10.6 GiB" binary, as the converter writes them.
fn plan_bytes(plan: &str, label: &str) -> Option<u64> {
    let rest = plan.lines().find_map(|l| l.split_once(label).map(|(_, r)| r))?;
    let mut words = rest.split_whitespace();
    let n: f64 = words.next()?.trim_start_matches('~').parse().ok()?;
    let unit = match words.next()? {
        "GB" => 1e9,
        "GiB" => (1u64 << 30) as f64,
        _ => return None,
    };
    Some((n * unit) as u64)
}

/// The plan's four sizes; a plan without them is not one this tool can check.
fn parse_plan(plan: &str) -> Option<Needs> {
    Some(Needs {
        pack: plan_bytes(plan, "On-disk size (calculated):")?,
        ram: plan_bytes(plan, "Host RAM:")?,
        vram: plan_bytes(plan, "Peak GPU VRAM:")?,
        scratch: plan_bytes(plan, "Transient scratch disk:")?,
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Gpu {
    index: u32,
    free: u64,
    /// A monitor is connected to it, or it draws a desktop.
    display: bool,
}

/// The GPUs, from nvidia-smi's "1, 24467, 16531, No, Disabled" (index, total
/// and used MiB, display attached, display active).
fn parse_gpus(out: &str) -> Vec<Gpu> {
    out.lines()
        .filter_map(|l| {
            let f: Vec<&str> = l.split(',').map(str::trim).collect();
            let (total, used): (u64, u64) = (f.get(1)?.parse().ok()?, f.get(2)?.parse().ok()?);
            let display = *f.get(3)? == "Yes" || *f.get(4)? == "Enabled";
            Some(Gpu { index: f.first()?.parse().ok()?, free: total.saturating_sub(used) << 20, display })
        })
        .collect()
}

/// The GPU to convert on: the one asked for, else the one with the most free
/// memory. Never one with a display: a conversion there freezes the desktop.
fn pick_gpu(all: &[Gpu], want: Option<u32>) -> Result<Gpu, String> {
    if let Some(n) = want {
        let g = all.iter().find(|g| g.index == n).ok_or(format!("there is no GPU {n}"))?;
        return if g.display {
            Err(format!("GPU {n} has a display: a conversion there would freeze the desktop (--gpu another)"))
        } else {
            Ok(*g)
        };
    }
    if all.is_empty() {
        return Err("no NVIDIA GPU found (nvidia-smi)".into());
    }
    all.iter()
        .filter(|g| !g.display)
        .max_by_key(|g| g.free)
        .copied()
        .ok_or("every GPU has a display: a conversion there would freeze the desktop".into())
}

/// What the machine has, in bytes.
#[derive(Debug, Default)]
struct Has {
    /// Free where the scratch goes and where the pack goes, and whether the
    /// two are one disk (then one free space pays for both).
    work_free: u64,
    out_free: u64,
    same_disk: bool,
    /// A scratch folder is already there: a run being continued, whose
    /// space is partly spent already — its size is not asked for again.
    resuming: bool,
    ram_free: u64,
    gpu_free: u64,
}

fn gb(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

/// Every reason the run cannot start, each with the numbers. Empty: go. Pure.
fn shortfalls(needs: &Needs, has: &Has, gpu: u32) -> Vec<String> {
    let scratch = if has.resuming { 0 } else { needs.scratch };
    let mut why = vec![];
    if has.same_disk {
        if has.work_free < scratch + needs.pack {
            why.push(format!(
                "disk: scratch and pack need {} together, {} is free (put --work on another disk)",
                gb(scratch + needs.pack),
                gb(has.work_free)
            ));
        }
    } else {
        if has.work_free < scratch {
            why.push(format!("scratch disk: {} needed, {} free (--work chooses another)", gb(scratch), gb(has.work_free)));
        }
        if has.out_free < needs.pack {
            why.push(format!("pack disk: {} needed, {} free (--out chooses another)", gb(needs.pack), gb(has.out_free)));
        }
    }
    if has.ram_free < needs.ram {
        why.push(format!("RAM: {} needed, {} available", gb(needs.ram), gb(has.ram_free)));
    }
    let vram = needs.vram + (GPU_MARGIN_GIB * (1u64 << 30) as f64) as u64;
    if has.gpu_free < vram {
        why.push(format!("GPU {gpu}: {} needed, {} free (close what is using it, or --gpu another)", gb(vram), gb(has.gpu_free)));
    }
    why
}

// ---- the world ----

fn home() -> PathBuf {
    std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default()
}

fn packs_home() -> PathBuf {
    let shared = Path::new("/opt/models/fitq");
    if shared.is_dir() { shared.into() } else { home().join(".local/share/fitq") }
}

/// The nearest folder that exists, at or above `path`: where its bytes will land.
fn existing(path: &Path) -> &Path {
    path.ancestors().find(|p| p.exists()).unwrap_or(Path::new("/"))
}

/// Free bytes on the disk `path` will live on, and that disk's id.
fn disk(path: &Path) -> (u64, u64) {
    use std::os::unix::fs::MetadataExt;
    let at = existing(path);
    let free = Command::new("df")
        .args(["-B1", "--output=avail"])
        .arg(at)
        .output()
        .ok()
        .and_then(|o| String::from_utf8_lossy(&o.stdout).lines().nth(1)?.trim().parse().ok())
        .unwrap_or(0);
    (free, std::fs::metadata(at).map_or(0, |m| m.dev()))
}

fn gpus() -> Vec<Gpu> {
    Command::new("nvidia-smi")
        .args(["--query-gpu=index,memory.total,memory.used,display_attached,display_active", "--format=csv,noheader,nounits"])
        // Between-layer data on disk, not in shared memory: the converter deletes the
        // latter when it crashes, and then the run cannot continue.
        .env("FITQ_SHM_STREAMS", "0")
        .env("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        .output()
        .map(|o| parse_gpus(&String::from_utf8_lossy(&o.stdout)))
        .unwrap_or_default()
}

fn ram_free() -> u64 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|m| m.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?.split_whitespace().next()?.parse::<u64>().ok())
        .map_or(0, |kb| kb << 10)
}

/// The converter's command on the one GPU: `uvx` runs it from its source, so
/// nothing is installed beside the user's own Python.
fn fitq(gpu: u32) -> Command {
    let src = std::env::var("MODEL2FITQ_FITQ").unwrap_or_else(|_| FITQ_GIT.into());
    let from = if Path::new(&src).is_dir() { format!("{src}[cuda]") } else { format!("fitq[cuda] @ {src}") };
    let mut cmd = Command::new("uvx");
    // tiktoken: some models ship their vocabulary in that format only.
    cmd.args(["--from", &from, "--with", "tiktoken", "fitq"])
        // Between-layer data on disk, not in shared memory: the converter deletes the
        // latter when it crashes, and then the run cannot continue.
        .env("FITQ_SHM_STREAMS", "0")
        .env("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        .env("CUDA_VISIBLE_DEVICES", gpu.to_string());
    if let Some(cuda) = std::env::var_os("CUDA_HOME") {
        let bin = Path::new(&cuda).join("bin");
        let path = std::env::var_os("PATH").unwrap_or_default();
        cmd.env("PATH", std::env::join_paths(std::iter::once(bin).chain(std::env::split_paths(&path))).unwrap_or(path));
    }
    cmd
}

/// A repo's files into `to`, one curl each: a file already whole is
/// skipped, a partial one continues, and `rate` caps the speed. Every file
/// must end at the size the Hub lists for it.
fn download(repo: &str, to: &Path, rate: Option<&str>) -> Result<(), String> {
    let on_disk = |name: &str| std::fs::metadata(to.join(name)).map_or(0, |m| m.len());
    let listing = Command::new("curl")
        .args(["-sS", "--fail", "-L", &format!("https://huggingface.co/api/models/{repo}?blobs=true")])
        .stderr(Stdio::inherit())
        .output()
        .map_err(|e| format!("curl could not start: {e}"))?;
    let files = parse_files(&String::from_utf8_lossy(&listing.stdout));
    if files.is_empty() {
        return Err(format!("{repo}: the Hub lists no files (is the name right?)"));
    }
    let todo: Vec<&(String, u64)> = files.iter().filter(|(name, size)| on_disk(name) != *size).collect();
    let left: u64 = todo.iter().map(|(name, size)| size.saturating_sub(on_disk(name))).sum();
    eprintln!(
        "\n== download {repo} to {}: {} of {} files whole, {} to go{}",
        to.display(),
        files.len() - todo.len(),
        files.len(),
        gb(left),
        rate.map_or(String::new(), |r| format!(", capped at {r}/s")),
    );
    for (name, size) in todo {
        let file = to.join(name);
        if let Some(dir) = file.parent() {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        eprintln!("-> {name} ({})", gb(*size));
        let mut curl = Command::new("curl");
        curl.args(["-sS", "-L", "--fail", "--retry", "20", "--retry-delay", "10", "--retry-all-errors", "-C", "-", "-o"])
            .arg(&file)
            .arg(format!("https://huggingface.co/{repo}/resolve/main/{name}"));
        if let Some(rate) = rate {
            curl.args(["--limit-rate", rate]);
        }
        match curl.status() {
            Ok(s) if s.success() && on_disk(name) == *size => {}
            Ok(s) => return Err(format!("{name}: the download ended at {} of {} ({s})", gb(on_disk(name)), gb(*size))),
            Err(e) => return Err(format!("curl could not start: {e}")),
        }
    }
    Ok(())
}

/// Runs a step with its output on the terminal; a failure names the step.
fn run(step: &str, cmd: &mut Command) -> Result<(), String> {
    eprintln!("\n== {step}");
    match cmd.status() {
        Ok(s) if s.success() => Ok(()),
        Ok(s) => Err(format!("{step} failed ({s})")),
        Err(e) => Err(format!("{step} could not start: {e}")),
    }
}

fn convert(args: &Args) -> Result<(), String> {
    let packs = packs_home();
    // The source: a folder as given, a repo downloaded beside the packs.
    let src = if Path::new(&args.model).is_dir() {
        PathBuf::from(&args.model)
    } else {
        let to = args.src.clone().unwrap_or_else(|| packs.join("src").join(model_name(&args.model)));
        if !args.dry_run {
            download(&args.model, &to, args.rate.as_deref())?;
        }
        to
    };
    if args.download_only {
        eprintln!("\nthe 16-bit files are in {}", src.display());
        return Ok(());
    }
    let out = args.out.clone().unwrap_or_else(|| packs.join(pack_name(&args.model, &args.bpw)));
    let work = args.work.clone().unwrap_or_else(|| PathBuf::from(format!("{}.work", out.display())));

    let Gpu { index: gpu, free: gpu_free, .. } = pick_gpu(&gpus(), args.gpu)?;

    // The plan reads headers only: seconds, no GPU. A source not downloaded
    // yet (a dry run) is planned from the repo.
    let planned: &Path = if src.is_dir() { &src } else { Path::new(&args.model) };
    eprintln!("\n== plan {} at {} bpw", planned.display(), args.bpw);
    let plan = fitq(gpu)
        .args(["plan", "--model"])
        .arg(planned)
        .args(["--bpw", &args.bpw, "--quality", &args.quality])
        .stderr(Stdio::inherit())
        .output()
        .map_err(|e| format!("the converter could not start (is uv installed?): {e}"))?;
    let plan = String::from_utf8_lossy(&plan.stdout).into_owned();
    print!("{plan}");
    let needs = parse_plan(&plan).ok_or("the converter gave no plan for this model: see its message above")?;

    let ((work_free, work_disk), (out_free, out_disk)) = (disk(&work), disk(&out));
    let has = Has { work_free, out_free, same_disk: work_disk == out_disk, resuming: work.is_dir(), ram_free: ram_free(), gpu_free };
    eprintln!(
        "\n== check\n  source   {}\n  pack     {} ({})\n  scratch  {} ({}{})\n  GPU {gpu}    {} free, {} needed\n  RAM      {} available, {} needed",
        src.display(),
        out.display(),
        gb(needs.pack),
        work.display(),
        gb(needs.scratch),
        if has.resuming { ", continuing" } else { "" },
        gb(gpu_free),
        gb(needs.vram),
        gb(has.ram_free),
        gb(needs.ram),
    );
    let why = shortfalls(&needs, &has, gpu);
    if !why.is_empty() {
        let short = format!("not enough room:\n  - {}", why.join("\n  - "));
        if !args.force {
            return Err(short);
        }
        eprintln!("\n{short}\n--force: going on anyway");
    }
    if args.dry_run {
        eprintln!("\nall checks pass; without --dry-run the conversion starts");
        return Ok(());
    }

    run(
        &format!("convert on GPU {gpu} ({} quality)", args.quality),
        fitq(gpu)
            .args(["quantize", "--model"])
            .arg(&src)
            .args(["--bpw", &args.bpw, "--quality", &args.quality, "--out"])
            .arg(&out)
            .arg("--work")
            .arg(&work)
            .args(&args.extra),
    )?;
    // The engine reads tokenizer.json and a chat template. A model that keeps
    // them in tokenizer-compat/ has them copied beside the pack.
    for name in ["tokenizer.json", "chat_template.jinja"] {
        let (from, to) = (src.join("tokenizer-compat").join(name), out.join(name));
        if from.is_file() && !to.exists() {
            std::fs::copy(&from, &to).map_err(|e| format!("{}: {e}", to.display()))?;
        }
    }
    if args.eval {
        run(
            "measure the pack against the original",
            fitq(gpu).args(["eval", "--orig"]).arg(&src).arg("--quant").arg(&out).arg("--out").arg(out.join("eval.json")),
        )?;
    }
    eprintln!("\ndone: {}\nthe 16-bit source in {} can go now", out.display(), src.display());
    Ok(())
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    if argv.is_empty() || argv.iter().any(|a| a == "-h" || a == "--help") {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    match parse_args(&argv).map_err(|e| (2, format!("{e}\n\n{USAGE}"))).and_then(|a| convert(&a).map_err(|e| (1, e))) {
        Ok(()) => ExitCode::SUCCESS,
        Err((code, why)) => {
            eprintln!("model2fitq: {why}");
            ExitCode::from(code)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn argv(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }

    #[test]
    fn the_command_line_reads_and_refuses() {
        let a = parse_args(&argv("ukisai/Swift-Qwen4-35B-A3B --gpu 1 --quality fast --work /home/w --eval")).unwrap();
        assert_eq!((a.model.as_str(), a.bpw.as_str(), a.quality.as_str()), ("ukisai/Swift-Qwen4-35B-A3B", "4.0", "fast"));
        assert_eq!((a.gpu, a.work, a.eval, a.dry_run), (Some(1), Some("/home/w".into()), true, false));
        let a = parse_args(&argv("a/b --rate 1500k --src /opt/src/b")).unwrap();
        assert_eq!((a.rate.as_deref(), a.src), (Some("1500k"), Some("/opt/src/b".into())));
        assert!(parse_args(&argv("a/b --rate fast")).is_err(), "a rate is digits and a unit");
        assert!(is_rate("5m") && is_rate("200000") && !is_rate("k") && !is_rate("5mk") && !is_rate("1.5m"));
        assert!(parse_args(&argv("--gpu 1")).is_err(), "no model");
        assert!(parse_args(&argv("a/b c/d")).is_err(), "two models");
        assert!(parse_args(&argv("a/b --bpw 12")).is_err(), "bpw out of range");
        assert!(parse_args(&argv("a/b --quality best")).is_err());
        assert!(parse_args(&argv("a/b --gpu")).is_err(), "a value is missing");
        assert!(parse_args(&argv("a/b --fast")).is_err(), "unknown option");
    }

    /// The Hub's listing, cut to two entries: the file's own size comes
    /// before the nested lfs one.
    #[test]
    fn the_listing_reads_names_and_sizes() {
        let listing = r#"{"id":"a/b","siblings":[{"rfilename":"config.json","blobId":"x","size":3831},{"rfilename":"model-00001-of-00033.safetensors","blobId":"y","size":3836214480,"lfs":{"sha256":"z","size":3836214480,"pointerSize":135}}],"usedStorage":9}"#;
        assert_eq!(
            parse_files(listing),
            [("config.json".to_string(), 3831), ("model-00001-of-00033.safetensors".to_string(), 3836214480)]
        );
        assert!(parse_files(r#"{"error":"Repository not found"}"#).is_empty());
    }

    #[test]
    fn the_names_come_from_the_model() {
        assert_eq!(model_name("ukisai/Swift-Qwen4-35B-A3B"), "Swift-Qwen4-35B-A3B");
        assert_eq!(model_name("/opt/models/src/Swift-Qwen4-35B-A3B/"), "Swift-Qwen4-35B-A3B");
        assert_eq!(pack_name("ukisai/Swift-Qwen4-35B-A3B", "4.0"), "Swift-Qwen4-35B-A3B-FITQ-4.00bpw");
        assert_eq!(pack_name("x/Y", "3.5"), "Y-FITQ-3.50bpw");
    }

    /// The converter's own plan text, as it printed for Swift-Qwen4.
    const PLAN: &str = "\
FITQ Quantization Plan (MoE, 40 layers, 56.82B params)
  On-disk size (calculated):       39.82 GB  (includes 0.45 GB vision (int8))
    Total VRAM per card:           23.29 GiB  (active usage 21.29 GiB)
  Estimated conversion-time resources (calculated):
    Host RAM:                    ~16.2 GiB
    Peak GPU VRAM:               ~10.6 GiB  (auto row-chunk=auto, segment=auto)
    Transient scratch disk:      ~276.4 GB
";

    #[test]
    fn the_plan_reads_its_four_sizes() {
        let n = parse_plan(PLAN).unwrap();
        assert_eq!(n.pack, 39_820_000_000);
        assert_eq!(n.scratch, 276_400_000_000);
        assert_eq!(n.vram, (10.6 * (1u64 << 30) as f64) as u64);
        assert_eq!(n.ram, (16.2 * (1u64 << 30) as f64) as u64);
        assert_eq!(parse_plan("error: unsupported architecture"), None);
    }

    #[test]
    fn the_gpus_read_their_free_memory() {
        let g = parse_gpus("0, 24467, 23694, Yes, Enabled\n1, 24467, 16531, No, Disabled\njunk\n");
        assert_eq!(g, [Gpu { index: 0, free: 773 << 20, display: true }, Gpu { index: 1, free: 7936 << 20, display: false }]);
    }

    #[test]
    fn a_gpu_with_a_display_is_never_picked() {
        let all = parse_gpus("0, 24467, 500, Yes, Enabled\n1, 24467, 16531, No, Disabled\n2, 24467, 400, No, Enabled\n");
        assert_eq!(pick_gpu(&all, None).unwrap().index, 1, "the display ones have more free memory");
        assert_eq!(pick_gpu(&all, Some(1)).unwrap().index, 1);
        assert!(pick_gpu(&all, Some(0)).unwrap_err().contains("display"));
        assert!(pick_gpu(&all, Some(2)).unwrap_err().contains("display"));
        assert!(pick_gpu(&all, Some(7)).unwrap_err().contains("no GPU 7"));
        assert!(pick_gpu(&all[..1], None).unwrap_err().contains("every GPU"));
        assert!(pick_gpu(&[], None).unwrap_err().contains("no NVIDIA GPU"));
    }

    #[test]
    fn the_check_names_every_shortfall() {
        let needs = parse_plan(PLAN).unwrap();
        let roomy = Has { work_free: 433_000_000_000, out_free: 264_000_000_000, same_disk: false, resuming: false, ram_free: 150 << 30, gpu_free: 24 << 30 };
        assert!(shortfalls(&needs, &roomy, 1).is_empty());

        // One disk pays for scratch and pack together.
        let one = Has { work_free: 300_000_000_000, same_disk: true, ..roomy };
        assert_eq!(shortfalls(&needs, &one, 1).len(), 1, "276.4 + 39.8 does not fit 300");
        // A run being continued has spent its scratch already.
        assert!(shortfalls(&needs, &Has { resuming: true, ..one }, 1).is_empty());

        let tight = Has { work_free: 100_000_000_000, out_free: 1_000_000_000, same_disk: false, resuming: false, ram_free: 8 << 30, gpu_free: 7936 << 20 };
        let why = shortfalls(&needs, &tight, 1);
        assert_eq!(why.len(), 4, "{why:?}");
        assert!(why[3].starts_with("GPU 1: 11.9 GB needed, 8.3 GB free"), "{}", why[3]);
    }
}
