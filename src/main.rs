//! model2fitq: one command from a 16-bit model to a FITQ pack the TensorFold
//! engine serves.
//!
//! It drives the FITQ converter rather than replacing it: the converter's
//! search already runs as CUDA kernels, and its quality is its method. What
//! this adds is the path around it: the download, the right compiler, the
//! settings the engine needs, and a check that everything fits *before*
//! hours of work start.
//!
//! What decides is a pure function of text and numbers, tested beside it;
//! each module keeps what touches the world under its own heading.
mod cli;
mod converter;
mod hub;
mod machine;

use cli::{Args, USAGE};
use converter::{Converter, state_dir};
use machine::Disk;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::Instant;

pub fn size(bytes: u64) -> String {
    match bytes as f64 {
        b if b < 1e6 => format!("{:.0} KB", (b / 1e3).ceil()),
        b if b < 1e9 => format!("{:.0} MB", b / 1e6),
        b => format!("{:.1} GB", b / 1e9),
    }
}

pub fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

pub fn home() -> PathBuf {
    std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default()
}

/// Runs a step with its output on the terminal; a failure names the step.
pub fn run(step: &str, cmd: &mut Command) -> Result<(), String> {
    eprintln!("\n== {step}");
    match cmd.status() {
        Ok(s) if s.success() => Ok(()),
        Ok(s) => Err(format!("{step}: failed ({s}), see the message above")),
        Err(e) => Err(format!("{step}: could not start: {e}")),
    }
}

fn packs_home() -> PathBuf {
    let shared = Path::new("/opt/models/fitq");
    if shared.is_dir() && machine::writable(shared) { shared.into() } else { home().join(".local/share/fitq") }
}

fn took(secs: u64) -> String {
    match (secs / 3600, secs / 60 % 60) {
        (0, 0) => format!("{secs} s"),
        (0, m) => format!("{m} min"),
        (h, m) => format!("{h} h {m} min"),
    }
}

/// Where the scratch goes: where it already is, else the first place with
/// the room, else the first (whose shortfall is then reported).
fn pick_work(places: &[(PathBuf, bool)], fits: impl Fn(&Path) -> bool) -> &Path {
    let started = places.iter().find(|(_, exists)| *exists);
    &started.or_else(|| places.iter().find(|(p, _)| fits(p))).unwrap_or(&places[0]).0
}

fn lock_path(name: &str) -> PathBuf {
    state_dir().join(format!("{name}.lock"))
}

/// One run per pack: a second one would write into the first one's files.
/// The lock goes with the processes that hold it, however they end.
fn lock(name: &str) -> Result<std::fs::File, String> {
    let path = lock_path(name);
    let io = |e: std::io::Error| format!("{}: {e}", path.display());
    std::fs::create_dir_all(state_dir()).map_err(io)?;
    let file = std::fs::File::create(&path).map_err(io)?;
    match file.try_lock() {
        Ok(()) => Ok(file),
        Err(std::fs::TryLockError::WouldBlock) => Err(format!("{name} is being made by another model2fitq right now")),
        Err(std::fs::TryLockError::Error(e)) => Err(io(e)),
    }
}

/// The files a run keeps beside the converter. They go when the run ends,
/// whatever its end, but stay while there is a conversion to continue.
struct Kept {
    files: [PathBuf; 2],
    stay: bool,
    /// Held until the files are gone, so that they are never a next run's.
    _lock: std::fs::File,
}

impl Drop for Kept {
    fn drop(&mut self) {
        if !self.stay {
            self.files.iter().for_each(|f| drop(std::fs::remove_file(f)));
        }
    }
}

/// A folder that can be a source, checked before anything is asked of the
/// converter.
fn check_source(dir: &Path) -> Result<(), String> {
    let names: Vec<String> =
        std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    let lacks = |what: &str| Err(format!("{}: {what}; name the folder of the original 16-bit model", dir.display()));
    if !names.iter().any(|n| n.ends_with(".safetensors")) {
        return lacks(if names.iter().any(|n| n.ends_with(".gguf")) { "a GGUF is already compressed" } else { "no safetensors in it" });
    }
    if !names.iter().any(|n| n == "config.json") { lacks("no config.json in it") } else { Ok(()) }
}

/// What the converter leaves behind: the tokenizer.json and chat template the
/// engine reads, when the model keeps them in tokenizer-compat/, and the
/// notice a licence asks to pass on.
fn complete(src: &Path, out: &Path) -> Result<(), String> {
    let compat = src.join("tokenizer-compat");
    for (dir, name) in [(&*compat, "tokenizer.json"), (&compat, "chat_template.jinja"), (src, "NOTICE"), (src, "NOTICE.txt"), (src, "NOTICE.md")] {
        let (from, to) = (dir.join(name), out.join(name));
        if from.is_file() && !to.exists() {
            std::fs::copy(&from, &to).map_err(|e| format!("{}: {e}", to.display()))?;
        }
    }
    Ok(())
}

fn convert(args: &Args) -> Result<(), String> {
    let began = Instant::now();
    if !home().is_absolute() {
        return Err("HOME is not set".into());
    }
    // A folder as given, or a repo whose files are kept beside the packs.
    let local = std::fs::canonicalize(&args.model).ok().filter(|p| p.is_dir());
    let repo = match &local {
        Some(_) => None,
        None => Some(cli::repo(&args.model).ok_or(format!("{}: no such folder, and not a repo's name (owner/name)", args.model))?),
    };
    let name = match (&local, &repo) {
        (Some(dir), _) => cli::folder_name(dir),
        (_, repo) => repo.as_deref().and_then(|r| r.rsplit('/').next()).unwrap_or_default().into(),
    };
    let packs = packs_home();
    let absolute = |p: PathBuf| std::path::absolute(&p).unwrap_or(p);
    let src = local.unwrap_or_else(|| absolute(args.src.clone().unwrap_or_else(|| packs.join("src").join(&name))));
    let out = absolute(args.out.clone().unwrap_or_else(|| packs.join(cli::pack_name(&name, &args.bpw))));
    let pack = out.file_name().ok_or("--out names no folder")?.to_string_lossy().into_owned();
    let mut revision = None;
    if let Some(repo) = &repo {
        let other = |what: &str, e: String| format!("{e}: name another folder with {what}");
        // The files of a pack fetched again are those it was made from.
        let packed = hub::held(&out, repo).map_err(|e| other("--out", e))?;
        revision = hub::held(&src, repo).map_err(|e| other("--src (and --out)", e))?.or(packed);
    }
    let places: Vec<(PathBuf, bool)> = match &args.work {
        Some(work) => vec![absolute(work.clone())],
        None => vec![PathBuf::from(format!("{}.work", out.display())), home().join(".cache/model2fitq").join(format!("{pack}.work"))],
    }
    .into_iter()
    .map(|p| (p.clone(), p.join("pipeline_state.json").is_file()))
    .collect();
    let resuming = places.iter().any(|(_, exists)| *exists);
    // The converter writes the checksum when the pack has passed its
    // verification, and then deletes the scratch.
    let finished = out.join("model.fitq.sha256").is_file() && !resuming;

    let programs = ["uv", "curl", "sha256sum", "nvidia-smi", "nice", "ionice", "g++"];
    let absent = machine::absent(if args.download_only { &programs[1..3] } else { &programs });
    if !absent.is_empty() {
        return Err(format!("missing programs: {} (uv is at https://docs.astral.sh/uv)", absent.join(", ")));
    }

    // A run being continued has its files: no network needed.
    let listing = match &repo {
        Some(repo) if !(resuming || finished) || args.download_only => Some(hub::list(repo, revision.as_deref())?),
        _ => None,
    };
    let lock = lock(&pack)?;
    let (to_fetch, fetch_bytes) = listing.as_ref().map_or((false, 0), |l| {
        let (todo, left) = hub::missing(&l.files, &src);
        (!todo.is_empty(), left)
    });
    let download = || match (&repo, &listing) {
        (Some(repo), Some(listing)) => hub::download(repo, listing, &src, args.rate.as_deref()),
        _ => Ok(()),
    };
    let settings = state_dir().join(format!("{pack}.settings.json"));
    let mut kept = Kept { files: [settings.clone(), lock_path(&pack)], stay: resuming, _lock: lock.try_clone().map_err(|e| format!("lock: {e}"))? };
    if args.download_only {
        let short = machine::short_disks(&[("download", &machine::disk(&src), fetch_bytes)]);
        if !short.is_empty() && !args.force {
            return Err(format!("not enough room:\n  - {}", short.join("\n  - ")));
        }
        if args.dry_run {
            println!("{} to download to {}", size(fetch_bytes), src.display());
            return Ok(());
        }
        download()?;
        println!("the 16-bit files are in {}", src.display());
        return Ok(());
    }
    if finished && (!args.eval || args.dry_run) {
        complete(&src, &out)?;
        println!("already converted: {}\nto make it again, delete that folder or name another with --out", out.display());
        return Ok(());
    }

    if !to_fetch {
        check_source(&src).map_err(|e| match &repo {
            Some(_) if finished => format!("--eval compares with the 16-bit files, and {} has none: --download-only fetches them again", src.display()),
            _ => e,
        })?;
    }

    let gpu = machine::pick_gpu(&machine::gpus(), args.gpu)?;
    let cuda = machine::pick_toolkit(&machine::toolkits(), &gpu.arch)?;
    let converter = Converter::ready(gpu.index, cuda.home, lock)?;
    // Beside the pack, not in it: the report names this machine's folders.
    let report = format!("{}.eval.json", out.display());
    let measure = || {
        let mut cmd = converter.eval();
        run("measure the pack against the original", cmd.arg("--orig").arg(&src).arg("--quant").arg(&out).arg("--out").arg(&report))
    };
    if finished {
        return measure();
    }

    // Files still to come are planned from the repo's headers.
    let planned = repo.as_deref().filter(|_| to_fetch).map_or(src.as_path(), Path::new);
    let own_settings = args.extra.iter().any(|a| a == "--model-settings" || a.starts_with("--model-settings="));
    let mut options: Vec<String> = ["--bpw", &args.bpw, "--quality", &args.quality].map(Into::into).into();
    eprintln!("\n== plan {} at {} bits per weight", planned.display(), args.bpw);
    let mut note = None;
    if !own_settings {
        note = converter::engine_note(&converter.engine_settings(planned, &settings)?);
        options.extend(["--model-settings".into(), settings.to_string_lossy().into_owned()]);
    }
    // Below 3 bits the converter wants to hear that it is meant.
    if args.bpw.parse::<f64>().is_ok_and(|b| b < 3.0) {
        options.push("--allow-lowbit".into());
    }
    let needs = converter.plan(planned, &options)?;

    let (src_disk, out_disk) = (machine::disk(&src), machine::disk(&out));
    // A run being continued has spent its scratch already.
    let scratch = if resuming { 0 } else { needs.scratch };
    let short_disks = |work: &Disk| {
        machine::short_disks(&[("scratch", work, scratch), ("pack", &out_disk, needs.pack), ("download", &src_disk, fetch_bytes)])
    };
    let work = pick_work(&places, |p| short_disks(&machine::disk(p)).is_empty());
    let ram_free = machine::ram_free();
    eprintln!("\n== check");
    eprintln!("  source   {}{}", src.display(), if to_fetch { format!(" ({} to download)", size(fetch_bytes)) } else { String::new() });
    eprintln!("  pack     {} ({})", out.display(), size(needs.pack));
    eprintln!("  scratch  {} ({})", work.display(), if resuming { "continuing".into() } else { size(needs.scratch) });
    eprintln!("  GPU {}    {} needed, {} free", gpu.index, size(needs.vram), size(gpu.free));
    eprintln!("  RAM      {} needed, {} free", size(needs.ram), size(ram_free));
    if let Some(note) = &note {
        eprintln!("\nNOTE: {note}");
    }
    let mut why = short_disks(&machine::disk(work));
    why.extend(machine::short_memory((needs.ram, ram_free), (needs.vram, gpu.free), gpu.index));
    if !why.is_empty() {
        let short = format!("not enough room:\n  - {}", why.join("\n  - "));
        if !args.force {
            return Err(format!("{short}\n--work, --out and --src choose other disks; --force goes on anyway (the needs are estimates)"));
        }
        eprintln!("\n{short}\n--force: going on anyway");
    }
    if let Some(dir) = [&src, &out, work].into_iter().skip(usize::from(!to_fetch)).find(|d| !machine::writable(d)) {
        return Err(format!("{}: cannot write there", dir.display()));
    }
    if args.dry_run {
        println!("\nready: without --dry-run the conversion starts");
        return Ok(());
    }

    converter.compile()?;
    download()?;
    if to_fetch && !own_settings {
        converter.engine_settings(&src, &settings)?;
    }
    eprintln!("\nSafe to stop at any time: the same command continues.");
    kept.stay = true;
    let mut quantize = converter.fitq(["quantize", "--model"]);
    quantize.arg(&src).args(&options).arg("--out").arg(&out).arg("--work").arg(work).args(&args.extra);
    run(&format!("convert on GPU {} ({} quality)", gpu.index, args.quality), &mut quantize)
        .map_err(|e| format!("{e}\nthe same command continues from the last finished step; to start over, delete {}", work.display()))?;
    kept.stay = false;
    complete(&src, &out)?;
    if repo.is_some() && src.join(hub::ORIGIN).is_file() {
        std::fs::copy(src.join(hub::ORIGIN), out.join(hub::ORIGIN)).map_err(|e| format!("{}: {e}", out.display()))?;
    }
    if args.eval {
        measure()?;
    }
    println!("\ndone in {}: {}", took(began.elapsed().as_secs()), out.display());
    if let Some(note) = note {
        println!("NOTE: {note}");
    }
    if repo.is_some() {
        println!("the 16-bit files are no longer needed: {}", src.display());
    }
    Ok(())
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    // What follows -- is the converter's, its --help too.
    let asks = |long: &str, short: &str| argv.iter().take_while(|a| *a != "--").any(|a| a == long || a == short);
    if argv.is_empty() || asks("--help", "-h") {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    if asks("--version", "-V") {
        println!("model2fitq {}", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }
    let (code, why) = match cli::parse_args(&argv) {
        Err(e) => (2, format!("{e}\nmodel2fitq --help lists what it takes")),
        Ok(args) => match convert(&args) {
            Ok(()) => return ExitCode::SUCCESS,
            Err(e) => (1, e),
        },
    };
    eprintln!("\nmodel2fitq: {why}");
    ExitCode::from(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scratch_goes_where_it_was_or_where_it_fits() {
        let places = |a, b| [(PathBuf::from("/a"), a), (PathBuf::from("/b"), b)];
        assert_eq!(pick_work(&places(false, false), |_| true), Path::new("/a"));
        assert_eq!(pick_work(&places(false, false), |p| p == Path::new("/b")), Path::new("/b"));
        assert_eq!(pick_work(&places(false, false), |_| false), Path::new("/a"), "its shortfall is reported");
        assert_eq!(pick_work(&places(false, true), |p| p == Path::new("/a")), Path::new("/b"), "a run is continued in its place");
    }

    #[test]
    fn a_folder_without_a_model_is_named() {
        let dir = std::env::temp_dir().join(format!("model2fitq-test-{}", std::process::id()));
        let put = |name: &str| std::fs::write(dir.join(name), "x").unwrap();
        std::fs::create_dir_all(&dir).unwrap();
        let empty = check_source(&dir).unwrap_err();
        put("m.gguf");
        let gguf = check_source(&dir).unwrap_err();
        put("m.safetensors");
        let bare = check_source(&dir).unwrap_err();
        put("config.json");
        let whole = check_source(&dir);
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(empty.contains("no safetensors") && gguf.contains("GGUF") && bare.contains("no config.json"));
        assert_eq!(whole, Ok(()));
    }

    #[test]
    fn a_pack_gets_what_the_converter_left_behind() {
        let dir = std::env::temp_dir().join(format!("model2fitq-test-complete-{}", std::process::id()));
        let (src, out) = (dir.join("src"), dir.join("out"));
        std::fs::create_dir_all(src.join("tokenizer-compat")).unwrap();
        std::fs::create_dir_all(&out).unwrap();
        for (file, words) in [("src/tokenizer-compat/tokenizer.json", "theirs"), ("src/NOTICE.txt", "notice"), ("out/tokenizer.json", "kept")] {
            std::fs::write(dir.join(file), words).unwrap();
        }
        let done = complete(&src, &out);
        let read = |name: &str| std::fs::read_to_string(out.join(name)).ok();
        let got = [read("tokenizer.json"), read("NOTICE.txt"), read("NOTICE")];
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(done, Ok(()));
        assert_eq!(got, [Some("kept".into()), Some("notice".into()), None]);
    }

    #[test]
    fn a_size_reads_at_a_glance() {
        assert_eq!([size(300), size(13_305_274), size(39_820_000_000)], ["1 KB", "13 MB", "39.8 GB"]);
    }

    #[test]
    fn a_duration_reads_at_a_glance() {
        assert_eq!([took(42), took(300), took(27_000)], ["42 s", "5 min", "7 h 30 min"]);
    }
}
