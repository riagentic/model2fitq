//! The FITQ converter (github.com/Morrowmake/fitq): installed at one fixed
//! version into a folder of its own, and run on one GPU.
use crate::{home, run, text};
use std::ffi::OsStr;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// v1.0.3, by commit: a run of hours must resume with the code it began with.
const SOURCE: &str = "git+https://github.com/Morrowmake/fitq.git@e9345aa0eb32417684a2c4587391b930c97ac072";
/// Its Python packages as they were on this day, the set the tool was tested with.
const PACKAGES_OF: &str = "2026-12-13T00:00:00Z";
const PYTHON: &str = "3.12";
/// The largest rotation block the TensorFold engine takes.
const ENGINE_BLOCK: &str = "4096";
const ENGINE_SETTINGS: &str = include_str!("engine_settings.py");

/// What the converter's plan says the run needs, in bytes.
#[derive(Debug, PartialEq)]
pub struct Needs {
    pub pack: u64,
    pub ram: u64,
    pub vram: u64,
    pub scratch: u64,
}

/// The number after `label` on its line of the plan, in bytes: "~276.4 GB"
/// is decimal, "~10.6 GiB" binary, as the converter writes them.
fn plan_bytes(plan: &str, label: &str) -> Option<u64> {
    let rest = plan.lines().find_map(|l| l.split_once(label).map(|(_, r)| r))?;
    let mut words = rest.split_whitespace();
    let n: f64 = words.next()?.trim_start_matches('~').parse().ok()?;
    let unit = match words.next()? {
        "MB" => 1e6,
        "GB" => 1e9,
        "TB" => 1e12,
        "MiB" => (1u64 << 20) as f64,
        "GiB" => (1u64 << 30) as f64,
        _ => return None,
    };
    Some((n * unit) as u64)
}

/// The plan's four sizes; a plan without them is not one this tool can check.
pub fn parse_plan(plan: &str) -> Option<Needs> {
    Some(Needs {
        pack: plan_bytes(plan, "On-disk size (calculated):")?,
        ram: plan_bytes(plan, "Host RAM:")?,
        vram: plan_bytes(plan, "Peak GPU VRAM:")?,
        scratch: plan_bytes(plan, "Transient scratch disk:")?,
    })
}

/// The converter takes more models than the engine serves. Said before the
/// hours of work, and no more than said: engines learn new models.
pub fn engine_note(model_type: &str) -> Option<String> {
    let only = match model_type {
        "qwen4_moe" | "qwen4_exp" | "inkling2_loop" => return None,
        "llama" => "only one Llama model, Nanbeige4.3-33B,".into(),
        other => format!("no {other} model"),
    };
    Some(format!("the TensorFold engine runs {only} from a FITQ pack (as of December 2026).\nThe pack will be good, but check that your engine can run it."))
}

// ---- the world ----

/// This tool's own folder: the converter, and what a run keeps until it ends.
pub fn state_dir() -> PathBuf {
    home().join(".local/share/model2fitq")
}

pub struct Converter {
    /// Where it is installed, or the source of another one to run instead.
    place: Result<PathBuf, String>,
    gpu: u32,
    cuda: PathBuf,
    lock: File,
}

impl Converter {
    /// Installs the converter on first use. Its folder stays the same for
    /// good: the converter refuses to continue a run begun from another place.
    pub fn ready(gpu: u32, cuda: PathBuf, lock: File) -> Result<Self, String> {
        if let Some(other) = std::env::var("MODEL2FITQ_FITQ").ok().filter(|s| !s.is_empty()) {
            let from = if Path::new(&other).is_dir() { format!("{other}[cuda]") } else { format!("fitq[cuda] @ {other}") };
            return Ok(Self { place: Err(from), gpu, cuda, lock });
        }
        let tools = state_dir().join("converter-1.0.3");
        // uv writes the receipt last: without it an install was cut short.
        if !tools.join("fitq/uv-receipt.toml").is_file() {
            run(
                "install the converter (once, about 6 GB)",
                Command::new("uv")
                    .args(["tool", "install", "--quiet", "--force", "--python", PYTHON, "--exclude-newer", PACKAGES_OF])
                    // tiktoken: some models ship their vocabulary in that format only.
                    .args(["--with", "tiktoken", &format!("fitq[cuda] @ {SOURCE}")])
                    .env("UV_TOOL_DIR", &tools)
                    .env("UV_TOOL_BIN_DIR", tools.join("bin")),
            )?;
        }
        Ok(Self { place: Ok(tools.join("fitq/bin")), gpu, cuda, lock })
    }

    /// A program of the converter's environment, on the one GPU, and behind
    /// everything else that wants the processor or the disk: at normal
    /// priority a conversion makes the desktop stutter.
    fn program(&self, name: &str) -> Command {
        let mut cmd = Command::new("nice");
        cmd.args(["-n", "19", "ionice", "-c", "3"]);
        match &self.place {
            Ok(bin) => cmd.arg(bin.join(name)),
            Err(from) => cmd.args(["uvx", "--python", PYTHON, "--from", from, "--with", "tiktoken", name]),
        };
        let path = std::env::var_os("PATH").unwrap_or_default();
        let with_cuda = std::iter::once(self.cuda.join("bin")).chain(std::env::split_paths(&path));
        // Between-layer data on disk, not in shared memory: the converter deletes the
        // latter when it crashes, and then the run cannot continue.
        cmd.env("FITQ_SHM_STREAMS", "0")
            .env("PYTHONUNBUFFERED", "1")
            .env("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
            .env("CUDA_VISIBLE_DEVICES", self.gpu.to_string())
            .env("CUDA_HOME", &self.cuda)
            .env("PATH", std::env::join_paths(with_cuda).unwrap_or(path))
            // The lock is the input of every process of the run (an empty file): it
            // holds until the last one ends, even when this tool is killed alone.
            .stdin(self.lock.try_clone().map_or_else(|_| Stdio::null(), Stdio::from));
        cmd
    }

    pub fn fitq<S: AsRef<OsStr>>(&self, args: impl IntoIterator<Item = S>) -> Command {
        let mut cmd = self.program("fitq");
        cmd.args(args);
        cmd
    }

    /// Measures a pack. Converter 1.0.3 maps the original's experts read-only, then
    /// writes the pack's into them when GPU memory is short, and crashes: it gets copies.
    pub fn eval(&self) -> Command {
        let mut cmd = self.program("python");
        cmd.args(["-c", "import sys; from fitq.convert.ckpt import Checkpoint as C; C.mmap_tensor = C.get; from fitq.cli import main; sys.exit(main())", "eval"]);
        cmd
    }

    /// Compiles the GPU code now (some minutes, once): a compiler that cannot
    /// would otherwise show only hours into the run.
    pub fn compile(&self) -> Result<(), String> {
        run("prepare the GPU code (up to 10 minutes the first time, then seconds)", self.program("python").args(["-m", "fitq.convert.runtime.build"]))
    }

    /// Writes the settings that make the pack one the engine takes, and
    /// tells the model's type.
    pub fn engine_settings(&self, model: &Path, to: &Path) -> Result<String, String> {
        let done = self.program("python").args(["-c", ENGINE_SETTINGS]).arg(model).arg(to).arg(ENGINE_BLOCK).output();
        let out = done.map_err(|e| format!("the converter could not start: {e}"))?;
        if out.status.success() {
            return Ok(text(&out.stdout).trim().to_string());
        }
        // A Python error's last line says what is wrong; the rest is its way there.
        let err = text(&out.stderr);
        let last = err.trim().lines().last().unwrap_or("no reason given");
        Err(format!("the converter cannot take this model: {}", last.split_once("Error: ").map_or(last, |(_, why)| why)))
    }

    /// What the run needs. Reads headers only: seconds, no GPU.
    pub fn plan(&self, model: &Path, options: &[String]) -> Result<Needs, String> {
        let mut cmd = self.fitq(["plan", "--model"]);
        let out = cmd.arg(model).args(options).stderr(Stdio::inherit()).output();
        let plan = text(&out.map_err(|e| format!("the converter could not start: {e}"))?.stdout);
        print!("{plan}");
        parse_plan(&plan).ok_or("the converter gave no plan for this model: see its message above".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let gib = |n: f64| (n * (1u64 << 30) as f64) as u64;
        let needs = Needs { pack: 39_820_000_000, scratch: 276_400_000_000, vram: gib(10.6), ram: gib(16.2) };
        assert_eq!(parse_plan(PLAN), Some(needs));
        assert_eq!(parse_plan("error: unsupported architecture"), None);
    }

    #[test]
    fn a_model_the_engine_does_not_serve_is_said() {
        assert_eq!(engine_note("qwen4_moe"), None);
        assert!(engine_note("llama").unwrap().contains("only one Llama model, Nanbeige4.3-33B"));
        assert!(engine_note("qwen3").unwrap().contains("no qwen3 model"));
    }
}
