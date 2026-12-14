//! What the machine has, and whether a conversion fits it.
use crate::{size, text};
use std::path::{Path, PathBuf};
use std::process::Command;

/// GPU memory kept free beyond what the converter says it peaks at.
const GPU_MARGIN: u64 = 512 << 20;

// ---- GPU ----

#[derive(Clone, Debug, PartialEq)]
pub struct Gpu {
    pub index: u32,
    pub free: u64,
    /// A monitor is connected to it, or it draws a desktop.
    pub display: bool,
    /// Its architecture as the CUDA compiler names it: sm_120.
    pub arch: String,
}

/// nvidia-smi's "1, 24467, 16531, No, Disabled, 12.0" (index, total and used
/// MiB, display attached, display active, compute capability).
pub fn parse_gpus(out: &str) -> Vec<Gpu> {
    out.lines()
        .filter_map(|l| {
            let f: Vec<&str> = l.split(',').map(str::trim).collect();
            let [index, total, used, attached, active, cap] = f[..] else { return None };
            let free = total.parse::<u64>().ok()?.saturating_sub(used.parse().ok()?) << 20;
            let display = attached == "Yes" || active == "Enabled";
            Some(Gpu { index: index.parse().ok()?, free, display, arch: format!("sm_{}", cap.replace('.', "")) })
        })
        .collect()
}

/// The GPU to convert on: the one asked for, else the one with the most free
/// memory. Never one with a display: a conversion there freezes the desktop.
pub fn pick_gpu(all: &[Gpu], want: Option<u32>) -> Result<Gpu, String> {
    if let Some(n) = want {
        let g = all.iter().find(|g| g.index == n).ok_or(format!("there is no GPU {n}"))?;
        return if g.display {
            Err(format!("GPU {n} has a display: a conversion there would freeze the desktop (--gpu another)"))
        } else {
            Ok(g.clone())
        };
    }
    if all.is_empty() {
        return Err("no NVIDIA GPU found (nvidia-smi)".into());
    }
    all.iter()
        .filter(|g| !g.display)
        .max_by_key(|g| g.free)
        .cloned()
        .ok_or("every GPU has a display: a conversion there would freeze the desktop".into())
}

// ---- CUDA toolkit ----

#[derive(Clone, Debug, PartialEq)]
pub struct Toolkit {
    pub home: PathBuf,
    pub version: (u32, u32),
    /// The architectures its compiler knows: sm_80 sm_86 …
    pub archs: Vec<String>,
}

/// "Cuda compilation tools, release 12.8, V12.8.93" → (12, 8).
pub fn parse_release(out: &str) -> Option<(u32, u32)> {
    let (major, minor) = out.split_once("release ")?.1.split(',').next()?.split_once('.')?;
    Some((major.parse().ok()?, minor.trim().parse().ok()?))
}

/// The newest toolkit whose compiler knows the GPU.
pub fn pick_toolkit(all: &[Toolkit], arch: &str) -> Result<Toolkit, String> {
    if let Some(t) = all.iter().filter(|t| t.archs.iter().any(|a| a == arch)).max_by_key(|t| t.version) {
        return Ok(t.clone());
    }
    let get = "install a newer one from https://developer.nvidia.com/cuda-downloads";
    Err(match all.iter().max_by_key(|t| t.version) {
        None => "no CUDA toolkit found (its compiler, nvcc): install it from https://developer.nvidia.com/cuda-downloads, or name it with CUDA_HOME".into(),
        Some(Toolkit { home, version: (a, b), .. }) => {
            format!("the CUDA toolkit {a}.{b} in {} does not know this GPU ({arch}): {get}", home.display())
        }
    })
}

// ---- room ----

/// A disk: its id, and the bytes free on it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Disk {
    pub id: String,
    pub free: u64,
}

/// Every disk that cannot hold all that goes on it, with the numbers.
pub fn short_disks(loads: &[(&str, &Disk, u64)]) -> Vec<String> {
    let mut seen: Vec<&str> = vec![];
    loads
        .iter()
        .filter_map(|(_, disk, _)| {
            if seen.contains(&disk.id.as_str()) {
                return None;
            }
            seen.push(&disk.id);
            let here: Vec<_> = loads.iter().filter(|(_, d, b)| d.id == disk.id && *b > 0).collect();
            let sum: u64 = here.iter().map(|(_, _, b)| b).sum();
            let what: Vec<String> = here.iter().map(|(w, _, b)| format!("{w} {}", size(*b))).collect();
            (sum > disk.free).then(|| format!("disk {}: {} needed ({}), {} free", disk.id, size(sum), what.join(" + "), size(disk.free)))
        })
        .collect()
}

pub fn short_memory(ram: (u64, u64), vram: (u64, u64), gpu: u32) -> Vec<String> {
    let line = |what: String, need: u64, has: u64, hint: &str| {
        (has < need).then(|| format!("{what}: {} needed, {} free ({hint})", size(need), size(has)))
    };
    [
        line("RAM".into(), ram.0, ram.1, "close other programs"),
        line(format!("GPU {gpu}"), vram.0 + GPU_MARGIN, vram.1, "close what is using it, or --gpu another"),
    ]
    .into_iter()
    .flatten()
    .collect()
}

// ---- the world ----

pub fn gpus() -> Vec<Gpu> {
    Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,memory.total,memory.used,display_attached,display_active,compute_cap",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .map(|o| parse_gpus(&text(&o.stdout)))
        .unwrap_or_default()
}

fn toolkit(home: PathBuf) -> Option<Toolkit> {
    let nvcc = |arg: &str| Command::new(home.join("bin/nvcc")).arg(arg).output().ok().map(|o| text(&o.stdout));
    let version = parse_release(&nvcc("--version")?)?;
    let archs = nvcc("--list-gpu-code")?.split_whitespace().map(Into::into).collect();
    Some(Toolkit { home, version, archs })
}

/// `CUDA_HOME` alone when it is set, else those on PATH, /usr/local and /opt.
pub fn toolkits() -> Vec<Toolkit> {
    if let Some(home) = std::env::var_os("CUDA_HOME").filter(|h| !h.is_empty()) {
        return toolkit(home.into()).into_iter().collect();
    }
    let path = std::env::var_os("PATH").unwrap_or_default();
    let on_path = std::env::split_paths(&path).filter_map(|bin| bin.parent().map(Path::to_path_buf));
    let installed = ["/usr/local", "/opt"].into_iter().flat_map(|dir| {
        let entries = std::fs::read_dir(dir).into_iter().flatten().flatten();
        entries.filter(|e| e.file_name().to_string_lossy().starts_with("cuda")).map(|e| e.path())
    });
    on_path.chain(installed).filter(|home| home.join("bin/nvcc").is_file()).filter_map(toolkit).collect()
}

/// The nearest folder that exists, at or above `path`.
fn existing(path: &Path) -> &Path {
    path.ancestors().find(|p| p.exists()).unwrap_or(Path::new("/"))
}

/// Whether a folder can be made or filled at `path`: tried, not guessed.
pub fn writable(path: &Path) -> bool {
    let probe = existing(path).join(format!(".model2fitq-{}", std::process::id()));
    std::fs::File::create(&probe).is_ok() && std::fs::remove_file(&probe).is_ok()
}

/// The disk `path` lives on, or will.
pub fn disk(path: &Path) -> Disk {
    let at = existing(path);
    let out = Command::new("df").args(["-B1", "--output=avail,source"]).arg(at).output();
    let out = out.map(|o| text(&o.stdout)).unwrap_or_default();
    let mut words = out.lines().nth(1).unwrap_or_default().split_whitespace();
    let free = words.next().and_then(|w| w.parse().ok()).unwrap_or(0);
    Disk { id: words.next().unwrap_or_default().into(), free }
}

pub fn ram_free() -> u64 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|m| m.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?.split_whitespace().next()?.parse::<u64>().ok())
        .map_or(0, |kb| kb << 10)
}

/// The programs a run calls that are not on PATH.
pub fn absent(programs: &[&'static str]) -> Vec<&'static str> {
    let path = std::env::var_os("PATH").unwrap_or_default();
    programs.iter().copied().filter(|p| !std::env::split_paths(&path).any(|d| d.join(p).is_file())).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1_000_000_000;

    #[test]
    fn a_gpu_with_a_display_is_never_picked() {
        let all = parse_gpus("0, 24467, 500, Yes, Enabled, 12.0\n1, 24467, 16531, No, Disabled, 8.6\njunk\n2, 24467, 400, No, Enabled, 12.0\n");
        assert_eq!(all[1], Gpu { index: 1, free: 7936 << 20, display: false, arch: "sm_86".into() });
        assert_eq!(all.len(), 3);
        assert_eq!(pick_gpu(&all, None).unwrap().index, 1, "the display ones have more free memory");
        assert_eq!(pick_gpu(&all, Some(1)).unwrap().index, 1);
        assert!(pick_gpu(&all, Some(0)).unwrap_err().contains("display"));
        assert!(pick_gpu(&all, Some(2)).unwrap_err().contains("display"));
        assert!(pick_gpu(&all, Some(7)).unwrap_err().contains("no GPU 7"));
        assert!(pick_gpu(&all[..1], None).unwrap_err().contains("every GPU"));
        assert!(pick_gpu(&[], None).unwrap_err().contains("no NVIDIA GPU"));
    }

    /// An old toolkit in /usr shadows a newer one in /usr/local: the GPU decides.
    #[test]
    fn the_toolkit_must_know_the_gpu() {
        assert_eq!(parse_release("Cuda compilation tools, release 12.8, V12.8.93\n"), Some((12, 8)));
        assert_eq!(parse_release("sh: not found"), None);
        let kit = |home: &str, version, archs: &[&str]| Toolkit { home: home.into(), version, archs: archs.iter().map(|a| a.to_string()).collect() };
        let all = [kit("/usr", (12, 0), &["sm_80"]), kit("/usr/local/cuda-12.10", (12, 10), &["sm_80", "sm_120"]), kit("/usr/local/cuda-12.8", (12, 8), &["sm_80", "sm_120"])];
        assert_eq!(pick_toolkit(&all, "sm_120").unwrap().version, (12, 10));
        assert!(pick_toolkit(&all[..1], "sm_120").unwrap_err().contains("12.0 in /usr does not know this GPU (sm_120)"));
        assert!(pick_toolkit(&[], "sm_120").unwrap_err().contains("no CUDA toolkit"));
    }

    #[test]
    fn one_disk_pays_for_all_that_goes_on_it() {
        let (a, b) = (Disk { id: "a".into(), free: 300 * GB }, Disk { id: "b".into(), free: 50 * GB });
        assert!(short_disks(&[("scratch", &a, 276 * GB), ("pack", &b, 40 * GB)]).is_empty());
        assert_eq!(
            short_disks(&[("scratch", &a, 276 * GB), ("pack", &a, 40 * GB), ("download", &b, 0)]),
            ["disk a: 316.0 GB needed (scratch 276.0 GB + pack 40.0 GB), 300.0 GB free"]
        );
        assert_eq!(short_disks(&[("scratch", &a, 400 * GB), ("pack", &b, 60 * GB)]).len(), 2);
    }

    #[test]
    fn short_memory_is_named() {
        assert!(short_memory((16 * GB, 150 * GB), (11 * GB, 24 * GB), 1).is_empty());
        let why = short_memory((16 * GB, 8 * GB), (11 * GB, 11 * GB), 1);
        assert_eq!(why.len(), 2, "the GPU keeps a margin: {why:?}");
        assert!(why[1].starts_with("GPU 1: 11.5 GB needed, 11.0 GB free"), "{}", why[1]);
    }
}
