//! A model's 16-bit files from Hugging Face: listed, fetched with curl
//! (resumable, speed-capped) and checked against the Hub's checksums.
use crate::{size, text};
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const HUB: &str = "https://huggingface.co";

#[derive(Clone, Debug, PartialEq)]
pub struct File {
    pub name: String,
    pub size: u64,
    /// Large files only: the Hub lists none for the small ones.
    pub sha256: Option<String>,
}

/// A repo at one revision, so that a download of hours is of one version.
#[derive(Debug, PartialEq)]
pub struct Listing {
    pub revision: String,
    pub gated: bool,
    pub files: Vec<File>,
}

/// Kept in a folder of downloaded files: the repo and the revision they are
/// of. Two repos may share a name and even every file's size.
pub const ORIGIN: &str = ".model2fitq";

/// "owner/name <revision>", as `download` writes it.
pub fn parse_origin(line: &str) -> Option<(String, String)> {
    let (repo, revision) = line.trim().split_once(' ')?;
    is_hex(revision, 40).then(|| (repo.into(), revision.into()))
}

fn is_hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// The Hub's `/api/models/<repo>?blobs=true`: the revision, then each file's
/// "rfilename", its own "size", and a nested "lfs" with the checksum. Flat
/// enough to read without a JSON library: a file name never holds a quote.
pub fn parse_listing(json: &str) -> Option<Listing> {
    let (head, siblings) = json.split_once("\"siblings\":")?;
    let revision = head.split_once("\"sha\":\"")?.1.split('"').next().filter(|s| is_hex(s, 40))?.to_string();
    let files = siblings
        .split("\"rfilename\":\"")
        .skip(1)
        .filter_map(|entry| {
            let (name, rest) = entry.split_once('"')?;
            let digits: String = rest.split_once("\"size\":")?.1.chars().take_while(char::is_ascii_digit).collect();
            let sha256 = rest.split_once("\"sha256\":\"").and_then(|(_, r)| r.split('"').next()).filter(|s| is_hex(s, 64));
            Some(File { name: name.into(), size: digits.parse().ok()?, sha256: sha256.map(Into::into) })
        })
        .collect();
    let gated = head.contains("\"gated\":\"") || head.contains("\"gated\":true");
    Some(Listing { revision, gated, files })
}

/// The files a conversion reads: no pictures, no second copy of the weights
/// in another format. An error when there are no safetensors at all.
pub fn wanted(files: Vec<File>) -> Result<Vec<File>, String> {
    const SKIP: [&str; 19] = [
        "bin", "pth", "pt", "ckpt", "gguf", "onnx", "onnx_data", "h5", "msgpack", "ot", "tflite", "mp4", "mov", "png", "jpg",
        "jpeg", "gif", "webp", "pdf",
    ];
    let ext = |f: &File| f.name.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase()).unwrap_or_default();
    let weights = |f: &File| ext(f) == "safetensors" && !f.name.contains('/');
    let original = |f: &File| f.name.starts_with("consolidated");
    if !files.iter().any(weights) {
        let gguf = files.iter().any(|f| ext(f) == "gguf");
        return Err(if gguf {
            "it holds GGUF files, which are already compressed: name the original 16-bit model".into()
        } else {
            "it holds no safetensors: name the original 16-bit model".into()
        });
    }
    let both = files.iter().any(|f| weights(f) && !original(f));
    Ok(files
        .into_iter()
        .filter(|f| !SKIP.contains(&ext(f).as_str()))
        .filter(|f| ext(f) != "safetensors" || (weights(f) && !(both && original(f))))
        .filter(|f| !f.name.starts_with('/') && f.name.split('/').all(|p| p != ".."))
        .collect())
}

/// A file's name inside a URL.
fn url_path(name: &str) -> String {
    name.bytes()
        .map(|b| match b {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'/' | b'.' | b'_' | b'-' | b'~' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

/// What can stand between quotes in curl's config. A browser login's token
/// has dots, where an access token is letters and digits.
fn is_token(t: &str) -> bool {
    !t.is_empty() && t.bytes().all(|b| b.is_ascii_graphic() && b != b'"' && b != b'\\')
}

// ---- the world ----

/// The user's Hugging Face token, where its own tools look for it.
fn token() -> Option<String> {
    let home = std::env::var_os("HF_HOME").map(PathBuf::from).unwrap_or_else(|| crate::home().join(".cache/huggingface"));
    std::env::var("HF_TOKEN")
        .ok()
        .or_else(|| std::fs::read_to_string(home.join("token")).ok())
        .map(|t| t.trim().to_string())
        .filter(|t| is_token(t))
}

/// Runs curl. The token goes in on stdin: a command line is readable by
/// every user of the machine. curl drops it when the Hub redirects elsewhere.
fn curl(cmd: &mut Command) -> Result<Output, String> {
    let failed = |e: std::io::Error| format!("curl: {e}");
    let mut child = cmd.args(["-K", "-"]).stdin(Stdio::piped()).stderr(Stdio::inherit()).spawn().map_err(failed)?;
    let config = token().map_or(String::new(), |t| format!("header = \"Authorization: Bearer {t}\"\n"));
    child.stdin.take().map_or(Ok(()), |mut s| s.write_all(config.as_bytes())).map_err(failed)?;
    child.wait_with_output().map_err(failed)
}

/// The revision of `repo` whose files `dir` holds, if it tells; an error when
/// they are another repo's.
pub fn held(dir: &Path, repo: &str) -> Result<Option<String>, String> {
    match std::fs::read_to_string(dir.join(ORIGIN)).ok().as_deref().and_then(parse_origin) {
        Some((other, _)) if !other.eq_ignore_ascii_case(repo) => Err(format!("{} is of {other}, not of {repo}", dir.display())),
        origin => Ok(origin.map(|(_, revision)| revision)),
    }
}

/// What the Hub holds for `repo`, at `revision` when a download of it has
/// begun, or why it cannot be had.
pub fn list(repo: &str, revision: Option<&str>) -> Result<Listing, String> {
    let at = revision.map_or(String::new(), |r| format!("/revision/{r}"));
    let out = curl(
        Command::new("curl")
            .args(["-sS", "-L", "--retry", "5", "-w", "\n%{http_code}", &format!("{HUB}/api/models/{repo}{at}?blobs=true")])
            .stdout(Stdio::piped()),
    )?;
    let body = text(&out.stdout);
    let (json, code) = body.rsplit_once('\n').unwrap_or(("", ""));
    match code {
        "200" => {}
        "404" if revision.is_some() => {
            return Err(format!("{repo}: the revision begun with is gone from the Hub; delete its 16-bit files, and a pack made from them, to begin again"));
        }
        "401" | "403" | "404" => {
            return Err(format!("{repo}: not on Hugging Face under this name, or private (if it is yours: `uvx hf auth login`)"));
        }
        _ => return Err(format!("Hugging Face did not answer (status {code}): is the network up?")),
    }
    let listing = parse_listing(json).ok_or(format!("{repo}: the Hub's listing cannot be read"))?;
    // The listing of a gated repo is open to all, its files are not.
    if listing.gated {
        let url = format!("{HUB}/{repo}/resolve/{}/config.json", listing.revision);
        let head = curl(Command::new("curl").args(["-sS", "-I", "--retry", "5", "-o", "/dev/null", "-w", "%{http_code}", &url]).stdout(Stdio::piped()))?;
        if ["401", "403"].contains(&text(&head.stdout).as_str()) {
            return Err(format!("{repo} is gated: accept its terms on {HUB}/{repo}, then run `uvx hf auth login` once"));
        }
    }
    Ok(Listing { files: wanted(listing.files).map_err(|e| format!("{repo}: {e}"))?, ..listing })
}

fn on_disk(path: &Path) -> Option<u64> {
    std::fs::metadata(path).ok().map(|m| m.len())
}

/// Where a file grows until it is whole and checked.
fn part(to: &Path, f: &File) -> PathBuf {
    to.join(format!("{}.part", f.name))
}

/// The files `to` does not hold whole, and the bytes still to come.
pub fn missing<'a>(files: &'a [File], to: &Path) -> (Vec<&'a File>, u64) {
    let todo: Vec<&File> = files.iter().filter(|f| on_disk(&to.join(&f.name)) != Some(f.size)).collect();
    let left = todo.iter().map(|f| f.size.saturating_sub(on_disk(&part(to, f)).unwrap_or(0))).sum();
    (todo, left)
}

fn sha256(path: &Path) -> Result<String, String> {
    let out = Command::new("sha256sum").arg("--").arg(path).output().map_err(|e| format!("sha256sum: {e}"))?;
    // A name with odd characters makes sha256sum start the line with a backslash.
    Ok(text(&out.stdout).trim_start_matches('\\').split_whitespace().next().unwrap_or_default().to_string())
}

/// One file: fetched or continued beside its place, checked, then moved in.
fn fetch(url: &str, f: &File, to: &Path, rate: Option<&str>) -> Result<(), String> {
    let io = |e: std::io::Error| format!("{}: {e}", f.name);
    let part = part(to, f);
    std::fs::create_dir_all(part.parent().unwrap_or(to)).map_err(io)?;
    // Creates it when absent: curl writes no file for an empty one.
    std::fs::OpenOptions::new().create(true).append(true).open(&part).map_err(io)?;
    if on_disk(&part) > Some(f.size) {
        std::fs::write(&part, []).map_err(io)?;
    }
    if on_disk(&part) != Some(f.size) {
        let mut cmd = Command::new("curl");
        cmd.args(["-L", "--fail", "--retry", "20", "--retry-delay", "10", "--retry-all-errors", "-C", "-", "-o"]).arg(&part).arg(url);
        cmd.args(if std::io::stderr().is_terminal() { ["-#", "-S"] } else { ["-s", "-S"] });
        if let Some(rate) = rate {
            cmd.args(["--limit-rate", rate]);
        }
        let status = curl(&mut cmd)?.status;
        if !status.success() || on_disk(&part) != Some(f.size) {
            let got = on_disk(&part).unwrap_or(0);
            return Err(format!("{}: the download stopped at {} of {} ({status}); the same command continues it", f.name, size(got), size(f.size)));
        }
    }
    if let Some(want) = &f.sha256
        && sha256(&part)? != *want
    {
        std::fs::remove_file(&part).map_err(io)?;
        return Err(format!("{}: damaged on the way (wrong checksum), deleted; the same command fetches it again", f.name));
    }
    std::fs::rename(&part, to.join(&f.name)).map_err(io)
}

/// What is missing of `files` into `to`. A damaged file is fetched once more.
pub fn download(repo: &str, listing: &Listing, to: &Path, rate: Option<&str>) -> Result<(), String> {
    let (todo, left) = missing(&listing.files, to);
    if todo.is_empty() {
        return Ok(());
    }
    // One download per folder, whatever packs it is for.
    let origin = to.join(ORIGIN);
    let io = |e: std::io::Error| format!("{}: {e}", origin.display());
    std::fs::create_dir_all(to).map_err(io)?;
    let mut held = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(&origin).map_err(io)?;
    held.try_lock().map_err(|e| match e {
        std::fs::TryLockError::WouldBlock => format!("another model2fitq is downloading to {} right now", to.display()),
        std::fs::TryLockError::Error(e) => io(e),
    })?;
    writeln!(held, "{repo} {}", listing.revision).map_err(io)?;
    let cap = rate.map_or(String::new(), |r| format!(", capped at {r}/s"));
    eprintln!("\n== download {} of {} files, {}{cap}, to {}", todo.len(), listing.files.len(), size(left), to.display());
    for (i, f) in todo.iter().enumerate() {
        eprintln!("[{}/{}] {} ({})", i + 1, todo.len(), f.name, size(f.size));
        let url = format!("{HUB}/{repo}/resolve/{}/{}", listing.revision, url_path(&f.name));
        fetch(&url, f, to, rate).or_else(|e| if part(to, f).exists() { Err(e) } else { fetch(&url, f, to, rate) })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(name: &str) -> File {
        File { name: name.into(), size: 1, sha256: None }
    }

    fn names(files: Vec<File>) -> Vec<String> {
        files.into_iter().map(|f| f.name).collect()
    }

    /// The Hub's listing, cut to two files: a file's own size comes before
    /// the nested lfs one.
    #[test]
    fn the_listing_reads_revision_names_sizes_and_checksums() {
        let (rev, sum) = ("c1".repeat(20), "ab".repeat(32));
        let json = format!(
            r#"{{"id":"a/b","sha":"{rev}","gated":false,"siblings":[{{"rfilename":"config.json","blobId":"x","size":3831}},{{"rfilename":"model.safetensors","blobId":"y","size":3836214480,"lfs":{{"sha256":"{sum}","size":3836214480,"pointerSize":135}}}}],"usedStorage":9}}"#
        );
        let l = parse_listing(&json).unwrap();
        assert_eq!((l.revision, l.gated), (rev, false));
        assert_eq!(
            l.files,
            [
                File { name: "config.json".into(), size: 3831, sha256: None },
                File { name: "model.safetensors".into(), size: 3836214480, sha256: Some(sum) }
            ]
        );
        assert!(parse_listing(&json.replace("\"gated\":false", "\"gated\":\"manual\"")).unwrap().gated);
        assert_eq!(parse_listing(r#"{"error":"Repository not found"}"#), None);
    }

    #[test]
    fn only_what_a_conversion_reads_is_fetched() {
        let all = [
            "config.json", "tiktoken.model", "model-1.safetensors", "consolidated.safetensors", "pytorch_model.bin", "demo.MP4",
            "original/consolidated.00.pth", "onnx/model.safetensors", "tokenizer-compat/tokenizer.json", "../x.json", "/etc/x",
        ];
        let got = names(wanted(all.map(file).into()).unwrap());
        assert_eq!(got, ["config.json", "tiktoken.model", "model-1.safetensors", "tokenizer-compat/tokenizer.json"]);
        assert_eq!(names(wanted(vec![file("consolidated.safetensors")]).unwrap()), ["consolidated.safetensors"]);
        assert!(wanted(vec![file("m.gguf")]).unwrap_err().contains("GGUF"));
        assert!(wanted(vec![file("m.bin")]).unwrap_err().contains("no safetensors"));
    }

    #[test]
    fn a_folder_tells_whose_files_it_holds() {
        let rev = "c1".repeat(20);
        assert_eq!(parse_origin(&format!("a/b {rev}\n")), Some(("a/b".into(), rev)));
        assert_eq!(parse_origin("a/b main"), None);
        assert_eq!(parse_origin(""), None);
    }

    #[test]
    fn both_kinds_of_login_are_tokens() {
        assert!(is_token("hf_abcDEF123") && is_token("hf_oauth_ab-c.de_f.gh"));
        assert!(!is_token("") && !is_token("a b") && !is_token("a\"b") && !is_token("a\\b") && !is_token("a\nb"));
    }

    #[test]
    fn a_url_holds_no_odd_characters() {
        assert_eq!(url_path("a-b_c/d 1#.json"), "a-b_c/d%201%23.json");
    }
}
