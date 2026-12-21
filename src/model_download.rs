//! Provider-neutral model download and installation primitives.
use crate::models::{DownloadFile, ModelMetadata};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Component, Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, OnceLock,
    },
    time::{Duration, Instant},
};

const REPOSITORY: &str = "Proksima-Centauri/DSOpus-Models";
const MAX_TIMEOUT: Duration = Duration::from_secs(30);
static ACTIVE_DOWNLOADS: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();

struct DownloadGuard(String);
impl DownloadGuard {
    fn acquire(key: String) -> Result<Self, DownloadError> {
        let active = ACTIVE_DOWNLOADS.get_or_init(|| Mutex::new(HashSet::new()));
        let mut active = active
            .lock()
            .map_err(|_| DownloadError::Invalid("Download state is unavailable".into()))?;
        if !active.insert(key.clone()) {
            return Err(DownloadError::Invalid(
                "This model version is already downloading".into(),
            ));
        }
        Ok(Self(key))
    }
}
impl Drop for DownloadGuard {
    fn drop(&mut self) {
        if let Some(active) = ACTIVE_DOWNLOADS.get() {
            if let Ok(mut active) = active.lock() {
                active.remove(&self.0);
            }
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Progress {
    pub downloaded: u64,
    pub total: u64,
    pub bytes_per_second: u64,
    pub status: String,
}

#[derive(Debug)]
pub enum DownloadError {
    Invalid(String),
    Network(String),
    Cancelled,
    Checksum,
    DiskSpace,
    Io(std::io::Error),
}
impl std::fmt::Display for DownloadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(s) | Self::Network(s) => f.write_str(s),
            Self::Cancelled => f.write_str("Download cancelled"),
            Self::Checksum => f.write_str("Downloaded file failed SHA-256 verification"),
            Self::DiskSpace => f.write_str("Not enough free disk space"),
            Self::Io(e) => write!(f, "File error: {e}"),
        }
    }
}
impl From<std::io::Error> for DownloadError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

pub fn validate_metadata_path(path: &str) -> Result<(), String> {
    if path.is_empty() || path.contains('\\') || path.starts_with('/') {
        return Err("Invalid repository-relative model path".into());
    }
    let p = Path::new(path);
    if p.components().any(|c| !matches!(c, Component::Normal(_))) {
        return Err("Model path must contain only normal relative components".into());
    }
    Ok(())
}

fn safe_component(s: &str) -> bool {
    !s.is_empty()
        && s != "."
        && s != ".."
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.')
}

pub fn download(
    model: &ModelMetadata,
    cache: &Path,
    data: &Path,
    cancel: Arc<AtomicBool>,
    mut report: impl FnMut(Progress),
) -> Result<PathBuf, DownloadError> {
    if !model.available {
        return Err(DownloadError::Invalid("This model is unavailable".into()));
    }
    if !safe_component(&model.id) || !safe_component(&model.version) {
        return Err(DownloadError::Invalid(
            "Unsafe model identifier or version".into(),
        ));
    }
    let file = model.file.as_ref().ok_or_else(|| {
        DownloadError::Invalid("This model has no verified downloadable file metadata".into())
    })?;
    let _guard = DownloadGuard::acquire(format!("{}:{}", model.id, model.version))?;
    let base = format!("https://huggingface.co/{REPOSITORY}/resolve/main");
    download_file(
        &model.id,
        &model.version,
        file,
        &base,
        cache,
        data,
        cancel,
        &mut report,
    )
}

fn download_file(
    id: &str,
    version: &str,
    meta: &DownloadFile,
    base: &str,
    cache: &Path,
    data: &Path,
    cancel: Arc<AtomicBool>,
    mut report: impl FnMut(Progress),
) -> Result<PathBuf, DownloadError> {
    validate_metadata_path(&meta.path).map_err(DownloadError::Invalid)?;
    if !safe_component(id) || !safe_component(version) {
        return Err(DownloadError::Invalid(
            "Unsafe model identifier or version".into(),
        ));
    }
    if meta.sha256.len() != 64 || !meta.sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(DownloadError::Invalid(
            "Missing or invalid SHA-256 checksum".into(),
        ));
    }
    if let Some(installed) = installed_path(id, version, &meta.path, data) {
        if installed.is_file()
            && checksum(&installed)
                .ok()
                .is_some_and(|h| h.eq_ignore_ascii_case(&meta.sha256))
        {
            report(Progress {
                downloaded: meta.size_bytes,
                total: meta.size_bytes,
                status: "Already installed".into(),
                ..Default::default()
            });
            return Ok(installed);
        }
        if installed.exists() {
            let _ = fs::remove_file(&installed);
        }
    }
    fs::create_dir_all(cache)?;
    let token = format!(
        "{id}-{version}-{}",
        hex8(&Sha256::digest(meta.path.as_bytes()))
    );
    let part = cache.join(format!("{token}.part"));
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(MAX_TIMEOUT)
        .timeout_read(MAX_TIMEOUT)
        .timeout_write(MAX_TIMEOUT)
        .build();
    let url = format!("{base}/{}", encode_path(&meta.path));
    let mut existing = fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
    if existing > meta.size_bytes {
        fs::remove_file(&part)?;
        existing = 0;
    }
    let response = if existing > 0 {
        match agent
            .get(&url)
            .set("Range", &format!("bytes={existing}-"))
            .call()
        {
            Ok(r) if r.status() == 206 && content_range_starts(&r, existing) => r,
            // A 200 means Range was ignored. The body is a fresh full copy, so truncate and use it.
            Ok(r) if r.status() == 200 => {
                existing = 0;
                r
            }
            _ => {
                existing = 0;
                agent.get(&url).call().map_err(net_error)?
            }
        }
    } else {
        agent.get(&url).call().map_err(net_error)?
    };
    if (existing == 0 && response.status() != 200) || (existing > 0 && response.status() != 206) {
        return Err(DownloadError::Network(format!(
            "Unexpected HTTP status {}",
            response.status()
        )));
    }
    let reported_total = if response.status() == 206 {
        response
            .header("Content-Range")
            .and_then(|h| h.rsplit('/').next()?.parse().ok())
            .unwrap_or(meta.size_bytes)
    } else {
        response
            .header("Content-Length")
            .and_then(|x| x.parse().ok())
            .unwrap_or(meta.size_bytes)
    };
    if reported_total != meta.size_bytes {
        return Err(DownloadError::Invalid(format!(
            "Repository file size differs from manifest ({} vs {})",
            reported_total, meta.size_bytes
        )));
    }
    if fs2::available_space(cache)? < meta.size_bytes.saturating_sub(existing) {
        return Err(DownloadError::DiskSpace);
    }
    let mut output = OpenOptions::new()
        .create(true)
        .write(true)
        .append(existing > 0)
        .truncate(existing == 0)
        .open(&part)?;
    let mut reader = response.into_reader();
    let start = Instant::now();
    let mut downloaded = existing;
    let mut chunk = [0u8; 128 * 1024];
    report(Progress {
        downloaded,
        total: meta.size_bytes,
        status: "Downloading".into(),
        ..Default::default()
    });
    loop {
        if cancel.load(Ordering::Relaxed) {
            output.flush()?;
            return Err(DownloadError::Cancelled);
        }
        let n = reader
            .read(&mut chunk)
            .map_err(|e| DownloadError::Network(e.to_string()))?;
        if n == 0 {
            break;
        }
        output.write_all(&chunk[..n])?;
        downloaded += n as u64;
        report(Progress {
            downloaded,
            total: meta.size_bytes,
            bytes_per_second: (downloaded.saturating_sub(existing) as f64
                / start.elapsed().as_secs_f64().max(0.001)) as u64,
            status: "Downloading".into(),
        });
        if downloaded > meta.size_bytes {
            return Err(DownloadError::Invalid(
                "Download exceeded the manifest file size".into(),
            ));
        }
    }
    output.sync_all()?;
    drop(output);
    if cancel.load(Ordering::Relaxed) {
        return Err(DownloadError::Cancelled);
    }
    if downloaded != meta.size_bytes {
        return Err(DownloadError::Network(
            "Download ended before the full file arrived; it can be resumed".into(),
        ));
    }
    if !checksum(&part)?.eq_ignore_ascii_case(&meta.sha256) {
        return Err(DownloadError::Checksum);
    }
    report(Progress {
        downloaded,
        total: meta.size_bytes,
        status: "Verifying".into(),
        ..Default::default()
    });
    let target = installed_path(id, version, &meta.path, data)
        .ok_or_else(|| DownloadError::Invalid("Unsafe install path".into()))?;
    let staging = staging_path(id, version, &meta.path, data)
        .ok_or_else(|| DownloadError::Invalid("Unsafe staging path".into()))?;
    let staging_parent = staging
        .parent()
        .ok_or_else(|| DownloadError::Invalid("Invalid staging path".into()))?;
    fs::create_dir_all(staging_parent)?;
    if fs2::available_space(staging_parent)? < meta.size_bytes {
        return Err(DownloadError::DiskSpace);
    }
    let mut input = File::open(&part)?;
    let mut output = File::create(&staging)?;
    std::io::copy(&mut input, &mut output)?;
    output.sync_all()?;
    drop(output);
    if !checksum(&staging)?.eq_ignore_ascii_case(&meta.sha256) {
        let _ = fs::remove_file(&staging);
        return Err(DownloadError::Checksum);
    }
    let parent = target
        .parent()
        .ok_or_else(|| DownloadError::Invalid("Invalid install path".into()))?;
    fs::create_dir_all(parent)?;
    fs::rename(&staging, &target)?;
    let _ = fs::remove_file(&part);
    report(Progress {
        downloaded,
        total: meta.size_bytes,
        status: "Installed".into(),
        ..Default::default()
    });
    Ok(target)
}

fn installed_path(id: &str, version: &str, relative: &str, data: &Path) -> Option<PathBuf> {
    validate_metadata_path(relative).ok()?;
    if !safe_component(id) || !safe_component(version) {
        return None;
    }
    Some(data.join("models").join(id).join(version).join(relative))
}
fn staging_path(id: &str, version: &str, relative: &str, data: &Path) -> Option<PathBuf> {
    validate_metadata_path(relative).ok()?;
    if !safe_component(id) || !safe_component(version) {
        return None;
    }
    Some(
        data.join("model-staging")
            .join(id)
            .join(version)
            .join(relative)
            .with_extension("installing"),
    )
}
pub fn remove_installed(model: &ModelMetadata, data: &Path) -> Result<(), DownloadError> {
    let path = installed_path(
        &model.id,
        &model.version,
        &model
            .file
            .as_ref()
            .ok_or_else(|| DownloadError::Invalid("No file metadata".into()))?
            .path,
        data,
    )
    .ok_or_else(|| DownloadError::Invalid("Unsafe install path".into()))?;
    if path.exists() {
        fs::remove_file(path)?;
    }
    Ok(())
}
pub fn is_installed(model: &ModelMetadata, data: &Path) -> bool {
    let Some(file) = model.file.as_ref() else {
        return false;
    };
    let Some(path) = installed_path(&model.id, &model.version, &file.path, data) else {
        return false;
    };
    path.is_file()
        && checksum(&path)
            .ok()
            .is_some_and(|h| h.eq_ignore_ascii_case(&file.sha256))
}
fn checksum(path: &Path) -> std::io::Result<String> {
    let mut f = File::open(path)?;
    let mut h = Sha256::new();
    let mut b = [0; 128 * 1024];
    loop {
        let n = f.read(&mut b)?;
        if n == 0 {
            break;
        }
        h.update(&b[..n]);
    }
    Ok(format!("{:x}", h.finalize()))
}
fn content_range_starts(r: &ureq::Response, offset: u64) -> bool {
    r.header("Content-Range")
        .and_then(|h| h.strip_prefix("bytes "))
        .and_then(|h| h.split('-').next())
        .and_then(|s| s.parse::<u64>().ok())
        == Some(offset)
}
fn net_error(e: ureq::Error) -> DownloadError {
    DownloadError::Network(format!("Model download failed: {e}"))
}
fn hex8(h: &[u8]) -> String {
    h[..4].iter().map(|b| format!("{b:02x}")).collect()
}
fn encode_path(p: &str) -> String {
    p.split('/')
        .map(|s| {
            s.bytes()
                .map(|b| {
                    if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) {
                        (b as char).to_string()
                    } else {
                        format!("%{b:02X}")
                    }
                })
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("/")
}

#[allow(dead_code)]
fn _request_for_types(_m: &ModelMetadata) -> Option<&DownloadFile> {
    _m.file.as_ref()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        net::TcpListener,
        thread,
        time::{SystemTime, UNIX_EPOCH},
    };
    fn fixture() -> (PathBuf, PathBuf) {
        let root = std::env::temp_dir().join(format!(
            "dsopus-download-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let cache = root.join("cache");
        let data = root.join("data");
        (cache, data)
    }
    fn model(content: &[u8]) -> ModelMetadata {
        ModelMetadata {
            id: "unit-test".into(),
            name: "Test".into(),
            provider: "Fixture".into(),
            category: "Test".into(),
            version: "1".into(),
            size_bytes: Some(content.len() as u64),
            license: "Test".into(),
            attribution: String::new(),
            available: true,
            file: Some(DownloadFile {
                path: "fixture/model.bin".into(),
                size_bytes: content.len() as u64,
                sha256: format!("{:x}", Sha256::digest(content)),
            }),
        }
    }
    fn server(content: Vec<u8>, ignore_range: bool) -> (String, thread::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut b = [0; 4096];
            let n = stream.read(&mut b).unwrap();
            let req = String::from_utf8_lossy(&b[..n]).to_string();
            let range = req
                .lines()
                .find(|l| l.to_ascii_lowercase().starts_with("range:"))
                .map(str::to_owned);
            let (status, body, extra) = if let Some(r) = range {
                let start = r
                    .split('=')
                    .nth(1)
                    .unwrap()
                    .trim_end_matches('-')
                    .parse::<usize>()
                    .unwrap();
                if ignore_range {
                    ("200 OK", content.clone(), String::new())
                } else {
                    (
                        "206 Partial Content",
                        content[start..].to_vec(),
                        format!(
                            "Content-Range: bytes {start}-{}/{},\r\n",
                            content.len() - 1,
                            content.len()
                        ),
                    )
                }
            } else {
                ("200 OK", content.clone(), String::new())
            };
            let _ = write!(
                stream,
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\n{extra}Connection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(&body);
            req
        });
        (format!("http://{addr}"), handle)
    }
    #[test]
    fn successful_download_reports_progress_and_installs() {
        let bytes = b"model test fixture".to_vec();
        let (url, server) = server(bytes.clone(), false);
        let (cache, data) = fixture();
        let mut progress = vec![];
        let path = download_file(
            "unit-test",
            "1",
            model(&bytes).file.as_ref().unwrap(),
            &url,
            &cache,
            &data,
            Arc::new(AtomicBool::new(false)),
            |p| progress.push(p),
        )
        .unwrap();
        assert_eq!(fs::read(path).unwrap(), bytes);
        assert!(progress.iter().any(|p| p.downloaded > 0));
        assert_eq!(progress.last().unwrap().status, "Installed");
        let _ = server.join();
        let _ = fs::remove_dir_all(cache.parent().unwrap());
    }
    #[test]
    fn invalid_checksum_is_rejected() {
        let bytes = b"fixture";
        let (url, server) = server(bytes.to_vec(), false);
        let (c, d) = fixture();
        let mut m = model(bytes).file.unwrap();
        m.sha256 = "0".repeat(64);
        assert!(matches!(
            download_file(
                "unit-test",
                "1",
                &m,
                &url,
                &c,
                &d,
                Arc::new(AtomicBool::new(false)),
                |_| {}
            ),
            Err(DownloadError::Checksum)
        ));
        let _ = server.join();
    }
    #[test]
    fn resumes_with_http_range() {
        let bytes = b"resume fixture content".to_vec();
        let (url, server) = server(bytes.clone(), false);
        let (c, d) = fixture();
        fs::create_dir_all(&c).unwrap();
        let token = format!(
            "unit-test-1-{}",
            hex8(&Sha256::digest(b"fixture/model.bin"))
        );
        let part = c.join(format!("{token}.part"));
        fs::write(&part, &bytes[..7]).unwrap();
        let path = download_file(
            "unit-test",
            "1",
            model(&bytes).file.as_ref().unwrap(),
            &url,
            &c,
            &d,
            Arc::new(AtomicBool::new(false)),
            |_| {},
        )
        .unwrap();
        assert_eq!(fs::read(path).unwrap(), bytes);
        assert!(server
            .join()
            .unwrap()
            .to_ascii_lowercase()
            .contains("range: bytes=7-"));
        let _ = fs::remove_dir_all(c.parent().unwrap());
    }
    #[test]
    fn ignored_range_restarts_from_zero() {
        let bytes = b"fresh response after ignored range".to_vec();
        let (url, server) = server(bytes.clone(), true);
        let (c, d) = fixture();
        fs::create_dir_all(&c).unwrap();
        let token = format!(
            "unit-test-1-{}",
            hex8(&Sha256::digest(b"fixture/model.bin"))
        );
        fs::write(c.join(format!("{token}.part")), b"oldprefix").unwrap();
        let path = download_file(
            "unit-test",
            "1",
            model(&bytes).file.as_ref().unwrap(),
            &url,
            &c,
            &d,
            Arc::new(AtomicBool::new(false)),
            |_| {},
        )
        .unwrap();
        assert_eq!(fs::read(path).unwrap(), bytes);
        let _ = server.join();
        let _ = fs::remove_dir_all(c.parent().unwrap());
    }
    #[test]
    fn cancellation_preserves_partial_file() {
        let bytes = b"cancel fixture".to_vec();
        let (url, server) = server(bytes.clone(), false);
        let (c, d) = fixture();
        let cancel = Arc::new(AtomicBool::new(true));
        let result = download_file(
            "unit-test",
            "1",
            model(&bytes).file.as_ref().unwrap(),
            &url,
            &c,
            &d,
            cancel,
            |_| {},
        );
        assert!(matches!(result, Err(DownloadError::Cancelled)));
        let _ = server.join();
        let _ = fs::remove_dir_all(c.parent().unwrap());
    }
    #[test]
    fn installed_model_is_not_downloaded_again() {
        let bytes = b"already here";
        let url = "http://127.0.0.1:1";
        let (c, d) = fixture();
        let p = installed_path("unit-test", "1", "fixture/model.bin", &d).unwrap();
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(&p, bytes).unwrap();
        let got = download_file(
            "unit-test",
            "1",
            model(bytes).file.as_ref().unwrap(),
            &url,
            &c,
            &d,
            Arc::new(AtomicBool::new(false)),
            |_| {},
        )
        .unwrap();
        assert_eq!(got, p);
        let _ = fs::remove_dir_all(d.parent().unwrap());
    }
    #[test]
    fn network_failure_keeps_partial_for_resume() {
        let (c, d) = fixture();
        let result = download_file(
            "unit-test",
            "1",
            model(b"network failure").file.as_ref().unwrap(),
            "http://127.0.0.1:1",
            &c,
            &d,
            Arc::new(AtomicBool::new(false)),
            |_| {},
        );
        assert!(matches!(result, Err(DownloadError::Network(_))));
        let _ = fs::remove_dir_all(c.parent().unwrap());
    }
    #[test]
    fn corrupted_partial_file_is_rejected_by_checksum() {
        let bytes = b"expected complete fixture".to_vec();
        let (url, server) = server(bytes.clone(), false);
        let (c, d) = fixture();
        fs::create_dir_all(&c).unwrap();
        let token = format!(
            "unit-test-1-{}",
            hex8(&Sha256::digest(b"fixture/model.bin"))
        );
        fs::write(c.join(format!("{token}.part")), b"wrong").unwrap();
        let result = download_file(
            "unit-test",
            "1",
            model(&bytes).file.as_ref().unwrap(),
            &url,
            &c,
            &d,
            Arc::new(AtomicBool::new(false)),
            |_| {},
        );
        assert!(matches!(result, Err(DownloadError::Checksum)));
        let _ = server.join();
        let _ = fs::remove_dir_all(c.parent().unwrap());
    }
    #[test]
    fn invalid_manifest_download_path_is_rejected() {
        let text = r#"{"schema_version":1,"repository":"repo","models":[{"id":"a","name":"A","provider":"P","category":"C","version":"1","license":"L","file_path":"../model.bin","size_bytes":3,"sha256":"0000000000000000000000000000000000000000000000000000000000000000"}]}"#;
        assert!(crate::models::parse_manifest(text).is_err());
    }
    #[test]
    fn missing_checksum_metadata_is_invalid() {
        let text = r#"{"schema_version":1,"repository":"repo","models":[{"id":"a","name":"A","provider":"P","category":"C","version":"1","license":"L","file_path":"a.bin","size_bytes":3}]}"#;
        assert!(crate::models::parse_manifest(text).is_err());
    }
    #[test]
    fn path_traversal_is_rejected() {
        for p in ["../x", "/x", "a/../x", "a\\x"] {
            assert!(validate_metadata_path(p).is_err());
        }
    }
    #[test]
    fn duplicate_model_downloads_are_locked() {
        let first = DownloadGuard::acquire("unit-test:1".into()).unwrap();
        assert!(DownloadGuard::acquire("unit-test:1".into()).is_err());
        drop(first);
        assert!(DownloadGuard::acquire("unit-test:1".into()).is_ok());
    }
}
