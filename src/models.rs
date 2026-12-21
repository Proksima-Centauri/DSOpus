//! Public model repository manifest retrieval and validation.
use crate::model_download::Progress;
use serde_json::Value;
use std::{
    cell::{Cell, RefCell},
    path::{Path, PathBuf},
    rc::Rc,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

pub const MANIFEST_URL: &str =
    "https://huggingface.co/Proksima-Centauri/DSOpus-Models/resolve/main/manifest.json";
const MAX_MANIFEST_BYTES: u64 = 2 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq)]
pub struct Manifest {
    pub schema_version: u64,
    pub repository: String,
    pub models: Vec<ModelMetadata>,
}

/// Optional metadata keeps the schema useful across providers and model types.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelMetadata {
    pub id: String,
    pub name: String,
    pub provider: String,
    pub category: String,
    pub version: String,
    pub size_bytes: Option<u64>,
    pub license: String,
    pub attribution: String,
    pub available: bool,
    pub file: Option<DownloadFile>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DownloadFile {
    pub path: String,
    pub size_bytes: u64,
    pub sha256: String,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Source {
    Remote,
    Cache,
}

#[derive(Debug)]
pub enum LoadError {
    Unavailable(String),
    Invalid(String),
}

pub fn parse_manifest(text: &str) -> Result<Manifest, String> {
    let value: Value =
        serde_json::from_str(text).map_err(|e| format!("Invalid manifest JSON: {e}"))?;
    let object = value.as_object().ok_or("Manifest must be a JSON object")?;
    let version = object
        .get("schema_version")
        .and_then(Value::as_u64)
        .ok_or("Missing or invalid schema_version")?;
    if version != 1 {
        return Err(format!("Unsupported manifest schema version: {version}"));
    }
    let repository = object
        .get("repository")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or("Missing or invalid repository")?
        .to_owned();
    let entries = object
        .get("models")
        .and_then(Value::as_array)
        .ok_or("Missing or invalid models list")?;
    let mut models = Vec::with_capacity(entries.len());
    for (i, entry) in entries.iter().enumerate() {
        let obj = entry
            .as_object()
            .ok_or_else(|| format!("Model {i} must be an object"))?;
        let required = |key: &str| {
            obj.get(key)
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(str::to_owned)
                .ok_or_else(|| format!("Model {i} is missing valid {key}"))
        };
        let size_bytes = match obj.get("size_bytes") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                v.as_u64()
                    .ok_or_else(|| format!("Model {i} has invalid size_bytes"))?,
            ),
        };
        let available = match obj.get("available") {
            None => true,
            Some(Value::Bool(value)) => *value,
            Some(_) => return Err(format!("Model {i} has invalid available flag")),
        };
        let file = match obj.get("file_path") {
            None | Some(Value::Null) if obj.get("sha256").is_none() => None,
            None | Some(Value::Null) => {
                return Err(format!("Model {i} has a checksum but no file_path"))
            }
            Some(path) => {
                let path = path
                    .as_str()
                    .ok_or_else(|| format!("Model {i} has invalid file_path"))?
                    .to_owned();
                let size = size_bytes
                    .ok_or_else(|| format!("Model {i} download metadata needs size_bytes"))?;
                let hash = obj
                    .get("sha256")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("Model {i} download metadata needs sha256"))?
                    .to_owned();
                crate::model_download::validate_metadata_path(&path)
                    .map_err(|e| format!("Model {i}: {e}"))?;
                if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err(format!("Model {i} has invalid SHA-256 checksum"));
                }
                Some(DownloadFile {
                    path,
                    size_bytes: size,
                    sha256: hash.to_ascii_lowercase(),
                })
            }
        };
        models.push(ModelMetadata {
            id: required("id")?,
            name: required("name")?,
            provider: required("provider")?,
            category: required("category")?,
            version: required("version")?,
            size_bytes,
            license: required("license")?,
            attribution: obj
                .get("attribution")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned(),
            available,
            file,
        });
    }
    Ok(Manifest {
        schema_version: version,
        repository,
        models,
    })
}

pub fn cache_path() -> PathBuf {
    gtk::glib::user_cache_dir()
        .join("dsopus")
        .join("model-manifest.json")
}

pub fn load(cache: &Path) -> Result<(Manifest, Source), LoadError> {
    load_from(MANIFEST_URL, cache)
}

pub fn show(app: &crate::App) {
    use adw::prelude::*;
    let status = adw::StatusPage::builder()
        .icon_name("package-x-generic-symbolic")
        .title("Loading model repository")
        .description("Checking the public DSOpus model catalog…")
        .build();
    let window = adw::Window::builder()
        .title("Model Manager")
        .transient_for(&app.window)
        .default_width(620)
        .default_height(480)
        .content(&status)
        .build();
    crate::theme::style_window(window.upcast_ref());
    window.present();
    let weak = window.downgrade();
    crate::ui::background(
        move || load(&cache_path()),
        move |result| {
            let Some(window) = weak.upgrade() else { return };
            match result {
                Ok((manifest, source)) => {
                    let page = adw::PreferencesPage::new();
                    if source == Source::Cache {
                        let group = adw::PreferencesGroup::new();
                        group.add(
                            &adw::ActionRow::builder()
                                .title("Offline catalog")
                                .subtitle("Showing the last successfully saved model catalog.")
                                .build(),
                        );
                        page.add(&group);
                    }
                    let group = adw::PreferencesGroup::builder()
                        .title("Available models")
                        .build();
                    let is_empty = manifest.models.is_empty();
                    for model in &manifest.models {
                        let mut details = format!(
                            "{} · {} · {}",
                            model.provider, model.category, model.version
                        );
                        if let Some(bytes) = model.size_bytes {
                            details.push_str(&format!(" · {}", format_size(bytes)));
                        }
                        details.push_str(&format!(" · {}", model.license));
                        if !model.attribution.is_empty() {
                            details.push_str(&format!(" · {}", model.attribution));
                        }
                        if !model.available {
                            details.push_str(" · Unavailable");
                        }
                        let row = adw::ActionRow::builder()
                            .title(&model.name)
                            .subtitle(&details)
                            .subtitle_lines(0)
                            .build();
                        add_model_controls(&row, model.clone());
                        group.add(&row);
                    }
                    page.add(&group);
                    let body: gtk::Widget = if is_empty {
                        adw::StatusPage::builder()
                            .icon_name("package-x-generic-symbolic")
                            .title("No models available")
                            .description(if source == Source::Cache {
                                "Showing the last saved catalog while offline."
                            } else {
                                "The public catalog is reachable, but it contains no models yet."
                            })
                            .build()
                            .upcast()
                    } else {
                        page.upcast()
                    };
                    window.set_content(Some(&body));
                }
                Err(LoadError::Unavailable(message)) => window.set_content(Some(
                    &adw::StatusPage::builder()
                        .icon_name("network-error-symbolic")
                        .title("Model catalog unavailable")
                        .description(message)
                        .build(),
                )),
                Err(LoadError::Invalid(message)) => window.set_content(Some(
                    &adw::StatusPage::builder()
                        .icon_name("dialog-warning-symbolic")
                        .title("Model catalog could not be read")
                        .description(message)
                        .build(),
                )),
            }
        },
    );
}

fn add_model_controls(row: &adw::ActionRow, model: ModelMetadata) {
    use adw::prelude::*;
    let actions = gtk::Box::builder()
        .orientation(gtk::Orientation::Vertical)
        .spacing(6)
        .width_request(190)
        .valign(gtk::Align::Center)
        .build();
    let downloadable = model.available && model.file.is_some();
    let button = gtk::Button::with_label(if downloadable {
        "Checking…"
    } else {
        "Unavailable"
    });
    button.set_sensitive(false);
    let progress = gtk::ProgressBar::new();
    progress.set_visible(false);
    let status = gtk::Label::builder()
        .xalign(0.0)
        .ellipsize(gtk::pango::EllipsizeMode::End)
        .visible(false)
        .build();
    actions.append(&button);
    actions.append(&progress);
    actions.append(&status);
    row.add_suffix(&actions);
    let cancellation: Rc<RefCell<Option<Arc<AtomicBool>>>> = Rc::new(RefCell::new(None));
    let active = Rc::new(Cell::new(false));
    let installed = Rc::new(Cell::new(false));
    if downloadable {
        let model = model.clone();
        let button = button.clone();
        let installed = installed.clone();
        crate::ui::background(
            move || crate::model_download::is_installed(&model, &data_dir()),
            move |present| {
                installed.set(present);
                button.set_label(if present { "Remove" } else { "Download" });
                button.set_sensitive(true);
            },
        );
    }
    let update = {
        let progress = progress.clone();
        let status = status.clone();
        let button = button.clone();
        let active = active.clone();
        let installed = installed.clone();
        let cancellation = cancellation.clone();
        let model = model.clone();
        move |result: Result<(), String>| {
            active.set(false);
            progress.set_visible(false);
            status.set_visible(true);
            if result.is_ok() {
                installed.set(true);
                status.set_text("Installed and verified");
                button.set_label("Remove");
                button.set_sensitive(true);
            } else if matches!(&result, Err(e) if e == "cancelled") {
                status.set_text("Paused · partial file kept");
                button.set_label("Resume");
                button.set_sensitive(true);
            } else {
                status.set_text(
                    result
                        .as_ref()
                        .err()
                        .map(String::as_str)
                        .unwrap_or("Download failed"),
                );
                button.set_label("Resume");
                button.set_sensitive(model.file.is_some());
            }
            cancellation.borrow_mut().take();
        }
    };
    button.connect_clicked({
        let button = button.clone();
        let progress_bar = progress.clone();
        let status_label = status.clone();
        let cancellation = cancellation.clone();
        let active = active.clone();
        let model = model.clone();
        let update = update.clone();
        move |_| {
            if active.get() {
                if let Some(cancel) = cancellation.borrow().as_ref() {
                    cancel.store(true, Ordering::Relaxed);
                }
                button.set_sensitive(false);
                status_label.set_text("Cancelling…");
                return;
            }
            if installed.get() {
                button.set_sensitive(false);
                status_label.set_text("Removing…");
                status_label.set_visible(true);
                let model = model.clone();
                let remove_button = button.clone();
                let remove_status = status_label.clone();
                let installed = installed.clone();
                crate::ui::background(
                    move || {
                        crate::model_download::remove_installed(&model, &data_dir())
                            .map_err(|e| e.to_string())
                    },
                    move |r| {
                        remove_button.set_sensitive(true);
                        if r.is_ok() {
                            installed.set(false);
                            remove_status.set_text("Removed");
                            remove_button.set_label("Download");
                        } else {
                            remove_status.set_text(r.as_ref().unwrap_err());
                        }
                    },
                );
                return;
            }
            let Some(_file) = model.file.as_ref() else {
                return;
            };
            if !model.available {
                return;
            }
            let cancel = Arc::new(AtomicBool::new(false));
            *cancellation.borrow_mut() = Some(cancel.clone());
            let snapshot = Arc::new(Mutex::new(Progress::default()));
            let worker_snapshot = snapshot.clone();
            active.set(true);
            button.set_label("Cancel");
            button.set_sensitive(true);
            progress_bar.set_visible(true);
            status_label.set_visible(true);
            status_label.set_text("Starting…");
            progress_bar.set_fraction(0.0);
            let model = model.clone();
            let update_worker = update.clone();
            crate::ui::background(
                move || {
                    crate::model_download::download(
                        &model,
                        &download_cache_dir(),
                        &data_dir(),
                        cancel,
                        |p| {
                            if let Ok(mut s) = worker_snapshot.lock() {
                                *s = p;
                            }
                        },
                    )
                    .map(|_| ())
                    .map_err(|e| {
                        if matches!(e, crate::model_download::DownloadError::Cancelled) {
                            "cancelled".into()
                        } else {
                            e.to_string()
                        }
                    })
                },
                move |result| update_worker(result),
            );
            let progress_bar = progress_bar.clone();
            let status_label = status_label.clone();
            let active = active.clone();
            let snapshot = snapshot.clone();
            gtk::glib::timeout_add_local(Duration::from_millis(150), move || {
                if let Ok(p) = snapshot.lock() {
                    if p.total > 0 {
                        progress_bar
                            .set_fraction((p.downloaded as f64 / p.total as f64).clamp(0.0, 1.0));
                    }
                    let percent = if p.total > 0 {
                        format!("{:.1}%", 100.0 * p.downloaded as f64 / p.total as f64)
                    } else {
                        "…".into()
                    };
                    status_label.set_text(&format!(
                        "{} · {} / {} · {}/s",
                        p.status,
                        format_size(p.downloaded),
                        format_size(p.total),
                        format_size(p.bytes_per_second)
                    ));
                    progress_bar.set_text(Some(&percent));
                    progress_bar.set_show_text(true);
                }
                if active.get() {
                    gtk::glib::ControlFlow::Continue
                } else {
                    gtk::glib::ControlFlow::Break
                }
            });
        }
    });
}

fn data_dir() -> PathBuf {
    gtk::glib::user_data_dir().join("dsopus")
}
fn download_cache_dir() -> PathBuf {
    gtk::glib::user_cache_dir()
        .join("dsopus")
        .join("model-download-cache")
}

fn format_size(bytes: u64) -> String {
    if bytes >= 1_000_000_000 {
        format!("{:.1} GB", bytes as f64 / 1_000_000_000.0)
    } else if bytes >= 1_000_000 {
        format!("{:.1} MB", bytes as f64 / 1_000_000.0)
    } else if bytes >= 1_000 {
        format!("{:.1} kB", bytes as f64 / 1_000.0)
    } else {
        format!("{bytes} B")
    }
}

fn load_from(url: &str, cache: &Path) -> Result<(Manifest, Source), LoadError> {
    match retrieve(url) {
        Ok(text) => match parse_manifest(&text) {
            Ok(manifest) => {
                if let Some(parent) = cache.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let _ = std::fs::write(cache, text);
                Ok((manifest, Source::Remote))
            }
            Err(e) => Err(LoadError::Invalid(e)),
        },
        Err(network_error) => match std::fs::read_to_string(cache) {
            Ok(text) => parse_manifest(&text)
                .map(|m| (m, Source::Cache))
                .map_err(LoadError::Invalid),
            Err(_) => Err(LoadError::Unavailable(network_error)),
        },
    }
}

fn retrieve(url: &str) -> Result<String, String> {
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(8))
        .timeout_read(Duration::from_secs(15))
        .timeout_write(Duration::from_secs(8))
        .build();
    let response = agent
        .get(url)
        .call()
        .map_err(|e| format!("Could not retrieve model manifest: {e}"))?;
    if response.status() != 200 {
        return Err(format!(
            "Model repository returned HTTP {}",
            response.status()
        ));
    }
    let mut reader = response.into_reader();
    let mut bytes = Vec::new();
    let mut chunk = [0; 8192];
    loop {
        let n = std::io::Read::read(&mut reader, &mut chunk)
            .map_err(|e| format!("Could not read model manifest: {e}"))?;
        if n == 0 {
            break;
        }
        if bytes.len() + n > MAX_MANIFEST_BYTES as usize {
            return Err("Model manifest is larger than 2 MiB".into());
        }
        bytes.extend_from_slice(&chunk[..n]);
    }
    String::from_utf8(bytes).map_err(|e| format!("Model manifest is not UTF-8: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    const EMPTY: &str =
        r#"{"schema_version":1,"repository":"Proksima-Centauri/DSOpus-Models","models":[]}"#;
    fn server(reply: &'static str) -> String {
        use std::{
            io::{Read, Write},
            net::TcpListener,
            thread,
        };
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut req = [0; 512];
            let _ = stream.read(&mut req);
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                reply.len(),
                reply
            )
            .unwrap();
        });
        format!("http://{addr}/manifest.json")
    }
    #[test]
    fn valid_manifest_parses() {
        assert_eq!(parse_manifest(EMPTY).unwrap().schema_version, 1);
    }
    #[test]
    fn empty_models_parse() {
        assert!(parse_manifest(EMPTY).unwrap().models.is_empty());
    }
    #[test]
    fn invalid_json_fails() {
        assert!(parse_manifest("{").is_err());
    }
    #[test]
    fn unsupported_version_fails() {
        assert!(
            parse_manifest(&EMPTY.replace("\"schema_version\":1", "\"schema_version\":2"))
                .unwrap_err()
                .contains("Unsupported")
        );
    }
    #[test]
    fn missing_fields_fail() {
        assert!(parse_manifest(r#"{"schema_version":1,"models":[]}"#).is_err());
    }
    #[test]
    fn downloadable_metadata_is_parsed() {
        let text = r#"{"schema_version":1,"repository":"Proksima-Centauri/DSOpus-Models","models":[{"id":"demo","name":"Demo","provider":"Example","category":"Test","version":"1","license":"CC0","attribution":"Example","available":true,"file_path":"models/demo.bin","size_bytes":3,"sha256":"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}]}"#;
        let parsed = parse_manifest(text).unwrap();
        assert_eq!(
            parsed.models[0].file.as_ref().unwrap().path,
            "models/demo.bin"
        );
    }
    #[test]
    fn incomplete_download_metadata_is_rejected() {
        let text = r#"{"schema_version":1,"repository":"repo","models":[{"id":"demo","name":"Demo","provider":"P","category":"C","version":"1","license":"L","sha256":"0000000000000000000000000000000000000000000000000000000000000000"}]}"#;
        assert!(parse_manifest(text).is_err());
    }
    #[test]
    fn network_failure_uses_valid_cache() {
        let p = std::env::temp_dir().join(format!("dsopus-models-{}", std::process::id()));
        std::fs::write(&p, EMPTY).unwrap();
        let (manifest, source) = load_from("http://127.0.0.1:1/unreachable", &p).unwrap();
        std::fs::remove_file(p).ok();
        assert_eq!(source, Source::Cache);
        assert!(manifest.models.is_empty());
    }
    #[test]
    fn mocked_http_response_is_read() {
        assert_eq!(retrieve(&server(EMPTY)).unwrap(), EMPTY);
    }
}
