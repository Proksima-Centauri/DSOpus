//! Progress dialog for the AI tools (external programs), with a working Cancel button.
use crate::i18n::tr;
use adw::prelude::*;
use gtk::glib;
use std::{
    io::Read,
    process::{Command, ExitStatus, Stdio},
    sync::{atomic::{AtomicBool, AtomicUsize, Ordering}, Arc, Mutex},
    time::{Duration, Instant},
};

/// Stage-based progress for jobs whose individual operations have no reliable percentage.
#[derive(Clone)]
pub struct Stages {
    current: Arc<AtomicUsize>,
    total: usize,
}

impl Stages {
    pub fn start(&self, index: usize) {
        self.current.store(index.min(self.total), Ordering::Relaxed);
    }

    pub fn finish(&self) {
        self.start(self.total);
    }
}

/// Shows the current operation and the number of completed operations.
pub fn open_stages(parent: &adw::ApplicationWindow, title: &str, names: &'static [&'static str]) -> Stages {
    assert!(!names.is_empty());
    let stages = Stages { current: Arc::new(AtomicUsize::new(0)), total: names.len() };
    let body = gtk::Box::builder().orientation(gtk::Orientation::Vertical).spacing(10)
        .margin_top(18).margin_bottom(18).margin_start(18).margin_end(18).build();
    let rows: Vec<_> = names.iter().map(|name| {
        let row = gtk::Box::new(gtk::Orientation::Horizontal, 10);
        let marker = gtk::Label::new(Some("○"));
        let label = gtk::Label::builder().label(tr(name)).xalign(0.0).wrap(true).build();
        row.append(&marker);
        row.append(&label);
        body.append(&row);
        (marker, label)
    }).collect();
    let bar = gtk::ProgressBar::builder().show_text(true).build();
    body.append(&bar);
    let view = adw::ToolbarView::new();
    view.add_top_bar(&adw::HeaderBar::builder().show_end_title_buttons(false).show_start_title_buttons(false).build());
    view.set_content(Some(&body));
    let window = adw::Window::builder().title(title).transient_for(parent).modal(true)
        .resizable(false).default_width(420).content(&view).build();
    crate::theme::style_window(window.upcast_ref());
    window.connect_close_request(|_| glib::Propagation::Stop);
    let (state, w) = (stages.clone(), window.clone());
    glib::timeout_add_local(Duration::from_millis(100), move || {
        let current = state.current.load(Ordering::Relaxed);
        if current >= state.total {
            w.destroy();
            return glib::ControlFlow::Break;
        }
        for (i, (marker, label)) in rows.iter().enumerate() {
            marker.set_label(if i < current { "✓" } else if i == current { "▶" } else { "○" });
            label.set_sensitive(i <= current);
        }
        bar.set_fraction(current as f64 / state.total as f64);
        bar.set_text(Some(&format!("{current}/{}", state.total)));
        glib::ControlFlow::Continue
    });
    window.present();
    stages
}

#[derive(Default)]
struct Shared {
    fraction: Mutex<Option<f64>>,
    cancel: AtomicBool,
    done: AtomicBool,
}

/// What the worker thread and the dialog share.
#[derive(Clone, Default)]
pub struct Monitor(Arc<Shared>);

/// Closes the dialog when dropped, however the job ended.
pub struct Finish(Monitor);

impl Drop for Finish {
    fn drop(&mut self) {
        self.0 .0.done.store(true, Ordering::Relaxed);
    }
}

impl Monitor {
    pub fn set_fraction(&self, fraction: f64) {
        if let Ok(mut value) = self.0.fraction.lock() {
            *value = Some(fraction.clamp(0.0, 1.0));
        }
    }

    pub fn finish_on_drop(&self) -> Finish {
        Finish(self.clone())
    }

    pub fn cancelled(&self) -> bool {
        self.0.cancel.load(Ordering::Relaxed)
    }

    fn fraction(&self) -> Option<f64> {
        self.0.fraction.lock().ok().and_then(|f| *f)
    }

    /// Takes the progress from one output line; other lines are kept for error messages.
    fn read_line(&self, line: &str, log: &Mutex<String>) {
        if let Some(value) = percent(line) {
            if let Ok(mut f) = self.0.fraction.lock() {
                *f = Some(value);
            }
        } else if !line.trim().is_empty() {
            if let Ok(mut last) = log.lock() {
                *last = line.trim().to_owned();
            }
        }
    }

    /// Runs the tool to the end. Returns its status and the last message it printed.
    pub fn run(&self, command: &mut Command) -> Result<(ExitStatus, String), std::io::Error> {
        // Its own process group, so that Cancel also stops the helpers it starts.
        #[cfg(unix)]
        std::os::unix::process::CommandExt::process_group(command, 0);
        let mut child = command.env("PYTHONUNBUFFERED", "1").stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
        let log = Arc::new(Mutex::new(String::new()));
        let pipes: [Option<Box<dyn Read + Send>>; 2] = [
            child.stdout.take().map(|p| Box::new(p) as _),
            child.stderr.take().map(|p| Box::new(p) as _),
        ];
        let readers: Vec<_> = pipes.into_iter().flatten().map(|mut pipe| {
            let (monitor, log) = (self.clone(), log.clone());
            std::thread::spawn(move || {
                let (mut chunk, mut line) = ([0; 512], Vec::new());
                while let Ok(n @ 1..) = pipe.read(&mut chunk) {
                    // Progress is usually rewritten in place with a carriage return.
                    for &b in &chunk[..n] {
                        if b == b'\n' || b == b'\r' {
                            monitor.read_line(&String::from_utf8_lossy(&line), &log);
                            line.clear();
                        } else {
                            line.push(b);
                        }
                    }
                }
                monitor.read_line(&String::from_utf8_lossy(&line), &log);
            })
        }).collect();
        let status = loop {
            if let Some(status) = child.try_wait()? {
                break status;
            }
            if self.cancelled() {
                #[cfg(unix)]
                let _ = Command::new("kill").args(["-KILL", "--", &format!("-{}", child.id())]).status();
                let _ = child.kill();
                break child.wait()?;
            }
            std::thread::sleep(Duration::from_millis(100));
        };
        if !self.cancelled() {
            readers.into_iter().for_each(|r| drop(r.join()));
        }
        let last = log.lock().map(|l| l.clone()).unwrap_or_default();
        Ok((status, last))
    }
}

/// The last "NN%" in a line, as 0..1.
fn percent(line: &str) -> Option<f64> {
    let head = line[..line.rfind('%')?].trim_end();
    let start = head.rfind(|c: char| !c.is_ascii_digit() && c != '.').map_or(0, |i| i + head[i..].chars().next().map_or(1, char::len_utf8));
    head[start..].parse::<f64>().ok().filter(|v| *v <= 100.0).map(|v| v / 100.0)
}

/// Shows the dialog. It closes once the `Finish` guard of the returned monitor is dropped.
pub fn open(parent: &adw::ApplicationWindow, title: &str) -> Monitor {
    let monitor = Monitor::default();
    let body = gtk::Box::builder().orientation(gtk::Orientation::Vertical).spacing(12)
        .margin_top(18).margin_bottom(18).margin_start(18).margin_end(18).build();
    let status = gtk::Label::builder().label(tr("Working…")).xalign(0.0).wrap(true).build();
    let bar = gtk::ProgressBar::builder().show_text(true).build();
    let cancel = gtk::Button::builder().label(tr("Cancel")).halign(gtk::Align::End).build();
    body.append(&status);
    body.append(&bar);
    body.append(&cancel);
    let view = adw::ToolbarView::new();
    view.add_top_bar(&adw::HeaderBar::builder().show_end_title_buttons(false).show_start_title_buttons(false).build());
    view.set_content(Some(&body));
    let window = adw::Window::builder().title(title).transient_for(parent).modal(true).resizable(false).default_width(420).content(&view).build();
    crate::theme::style_window(window.upcast_ref());

    let (m, label) = (monitor.clone(), status.clone());
    cancel.connect_clicked(move |b| {
        m.0.cancel.store(true, Ordering::Relaxed);
        label.set_label(tr("Cancelling…"));
        b.set_sensitive(false);
    });
    // Closing the window means Cancel; it disappears when the job has really stopped.
    let button = cancel.clone();
    window.connect_close_request(move |_| {
        button.emit_clicked();
        glib::Propagation::Stop
    });
    let (m, w, started) = (monitor.clone(), window.clone(), Instant::now());
    glib::timeout_add_local(Duration::from_millis(100), move || {
        if m.0.done.load(Ordering::Relaxed) {
            w.destroy();
            return glib::ControlFlow::Break;
        }
        let t = started.elapsed().as_secs();
        let time = format!("{}:{:02}", t / 60, t % 60);
        match m.fraction() {
            Some(f) => {
                bar.set_fraction(f);
                bar.set_text(Some(&format!("{:.0}% · {time}", f * 100.0)));
            }
            // No percentage from the tool (yet): show that it is still busy.
            None => {
                bar.pulse();
                bar.set_text(Some(&time));
            }
        }
        glib::ControlFlow::Continue
    });
    window.present();
    monitor
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn reads_percentages_and_messages() {
        assert_eq!(percent("Progress: 42%"), Some(0.42));
        assert_eq!(percent("7.5 % finished"), Some(0.075));
        assert_eq!(percent("no number %"), None);
        let m = Monitor::default();
        let (status, last) = m.run(Command::new("sh").args(["-c", "printf '10%%\\r80%%\\n'; echo broken >&2; exit 1"])).unwrap();
        assert!(!status.success());
        assert_eq!((m.fraction(), last.as_str()), (Some(0.8), "broken"));
    }

    #[test]
    fn cancel_stops_the_tool_and_its_children() {
        let m = Monitor::default();
        m.0.cancel.store(true, Ordering::Relaxed);
        let start = Instant::now();
        m.run(Command::new("sh").args(["-c", "sleep 30; true"])).unwrap();
        assert!(start.elapsed() < Duration::from_secs(10));
    }
}
