//! Star removal with the external StarNet tool. It splits the working image into a starless
//! image and a stars-only image, saves both, and lets either one be the working image (so
//! masks and adjustments can be applied to it).
use crate::{file_busy, i18n::tr, io, make_doc, processing::{Img, Stretch}, progress, steps, toast, ui, App, Doc};
use adw::prelude::*;
use gtk::{gio, glib};
use std::{cell::RefCell, path::{Path, PathBuf}, process::Command, sync::Arc};

struct Layers {
    /// Original, starless, stars only; each keeps its own pixel edits.
    docs: [Arc<Doc>; 3],
    paths: [PathBuf; 3],
    active: usize,
}

#[derive(Default)]
pub struct Panel {
    layers: RefCell<Option<Layers>>,
    row: RefCell<Option<adw::ComboRow>>,
}

/// Return the original for astrometry and the current StarNet starless layer
/// for the 3D image texture, including edits to the active layer.
pub fn scene_layers(s: &App) -> Option<(Arc<Doc>, Arc<Doc>, PathBuf)> {
    let layers = s.starnet.layers.borrow();
    let layers = layers.as_ref()?;
    let current = s.doc.borrow().clone()?;
    let original = if layers.active == 0 { current.clone() } else { layers.docs[0].clone() };
    let starless = if layers.active == 1 { current } else { layers.docs[1].clone() };
    Some((original, starless, layers.paths[0].clone()))
}

fn config() -> PathBuf {
    glib::user_config_dir().join("dsopus-starnet")
}

fn executable() -> PathBuf {
    std::fs::read_to_string(config()).map(PathBuf::from)
        .or_else(|_| std::env::var("STARNET").map(PathBuf::from))
        .ok()
        .or_else(|| ["starnet2", "starnet++"].iter().find_map(|n| glib::find_program_in_path(n)))
        .unwrap_or_else(|| "starnet2".into())
}

/// Returns (starless, stars). StarNet needs stretched data, so `st` (identity for data that
/// is stretched already) is applied first and undone afterwards: the results are in the same
/// space as `img`, and wherever StarNet changes nothing the pixels stay exactly as they were.
fn separate(exe: &Path, img: &Img, st: Stretch, dir: &Path, monitor: &progress::Monitor) -> Result<(Img, Img), String> {
    let (w, h) = (img.w, img.h);
    let quantized: Vec<u16> = img.px.iter()
        .flat_map(|p| [0, 1, 2].map(|c| (st.apply(c, p[c]).clamp(0.0, 1.0) * 65535.0).round() as u16))
        .collect();
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let (input, output) = (dir.join("in.tif"), dir.join("starless.tif"));
    let _ = std::fs::remove_file(&output);
    image::ImageBuffer::<image::Rgb<u16>, _>::from_raw(w as u32, h as u32, quantized.clone())
        .ok_or_else(|| tr("Bad size").to_owned())?
        .save(&input)
        .map_err(|e| e.to_string())?;
    let mut command = Command::new(exe);
    // The older starnet++ takes plain file names; both look for their model next to themselves.
    if exe.file_name().is_some_and(|n| n.to_string_lossy().contains("++")) {
        command.arg(&input).arg(&output);
    } else {
        command.arg("--input").arg(&input).arg("--output").arg(&output);
    }
    if let Some(folder) = exe.parent().filter(|p| p.is_dir()) {
        command.current_dir(folder);
    }
    let (status, log) = monitor.run(&mut command)
        .map_err(|e| tr("Cannot start StarNet ({}). Use “Locate StarNet”.").replace("{}", &e.to_string()))?;
    if monitor.cancelled() {
        return Err(tr("Cancelled").into());
    }
    if !status.success() || !output.exists() {
        return Err(if log.is_empty() { tr("StarNet produced no output").into() } else { log });
    }
    let (out, _) = io::load(&output)?;
    if (out.w, out.h) != (w, h) {
        return Err(tr("StarNet produced no output").into());
    }
    let stars: Vec<[f32; 3]> = img.px.iter().zip(&out.px).enumerate()
        .map(|(i, (p, o))| [0, 1, 2].map(|c| {
            let before = st.invert(c, quantized[i * 3 + c] as f32 / 65535.0);
            (before - st.invert(c, o[c])).clamp(0.0, p[c].max(0.0))
        }))
        .collect();
    let starless = img.px.iter().zip(&stars).map(|(p, s)| [0, 1, 2].map(|c| p[c] - s[c])).collect();
    Ok((Img { w, h, px: starless }, Img { w, h, px: stars }))
}

/// `<stem>_<tag>.<ext>` next to the source, numbered so that nothing is overwritten.
fn free_path(source: &Path, tag: &str, ext: &str) -> PathBuf {
    let stem = source.file_stem().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let mut path = source.with_file_name(format!("{stem}_{tag}.{ext}"));
    let mut n = 2;
    while path.exists() {
        path = source.with_file_name(format!("{stem}_{tag}_{n}.{ext}"));
        n += 1;
    }
    path
}

fn run(s: &App) {
    if s.editing.get() || s.hot_busy.get() {
        return toast(s, tr("Wait until processing has finished"));
    }
    if s.starnet.layers.borrow().as_ref().is_some_and(|l| l.active != 0) {
        return toast(s, tr("Switch the working image back to Original first"));
    }
    let Some((_, st, d)) = crate::current(s) else { return toast(s, tr("Open an image first")) };
    let source = s.path.borrow().clone();
    let ext = if d.meta.fits { "fits" } else { "tif" };
    let paths = [source.clone(), free_path(&source, "starless", ext), free_path(&source, "stars", ext)];
    file_busy(s, true);
    let monitor = progress::open(&s.window, tr("Removing stars…"));
    let (s, exe) = (s.clone(), executable());
    ui::background(
        move || {
            let _close = monitor.finish_on_drop();
            let dir = std::env::temp_dir().join(format!("dsopus-starnet-{}", std::process::id()));
            let result = separate(&exe, &d.full, st, &dir, &monitor);
            let _ = std::fs::remove_dir_all(&dir);
            let (starless, stars) = result?;
            for (img, path) in [(&starless, &paths[1]), (&stars, &paths[2])] {
                io::save(img.crop(0, 0, img.w, img.h), &d.meta, path).map_err(|e| tr("Save failed: {}").replace("{}", &e))?;
            }
            // Both layers keep the look of the original; the stars sit on black, not on sky.
            let starless = Doc { stretch: d.stretch, ..make_doc(starless, d.meta.clone()) };
            let stars = Doc { stretch: d.stretch.map(Stretch::black_at_zero), ..make_doc(stars, d.meta.clone()) };
            Ok::<_, String>(([d, Arc::new(starless), Arc::new(stars)], paths))
        },
        move |result| {
            file_busy(&s, false);
            match result {
                Ok((docs, paths)) => {
                    s.scene_3d.borrow_mut().take();
                    s.scene_3d_texture.borrow_mut().take();
                    let saved = tr("Saved {}").replace("{}", &format!("{}, {}", name(&paths[1]), name(&paths[2])));
                    *s.starnet.layers.borrow_mut() = Some(Layers { docs, paths, active: 0 });
                    if let Some(row) = s.starnet.row.borrow().clone() {
                        row.set_sensitive(true);
                    }
                    select(&s, 1);
                    toast(&s, &saved);
                }
                Err(e) => toast(&s, &e),
            }
        },
    );
}

fn name(path: &Path) -> String {
    path.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned())
}

fn select(s: &App, index: usize) {
    if let Some(row) = s.starnet.row.borrow().clone() {
        row.set_selected(index as u32);
    }
}

/// Makes layer `index` the working image.
fn switch(s: &App, index: usize) {
    let Some(active) = s.starnet.layers.borrow().as_ref().map(|l| l.active) else { return };
    if index == active || index > 2 {
        return;
    }
    if s.editing.get() || s.hot_busy.get() {
        toast(s, tr("Wait until processing has finished"));
        return select(s, active);
    }
    let Some(current) = s.doc.borrow().clone() else { return };
    let (doc, path) = {
        let mut layers = s.starnet.layers.borrow_mut();
        let Some(l) = layers.as_mut() else { return };
        l.docs[active] = current;
        l.active = index;
        (l.docs[index].clone(), l.paths[index].clone())
    };
    s.title.set_title(&name(&path));
    s.title.set_subtitle(&format!("{} × {} px", doc.full.w, doc.full.h));
    *s.path.borrow_mut() = path;
    s.star.set(doc.star);
    *s.view.borrow_mut() = None;
    *s.doc.borrow_mut() = Some(doc);
    crate::clear_masks(s);
    s.sent.set(None);
    s.frame.set([0.0; 4]);
    crate::refresh(s);
}

/// A newly opened image has no layers.
pub fn reset(s: &App) {
    s.starnet.layers.borrow_mut().take();
    if let Some(row) = s.starnet.row.borrow().clone() {
        row.set_selected(0);
        row.set_sensitive(false);
    }
}

fn locate(s: &App) {
    let dialog = gtk::FileDialog::builder().title(tr("Locate the StarNet executable")).build();
    dialog.open(Some(&s.window), gio::Cancellable::NONE, |res| {
        if let Some(path) = res.ok().and_then(|f| f.path()) {
            let _ = std::fs::write(config(), path.to_string_lossy().as_bytes());
        }
    });
}

/// The section at the top of the Masks card.
pub fn build(s: &App, parent: &gtk::Box) {
    let g = ui::group(parent, "Star Removal (StarNet)");
    g.set_description(Some(tr("Saves a starless and a stars-only file. Pick one below to mask and adjust it.")));
    steps::ai_notice(&g, "StarNet runs locally on your computer.");
    let names = ["Original", "Starless", "Stars only"].map(tr);
    let row = adw::ComboRow::builder().title(tr("Working image")).model(&gtk::StringList::new(&names)).sensitive(false).build();
    let st = s.clone();
    row.connect_selected_notify(move |r| switch(&st, r.selected() as usize));
    g.add(&row);
    *s.starnet.row.borrow_mut() = Some(row);
    for (label, action) in [("Remove stars (AI)", run as fn(&App)), ("Locate StarNet…", locate)] {
        let b = gtk::Button::with_label(tr(label));
        let st = s.clone();
        b.connect_clicked(move |_| action(&st));
        parent.append(&b);
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    /// A stand-in tool that "removes" everything bright by returning a black or unchanged image.
    #[test]
    fn unchanged_output_means_no_stars() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("dsopus-starnet-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let exe = dir.join("fake-starnet");
        std::fs::write(&exe, "#!/bin/sh\ncp \"$2\" \"$4\"\n").unwrap();
        std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755)).unwrap();
        let img = Img { w: 8, h: 8, px: (0..64).map(|i| [i as f32 / 100.0; 3]).collect() };
        let (starless, stars) = separate(&exe, &img, Stretch::default(), &dir.join("work"), &Default::default()).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(stars.px.iter().all(|p| p.iter().all(|v| *v < 2e-5)));
        assert!(starless.px.iter().zip(&img.px).all(|(a, b)| (a[0] - b[0]).abs() < 2e-5));
    }
}
