mod altair;
mod altair_tools;
mod analysis_window;
mod analyzer;
pub mod astronomy;
pub mod gaia;
pub mod dust_map;
mod dust_hdf5;
mod dust_wang;
mod galaxy_model;
mod nebula_catalog;
pub mod plate_solver;
pub mod scene3d;
mod renderer3d;
mod asinh_estimator;
mod background;
mod debayer;
mod denoise;
mod fitshdr;
mod develop;
mod hotpixel;
mod i18n;
mod io;
mod local;
mod local_contrast;
mod mask;
mod maskui;
mod models;
mod model_download;
mod mtf_estimator;
mod optics;
mod panel;
mod processing;
mod progress;
#[cfg(test)]
mod regression;
mod settings;
mod starnet;
mod steps;
mod stretch_candidates;
mod stretch_curves;
mod theme;
mod ui;
mod watermark;

use adw::prelude::*;
use develop::{develop, Dev, Scene};
use i18n::tr;
use gtk::{cairo, gio, glib};
use processing::{process, Img, Params, Stretch};
use rayon::prelude::*;
use std::{cell::{Cell, RefCell}, path::PathBuf, rc::Rc, sync::{atomic::{AtomicU64, Ordering}, Arc, Mutex, OnceLock}};
use watermark::Watermark;

const APP_ID: &str = "io.github.dsopus";
/// What "Open with" offers DSOpus for: the formats `io::load` reads (FITS has two names in use).
const MIME_TYPES: &str = "image/fits;application/fits;image/tiff;image/png;image/jpeg;";

/// Longest side of the live preview. Full resolution is used for the star view and saving.
const PROXY: usize = 1600;
const CROP: usize = 192;

#[derive(Clone, Copy, PartialEq)]
enum Channel { Rgb, R, G, B }

type Hist = [[u32; 256]; 3];
/// Everything that changes how pixels look. The `u64`s are the mask bank and watermark revisions.
type Key = (Params, Channel, bool, bool, bool, Dev, u64, mask::Overlay, bool, u64);
type Views<'a> = [Option<mask::View<'a>>; mask::SLOTS];

/// Only settings that affect the exported image; display-only toggles are left out.
#[derive(Clone, Copy, PartialEq)]
struct OutputVersion {
    document: u64,
    params: Params,
    stretch: Stretch,
    develop: Dev,
    masks: u64,
    watermark: u64,
}

impl OutputVersion {
    fn new(key: Key, stretch: Stretch, doc: &Doc) -> Self {
        Self { document: doc.id, params: key.0, stretch, develop: key.5, masks: key.6, watermark: key.9 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum SaveState { Hidden, Saved, Unsaved, Saving, Error }

struct DocumentIndicator {
    root: gtk::Box,
    text: gtk::Label,
}

impl DocumentIndicator {
    fn new() -> Self {
        let root = gtk::Box::builder()
            .orientation(gtk::Orientation::Horizontal)
            .spacing(7)
            .css_classes(["document-status"])
            .visible(false)
            .valign(gtk::Align::Center)
            .build();
        let dot = gtk::Label::builder().label("●").css_classes(["status-dot"]).build();
        let text = gtk::Label::builder().label(tr("Saved")).css_classes(["status-text"]).build();
        root.append(&dot);
        root.append(&text);
        Self { root, text }
    }

    fn set(&self, state: SaveState) {
        for class in ["status-saved", "status-unsaved", "status-saving", "status-error"] {
            self.root.remove_css_class(class);
        }
        let (class, label) = match state {
            SaveState::Hidden => {
                self.root.set_visible(false);
                return;
            }
            SaveState::Saved => ("status-saved", "Saved"),
            SaveState::Unsaved => ("status-unsaved", "Unsaved changes"),
            SaveState::Saving => ("status-saving", "Saving…"),
            SaveState::Error => ("status-error", "Save failed"),
        };
        self.root.add_css_class(class);
        self.root.set_visible(true);
        self.text.set_label(tr(label));
        self.root.set_tooltip_text(Some(tr(label)));
    }
}

struct Doc {
    /// Unique per working image; part of the mask cache key.
    id: u64,
    full: Img,
    proxy: Img,
    factor: usize,
    meta: io::Meta,
    /// Auto-stretch curves: [unlinked, linked].
    stretch: [Stretch; 2],
    star: (f64, f64),
    /// Noise of [full, proxy] for Local Contrast, measured when first needed. A changed image
    /// is a new `Doc`, so this never goes stale.
    noise: [OnceLock<local_contrast::Noise>; 2],
}

fn to_view(img: &Img, st: Stretch, ch: Channel) -> Vec<u8> {
    let byte = |c: usize, v: f32| (st.apply(c, v) * 255.0 + 0.5) as u8;
    img.px
        .par_iter()
        .flat_map_iter(|&[r, g, b]| match ch {
            Channel::Rgb => [byte(2, b), byte(1, g), byte(0, r), 255],
            Channel::R => [byte(0, r); 4],
            Channel::G => [byte(1, g); 4],
            Channel::B => [byte(2, b); 4],
        })
        .collect()
}

fn histogram(img: &Img, st: Stretch) -> Hist {
    img.px
        .par_chunks(1 << 16)
        .map(|chunk| {
            let mut h = [[0u32; 256]; 3];
            for p in chunk {
                for c in 0..3 {
                    h[c][((st.apply(c, p[c]) * 256.0) as usize).min(255)] += 1;
                }
            }
            h
        })
        .reduce(
            || [[0u32; 256]; 3],
            |mut a, b| {
                for c in 0..3 {
                    for i in 0..256 {
                        a[c][i] += b[c][i];
                    }
                }
                a
            },
        )
}

fn make_doc(full: Img, meta: io::Meta) -> Doc {
    let factor = full.w.max(full.h).div_ceil(PROXY).max(1);
    let proxy = full.downscale(factor);
    let stretch = [Stretch::auto(&proxy, false), Stretch::auto(&proxy, true)];
    let sum = |p: &[f32; 3]| p[0] + p[1] + p[2];
    let i = full.px.iter().enumerate().max_by(|a, b| sum(a.1).total_cmp(&sum(b.1))).map_or(0, |m| m.0);
    let star = ((i % full.w) as f64, (i / full.w) as f64);
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    Doc { id, full, proxy, factor, meta, stretch, star, noise: Default::default() }
}

/// A new working image after a local touch-up. The auto-stretch curves are kept, so that
/// the picture does not shift in brightness with every brush stroke.
fn retouched(old: &Doc, full: Img) -> Doc {
    Doc { stretch: old.stretch, ..make_doc(full, old.meta.clone()) }
}

fn load_doc(path: &std::path::Path) -> Result<Doc, String> {
    io::load(path).map(|(full, meta)| make_doc(full, meta))
}

/// Pipeline: stretch and correction (steps 4–5), then star processing (step 6).
/// `img` is the full image or the proxy of `d` (by `factor`), or a part of one of them.
fn render(img: &Img, key: &Key, st: Stretch, factor: usize, masks: &Views, d: &Doc) -> Img {
    let contrast = !key.2 && key.5.local_contrast.is_some_and(|p| p.is_active());
    let noise = contrast.then(|| {
        let (cache, whole) = if factor > 1 { (&d.noise[1], &d.proxy) } else { (&d.noise[0], &d.full) };
        cache.get_or_init(|| local_contrast::Noise::measure(whole))
    });
    let scene = Scene { factor, sample: &d.proxy, noise };
    if key.2 {
        return develop(img, st, &Dev::default(), &Views::default(), scene);
    }
    process(&develop(img, st, &key.5, masks, scene), &key.0, Stretch::default(), factor)
}

/// What masks are computed from: the preview proxy or the full image, before adjustments.
fn mask_source<'a>(d: &'a Doc, proxy: bool, key: &Key, st: Stretch) -> mask::Source<'a> {
    let variant = if key.3 { 1 + key.4 as u64 } else { 0 };
    let (img, factor) = if proxy { (&d.proxy, d.factor) } else { (&d.full, 1) };
    mask::Source { img, st, tag: d.id << 2 | variant, factor }
}

/// Whole-image render with masks. Slow: call off the UI thread.
fn render_doc(d: &Doc, proxy: bool, key: &Key, st: Stretch, bank: &mask::Bank, cache: &Mutex<mask::Cache>) -> Img {
    let src = mask_source(d, proxy, key, st);
    let masks = (!key.2).then(|| mask::resolve(bank, &src, cache));
    let views = masks.as_ref().map(|m| m.views(0, 0)).unwrap_or_default();
    render(src.img, key, st, src.factor, &views, d)
}

/// What gets saved: the full-resolution render with the watermark on top.
fn export_image(d: &Doc, key: &Key, st: Stretch, bank: &mask::Bank, cache: &Mutex<mask::Cache>, wm: &Watermark) -> Img {
    // "Show original" is only a preview switch; always save the processed image.
    let mut key = *key;
    key.2 = false;
    let mut img = render_doc(d, false, &key, st, bank, cache);
    watermark::apply(&mut img, wm);
    img
}

/// The preview-size picture as BGRX, with its output and input histograms.
/// Histograms and the clipping warning describe the picture without the watermark.
fn preview_frame(
    d: &Doc,
    key: &Key,
    st: Stretch,
    bank: &mask::Bank,
    cache: &Mutex<mask::Cache>,
    wm: &Watermark,
) -> (usize, usize, Vec<u8>, (Hist, Hist)) {
    let mut img = render_doc(d, true, key, st, bank, cache);
    // Histograms come from the preview-size image: live, and no extra render.
    let hists = (histogram(&img, Stretch::default()), histogram(&d.proxy, st));
    if key.7.mode != mask::Preview::Off {
        let src = mask_source(d, true, key, st);
        if let Some(m) = mask::mask_for(bank, key.7.mask, &src, cache, true) {
            mask::overlay(&mut img, &m, key.7.mode);
        }
    }
    let clean = key.8.then(|| img.crop(0, 0, img.w, img.h));
    if !key.2 {
        watermark::apply(&mut img, wm);
    }
    let mut data = to_view(&img, Stretch::default(), key.1);
    if let Some(clean) = clean {
        clip_warning(&mut data, &clean, key.1);
    }
    (img.w, img.h, data, hists)
}

/// Destructive step (crop, rotate, GraXpert) on the working image.
fn edit(s: &App, job: impl FnOnce(&Doc) -> Result<Img, String> + Send + 'static) {
    edit_then(s, job, |_| {});
}

/// `edit`, then `done` once the new image is in place and before it is first drawn.
fn edit_then(s: &App, job: impl FnOnce(&Doc) -> Result<Img, String> + Send + 'static, done: impl FnOnce(&App) + 'static) {
    if s.editing.get() {
        return;
    }
    let Some(d) = s.doc.borrow().clone() else { return toast(s, tr("Open an image first")) };
    file_busy(s, true);
    toast(s, tr("Processing…"));
    let s = s.clone();
    ui::background(
        move || job(&d).map(|img| make_doc(img, d.meta.clone())),
        move |result| {
            file_busy(&s, false);
            match result {
                Ok(new) => {
                    s.title.set_subtitle(&format!("{} × {} px", new.full.w, new.full.h));
                    s.star.set(new.star);
                    *s.view.borrow_mut() = None;
                    *s.doc.borrow_mut() = Some(Arc::new(new));
                    clear_masks(&s);
                    s.sent.set(None);
                    s.frame.set([0.0; 4]);
                    done(&s);
                    refresh(&s);
                }
                Err(e) => toast(&s, &e),
            }
        },
    );
}

/// The toolbar's auto-stretch written into the pixels: the same curve through the same
/// `develop` step the display uses, with no other adjustment.
fn bake_stretch(d: &Doc, linked: bool) -> Img {
    let scene = Scene { factor: 1, sample: &d.proxy, noise: None };
    develop(&d.full, d.stretch[linked as usize], &Dev::default(), &Views::default(), scene)
}

/// Step 4 "Auto Stretch": permanent. Levels, curves and sliders are left as they are.
fn apply_auto_stretch(s: &App) {
    let widgets = s.controls.borrow().as_ref().map(|c| (c.stretch.clone(), c.linked.is_active()));
    let Some((display, linked)) = widgets else { return };
    // The pixels now carry the stretch, so the display one goes off: never stretched twice.
    edit_then(s, move |d: &Doc| Ok(bake_stretch(d, linked)), move |_| display.set_active(false));
}

fn quick_save(s: &App) {
    if s.editing.get() {
        return;
    }
    let Some((key, st, d)) = current(s) else { return };
    let format = s.controls.borrow().as_ref().map_or(0, |c| c.format.selected());
    let ext = ["fits", "tif", "png", "jpg"][(format as usize).min(3)];
    let source = s.path.borrow().clone();
    let stem = source.file_stem().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    // Never overwrite: add a number if needed.
    let mut path = source.with_file_name(format!("{stem}_dsopus.{ext}"));
    for n in 2.. {
        if !path.exists() {
            break;
        }
        path = source.with_file_name(format!("{stem}_dsopus_{n}.{ext}"));
    }
    write_file(s, key, st, d, path);
}

fn write_file(s: &App, key: Key, st: Stretch, d: Arc<Doc>, path: PathBuf) {
    let version = OutputVersion::new(key, st, &d);
    file_busy(s, true);
    s.save_state.set(SaveState::Saving);
    s.failed_version.set(None);
    s.document_status.set(SaveState::Saving);
    toast(s, tr("Saving full resolution…"));
    let (bank, cache) = (s.bank.borrow().clone(), s.cache.clone());
    let wm = s.watermark.borrow().clone();
    let (s, save_path) = (s.clone(), path.clone());
    ui::background(
        move || io::save(export_image(&d, &key, st, &bank, &cache, &wm), &d.meta, &save_path),
        move |result| {
            file_busy(&s, false);
            match result {
                Ok(()) => {
                    s.saved_version.set(Some(version));
                    s.failed_version.set(None);
                    toast(&s, &tr("Saved {}").replace("{}", &path.display().to_string()));
                }
                Err(error) => {
                    s.failed_version.set(output_version(&s).or(Some(version)));
                    toast(&s, &tr("Save failed: {}").replace("{}", &error));
                }
            }
            update_document_status(&s);
        },
    );
}

struct Controls {
    // magenta, blue, red, threshold, halo, reduction, radius, saturation
    sliders: Vec<ui::Slider>,
    stars_only: adw::SwitchRow,
    original: gtk::ToggleButton,
    clip: gtk::ToggleButton,
    stretch: gtk::ToggleButton,
    linked: gtk::ToggleButton,
    zoom: gtk::Adjustment,
    star_zoom: gtk::Adjustment,
    dev: steps::DevControls,
    format: gtk::DropDown,
}

struct State {
    path: RefCell<PathBuf>,
    editing: Cell<bool>,
    doc: RefCell<Option<Arc<Doc>>>,
    view: RefCell<Option<cairo::ImageSurface>>,
    crop: RefCell<Option<(cairo::ImageSurface, cairo::ImageSurface, usize, usize)>>,
    hist: RefCell<Box<Hist>>,
    input_hist: RefCell<Box<Hist>>,
    levels: gtk::DrawingArea,
    curves: gtk::DrawingArea,
    /// Star inspector: latest request, the one on screen, and whether one is being rendered.
    crop_request: Cell<u64>,
    crop_shown: Cell<u64>,
    crop_busy: Cell<bool>,
    channel: Cell<Channel>,
    star: Cell<(f64, f64)>,
    pan: Cell<(f64, f64)>,
    split: Cell<f64>,
    sent: Cell<Option<Key>>,
    rendering: Cell<bool>,
    controls: RefCell<Option<Controls>>,
    window: adw::ApplicationWindow,
    toasts: adw::ToastOverlay,
    title: adw::WindowTitle,
    document_status: DocumentIndicator,
    save_state: Cell<SaveState>,
    saved_version: Cell<Option<OutputVersion>>,
    failed_version: Cell<Option<OutputVersion>>,
    spinner: gtk::Spinner,
    stack: gtk::Stack,
    main: gtk::DrawingArea,
    preview: gtk::DrawingArea,
    histogram: gtk::DrawingArea,
    /// Crop tool on: dragging edits `frame` instead of panning / selecting stars.
    crop_mode: Cell<bool>,
    /// Crop frame as the fraction removed from left, top, right, bottom.
    frame: Cell<[f32; 4]>,
    crop_toggle: gtk::ToggleButton,
    mask_busy: Cell<bool>,
    /// (bank revision, source tag) the full-resolution masks were last built for.
    mask_done: Cell<Option<(u64, u64)>>,
    /// Visible part of the histogram, 0..1.
    hist_range: Rc<Cell<(f64, f64)>>,
    /// Mask definitions, copy-on-write so background renders keep a snapshot.
    bank: RefCell<Arc<mask::Bank>>,
    cache: Arc<Mutex<mask::Cache>>,
    edit_mask: Cell<Option<mask::MaskId>>,
    sel_layer: Cell<Option<usize>>,
    /// Set while widgets are synced from the bank, so their signals are ignored.
    ui_busy: Cell<bool>,
    maskui: RefCell<Option<Rc<maskui::Editor>>>,
    slot_ui: RefCell<Vec<maskui::SlotUi>>,
    mask_tool: Cell<maskui::Tool>,
    overlay: Cell<mask::Overlay>,
    /// Brush radius (fraction of the long side) and hardness.
    brush: Cell<[f32; 2]>,
    /// A brush stroke or shape drag is in progress.
    painting: Cell<bool>,
    /// The right-hand widget panel.
    dock: RefCell<Option<Rc<panel::Dock>>>,
    watermark: RefCell<Watermark>,
    /// The Altair assistant card.
    altair: RefCell<Option<Rc<altair::Chat>>>,
    /// Hot pixel brush: its button, diameter (image pixels), median radius, the stroke being
    /// painted, strokes waiting to be applied and whether one is being applied.
    starnet: starnet::Panel,
    hot_toggle: gtk::ToggleButton,
    hot_size: Cell<f32>,
    hot_window: Cell<usize>,
    hot_path: RefCell<Vec<[f32; 2]>>,
    hot_queue: RefCell<Vec<hotpixel::Stroke>>,
    hot_busy: Cell<bool>,
    /// Pointer position over the main image.
    cursor: Cell<Option<(f64, f64)>>,
    scene_3d: RefCell<Option<scene3d::Scene3d>>,
    scene_3d_texture: RefCell<Option<(u32, u32, Vec<u8>, Vec<u8>)>>,
    scene_3d_busy: Cell<bool>,
}

type App = Rc<State>;

fn params(c: &Controls) -> Params {
    // A switched-off effect uses its neutral value; its slider keeps the setting.
    let v = |i: usize, off: f64| c.sliders[i].get(off) as f32;
    Params {
        magenta: v(0, 0.0) / 100.0,
        blue: v(1, 0.0) / 100.0,
        red: v(2, 0.0) / 100.0,
        stars_only: c.stars_only.is_active(),
        threshold: v(3, 0.0) / 100.0,
        grow: v(4, 0.0).round(),
        reduce: v(5, 0.0) / 100.0,
        erode: v(6, 0.0).round(),
        saturation: v(7, 100.0).round() / 100.0,
    }
}

fn current(s: &State) -> Option<(Key, Stretch, Arc<Doc>)> {
    let controls = s.controls.borrow();
    let c = controls.as_ref()?;
    let doc = s.doc.borrow().clone()?;
    let auto = c.stretch.is_active();
    let linked = c.linked.is_active();
    let st = if auto { doc.stretch[linked as usize] } else { Stretch::default() };
    let (rev, overlay) = (s.bank.borrow().rev, s.overlay.get());
    let wm = s.watermark.borrow().rev;
    Some(((params(c), s.channel.get(), c.original.is_active(), auto, linked, c.dev.get(), rev, overlay, c.clip.is_active(), wm), st, doc))
}

fn output_version(s: &State) -> Option<OutputVersion> {
    let (key, stretch, doc) = current(s)?;
    Some(OutputVersion::new(key, stretch, &doc))
}

fn document_save_state(
    current: Option<OutputVersion>,
    saved: Option<OutputVersion>,
    failed: Option<OutputVersion>,
    saving: bool,
) -> SaveState {
    let Some(current) = current else { return SaveState::Hidden };
    if saving { return SaveState::Saving; }
    if failed == Some(current) { return SaveState::Error; }
    if saved == Some(current) { SaveState::Saved } else { SaveState::Unsaved }
}

fn update_document_status(s: &State) {
    let state = document_save_state(
        output_version(s), s.saved_version.get(), s.failed_version.get(),
        s.save_state.get() == SaveState::Saving,
    );
    if state != SaveState::Error { s.failed_version.set(None); }
    s.save_state.set(state);
    s.document_status.set(state);
}

#[cfg(test)]
mod document_status_tests {
    use super::*;

    fn version(document: u64) -> OutputVersion {
        OutputVersion {
            document,
            params: Params::default(),
            stretch: Stretch::default(),
            develop: Dev::default(),
            masks: 0,
            watermark: 0,
        }
    }

    #[test]
    fn status_tracks_saved_dirty_saving_and_failed_versions() {
        let saved = version(1);
        let edited = version(2);
        assert_eq!(document_save_state(None, None, None, false), SaveState::Hidden);
        assert_eq!(document_save_state(Some(saved), Some(saved), None, false), SaveState::Saved);
        assert_eq!(document_save_state(Some(edited), Some(saved), None, false), SaveState::Unsaved);
        assert_eq!(document_save_state(Some(saved), Some(saved), None, true), SaveState::Saving);
        assert_eq!(document_save_state(Some(saved), Some(saved), Some(saved), false), SaveState::Error);
        assert_eq!(document_save_state(Some(edited), Some(saved), Some(saved), false), SaveState::Unsaved);
    }
}

fn refresh(s: &App) {
    if let Some(c) = s.controls.borrow().as_ref() {
        let p = params(c);
        let masked = p.stars_only || p.reduce > 0.0 || p.saturation != 1.0;
        c.sliders[3].row.set_sensitive(masked);
        c.sliders[4].row.set_sensitive(masked);
        c.sliders[6].row.set_sensitive(c.sliders[5].on.is_active());
    }
    update_crop(s);
    update_document_status(s);
    let Some((key, st, d)) = current(s) else { return };
    if s.rendering.get() {
        return;
    }
    if s.sent.get() == Some(key) {
        // End of a brush stroke: nothing to re-render, but the full masks were held back.
        refresh_masks(s);
        return;
    }
    s.sent.set(Some(key));
    s.rendering.set(true);
    s.spinner.start();
    let (bank, cache) = (s.bank.borrow().clone(), s.cache.clone());
    let wm = s.watermark.borrow().clone();
    let (s, doc) = (s.clone(), d.clone());
    ui::background(
        move || preview_frame(&d, &key, st, &bank, &cache, &wm),
        move |(w, h, data, (out, input))| {
            s.rendering.set(false);
            s.spinner.stop();
            if s.doc.borrow().as_ref().is_some_and(|x| Arc::ptr_eq(x, &doc)) {
                *s.view.borrow_mut() = ui::surface(w, h, data);
                s.main.queue_draw();
                *s.hist.borrow_mut() = Box::new(out);
                *s.input_hist.borrow_mut() = Box::new(input);
                s.histogram.queue_draw();
                s.levels.queue_draw();
                s.curves.queue_draw();
                panel::update_stats(&s);
            }
            refresh(&s); // pick up changes made while rendering
            if !s.rendering.get() {
                refresh_masks(&s);
            }
        },
    );
}

/// The star inspector needs full-resolution masks; build them off the UI thread.
fn refresh_masks(s: &App) {
    let Some((key, st, d)) = current(s) else { return };
    let want = (key.6, mask_source(&d, false, &key, st).tag);
    // One attempt per state, so an over-full cache cannot cause a loop.
    if s.mask_busy.get() || s.painting.get() || key.2 || s.mask_done.get() == Some(want) {
        return;
    }
    if mask::peek(&s.bank.borrow(), &mask_source(&d, false, &key, st), &s.cache).is_some() {
        return;
    }
    s.mask_busy.set(true);
    s.mask_done.set(Some(want));
    let (bank, cache, s) = (s.bank.borrow().clone(), s.cache.clone(), s.clone());
    ui::background(
        move || {
            mask::resolve(&bank, &mask_source(&d, false, &key, st), &cache);
        },
        move |()| {
            s.mask_busy.set(false);
            update_crop(&s);
            refresh_masks(&s);
        },
    );
}

/// Marks clipped pixels in the BGRX preview: red = white clipping, blue = black.
fn clip_warning(data: &mut [u8], img: &Img, ch: Channel) {
    data.par_chunks_mut(4).zip(&img.px).for_each(|(out, p)| {
        let v = match ch { Channel::Rgb => &p[..], Channel::R => &p[0..1], Channel::G => &p[1..2], Channel::B => &p[2..3] };
        if v.iter().any(|v| *v >= 255.0 / 256.0) {
            out.copy_from_slice(&[0, 0, 255, 255]);
        } else if v.iter().any(|v| *v < 1.0 / 256.0) {
            out.copy_from_slice(&[255, 110, 0, 255]);
        }
    });
}

/// Extra pixels around the star crop, so that masks, erosion and the local adjustments
/// come out the same as on the full image.
fn crop_margin(key: &Key) -> usize {
    28 + key.0.grow as usize + key.0.erode as usize + local::margin(key.5.texture, key.5.clarity)
        + key.5.local_contrast.map_or(0, |p| local_contrast::margin(&p, 1))
}

/// Full-resolution before/after crop around the selected star.
fn update_crop(s: &App) {
    let Some((key, st, d)) = current(s) else { return };
    let (sx, sy) = s.star.get();
    let x0 = (sx as usize).saturating_sub(CROP / 2).min(d.full.w.saturating_sub(CROP));
    let y0 = (sy as usize).saturating_sub(CROP / 2).min(d.full.h.saturating_sub(CROP));
    let m = crop_margin(&key);
    let (mx, my) = (x0.saturating_sub(m), y0.saturating_sub(m));
    // Never build masks on the UI thread; the histogram job does, then calls back here.
    let masks = if key.2 {
        None
    } else {
        let Some(m) = mask::peek(&s.bank.borrow(), &mask_source(&d, false, &key, st), &s.cache) else { return };
        Some(m)
    };
    let doc = d.clone();
    let job = move || {
        let views = masks.as_ref().map(|m| m.views(mx, my)).unwrap_or_default();
        let area = d.full.crop(mx, my, CROP + 2 * m, CROP + 2 * m);
        let after = render(&area, &key, st, 1, &views, &d).crop(x0 - mx, y0 - my, CROP, CROP);
        let scene = Scene { factor: 1, sample: &d.proxy, noise: None };
        let before = develop(&d.full.crop(x0, y0, CROP, CROP), st, &Dev::default(), &Views::default(), scene);
        let view = |i: &Img| (i.w, i.h, to_view(i, Stretch::default(), key.1));
        [view(&before), view(&after)]
    };
    let request = s.crop_request.get() + 1;
    s.crop_request.set(request);
    // Local Contrast needs a wide margin and takes too long for the UI thread.
    if key.2 || !key.5.local_contrast.is_some_and(|p| p.is_active()) {
        return show_crop(s, request, job(), x0, y0);
    }
    // One job at a time; requests made meanwhile are served by one more afterwards.
    if s.crop_busy.replace(true) {
        return;
    }
    let s = s.clone();
    ui::background(job, move |views| {
        s.crop_busy.set(false);
        // Not for a replaced image, nor over a picture of a later request.
        if s.doc.borrow().as_ref().is_some_and(|x| Arc::ptr_eq(x, &doc)) && request > s.crop_shown.get() {
            show_crop(&s, request, views, x0, y0);
        }
        if s.crop_request.get() != request {
            update_crop(&s);
        }
    });
}

/// Puts the before and after pictures of `request` into the star inspector.
fn show_crop(s: &State, request: u64, [before, after]: [(usize, usize, Vec<u8>); 2], x0: usize, y0: usize) {
    let surface = |(w, h, data): (usize, usize, Vec<u8>)| ui::surface(w, h, data);
    *s.crop.borrow_mut() = surface(before).zip(surface(after)).map(|(b, a)| (b, a, x0, y0));
    s.crop_shown.set(request);
    s.preview.queue_draw();
}

/// Drops rendered masks of a replaced image; the definitions stay.
fn clear_masks(s: &State) {
    if let Ok(mut c) = s.cache.lock() {
        c.clear();
    }
}

fn toast(s: &State, text: &str) {
    s.toasts.add_toast(adw::Toast::new(text));
}

/// Blocks opening, saving and other edits while the working image changes.
fn file_busy(s: &State, busy: bool) {
    s.editing.set(busy);
    for name in ["open", "save", "quick"] {
        if let Some(a) = s.window.lookup_action(name).and_downcast::<gio::SimpleAction>() {
            a.set_enabled(!busy);
        }
    }
    if busy { s.spinner.start() } else { s.spinner.stop() }
}

fn filters(list: &[(&str, &[&str])]) -> gio::ListStore {
    let store = gio::ListStore::new::<gtk::FileFilter>();
    for (name, suffixes) in list {
        let f = gtk::FileFilter::new();
        f.set_name(Some(tr(name)));
        suffixes.iter().for_each(|x| f.add_suffix(x));
        store.append(&f);
    }
    store
}

fn open(s: &App) {
    if s.editing.get() {
        return;
    }
    let dialog = gtk::FileDialog::builder().title(tr("Open image")).build();
    dialog.set_filters(Some(&filters(&[("Images", &["fit", "fits", "fts", "tif", "tiff", "png", "jpg", "jpeg"])])));
    let s = s.clone();
    dialog.open(Some(&s.window.clone()), gio::Cancellable::NONE, move |res| {
        if let Some(path) = res.ok().and_then(|f| f.path()) {
            open_path(&s, path);
        }
    });
}

/// Loads `path` as the working image: from the dialog, or from the file manager's "Open with".
fn open_path(s: &App, path: std::path::PathBuf) {
    open_path_then(s, path, |_, _| {});
}

/// `open_path`, reporting the outcome (`Err` = message already shown as a toast) to `done`.
fn open_path_then(s: &App, path: std::path::PathBuf, done: impl FnOnce(&App, Result<(), String>) + 'static) {
    if s.editing.get() {
        toast(s, tr("Wait until processing has finished"));
        return done(s, Err("the program is busy processing; try again in a moment".into()));
    }
    file_busy(s, true);
    let s = s.clone();
    let source = path.clone();
    let name = path.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    ui::background(move || load_doc(&path), move |result| {
        file_busy(&s, false);
        match result {
            Ok(d) => {
                *s.path.borrow_mut() = source;
                let format = if d.meta.fits { 0 } else { 1 };
                if let Some(c) = s.controls.borrow().as_ref() {
                    c.format.set_selected(format);
                }
                loaded(&s, d, &name);
                done(&s, Ok(()));
            }
            Err(e) => {
                toast(&s, &tr("Open failed: {}").replace("{}", &e));
                done(&s, Err(e));
            }
        }
    });
}

fn loaded(s: &App, d: Doc, name: &str) {
    s.scene_3d.borrow_mut().take();
    s.scene_3d_texture.borrow_mut().take();
    let (w, h, fits, star) = (d.full.w, d.full.h, d.meta.fits, d.star);
    s.title.set_title(name);
    s.title.set_subtitle(&format!("{w} × {h} px"));
    s.star.set(star);
    s.pan.set((0.0, 0.0));
    *s.view.borrow_mut() = None;
    *s.doc.borrow_mut() = Some(Arc::new(d));
    clear_masks(s);
    starnet::reset(s);
    s.stack.set_visible_child_name("image");
    // Clone the widgets so no borrow is held while their callbacks run.
    let widgets = s.controls.borrow().as_ref().map(|c| (c.stretch.clone(), c.zoom.clone()));
    if let Some((stretch, zoom)) = widgets {
        stretch.set_active(fits);
        let fit = (s.main.width().max(400) as f64 / w as f64).min(s.main.height().max(300) as f64 / h as f64);
        zoom.set_value(fit.min(1.0) * 100.0);
    }
    s.sent.set(None);
    s.frame.set([0.0; 4]);
    s.crop_toggle.set_active(false);
    maskui::set_tool(s, maskui::Tool::None);
    s.saved_version.set(output_version(s));
    s.failed_version.set(None);
    refresh(s);
}

fn save(s: &App) {
    if s.editing.get() {
        return;
    }
    let Some((key, st, d)) = current(s) else { return };
    let initial = if d.meta.fits { "corrected.fits" } else { "corrected.tif" };
    let dialog = gtk::FileDialog::builder().title(tr("Save as")).initial_name(initial).build();
    dialog.set_filters(Some(&filters(&[
        ("All supported", &["fits", "tif", "png", "jpg"]),
        ("FITS 32-bit", &["fits"]),
        ("TIFF 32-bit", &["tif"]),
        ("PNG 16-bit", &["png"]),
        ("JPEG", &["jpg"]),
    ])));
    let s = s.clone();
    dialog.save(Some(&s.window.clone()), gio::Cancellable::NONE, move |res| {
        let Some(mut path) = res.ok().and_then(|f| f.path()) else { return };
        if path.extension().is_none() {
            path.set_extension(if d.meta.fits { "fits" } else { "tif" });
        }
        write_file(&s, key, st, d, path);
    });
}

fn draw_setup(s: &App) {
    let weak = s.clone();
    s.main.set_draw_func(move |_, cr, w, h| {
        let (view, doc, controls) = (weak.view.borrow(), weak.doc.borrow(), weak.controls.borrow());
        let (Some(v), Some(d), Some(c)) = (view.as_ref(), doc.as_ref(), controls.as_ref()) else { return };
        let z = c.zoom.value() / 100.0;
        let (x, y) = origin(&weak, d, z, w, h);
        ui::blit(cr, v, x, y, z * d.factor as f64, cairo::Filter::Good);
        let (sx, sy) = weak.star.get();
        ui::marker(cr, x + sx * z, y + sy * z);
        hotpixel::draw(&weak, cr, x, y, z);
        if weak.crop_mode.get() {
            ui::crop_overlay(cr, (x, y, d.full.w as f64 * z, d.full.h as f64 * z), weak.frame.get());
        }
    });

    let st = s.clone();
    s.preview.set_draw_func(move |_, cr, w, h| {
        let (crop, controls) = (st.crop.borrow(), st.controls.borrow());
        let (Some((before, after, x0, y0)), Some(c)) = (crop.as_ref(), controls.as_ref()) else { return };
        let (z, (sx, sy)) = (c.star_zoom.value(), st.star.get());
        let x = w as f64 / 2.0 - (sx - *x0 as f64) * z;
        let y = h as f64 / 2.0 - (sy - *y0 as f64) * z;
        let split = st.split.get() * w as f64;
        for (img, left, width) in [(before, 0.0, split), (after, split, w as f64 - split)] {
            let _ = cr.save();
            cr.rectangle(left, 0.0, width, h as f64);
            cr.clip();
            ui::blit(cr, img, x, y, z, cairo::Filter::Nearest);
            let _ = cr.restore();
        }
        cr.set_source_rgb(0.92, 0.92, 0.92);
        cr.rectangle(split - 1.0, 0.0, 2.0, h as f64);
        let _ = cr.fill();
        cr.arc(split, h as f64 / 2.0, 7.0, 0.0, std::f64::consts::TAU);
        let _ = cr.fill();
    });

    // Same histogram as Levels and Curves (shared drawing code, same plot size).
    let st = s.clone();
    s.histogram.set_draw_func(move |_, cr, w, h| {
        ui::draw_hist(cr, &st.hist.borrow(), st.channel.get() as usize, ui::hist_x0(w), h as f64, st.hist_range.get());
    });
}

fn origin(s: &State, d: &Doc, z: f64, w: i32, h: i32) -> (f64, f64) {
    let (px, py) = s.pan.get();
    ((w as f64 - d.full.w as f64 * z) / 2.0 + px, (h as f64 - d.full.h as f64 * z) / 2.0 + py)
}

fn gestures(s: &App) {
    // Main view: drag pans, click selects a star, wheel zooms.
    let drag = gtk::GestureDrag::new();
    let start = Rc::new(Cell::new((0.0, 0.0)));
    let masking = Rc::new(Cell::new(false));
    let (st, p0, busy) = (s.clone(), start.clone(), masking.clone());
    drag.connect_drag_begin(move |_, _, _| {
        busy.set(st.mask_tool.get() != maskui::Tool::None);
        if !st.crop_mode.get() {
            p0.set(st.pan.get());
        }
    });
    let (st, busy) = (s.clone(), masking.clone());
    drag.connect_drag_update(move |_, dx, dy| {
        if st.crop_mode.get() || busy.get() {
            return;
        }
        let (x, y) = start.get();
        st.pan.set((x + dx, y + dy));
        st.main.queue_draw();
    });
    let st = s.clone();
    drag.connect_drag_end(move |g, dx, dy| {
        if st.crop_mode.get() || masking.get() {
            return;
        }
        let Some((bx, by)) = g.start_point() else { return };
        if dx.hypot(dy) > 4.0 {
            return;
        }
        let Some(d) = st.doc.borrow().clone() else { return };
        let Some(z) = st.controls.borrow().as_ref().map(|c| c.zoom.value() / 100.0) else { return };
        let (x, y) = origin(&st, &d, z, st.main.width(), st.main.height());
        let (ix, iy) = ((bx - x) / z, (by - y) / z);
        if ix >= 0.0 && iy >= 0.0 && ix < d.full.w as f64 && iy < d.full.h as f64 {
            st.star.set((ix, iy));
            st.main.queue_draw();
            update_crop(&st);
            panel::suggest(&st, panel::STAR);
        }
    });
    s.main.add_controller(drag);

    for (area, preview) in [(&s.main, false), (&s.preview, true)] {
        let wheel = gtk::EventControllerScroll::new(gtk::EventControllerScrollFlags::VERTICAL);
        let st = s.clone();
        wheel.connect_scroll(move |_, _, dy| {
            let adj = st.controls.borrow().as_ref().map(|c| if preview { c.star_zoom.clone() } else { c.zoom.clone() });
            if let Some(a) = adj {
                a.set_value(a.value() * (-dy * 0.12).exp());
            }
            glib::Propagation::Stop
        });
        area.add_controller(wheel);
    }

    let divider = gtk::GestureDrag::new();
    let st = s.clone();
    let set = Rc::new(move |x: f64| {
        st.split.set((x / st.preview.width().max(1) as f64).clamp(0.0, 1.0));
        st.preview.queue_draw();
    });
    let f = set.clone();
    divider.connect_drag_begin(move |_, x, _| f(x));
    divider.connect_drag_update(move |g, dx, _| {
        if let Some((x, _)) = g.start_point() {
            set(x + dx);
        }
    });
    s.preview.add_controller(divider);
}

/// Zoom (percent) about the centre of the view.
fn set_zoom(s: &App, value: f64) {
    let Some(zoom) = s.controls.borrow().as_ref().map(|c| c.zoom.clone()) else { return };
    let old = zoom.value();
    zoom.set_value(value);
    let k = zoom.value() / old;
    let (x, y) = s.pan.get();
    s.pan.set((x * k, y * k));
    s.main.queue_draw();
}

/// Fit the whole image into the view and centre it.
fn fit(s: &App) {
    let Some(d) = s.doc.borrow().clone() else { return };
    let Some(zoom) = s.controls.borrow().as_ref().map(|c| c.zoom.clone()) else { return };
    let z = (s.main.width().max(1) as f64 / d.full.w as f64).min(s.main.height().max(1) as f64 / d.full.h as f64);
    s.pan.set((0.0, 0.0));
    zoom.set_value(z * 100.0);
    s.main.queue_draw();
}

/// Compact bar above the image: stretch, original, clipping, zoom.
fn toolbar(
    s: &App,
    stretch: &gtk::ToggleButton,
    linked: &gtk::ToggleButton,
    original: &gtk::ToggleButton,
    clip: &gtk::ToggleButton,
    zoom: &gtk::Adjustment,
) -> gtk::ScrolledWindow {
    let bar = gtk::Box::builder().spacing(12).margin_top(6).margin_bottom(6).margin_start(8).margin_end(8)
        .build();
    let stretching = gtk::Box::builder().css_classes(["linked"]).build();
    stretching.append(stretch);
    stretching.append(linked);
    bar.append(&stretching);
    bar.append(original);
    bar.append(clip);
    bar.append(&gtk::Box::builder().hexpand(true).build());

    let out = gtk::Button::builder().icon_name("zoom-out-symbolic").tooltip_text(tr("Zoom out (−)")).build();
    let into = gtk::Button::builder().icon_name("zoom-in-symbolic").tooltip_text(tr("Zoom in (+)")).build();
    let spin = gtk::SpinButton::new(Some(zoom), 1.0, 0);
    spin.set_width_chars(4);
    spin.set_tooltip_text(Some(tr("Zoom (%)\n+ / − zoom · arrows pan (Shift: faster) · 0 fit · 1 actual size")));
    let (st, z) = (s.clone(), zoom.clone());
    out.connect_clicked(move |_| set_zoom(&st, z.value() / 1.25));
    let (st, z) = (s.clone(), zoom.clone());
    into.connect_clicked(move |_| set_zoom(&st, z.value() * 1.25));
    let zoomer = gtk::Box::builder().css_classes(["linked"]).build();
    zoomer.append(&out);
    zoomer.append(&spin);
    zoomer.append(&into);
    bar.append(&zoomer);
    bar.append(&gtk::Label::builder().label("%").css_classes(["dim-label"]).build());

    let fit_button = gtk::Button::builder().label(tr("Fit")).tooltip_text(tr("Fit to window (0)")).build();
    let st = s.clone();
    fit_button.connect_clicked(move |_| fit(&st));
    let actual = gtk::Button::builder().label(tr("100%")).tooltip_text(tr("Actual size (1)")).build();
    let st = s.clone();
    actual.connect_clicked(move |_| set_zoom(&st, 100.0));
    let sizes = gtk::Box::builder().css_classes(["linked"]).build();
    sizes.append(&fit_button);
    sizes.append(&actual);
    bar.append(&sizes);

    // Scrolls instead of forcing a minimum window width.
    gtk::ScrolledWindow::builder()
        .hscrollbar_policy(gtk::PolicyType::Automatic)
        .vscrollbar_policy(gtk::PolicyType::Never)
        .propagate_natural_height(true)
        .child(&bar)
        .build()
}

/// Crop tool: drag a handle to resize, drag inside the frame to move it. Only active in crop mode.
fn crop_gesture(s: &App) {
    const MIN: f32 = 0.02; // smallest frame side, as a fraction of the image
    const GRAB: f64 = 12.0; // handle reach in screen pixels
    // (left, top, right, bottom edges grabbed, whole frame grabbed, margins at drag start)
    let grab = Rc::new(Cell::new(None::<([bool; 4], bool, [f32; 4])>));
    let view = |st: &State| -> Option<(Arc<Doc>, f64)> {
        let d = st.doc.borrow().clone()?;
        let z = st.controls.borrow().as_ref().map(|c| c.zoom.value() / 100.0)?;
        Some((d, z))
    };
    let drag = gtk::GestureDrag::new();
    let (st, g0) = (s.clone(), grab.clone());
    drag.connect_drag_begin(move |_, px, py| {
        g0.set(None);
        if !st.crop_mode.get() {
            return;
        }
        let Some((d, z)) = view(&st) else { return };
        let (x, y) = origin(&st, &d, z, st.main.width(), st.main.height());
        let (iw, ih) = (d.full.w as f64 * z, d.full.h as f64 * z);
        let m = st.frame.get();
        let (x0, y0) = (x + m[0] as f64 * iw, y + m[1] as f64 * ih);
        let (x1, y1) = (x + (1.0 - m[2] as f64) * iw, y + (1.0 - m[3] as f64) * ih);
        let in_x = px >= x0 - GRAB && px <= x1 + GRAB;
        let in_y = py >= y0 - GRAB && py <= y1 + GRAB;
        // Near either of two opposite edges: the closer one wins.
        let pick = |a: f64, b: f64, v: f64, ok: bool| {
            let (na, nb) = (ok && (v - a).abs() <= GRAB, ok && (v - b).abs() <= GRAB);
            if na && nb { ((v - a).abs() <= (v - b).abs(), (v - a).abs() > (v - b).abs()) } else { (na, nb) }
        };
        let (l, r) = pick(x0, x1, px, in_y);
        let (t, b) = pick(y0, y1, py, in_x);
        if l || r || t || b {
            g0.set(Some(([l, t, r, b], false, m)));
        } else if px >= x0 && px <= x1 && py >= y0 && py <= y1 {
            g0.set(Some(([false; 4], true, m)));
        }
    });
    let (st, g1) = (s.clone(), grab);
    drag.connect_drag_update(move |_, dx, dy| {
        let Some(([l, t, r, b], moving, start)) = g1.get() else { return };
        let Some((d, z)) = view(&st) else { return };
        let (du, dv) = ((dx / (d.full.w as f64 * z)) as f32, (dy / (d.full.h as f64 * z)) as f32);
        let mut m = start;
        if moving {
            let (du, dv) = (du.clamp(-start[0], start[2]), dv.clamp(-start[1], start[3]));
            m = [start[0] + du, start[1] + dv, start[2] - du, start[3] - dv];
        } else {
            if l { m[0] = (start[0] + du).clamp(0.0, (1.0 - m[2] - MIN).max(0.0)); }
            if r { m[2] = (start[2] - du).clamp(0.0, (1.0 - m[0] - MIN).max(0.0)); }
            if t { m[1] = (start[1] + dv).clamp(0.0, (1.0 - m[3] - MIN).max(0.0)); }
            if b { m[3] = (start[3] - dv).clamp(0.0, (1.0 - m[1] - MIN).max(0.0)); }
        }
        st.frame.set(m);
        st.main.queue_draw();
    });
    s.main.add_controller(drag);
}

/// Keyboard zoom and pan for the main image.
fn keys(s: &App) {
    use gtk::gdk::Key as K;
    s.main.set_focusable(true);
    let click = gtk::GestureClick::new();
    let main = s.main.clone();
    click.connect_pressed(move |_, _, _, _| {
        main.grab_focus();
    });
    s.main.add_controller(click);

    let keys = gtk::EventControllerKey::new();
    keys.set_propagation_phase(gtk::PropagationPhase::Capture);
    let st = s.clone();
    keys.connect_key_pressed(move |_, key, _, mods| {
        use gtk::gdk::ModifierType as M;
        // Focused sliders keep their arrow keys; Ctrl / Alt shortcuts pass through.
        let on_slider = gtk::prelude::GtkWindowExt::focus(&st.window).is_some_and(|w| w.is::<gtk::Scale>() || w.is::<gtk::Text>() || w.is::<gtk::TextView>());
        if on_slider || mods.intersects(M::CONTROL_MASK | M::ALT_MASK) {
            return glib::Propagation::Proceed;
        }
        let Some(zoom) = st.controls.borrow().as_ref().map(|c| c.zoom.clone()) else { return glib::Propagation::Proceed };
        let step = if mods.contains(M::SHIFT_MASK) { 200.0 } else { 50.0 };
        let (x, y) = st.pan.get();
        let old = zoom.value();
        // Zoom about the centre of the view.
        let set_zoom = |value: f64| {
            zoom.set_value(value);
            let k = zoom.value() / old;
            st.pan.set((x * k, y * k));
        };
        match key {
            K::plus | K::equal | K::KP_Add => set_zoom(old * 1.25),
            K::minus | K::KP_Subtract => set_zoom(old / 1.25),
            K::_1 | K::KP_1 => set_zoom(100.0),
            K::_0 | K::KP_0 => fit(&st),
            K::Escape if st.crop_mode.get() => st.crop_toggle.set_active(false),
            K::Escape if st.mask_tool.get() != maskui::Tool::None => maskui::set_tool(&st, maskui::Tool::None),
            K::j | K::J => {
                let clip = st.controls.borrow().as_ref().map(|c| c.clip.clone());
                if let Some(b) = clip {
                    b.set_active(!b.is_active());
                }
            }
            K::Left => st.pan.set((x + step, y)),
            K::Right => st.pan.set((x - step, y)),
            K::Up => st.pan.set((x, y + step)),
            K::Down => st.pan.set((x, y - step)),
            _ => return glib::Propagation::Proceed,
        }
        st.main.queue_draw();
        glib::Propagation::Stop
    });
    s.window.add_controller(keys);
}

thread_local! {
    /// The window's state, for files handed over by the file manager.
    static CURRENT: std::cell::RefCell<Option<App>> = const { std::cell::RefCell::new(None) };
}

fn build(app: &adw::Application) {
    let window = adw::ApplicationWindow::builder()
        .application(app)
        .title("DSOpus")
        .default_width(1440)
        .default_height(880)
        .width_request(640)
        .height_request(480)
        .build();
    let main = gtk::DrawingArea::builder().hexpand(true).vexpand(true).width_request(320).build();
    let preview = gtk::DrawingArea::builder().content_height(320).build();
    let histogram = gtk::DrawingArea::builder().content_height(132).content_width(272).build();
    let stack = gtk::Stack::new();
    let empty = adw::StatusPage::builder()
        .icon_name("image-x-generic-symbolic")
        .title(tr("Open an Image"))
        .description(tr("FITS, TIFF, PNG or JPEG"))
        .build();
    let open_button = gtk::Button::builder()
        .label(tr("Open…"))
        .action_name("win.open")
        .halign(gtk::Align::Center)
        .css_classes(["pill", "suggested-action"])
        .build();
    empty.set_child(Some(&open_button));
    stack.add_named(&empty, Some("empty"));
    stack.add_named(&main, Some("image"));

    let s: App = Rc::new(State {
        path: Default::default(), editing: Default::default(),
        doc: Default::default(), view: Default::default(), crop: Default::default(),
        hist: RefCell::new(Box::new([[0; 256]; 3])), input_hist: RefCell::new(Box::new([[0; 256]; 3])),
        levels: gtk::DrawingArea::builder().content_height(150).content_width(272).build(),
        curves: gtk::DrawingArea::builder().content_height(260).content_width(272).build(),
        crop_request: Default::default(), crop_shown: Default::default(), crop_busy: Default::default(),
        channel: Cell::new(Channel::Rgb),
        star: Default::default(), pan: Default::default(), split: Cell::new(0.5),
        sent: Default::default(), rendering: Default::default(), controls: Default::default(),
        window: window.clone(), toasts: adw::ToastOverlay::new(),
        title: adw::WindowTitle::new("DSOpus", ""), document_status: DocumentIndicator::new(),
        save_state: Cell::new(SaveState::Hidden), saved_version: Cell::new(None), failed_version: Cell::new(None),
        spinner: gtk::Spinner::new(),
        stack, main, preview, histogram,
        crop_mode: Default::default(), frame: Default::default(),
        crop_toggle: gtk::ToggleButton::builder().label(tr("Crop Tool")).tooltip_text(tr("Show the crop frame")).build(),
        mask_busy: Default::default(), mask_done: Default::default(), hist_range: Rc::new(Cell::new((0.0, 1.0))),
        bank: Default::default(), cache: Default::default(), edit_mask: Default::default(),
        sel_layer: Default::default(), ui_busy: Default::default(), maskui: Default::default(),
        slot_ui: Default::default(), mask_tool: Default::default(), overlay: Default::default(),
        brush: Cell::new([0.03, 0.5]), painting: Default::default(), dock: Default::default(),
        watermark: Default::default(), altair: Default::default(), starnet: Default::default(),
        hot_toggle: gtk::ToggleButton::builder().label(tr("Paint hot pixels")).tooltip_text(tr("Turn the brush on or off")).build(),
        hot_size: Cell::new(12.0), hot_window: Cell::new(2), hot_path: Default::default(), hot_queue: Default::default(),
        hot_busy: Default::default(), cursor: Default::default(),
        scene_3d: Default::default(), scene_3d_texture: Default::default(), scene_3d_busy: Default::default(),
    });
    let changed = |s: &App| {
        let s = s.clone();
        move || refresh(&s)
    };

    // Left: tools.
    let (left, tools) = ui::panel(410);
    left.add_css_class("workflow-sidebar");
    let pages = steps::wizard(&tools);
    renderer3d::wizard_section(&pages[6], &s);
    let histogram_card = gtk::Box::new(gtk::Orientation::Vertical, 0);
    let g = histogram_card.clone();
    g.append(&ui::fixed_card(&s.histogram));
    let channels = gtk::Box::builder().css_classes(["linked"]).homogeneous(true).margin_top(8).build();
    let mut first: Option<gtk::ToggleButton> = None;
    for (ch, name) in [(Channel::Rgb, "RGB"), (Channel::R, "R"), (Channel::G, "G"), (Channel::B, "B")] {
        let b = gtk::ToggleButton::with_label(name);
        match &first {
            Some(f) => b.set_group(Some(f)),
            None => {
                b.set_active(true);
                first = Some(b.clone());
            }
        }
        let st = s.clone();
        b.connect_toggled(move |b| {
            if b.is_active() {
                st.channel.set(ch);
                st.histogram.queue_draw();
                refresh(&st);
            }
        });
        channels.append(&b);
    }
    g.append(&channels);
    let st = s.clone();
    g.append(&ui::range_bar(s.hist_range.clone(), move || st.histogram.queue_draw()));

    let mut sliders = Vec::new();
    let g = ui::group(&pages[5], "Fringe Removal");
    for (name, value) in [("Magenta", 0.0), ("Blue", 0.0), ("Red", 0.0)] {
        sliders.push(ui::slider_with(&g, name, (0.0, 100.0, value), 0, true, changed(&s)));
    }
    let switch = |g: &adw::PreferencesGroup, title: &str, on: bool| {
        let row = adw::SwitchRow::builder().title(tr(title)).active(on).build();
        let st = s.clone();
        row.connect_active_notify(move |_| refresh(&st));
        g.add(&row);
        row
    };
    let g = ui::group(&pages[5], "Star Mask");
    let stars_only = switch(&g, "Stars only", true);
    sliders.push(ui::slider_with(&g, "Threshold", (1.0, 50.0, 8.0), 0, false, changed(&s)));
    sliders.push(ui::slider_with(&g, "Halo radius", (1.0, 60.0, 8.0), 0, false, changed(&s)));
    let g = ui::group(&pages[5], "Stars");
    sliders.push(ui::slider_with(&g, "Reduction", (0.0, 100.0, 0.0), 0, true, changed(&s)));
    sliders.push(ui::slider_with(&g, "Erosion radius", (1.0, 6.0, 2.0), 0, false, changed(&s)));
    sliders.push(ui::slider_with(&g, "Saturation", (0.0, 200.0, 100.0), 0, true, changed(&s)));
    let zoom = gtk::Adjustment::new(100.0, 2.0, 400.0, 1.0, 10.0, 0.0);
    let st = s.clone();
    zoom.connect_value_changed(move |_| st.main.queue_draw());
    // View controls live in the toolbar above the image.
    let toggle_button = |label: &str, tip: &str, on: bool| {
        let b = gtk::ToggleButton::builder().label(tr(label)).tooltip_text(tr(tip)).active(on).build();
        let st = s.clone();
        b.connect_toggled(move |_| refresh(&st));
        b
    };
    let stretch = toggle_button("Auto-stretch", "Automatic midtones stretch", false);
    let linked = toggle_button("Link channels", "One stretch curve for all channels (auto-stretch display and step 4 button)", true);
    let original = toggle_button("Show original", "Preview without Develop and star processing", false);
    let clip = toggle_button("Clipping", "Clipping warning (J): red = white, blue = black", false);
    let (dev, format) = steps::build(&s, &pages);
    let mask_card = gtk::Box::new(gtk::Orientation::Vertical, 12);
    starnet::build(&s, &mask_card);
    maskui::build(&s, &mask_card);
    maskui::gesture(&s);
    hotpixel::gesture(&s);
    if let Some(steps) = pages[0].parent().and_downcast::<gtk::Stack>() {
        let st = s.clone();
        steps.connect_visible_child_name_notify(move |steps| match steps.visible_child_name().as_deref() {
            // The hot pixel brush belongs to step 3 (page "2"): leaving the step puts it away.
            name if name != Some("2") && st.mask_tool.get() == maskui::Tool::HotPixel => {
                maskui::set_tool(&st, maskui::Tool::None)
            }
            Some("3" | "4") => panel::suggest(&st, panel::HISTOGRAM),
            Some("5") => panel::suggest(&st, panel::STAR),
            _ => {}
        });
    }
    let st = s.clone();
    s.crop_toggle.connect_toggled(move |b| {
        if b.is_active() {
            maskui::set_tool(&st, maskui::Tool::None);
        }
    });
    let center = gtk::Box::new(gtk::Orientation::Vertical, 0);
    s.stack.set_vexpand(true);
    center.append(&s.stack);
    center.append(&toolbar(&s, &stretch, &linked, &original, &clip, &zoom));

    // Right: star inspector.
    let (right, inspector) = ui::panel(400);
    let star_card = gtk::Box::new(gtk::Orientation::Vertical, 8);
    star_card.append(&gtk::Label::builder().label(tr("Click a star. Drag the divider: before | after."))
        .wrap(true).xalign(0.0).css_classes(["dim-label"]).build());
    star_card.append(&ui::card(&s.preview));
    let g = adw::PreferencesGroup::new();
    star_card.append(&g);
    let st = s.clone();
    let (star_zoom, _) = ui::slider(&g, "Preview zoom", (2.0, 32.0, 8.0), 0, move || st.preview.queue_draw());
    *s.controls.borrow_mut() = Some(Controls { sliders, stars_only, original, clip, stretch, linked, zoom, star_zoom, dev, format });
    let altair_card = altair::build(&s);
    panel::build(&s, &right, &inspector, histogram_card, star_card, mask_card, altair_card);
    ui::cap_labels(&left);
    ui::cap_labels(&right);
    let st = s.clone();
    right.connect_visible_notify(move |p| {
        if !p.is_visible() && st.mask_tool.get() != maskui::Tool::HotPixel {
            maskui::set_tool(&st, maskui::Tool::None);
        }
    });

    let inner = gtk::Paned::builder()
        .start_child(&center).end_child(&right)
        .resize_end_child(false).shrink_start_child(false).shrink_end_child(false)
        .build();
    let outer = gtk::Paned::builder()
        .start_child(&left).end_child(&inner)
        .resize_start_child(false).shrink_start_child(false).shrink_end_child(false)
        .build();

    let title_area = gtk::Box::builder().orientation(gtk::Orientation::Horizontal).spacing(14)
        .halign(gtk::Align::Center).valign(gtk::Align::Center).build();
    title_area.append(&s.title);
    title_area.append(&s.document_status.root);
    let header = adw::HeaderBar::builder().title_widget(&title_area).build();
    let toggle = |icon: &str, tip: &str, panel: &gtk::ScrolledWindow| {
        let b = gtk::ToggleButton::builder().icon_name(icon).tooltip_text(tr(tip)).active(true).build();
        b.bind_property("active", panel, "visible").bidirectional().sync_create().build();
        b
    };
    header.pack_start(&toggle("sidebar-show-symbolic", "Tools", &left));
    header.pack_start(&gtk::Button::builder().label(tr("Open")).action_name("win.open").build());
    header.pack_start(&gtk::Button::builder().label(tr("Model Manager")).action_name("win.models").build());
    let menu = gio::Menu::new();
    menu.append(Some(tr("Analyze Image")), Some("win.analyze"));
    menu.append(Some(tr("Model Manager")), Some("win.models"));
    menu.append(Some(tr("Settings")), Some("win.settings"));
    menu.append(Some(tr("About")), Some("win.about"));
    header.pack_end(&gtk::MenuButton::builder().child(&gtk::Label::new(Some("•••"))).menu_model(&menu).primary(true).build());
    header.pack_end(&toggle("sidebar-show-right-symbolic", "Widget panel", &right));
    header.pack_end(&gtk::Button::builder().label(tr("Save As")).action_name("win.save").build());
    header.pack_end(&gtk::Button::builder().label(tr("Quick Save")).action_name("win.quick").css_classes(["suggested-action"]).build());
    header.pack_end(&s.spinner);

    // Narrow windows hide the inspector.
    let narrow = adw::Breakpoint::new(adw::BreakpointCondition::new_length(
        adw::BreakpointConditionLengthType::MaxWidth, 1100.0, adw::LengthUnit::Sp,
    ));
    let r = right.clone();
    narrow.connect_apply(move |_| r.set_visible(false));
    narrow.connect_unapply(move |_| right.set_visible(true));
    window.add_breakpoint(narrow);

    let view = adw::ToolbarView::new();
    view.add_top_bar(&header);
    view.set_content(Some(&outer));
    s.toasts.set_child(Some(&view));
    window.set_content(Some(&s.toasts));

    for name in ["open", "save", "quick", "analyze", "models", "settings", "about"] {
        let action = gio::SimpleAction::new(name, None);
        let st = s.clone();
        action.connect_activate(move |_, _| match name {
            "open" => open(&st),
            "save" => save(&st),
            "quick" => quick_save(&st),
            "analyze" => analysis_window::open(&st),
            "models" => models::show(&st),
            "settings" => settings::show(&st),
            _ => {
                let about = adw::AboutWindow::builder()
                    .application_name("DSOpus")
                    .application_icon(APP_ID)
                    .version(env!("CARGO_PKG_VERSION"))
                    .transient_for(&st.window)
                    .build();
                theme::style_window(about.upcast_ref());
                about.present();
            }
        });
        window.add_action(&action);
    }
    app.set_accels_for_action("win.settings", &["<Ctrl>comma"]);
    app.set_accels_for_action("win.open", &["<Ctrl>o"]);
    app.set_accels_for_action("win.save", &["<Ctrl><Shift>s"]);
    app.set_accels_for_action("win.quick", &["<Ctrl>s"]);

    draw_setup(&s);
    gestures(&s);
    crop_gesture(&s);
    keys(&s);
    theme::install();
    let appearance = settings::load();
    settings::apply_theme(appearance.theme, appearance.accent, &window);
    gtk::Window::set_default_icon_name(APP_ID);
    window.present();
    CURRENT.with(|c| *c.borrow_mut() = Some(s));
}

/// GNOME takes the dock icon from an installed desktop entry.
fn install_icon() -> std::io::Result<()> {
    let data = glib::user_data_dir();
    let icons = data.join("icons/hicolor/512x512/apps");
    std::fs::create_dir_all(&icons)?;
    std::fs::write(icons.join(format!("{APP_ID}.png")), include_bytes!("../data/icon.png"))?;
    let exe = std::env::current_exe()?;
    // `%F` passes the files chosen in "Open with"; MimeType lists DSOpus there for these formats.
    let entry = format!(
        "[Desktop Entry]\nType=Application\nName=DSOpus\nStartupWMClass={APP_ID}\nExec=\"{}\" %F\nIcon={APP_ID}\n\
         Terminal=false\nStartupNotify=true\nCategories=Graphics;\nMimeType={MIME_TYPES}\n",
        exe.display()
    );
    let (dir, file) = (data.join("applications"), data.join(format!("applications/{APP_ID}.desktop")));
    std::fs::create_dir_all(&dir)?;
    // The desktop reads the type list from a cache, so it is refreshed whenever the entry changes.
    if std::fs::read_to_string(&file).ok().as_deref() != Some(entry.as_str()) {
        std::fs::write(&file, entry)?;
        let _ = std::process::Command::new("update-desktop-database").arg(&dir).status();
    }
    pin_to_dock(&data.join("dsopus-pinned"));
    Ok(())
}

/// Adds DSOpus to the GNOME / Ubuntu dock once; unpinning it later is respected.
fn pin_to_dock(marker: &std::path::Path) {
    use std::process::Command;
    if marker.exists() {
        return;
    }
    let Ok(out) = Command::new("gsettings").args(["get", "org.gnome.shell", "favorite-apps"]).output() else { return };
    if !out.status.success() {
        return;
    }
    let list = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    let entry = format!("'{APP_ID}.desktop'");
    if !list.contains(&entry) {
        let new = match list.strip_suffix(']') {
            Some(head) if list.contains('\'') => format!("{head}, {entry}]"),
            _ => format!("[{entry}]"),
        };
        let set = Command::new("gsettings").args(["set", "org.gnome.shell", "favorite-apps", &new]).status();
        if !set.is_ok_and(|s| s.success()) {
            return;
        }
    }
    let _ = std::fs::write(marker, "");
}

fn main() -> glib::ExitCode {
    if let Err(e) = install_icon() {
        eprintln!("Icon not installed: {e}");
    }
    glib::set_application_name("DSOpus");
    let app = adw::Application::builder().application_id(APP_ID).flags(gio::ApplicationFlags::HANDLES_OPEN).build();
    app.connect_activate(build);
    // One image at a time: with several files the first is opened. Also reached when DSOpus
    // is already running and a file is opened with it again.
    app.connect_open(|app, files, _| {
        if CURRENT.with(|c| c.borrow().is_none()) {
            build(app);
        }
        let state = CURRENT.with(|c| c.borrow().clone());
        if let (Some(s), Some(path)) = (state, files.iter().find_map(|f| f.path())) {
            s.window.present();
            open_path(&s, path);
        }
    });
    app.run()
}
