//! Left panel: processing steps 1–5 and 7.
use crate::{apply_auto_stretch, background, debayer, denoise, hotpixel, local_contrast, optics, develop::{self, Curve, Dev, Tone, MAX_POINTS}, edit, io, mask, maskui, processing::Img, progress, refresh, save, quick_save, ui, watermark::Watermark, App, Doc};
use crate::i18n::tr;
use adw::prelude::*;
use gtk::{gio, glib};
use std::{cell::Cell, path::PathBuf, rc::Rc};

/// Wizard: numbered step buttons, Back / Next and one screen per step.
pub fn wizard(parent: &gtk::Box) -> Vec<gtk::Box> {
    const NAMES: [&str; 8] = ["Open & Crop", "Background Extraction", "Denoising", "Stretch", "Camera FITS", "Star Processing", "Tricks and Effects", "Save"];
    let stack = gtk::Stack::builder().hhomogeneous(false).vhomogeneous(false).transition_type(gtk::StackTransitionType::SlideLeftRight).build();
    let title = gtk::Label::builder().css_classes(["title-4"]).hexpand(true).wrap(true).label(tr(NAMES[0])).build();
    let back = gtk::Button::builder().icon_name("go-previous-symbolic").tooltip_text(tr("Back")).sensitive(false).build();
    let next = gtk::Button::builder().icon_name("go-next-symbolic").tooltip_text(tr("Next")).build();
    let dots = gtk::Box::builder().css_classes(["linked", "workflow-steps"]).homogeneous(true).build();
    let mut tabs: Vec<gtk::ToggleButton> = Vec::new();
    let mut pages = Vec::new();
    for (i, name) in NAMES.map(tr).into_iter().enumerate() {
        let page = gtk::Box::builder().orientation(gtk::Orientation::Vertical).spacing(12).build();
        stack.add_named(&page, Some(&i.to_string()));
        pages.push(page);
        let tab = gtk::ToggleButton::builder().label((i + 1).to_string()).tooltip_text(name).active(i == 0).build();
        tab.add_css_class("workflow-step");
        tab.set_group(tabs.first());
        let (stack, title, back, next) = (stack.clone(), title.clone(), back.clone(), next.clone());
        tab.connect_toggled(move |t| {
            if t.is_active() {
                stack.set_visible_child_name(&i.to_string());
                title.set_label(name);
                back.set_sensitive(i > 0);
                next.set_sensitive(i + 1 < NAMES.len());
            }
        });
        dots.append(&tab);
        tabs.push(tab);
    }
    for (button, delta) in [(&back, -1i32), (&next, 1)] {
        let (stack, tabs) = (stack.clone(), tabs.clone());
        button.connect_clicked(move |_| {
            let now: i32 = stack.visible_child_name().and_then(|n| n.parse().ok()).unwrap_or(0);
            tabs[(now + delta).clamp(0, (tabs.len() - 1) as i32) as usize].set_active(true);
        });
    }
    let nav = gtk::Box::builder().orientation(gtk::Orientation::Horizontal).spacing(8).css_classes(["workflow-nav"]).build();
    nav.append(&back);
    nav.append(&title);
    nav.append(&next);
    parent.append(&dots);
    parent.append(&nav);
    parent.append(&stack);
    pages
}

/// The circled "i" that marks everything using AI. Drawn here because icon themes differ
/// (Adwaita's "dialog-information" is a light bulb).
fn ai_icon() -> gtk::Label {
    gtk::Label::builder().label("i").css_classes(["ai-mark"]).halign(gtk::Align::Center).valign(gtk::Align::Center)
        .tooltip_text(tr("Uses AI")).build()
}

/// Says plainly that a tool uses AI.
pub(crate) fn ai_notice(g: &adw::PreferencesGroup, detail: &str) {
    let row = adw::ActionRow::builder().title(tr("This tool uses AI")).subtitle(tr(detail)).subtitle_lines(0).build();
    row.add_prefix(&ai_icon());
    g.add(&row);
}

fn button(parent: &gtk::Box, label: &str, s: &App, run: impl Fn(&App) + 'static) -> gtk::Button {
    let b = gtk::Button::with_label(tr(label));
    let s = s.clone();
    b.connect_clicked(move |_| run(&s));
    parent.append(&b);
    b
}

fn config() -> PathBuf {
    glib::user_config_dir().join("dsopus-graxpert")
}

fn graxpert_path() -> PathBuf {
    std::fs::read_to_string(config()).map(PathBuf::from)
        .or_else(|_| std::env::var("GRAXPERT").map(PathBuf::from))
        .ok()
        .or_else(|| ["GraXpert-linux", "graxpert", "GraXpert"].iter().find_map(|n| glib::find_program_in_path(n)))
        .unwrap_or_else(|| "graxpert".into())
}

fn locate(s: &App) {
    let dialog = gtk::FileDialog::builder().title(tr("Locate the GraXpert executable")).build();
    dialog.open(Some(&s.window), gio::Cancellable::NONE, |res| {
        if let Some(path) = res.ok().and_then(|f| f.path()) {
            let _ = std::fs::write(config(), path.to_string_lossy().as_bytes());
        }
    });
}

fn graxpert_step(page: &gtk::Box, s: &App, label: &'static str, cmd: &'static str, option: &'static str, title: &str) {
    let g = ui::group(page, "GraXpert AI (apply before stretching)");
    ai_notice(&g, "The AI runs locally on your computer. GraXpert may need internet once to download its model.");
    let (amount, _) = ui::slider(&g, title, (0.0, 100.0, 50.0), 0, || {});
    let run = button(page, label, s, move |s| {
        let (exe, value) = (graxpert_path(), amount.value() / 100.0);
        if s.editing.get() || s.doc.borrow().is_none() {
            return edit(s, |_: &Doc| Err::<Img, String>(String::new())); // reports why not
        }
        let monitor = progress::open(&s.window, &format!("GraXpert AI · {}", tr(label)));
        edit(s, move |d: &Doc| {
            let _close = monitor.finish_on_drop();
            develop::graxpert(&exe, &d.full, &d.meta, cmd, option, value, &monitor)
        });
    });
    run.set_label(&format!("{} (AI)", tr(label)));
    button(page, "Locate GraXpert…", s, locate);
}

const COLORS: [(f64, f64, f64); 4] = ui::HIST_COLORS;

fn channel_tabs(channel: Rc<Cell<usize>>, changed: impl Fn() + 'static) -> gtk::Box {
    let row = gtk::Box::builder().css_classes(["linked"]).homogeneous(true).build();
    let mut first: Option<gtk::ToggleButton> = None;
    let changed = Rc::new(changed);
    for (i, name) in ["RGB", "R", "G", "B"].into_iter().enumerate() {
        let b = gtk::ToggleButton::builder().label(name).active(i == 0).build();
        b.set_group(first.as_ref());
        first.get_or_insert_with(|| b.clone());
        let (channel, changed) = (channel.clone(), changed.clone());
        b.connect_toggled(move |b| {
            if b.is_active() {
                channel.set(i);
                changed();
            }
        });
        row.append(&b);
    }
    row
}

fn tabs_with_mask(tabs: gtk::Box, s: &App, slot: usize) -> gtk::Box {
    let row = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    tabs.set_hexpand(true);
    row.append(&tabs);
    row.append(&maskui::slot_button(s, slot));
    row
}

/// Develop sliders and their track colour. The order is the mask slot order and the order
/// `DevControls::get` reads them in.
pub(crate) const SLIDERS: [(&str, &str); 13] = [
    ("Exposure", "light"), ("Contrast", "light"), ("Highlights", "light"), ("Shadows", "light"),
    ("Whites", "light"), ("Blacks", "light"), ("Temperature", "temp"), ("Tint", "tint"),
    ("Vibrance", "vib"), ("Saturation", "sat"), ("Texture", "light"), ("Clarity", "light"), ("Dehaze", "light"),
];

/// Changes the watermark and re-renders.
fn mark(s: &App, f: impl FnOnce(&mut Watermark)) {
    {
        let mut wm = s.watermark.borrow_mut();
        f(&mut wm);
        wm.rev += 1;
    }
    refresh(s);
}

fn watermark_group(page: &gtk::Box, s: &App) {
    let wm = s.watermark.borrow().clone();
    let g = ui::group(page, "Watermark");
    g.set_description(Some(tr("Text drawn over the preview and every saved file.")));
    let on = adw::SwitchRow::builder().title(tr("Add watermark")).active(wm.on).build();
    let text = adw::EntryRow::builder().title(tr("Text")).text(wm.text.as_str()).build();
    let places = ["Top left", "Top", "Top right", "Left", "Centre", "Right", "Bottom left", "Bottom", "Bottom right"].map(tr);
    let pos = adw::ComboRow::builder().title(tr("Position")).model(&gtk::StringList::new(&places)).selected(wm.pos as u32).build();
    let colour = adw::ComboRow::builder().title(tr("Colour")).model(&gtk::StringList::new(&["White", "Black"].map(tr)))
        .selected(!wm.white as u32).build();
    g.add(&on);
    g.add(&text);
    g.add(&pos);
    g.add(&colour);
    let st = s.clone();
    on.connect_active_notify(move |r| mark(&st, |w| w.on = r.is_active()));
    let st = s.clone();
    text.connect_changed(move |e| mark(&st, |w| w.text = e.text().to_string()));
    let st = s.clone();
    pos.connect_selected_notify(move |r| mark(&st, |w| w.pos = (r.selected() as usize).min(8)));
    let st = s.clone();
    colour.connect_selected_notify(move |r| mark(&st, |w| w.white = r.selected() == 0));
    type Set = fn(&mut Watermark, f32);
    let rows: [(&str, (f64, f64, f64), Set); 3] = [
        ("Size (% of long side)", (0.5, 10.0, wm.size as f64), |w, v| w.size = v),
        ("Opacity (%)", (0.0, 100.0, wm.opacity as f64 * 100.0), |w, v| w.opacity = v / 100.0),
        ("Margin (% of long side)", (0.0, 10.0, wm.margin as f64), |w, v| w.margin = v),
    ];
    for (title, range, set) in rows {
        let (adj, _) = ui::slider(&g, title, range, 1, || {});
        let st = s.clone();
        adj.connect_value_changed(move |a| mark(&st, |w| set(w, a.value() as f32)));
    }
}

/// Photoshop-like levels: histogram with black, grey and white triangles below.
/// Returns the enable switch.
fn levels(page: &gtk::Box, s: &App, tone: Rc<Cell<Tone>>) -> gtk::Switch {
    let area = s.levels.clone();
    let channel = Rc::new(Cell::new(0));
    let readout = gtk::Label::builder().css_classes(["numeric", "dim-label"]).label("0    1.00    255").build();
    let positions = |[b, g, w]: [f32; 3]| [b, b + (w - b) * 0.5f32.powf(g), w].map(|v| v as f64);

    let (t, c, st) = (tone.clone(), channel.clone(), s.clone());
    area.set_draw_func(move |_, cr, w, h| {
        let (x0, base) = (ui::hist_x0(w), h as f64 - 18.0);
        ui::draw_hist(cr, &st.input_hist.borrow(), c.get(), x0, base, (0.0, 1.0));
        let i = c.get();
        for (x, shade) in positions(t.get().levels[i]).into_iter().zip([0.05, 0.5, 0.97]) {
            let x = x0 + x * ui::HIST_W;
            cr.move_to(x, base + 1.0);
            cr.line_to(x + 7.0, base + 15.0);
            cr.line_to(x - 7.0, base + 15.0);
            cr.close_path();
            cr.set_source_rgb(shade, shade, shade);
            let _ = cr.fill_preserve();
            cr.set_source_rgb(0.55, 0.55, 0.55);
            cr.set_line_width(1.0);
            let _ = cr.stroke();
        }
    });

    let show = {
        let (t, c, a, readout) = (tone.clone(), channel.clone(), area.clone(), readout.clone());
        Rc::new(move || {
            let [b, g, w] = t.get().levels[c.get()];
            readout.set_label(&format!("{:.0}    {g:.2}    {:.0}", b * 255.0, w * 255.0));
            a.queue_draw();
        })
    };
    let handle = Rc::new(Cell::new(0));
    let set = {
        let (t, c, a, s, h, show) = (tone.clone(), channel.clone(), area.clone(), s.clone(), handle.clone(), show.clone());
        Rc::new(move |x: f64| {
            let v = ((x - ui::hist_x0(a.width())) / ui::HIST_W).clamp(0.0, 1.0) as f32;
            let mut tone = t.get();
            let l = &mut tone.levels[c.get()];
            match h.get() {
                0 => l[0] = v.min(l[2] - 0.01),
                2 => l[2] = v.max(l[0] + 0.01),
                _ => l[1] = (((v - l[0]) / (l[2] - l[0])).clamp(0.02, 0.95).ln() / 0.5f32.ln()).clamp(0.1, 6.0),
            }
            t.set(tone);
            show();
            refresh(&s);
        })
    };
    let drag = gtk::GestureDrag::new();
    let (t, c, a, f) = (tone.clone(), channel.clone(), area.clone(), set.clone());
    drag.connect_drag_begin(move |_, x, _| {
        let v = (x - ui::hist_x0(a.width())) / ui::HIST_W;
        let p = positions(t.get().levels[c.get()]);
        let nearest = (0..3).min_by(|&i, &j| (p[i] - v).abs().total_cmp(&(p[j] - v).abs()));
        handle.set(nearest.unwrap_or(1));
        f(x);
    });
    drag.connect_drag_update(move |g, dx, _| {
        if let Some((x, _)) = g.start_point() {
            set(x + dx);
        }
    });
    area.add_controller(drag);

    let (_g, body, on) = ui::group_toggle(page, "Levels");
    let st = s.clone();
    on.connect_active_notify(move |_| refresh(&st));
    let refresh_view = show.clone();
    body.append(&tabs_with_mask(channel_tabs(channel.clone(), move || refresh_view()), s, mask::LEVELS));
    body.append(&ui::fixed_card(&area));
    body.append(&readout);
    let reset = gtk::Button::with_label(tr("Reset Channel"));
    let s = s.clone();
    reset.connect_clicked(move |_| {
        let mut t = tone.get();
        t.levels[channel.get()] = [0.0, 1.0, 1.0];
        tone.set(t);
        show();
        refresh(&s);
    });
    body.append(&reset);
    on
}

/// Curves: click adds a point, drag moves it, right-click removes it.
fn curves(page: &gtk::Box, s: &App, tone: Rc<Cell<Tone>>) -> gtk::Switch {
    let area = s.curves.clone();
    let channel = Rc::new(Cell::new(0));
    let (t, c, st) = (tone.clone(), channel.clone(), s.clone());
    area.set_draw_func(move |a, cr, w, h| {
        let x0 = ui::hist_x0(w);
        let (cw, h) = (ui::HIST_W, h as f64);
        ui::draw_hist(cr, &st.input_hist.borrow(), c.get(), x0, h, (0.0, 1.0));
        let fg = a.color();
        cr.set_source_rgba(fg.red().into(), fg.green().into(), fg.blue().into(), 0.15);
        cr.set_line_width(1.0);
        for i in 1..4 {
            let f = i as f64 / 4.0;
            cr.move_to(x0 + f * cw, 0.0);
            cr.line_to(x0 + f * cw, h);
            cr.move_to(x0, f * h);
            cr.line_to(x0 + cw, f * h);
        }
        let _ = cr.stroke();
        let curve = t.get().curves[c.get()];
        let (r, g, b) = COLORS[c.get()];
        // Dark halo so the curve stays visible on top of a histogram of its own colour.
        for (width, color) in [(4.0, (0.0, 0.0, 0.0, 0.55)), (2.0, (r, g, b, 1.0))] {
            for i in 0..=128 {
                let x = i as f32 / 128.0;
                cr.line_to(x0 + x as f64 * cw, (1.0 - curve.eval(x) as f64) * h);
            }
            cr.set_source_rgba(color.0, color.1, color.2, color.3);
            cr.set_line_width(width);
            let _ = cr.stroke();
        }
        for p in &curve.pts[..curve.n] {
            for (radius, color) in [(6.5, (0.0, 0.0, 0.0, 0.55)), (5.0, (r, g, b, 1.0))] {
                cr.arc(x0 + p[0] as f64 * cw, (1.0 - p[1] as f64) * h, radius, 0.0, std::f64::consts::TAU);
                cr.set_source_rgba(color.0, color.1, color.2, color.3);
                let _ = cr.fill();
            }
        }
    });

    // Applies a change to the current channel's curve and redraws.
    let modify = {
        let (t, c, a, s) = (tone.clone(), channel.clone(), area.clone(), s.clone());
        Rc::new(move |f: &dyn Fn(&mut Curve)| {
            let mut tone = t.get();
            f(&mut tone.curves[c.get()]);
            t.set(tone);
            a.queue_draw();
            refresh(&s);
        })
    };
    let to_curve = {
        let a = area.clone();
        move |x: f64, y: f64| {
            let x0 = ui::hist_x0(a.width());
            (((x - x0) / ui::HIST_W).clamp(0.0, 1.0) as f32, (1.0 - y / a.height().max(1) as f64).clamp(0.0, 1.0) as f32)
        }
    };
    let near = |c: &Curve, x: f32, y: f32| {
        (0..c.n).find(|&i| (c.pts[i][0] - x).hypot(c.pts[i][1] - y) < 0.06)
    };
    let selected = Rc::new(Cell::new(None::<usize>));

    let drag = gtk::GestureDrag::new();
    let (m, sel, map) = (modify.clone(), selected.clone(), to_curve.clone());
    drag.connect_drag_begin(move |_, x, y| {
        let (x, y) = map(x, y);
        let sel = sel.clone();
        m(&move |c| {
            let mut hit = near(c, x, y);
            if hit.is_none() && c.n < MAX_POINTS {
                let at = c.pts[..c.n].iter().position(|p| p[0] > x).unwrap_or(c.n);
                c.pts.copy_within(at..c.n, at + 1);
                c.pts[at] = [x, y];
                c.n += 1;
                hit = Some(at);
            }
            sel.set(hit);
        });
    });
    let (m, map) = (modify.clone(), to_curve.clone());
    drag.connect_drag_update(move |g, dx, dy| {
        let (Some((x0, y0)), Some(i)) = (g.start_point(), selected.get()) else { return };
        let (x, y) = map(x0 + dx, y0 + dy);
        m(&move |c| {
            let lo = if i > 0 { c.pts[i - 1][0] + 0.01 } else { 0.0 };
            let hi = if i + 1 < c.n { c.pts[i + 1][0] - 0.01 } else { 1.0 };
            c.pts[i] = [x.max(lo).min(hi), y];
        });
    });
    area.add_controller(drag);

    let remove = gtk::GestureClick::new();
    remove.set_button(3);
    let (m, map) = (modify.clone(), to_curve.clone());
    remove.connect_pressed(move |_, _, x, y| {
        let (x, y) = map(x, y);
        m(&move |c| {
            if let Some(i) = near(c, x, y).filter(|&i| i > 0 && i + 1 < c.n) {
                c.pts.copy_within(i + 1..c.n, i);
                c.n -= 1;
            }
        });
    });
    area.add_controller(remove);

    let (g, body, on) = ui::group_toggle(page, "Curves");
    g.set_description(Some(tr("Click to add, drag to move, right-click to remove.")));
    let st = s.clone();
    on.connect_active_notify(move |_| refresh(&st));
    let a = area.clone();
    body.append(&tabs_with_mask(channel_tabs(channel, move || a.queue_draw()), s, mask::CURVES));
    body.append(&ui::fixed_card(&area));
    let reset = gtk::Button::with_label(tr("Reset Channel"));
    reset.connect_clicked(move |_| modify(&|c| *c = Curve::default()));
    body.append(&reset);
    on
}

pub struct DevControls {
    sliders: Vec<ui::Slider>,
    tone: Rc<Cell<Tone>>,
    levels_on: gtk::Switch,
    curves_on: gtk::Switch,
    /// Hue, saturation, luminance sliders of the colour mixer, eight colours each, in this order.
    mixer: Vec<ui::Slider>,
    mixer_on: gtk::Switch,
    /// In the order of `LOCAL_SLIDERS`.
    local: Vec<ui::Slider>,
    local_on: gtk::Switch,
}

impl DevControls {
    pub fn get(&self) -> Dev {
        // A disabled adjustment contributes its neutral value; its settings stay stored.
        let v = |i: usize| self.sliders[i].get(0.0).round() as f32 / 100.0;
        let (mut tone, flat) = (self.tone.get(), Tone::default());
        if !self.levels_on.is_active() {
            tone.levels = flat.levels;
        }
        if !self.curves_on.is_active() {
            tone.curves = flat.curves;
        }
        // Mixer sliders are stored mode by mode; `Dev` wants them colour by colour.
        let mut mixer = [[0.0; 3]; 8];
        if self.mixer_on.is_active() {
            for (i, slider) in self.mixer.iter().enumerate() {
                mixer[i % 8][i / 8] = slider.get(0.0).round() as f32 / 100.0;
            }
        }
        let local_contrast = self.local_on.is_active().then(|| {
            let v = |i: usize| self.local[i].get(0.0).round() as f32 / 100.0;
            local_contrast::Params {
                amount: v(0), fine: v(1), medium: v(2), large: v(3),
                noise_protection: v(4), star_protection: v(5), detail_threshold: v(6),
            }
        });
        Dev {
            local_contrast, mixer, tone, exposure: v(0), contrast: v(1), highlights: v(2), shadows: v(3),
            whites: v(4), blacks: v(5), temp: v(6), tint: v(7), vibrance: v(8), saturation: v(9),
            texture: v(mask::TEXTURE), clarity: v(mask::CLARITY), dehaze: v(mask::DEHAZE),
        }
    }
}

/// Colour mixer: hue, saturation and luminance of eight colour ranges, one tab for each.
fn color_mixer(page: &gtk::Box, s: &App) -> (Vec<ui::Slider>, gtk::Switch) {
    let (g, body, on) = ui::group_toggle(page, "Color Mixer");
    g.set_description(Some(tr("Hue, saturation and luminance of eight colour ranges. Greys are left alone.")));
    let st = s.clone();
    on.connect_active_notify(move |_| refresh(&st));
    let stack = gtk::Stack::builder().hhomogeneous(false).vhomogeneous(false).build();
    let tabs = gtk::Box::builder().css_classes(["linked"]).homogeneous(true).build();
    let (mut first, mut sliders) = (None::<gtk::ToggleButton>, Vec::new());
    for (mode, name) in ["Hue", "Saturation", "Luminance"].into_iter().enumerate() {
        let group = adw::PreferencesGroup::new();
        stack.add_named(&group, Some(name));
        for (i, (color, _)) in ui::MIXER_COLORS.iter().enumerate() {
            let st = s.clone();
            let sl = ui::slider_with(&group, color, (-100.0, 100.0, 0.0), 0, false, move || refresh(&st));
            ui::gradient(&sl.row, &ui::mixer_class(mode, i));
            sliders.push(sl);
        }
        let b = gtk::ToggleButton::builder().label(tr(name)).active(mode == 0).build();
        b.set_group(first.as_ref());
        first.get_or_insert_with(|| b.clone());
        let stack = stack.clone();
        b.connect_toggled(move |b| {
            if b.is_active() {
                stack.set_visible_child_name(name);
            }
        });
        tabs.append(&b);
    }
    stack.set_visible_child_name("Hue");
    body.append(&tabs_with_mask(tabs, s, mask::MIXER));
    body.append(&stack);
    (sliders, on)
}

/// Title, maximum and default (percent), in the order `DevControls::get` reads them.
const LOCAL_SLIDERS: [(&str, f64, f64); 7] = [
    ("Amount", 200.0, 50.0), ("Fine", 200.0, 50.0), ("Medium", 200.0, 50.0), ("Large", 200.0, 0.0),
    ("Noise Protection", 100.0, 50.0), ("Star Protection", 100.0, 50.0), ("Detail Threshold", 100.0, 20.0),
];

/// Multiscale Local Contrast, switched off until asked for.
fn local_contrast_group(page: &gtk::Box, s: &App) -> (Vec<ui::Slider>, gtk::Switch) {
    let (g, body, on) = ui::group_toggle(page, "Local Contrast");
    g.set_description(Some(tr("Multiscale contrast that protects stars and noise.")));
    on.set_active(false);
    let st = s.clone();
    on.connect_active_notify(move |_| refresh(&st));
    let head = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    head.set_halign(gtk::Align::End);
    head.append(&maskui::slot_button(s, mask::LOCAL_CONTRAST));
    body.append(&head);
    let group = adw::PreferencesGroup::new();
    let sliders = LOCAL_SLIDERS
        .iter()
        .map(|&(name, max, default)| {
            let st = s.clone();
            ui::slider_with(&group, name, (0.0, max, default), 0, false, move || refresh(&st))
        })
        .collect();
    body.append(&group);
    (sliders, on)
}

/// Fills steps 1–5 and 7. Returns the live controls and the save format list.
pub fn build(s: &App, pages: &[gtk::Box]) -> (DevControls, gtk::DropDown) {
    // 1. Open, crop, rotate
    let page = &pages[0];
    button(page, "Open…", s, crate::open);
    let g = ui::group(page, "Debayer");
    g.set_description(Some(tr("For raw colour frames, before cropping. FITS files with BAYERPAT are debayered on opening.")));
    let pattern = adw::ComboRow::builder().title(tr("Bayer pattern")).model(&gtk::StringList::new(&debayer::PATTERNS)).build();
    g.add(&pattern);
    button(page, "Debayer image", s, move |s| {
        let p = debayer::PATTERNS[(pattern.selected() as usize).min(3)];
        edit(s, move |d: &Doc| debayer::image(&d.full, p, d.meta.bottom_up()));
    });
    button(page, "Auto Crop", s, |s| edit(s, |d: &Doc| Ok(develop::autocrop(&d.full))));
    // Crop mode is explicit: while it is on, dragging edits the frame; otherwise it pans / selects stars.
    let g = ui::group(page, "Crop");
    g.set_description(Some(tr("Turn the tool on, drag the handles or the frame. Esc leaves the tool.")));
    let st = s.clone();
    s.crop_toggle.connect_toggled(move |b| {
        st.crop_mode.set(b.is_active());
        st.main.queue_draw();
    });
    g.add(&s.crop_toggle);
    button(page, "Reset Frame", s, |s| {
        s.frame.set([0.0; 4]);
        s.main.queue_draw();
    });
    button(page, "Apply Crop", s, |s| {
        let m = s.frame.get();
        s.crop_toggle.set_active(false);
        edit(s, move |d: &Doc| Ok(develop::crop_margins(&d.full, m)));
    });
    let g = ui::group(page, "Rotation");
    let (angle, _) = ui::slider(&g, "Angle (°)", (-45.0, 45.0, 0.0), 1, || {});
    button(page, "Apply Angle", s, move |s| {
        let a = angle.value() as f32;
        edit(s, move |d: &Doc| Ok::<Img, String>(develop::rotate(&d.full, a)));
    });
    button(page, "Rotate 90° Left", s, |s| edit(s, |d: &Doc| Ok(develop::rotate90(&d.full, false))));
    button(page, "Rotate 90° Right", s, |s| edit(s, |d: &Doc| Ok(develop::rotate90(&d.full, true))));
    button(page, "Revert to Original", s, |s| {
        let path = s.path.borrow().clone();
        edit(s, move |_: &Doc| io::load(&path).map(|(img, _)| img));
    });

    // 2 and 3. GraXpert
    graxpert_step(&pages[1], s, "Extract Background", "background-extraction", "-smoothing", "Smoothing");
    let g = ui::group(&pages[1], "Built-in (no GraXpert needed)");
    g.set_description(Some(tr("Removes gradients; use on linear data, before stretching.")));
    let (degree, _) = ui::slider(&g, "Model degree", (1.0, 3.0, 2.0), 0, || {});
    let color = adw::SwitchRow::builder().title(tr("Calibrate colour")).subtitle(tr("Neutral background and average star")).active(true).build();
    g.add(&color);
    button(&pages[1], "Extract Background (built-in)", s, move |s| {
        let (n, c) = (degree.value().round() as usize, color.is_active());
        edit(s, move |d: &Doc| background::extract(&d.full, n, c));
    });
    graxpert_step(&pages[2], s, "Denoise", "denoising", "-strength", "Strength");

    let g = ui::group(&pages[2], "Built-in noise reduction");
    let (luma, _) = ui::slider(&g, "Luminance (%)", (0.0, 100.0, 50.0), 0, || {});
    let (chroma, _) = ui::slider(&g, "Colour (%)", (0.0, 100.0, 75.0), 0, || {});
    button(&pages[2], "Denoise (built-in)", s, move |s| {
        let (l, c) = (luma.value() as f32 / 100.0, chroma.value() as f32 / 100.0);
        edit(s, move |d: &Doc| Ok(denoise::denoise(&d.full, l, c)));
    });
    hotpixel::build(s, &pages[2]);

    let g = ui::group(&pages[5], "Optics");
    g.set_description(Some(tr("Lens distortion and elongated stars towards the corners.")));
    let (dist, _) = ui::slider(&g, "Distortion (− barrel, + pincushion)", (-10.0, 10.0, 0.0), 1, || {});
    let (corner, _) = ui::slider(&g, "Round corner stars (%)", (0.0, 100.0, 70.0), 0, || {});
    button(&pages[5], "Correct Optics", s, move |s| {
        let (k, c) = (dist.value() as f32 / 100.0, corner.value() as f32 / 100.0);
        edit(s, move |d: &Doc| Ok(optics::correct(&d.full, k, c)));
    });

    let g = ui::group(&pages[5], "Halo reduction");
    g.set_description(Some(tr("Removes the glow around bright stars. Changes the working image.")));
    let (strength, _) = ui::slider(&g, "Strength (%)", (0.0, 100.0, 70.0), 0, || {});
    let (size, _) = ui::slider(&g, "Halo size (× star radius)", (2.0, 8.0, 4.0), 1, || {});
    button(&pages[5], "Reduce Halos", s, move |s| {
        let (a, r) = (strength.value() as f32 / 100.0, size.value() as f32);
        edit(s, move |d: &Doc| Ok(optics::reduce_halos(&d.full, a, r)));
    });

    // 4. Levels and curves
    let tone = Rc::new(Cell::new(Tone::default()));
    let auto = button(&pages[3], "Auto Stretch", s, apply_auto_stretch);
    auto.set_tooltip_text(Some(tr("Permanently applies the toolbar auto-stretch to the image. Levels and curves are not changed.")));
    let levels_on = levels(&pages[3], s, tone.clone());
    let curves_on = curves(&pages[3], s, tone.clone());

    // 5. Camera FITS filter, gradient tracks like Camera Raw
    let g = ui::group(&pages[4], "Light and color");
    let mut sliders = Vec::new();
    for (name, class) in SLIDERS {
        let limit = if name == "Exposure" { 300.0 } else { 100.0 };
        let (s0, s) = (s.clone(), s.clone());
        let sl = ui::slider_with(&g, name, (-limit, limit, 0.0), 0, true, move || refresh(&s));
        ui::gradient(&sl.row, class);
        sl.add_suffix(&maskui::slot_button(&s0, sliders.len()));
        sliders.push(sl);
    }

    let (mixer, mixer_on) = color_mixer(&pages[4], s);
    let (local, local_on) = local_contrast_group(&pages[4], s);

    // 7. Save
    watermark_group(&pages[7], s);
    let format = gtk::DropDown::from_strings(&[("FITS 32-bit", "fits"), ("TIFF 32-bit", "tif"), ("PNG 16-bit", "png"), ("JPEG", "jpg")]
        .map(|(name, ext)| format!("{} (.{ext})", tr(name))).each_ref().map(String::as_str));
    pages[7].append(&format);
    button(&pages[7], "Quick Save", s, quick_save);
    button(&pages[7], "Save As…", s, save);
    (DevControls { sliders, tone, levels_on, curves_on, mixer, mixer_on, local, local_on }, format)
}
