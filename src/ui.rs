//! Small helpers composing native GTK4 / libadwaita widgets.
use crate::i18n::tr;
use adw::prelude::*;
use gtk::{cairo, gdk, glib};
use std::rc::Rc;

/// Slider row with an optional enable checkbox. Switching it off greys the slider out
/// and `get` returns the neutral value instead; the slider itself keeps its setting.
pub struct Slider {
    pub adj: gtk::Adjustment,
    pub row: adw::PreferencesRow,
    pub on: gtk::CheckButton,
}

impl Slider {
    /// Current value, or `neutral` while the effect is switched off.
    pub fn get(&self, neutral: f64) -> f64 {
        if self.on.is_active() { self.adj.value() } else { neutral }
    }

    /// Puts an extra widget after the number field.
    pub fn add_suffix(&self, widget: &impl IsA<gtk::Widget>) {
        if let Some(head) = self.row.child().and_then(|body| body.first_child()).and_downcast::<gtk::Box>() {
            head.append(widget);
        }
    }
}

/// Titled slider row; double-click resets it.
pub fn slider(
    group: &adw::PreferencesGroup,
    title: &str,
    range: (f64, f64, f64),
    digits: usize,
    changed: impl Fn() + 'static,
) -> (gtk::Adjustment, adw::PreferencesRow) {
    let s = slider_with(group, title, range, digits, false, changed);
    (s.adj, s.row)
}

/// Slider row with a number field for typing a value and, if `toggle`, an enable checkbox.
pub fn slider_with(
    group: &adw::PreferencesGroup,
    title: &str,
    (min, max, default): (f64, f64, f64),
    digits: usize,
    toggle: bool,
    changed: impl Fn() + 'static,
) -> Slider {
    let title = tr(title);
    let changed = Rc::new(changed);
    let adj = gtk::Adjustment::new(default, min, max, (max - min) / 100.0, (max - min) / 10.0, 0.0);
    // The spin button shares the adjustment, so typing and dragging stay in sync.
    let spin = gtk::SpinButton::new(Some(&adj), 0.0, digits as u32);
    spin.set_numeric(true);
    spin.set_width_chars(5);
    spin.set_valign(gtk::Align::Center);
    let on = gtk::CheckButton::builder().active(true).valign(gtk::Align::Center)
        .tooltip_text(tr("Enable / disable this adjustment")).build();
    let head = gtk::Box::new(gtk::Orientation::Horizontal, 12);
    if toggle {
        head.append(&on);
    }
    head.append(&gtk::Label::builder().label(title).hexpand(true).xalign(0.0).build());
    head.append(&spin);
    let scale = gtk::Scale::new(gtk::Orientation::Horizontal, Some(&adj));
    scale.set_draw_value(false);

    let reset = gtk::GestureClick::new();
    reset.set_propagation_phase(gtk::PropagationPhase::Capture);
    let a = adj.clone();
    reset.connect_pressed(move |g, n, _, _| {
        if n == 2 {
            g.set_state(gtk::EventSequenceState::Claimed);
            a.set_value(default);
        }
    });
    scale.add_controller(reset);

    let body = gtk::Box::builder()
        .orientation(gtk::Orientation::Vertical)
        .margin_top(10).margin_bottom(4).margin_start(12).margin_end(12)
        .build();
    body.append(&head);
    body.append(&scale);
    let row = adw::PreferencesRow::builder().title(title).activatable(false).child(&body).build();
    group.add(&row);
    let c = changed.clone();
    adj.connect_value_changed(move |_| c());
    if toggle {
        let (scale, spin) = (scale.clone(), spin.clone());
        on.connect_toggled(move |b| {
            scale.set_sensitive(b.is_active());
            spin.set_sensitive(b.is_active());
            changed();
        });
    }
    Slider { adj, row, on }
}

pub fn group(parent: &gtk::Box, title: &str) -> adw::PreferencesGroup {
    let g = adw::PreferencesGroup::builder().title(tr(title)).build();
    parent.append(&g);
    g
}

/// Group with an enable switch in its header; put the controls in the returned box.
/// Switching it off greys the controls out and leaves their settings untouched.
pub fn group_toggle(parent: &gtk::Box, title: &str) -> (adw::PreferencesGroup, gtk::Box, gtk::Switch) {
    let g = group(parent, title);
    let sw = gtk::Switch::builder().active(true).valign(gtk::Align::Center)
        .tooltip_text(tr("Enable / disable")).build();
    g.set_header_suffix(Some(&sw));
    let body = gtk::Box::builder().orientation(gtk::Orientation::Vertical).spacing(12).build();
    g.add(&body);
    let b = body.clone();
    sw.connect_active_notify(move |s| b.set_sensitive(s.is_active()));
    (g, body, sw)
}

/// Scrollable side panel.
pub fn panel(width: i32) -> (gtk::ScrolledWindow, gtk::Box) {
    let content = gtk::Box::builder()
        .orientation(gtk::Orientation::Vertical)
        .spacing(18)
        .margin_top(12).margin_bottom(18).margin_start(12).margin_end(12)
        .build();
    let scroll = gtk::ScrolledWindow::builder()
        .hscrollbar_policy(gtk::PolicyType::Never)
        .width_request(width)
        .child(&content)
        .build();
    (scroll, content)
}

/// Wrapping labels (group descriptions, hints) otherwise ask for their whole text on one line,
/// which sets the width of a side panel; this caps what they ask for.
pub fn cap_labels(widget: &impl IsA<gtk::Widget>) {
    let mut child = widget.first_child();
    while let Some(w) = child {
        if let Some(label) = w.downcast_ref::<gtk::Label>().filter(|l| l.wraps() && l.max_width_chars() < 0) {
            label.set_max_width_chars(44);
        }
        cap_labels(&w);
        child = w.next_sibling();
    }
}

/// Rounded card around a drawing area.
pub fn card(area: &gtk::DrawingArea) -> gtk::Frame {
    let f = gtk::Frame::builder().child(area).css_classes(["card"]).build();
    f.set_overflow(gtk::Overflow::Hidden);
    f
}

/// Histograms are drawn 1 px per bin: never stretched with the widget.
pub const HIST_W: f64 = 256.0;

/// Left edge of the 256 px histogram when the area is `width` wide (centred).
pub fn hist_x0(width: i32) -> f64 {
    ((width as f64 - HIST_W) / 2.0).floor().max(0.0)
}

/// Colours of the histogram channels: 0 = all channels summed, then R, G, B.
pub const HIST_COLORS: [(f64, f64, f64); 4] = [(0.6, 0.6, 0.6), (0.88, 0.2, 0.2), (0.18, 0.7, 0.4), (0.21, 0.52, 0.89)];

/// The one histogram look used by Levels, Curves and the side panel: 1 px per bin
/// (never stretched unless `range` zooms in), square-root scale, filled in the channel
/// colour, and clipping triangles in the top corners.
/// `ch`: 0 = all channels summed, 1..=3 = R, G, B. `range` = visible part, 0..1.
pub fn draw_hist(cr: &cairo::Context, hist: &[[u32; 256]; 3], ch: usize, x0: f64, base: f64, (lo, hi): (f64, f64)) {
    let ch = ch.min(3);
    let bins: Vec<u32> = (0..256).map(|x| if ch == 0 { hist[0][x] + hist[1][x] + hist[2][x] } else { hist[ch - 1][x] }).collect();
    let (first, last) = (((lo * 256.0).floor() as usize).min(255), ((hi * 256.0).ceil() as usize).clamp(1, 256));
    let (a, b) = (first.max(1), last.min(255));
    let max = bins[a..b.max(a)].iter().copied().max().unwrap_or(0).max(1) as f64;
    let k = HIST_W / ((hi - lo) * 256.0).max(1.0);
    let x = |bin: usize| (x0 + (bin as f64 - lo * 256.0) * k).clamp(x0, x0 + HIST_W);
    let (r, g, bl) = HIST_COLORS[ch];
    cr.move_to(x0, base);
    for bin in first..last.max(first) {
        let y = base - (bins[bin] as f64 / max).min(1.0).sqrt() * (base - 4.0);
        cr.line_to(x(bin), y);
        cr.line_to(x(bin + 1), y);
    }
    cr.line_to(x0 + HIST_W, base);
    cr.set_source_rgb(r, g, bl);
    let _ = cr.fill();
    // Corner triangles light up when more than 0.01 % of a channel is clipped.
    let total = hist[0].iter().map(|&v| v as u64).sum::<u64>().max(1);
    for (bin, edge, dir, rgb) in [(0, x0 + 3.0, 1.0, (0.0, 0.43, 1.0)), (255, x0 + HIST_W - 3.0, -1.0, (1.0, 0.0, 0.0))] {
        let on = (0..3).filter(|c| ch == 0 || *c == ch - 1).any(|c| hist[c][bin] as u64 * 10_000 > total);
        cr.move_to(edge, 3.0);
        cr.line_to(edge + dir * 12.0, 3.0);
        cr.line_to(edge, 15.0);
        cr.close_path();
        if on { cr.set_source_rgb(rgb.0, rgb.1, rgb.2) } else { cr.set_source_rgba(0.5, 0.5, 0.5, 0.3) }
        let _ = cr.fill();
    }
}

/// Card that keeps the natural width of its child, centred.
pub fn fixed_card(area: &gtk::DrawingArea) -> gtk::Frame {
    let f = card(area);
    f.set_halign(gtk::Align::Center);
    f
}

/// Zoom bar with two handles (like a video timeline): drag a handle to zoom, the middle
/// to pan, double-click to reset. `range` is the visible part, 0..1.
pub fn range_bar(range: Rc<std::cell::Cell<(f64, f64)>>, changed: impl Fn() + 'static) -> gtk::DrawingArea {
    const MIN: f64 = 1.0 / 16.0;
    let area = gtk::DrawingArea::builder().content_width(HIST_W as i32 + 16).content_height(18)
        .halign(gtk::Align::Center).margin_top(6).tooltip_text(tr("Histogram zoom; double-click resets")).build();
    let r = range.clone();
    area.set_draw_func(move |_, cr, w, h| {
        let (x0, mid) = (hist_x0(w), h as f64 / 2.0);
        let (a, b) = r.get();
        let (xa, xb) = (x0 + a * HIST_W, x0 + b * HIST_W);
        cr.set_source_rgba(0.5, 0.5, 0.5, 0.25);
        cr.rectangle(x0, mid - 3.0, HIST_W, 6.0);
        let _ = cr.fill();
        cr.set_source_rgba(0.5, 0.5, 0.5, 0.8);
        cr.rectangle(xa, mid - 4.0, xb - xa, 8.0);
        let _ = cr.fill();
        for x in [xa, xb] {
            cr.arc(x, mid, 7.0, 0.0, std::f64::consts::TAU);
            cr.set_source_rgb(0.92, 0.92, 0.92);
            let _ = cr.fill_preserve();
            cr.set_source_rgb(0.4, 0.4, 0.4);
            cr.set_line_width(1.0);
            let _ = cr.stroke();
        }
    });
    let changed = Rc::new(changed);
    // (moves left edge, moves right edge, range at drag start)
    let grab = Rc::new(std::cell::Cell::new((false, false, (0.0, 1.0))));
    let drag = gtk::GestureDrag::new();
    let (r, g, a, c) = (range.clone(), grab.clone(), area.clone(), changed.clone());
    drag.connect_drag_begin(move |gesture, x, _| {
        gesture.set_state(gtk::EventSequenceState::Claimed);
        let v = (x - hist_x0(a.width())) / HIST_W;
        let (lo, hi) = r.get();
        let near = |e: f64| (v - e).abs() * HIST_W <= 9.0;
        let (left, right) = if near(lo) && (!near(hi) || v < (lo + hi) / 2.0) {
            (true, false)
        } else if near(hi) {
            (false, true)
        } else {
            (true, true)
        };
        // A click beside the bar jumps there first.
        if left && right && (v < lo || v > hi) {
            let start = (v - (hi - lo) / 2.0).clamp(0.0, 1.0 - (hi - lo));
            r.set((start, start + (hi - lo)));
            a.queue_draw();
            c();
        }
        g.set((left, right, r.get()));
    });
    let (r, a, c) = (range.clone(), area.clone(), changed.clone());
    drag.connect_drag_update(move |_, dx, _| {
        let (left, right, (lo, hi)) = grab.get();
        let d = dx / HIST_W;
        r.set(match (left, right) {
            (true, true) => {
                let d = d.clamp(-lo, 1.0 - hi);
                (lo + d, hi + d)
            }
            (true, false) => ((lo + d).clamp(0.0, hi - MIN), hi),
            _ => (lo, (hi + d).clamp(lo + MIN, 1.0)),
        });
        a.queue_draw();
        c();
    });
    area.add_controller(drag);
    let click = gtk::GestureClick::new();
    let a = area.clone();
    click.connect_pressed(move |_, n, _, _| {
        if n == 2 {
            range.set((0.0, 1.0));
            a.queue_draw();
            changed();
        }
    });
    area.add_controller(click);
    area
}

/// Pixels are BGRX, as cairo's RGB24 expects on little-endian machines.
pub fn surface(w: usize, h: usize, data: Vec<u8>) -> Option<cairo::ImageSurface> {
    cairo::ImageSurface::create_for_data(data, cairo::Format::Rgb24, w as i32, h as i32, w as i32 * 4).ok()
}

pub fn blit(cr: &cairo::Context, s: &cairo::ImageSurface, x: f64, y: f64, scale: f64, filter: cairo::Filter) {
    let _ = cr.save();
    cr.translate(x, y);
    cr.scale(scale, scale);
    if cr.set_source_surface(s, 0.0, 0.0).is_ok() {
        cr.source().set_filter(filter);
        let _ = cr.paint();
    }
    let _ = cr.restore();
}

/// Crop frame over the image: dimmed outside, thirds grid, 8 handles.
/// `m` = fraction removed from left, top, right, bottom; `(x, y, w, h)` is the image on screen.
pub fn crop_overlay(cr: &cairo::Context, (x, y, w, h): (f64, f64, f64, f64), m: [f32; 4]) {
    let (x0, y0) = (x + m[0] as f64 * w, y + m[1] as f64 * h);
    let (x1, y1) = (x + (1.0 - m[2] as f64) * w, y + (1.0 - m[3] as f64) * h);
    let _ = cr.save();
    cr.set_fill_rule(cairo::FillRule::EvenOdd);
    cr.rectangle(x, y, w, h);
    cr.rectangle(x0, y0, x1 - x0, y1 - y0);
    cr.set_source_rgba(0.0, 0.0, 0.0, 0.55);
    let _ = cr.fill();
    cr.set_source_rgba(1.0, 1.0, 1.0, 0.35);
    cr.set_line_width(1.0);
    for i in 1..3 {
        let f = i as f64 / 3.0;
        cr.move_to(x0 + f * (x1 - x0), y0);
        cr.line_to(x0 + f * (x1 - x0), y1);
        cr.move_to(x0, y0 + f * (y1 - y0));
        cr.line_to(x1, y0 + f * (y1 - y0));
    }
    let _ = cr.stroke();
    cr.set_source_rgb(0.95, 0.95, 0.95);
    cr.set_line_width(1.5);
    cr.rectangle(x0, y0, x1 - x0, y1 - y0);
    let _ = cr.stroke();
    let (mx, my) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0);
    for (hx, hy) in [(x0, y0), (mx, y0), (x1, y0), (x0, my), (x1, my), (x0, y1), (mx, y1), (x1, y1)] {
        cr.rectangle(hx - 5.0, hy - 5.0, 10.0, 10.0);
        cr.set_source_rgb(0.95, 0.95, 0.95);
        let _ = cr.fill_preserve();
        cr.set_source_rgb(0.15, 0.15, 0.15);
        cr.set_line_width(1.0);
        let _ = cr.stroke();
    }
    let _ = cr.restore();
}

pub fn marker(cr: &cairo::Context, x: f64, y: f64) {
    let c = gdk::RGBA::WHITE;
    cr.set_source_rgba(c.red().into(), c.green().into(), c.blue().into(), 0.9);
    cr.set_line_width(1.5);
    cr.arc(x, y, 11.0, 0.0, std::f64::consts::TAU);
    let _ = cr.stroke();
}

/// Run `job` off the UI thread, then `done` back on it.
pub fn background<T: Send + 'static>(job: impl FnOnce() -> T + Send + 'static, done: impl FnOnce(T) + 'static) {
    glib::spawn_future_local(async move {
        if let Ok(result) = gtk::gio::spawn_blocking(job).await {
            done(result);
        }
    });
}

/// Colours the track of a slider row.
pub fn gradient(row: &adw::PreferencesRow, class: &str) {
    if let Some(scale) = row.child().and_then(|body| body.last_child()) {
        // No origin = no filled "highlight" part left of the knob, so the whole track shows the gradient.
        if let Ok(s) = scale.clone().downcast::<gtk::Scale>() {
            s.set_has_origin(false);
        }
        scale.add_css_class("gradient");
        scale.add_css_class(class);
    }
}

/// Colour ranges of the colour mixer, in the order of `develop::CENTRES`.
pub const MIXER_COLORS: [(&str, &str); 8] = [
    ("Red", "#e03c3c"), ("Orange", "#f08c32"), ("Yellow", "#e8c92f"), ("Green", "#3fb950"),
    ("Aqua", "#2fc4c4"), ("Blue", "#3b7ddd"), ("Purple", "#8a52d8"), ("Magenta", "#d23fb8"),
];

/// Style class of a mixer slider track: `mode` 0 = hue, 1 = saturation, 2 = luminance.
pub fn mixer_class(mode: usize, color: usize) -> String {
    format!("mix{}{color}", ["h", "s", "l"][mode])
}

/// Hue tracks run from the neighbouring colour through this one to the next, saturation tracks
/// from grey, luminance tracks from dark to light.
fn mixer_css() -> String {
    let mut css = String::new();
    for (i, (_, c)) in MIXER_COLORS.iter().enumerate() {
        let (prev, next) = (MIXER_COLORS[(i + 7) % 8].1, MIXER_COLORS[(i + 1) % 8].1);
        for (mode, stops) in [format!("{prev}, {c}, {next}"), format!("#8a8a8a, {c}, {c}"), format!("#1c1c1c, {c}, #f2f2f2")].iter().enumerate() {
            css += &format!("scale.{} trough {{ background-image: linear-gradient(to right, {stops}); }}\n", mixer_class(mode, i));
        }
    }
    css
}

pub fn load_css() {
    let css = gtk::CssProvider::new();
    let mut text = String::from(
        "label.ai-mark { border: 1.5px solid currentColor; border-radius: 999px; min-width: 15px; min-height: 15px;
             font: bold 11px serif; }
         scale.gradient trough { min-height: 8px; }
         scale.gradient trough highlight, scale.gradient trough fill {
             background: none; background-color: transparent; background-image: none;
             border: none; box-shadow: none; outline: none; min-height: 0; }
         scale.light trough { background-image: linear-gradient(to right, #111, #eee); }
         scale.temp trough { background-image: linear-gradient(to right, #2f6fe0, #bbb, #f2c230); }
         scale.tint trough { background-image: linear-gradient(to right, #2fae4f, #bbb, #d23fb8); }
         scale.sat trough { background-image: linear-gradient(to right, #8a8a8a, #c86478, #d2a03c, #50b478, #3c82d2); }
         scale.vib trough { background-image: linear-gradient(to right, #8a8a8a, #a68ab0, #8aa4c8, #8ab8a0, #c8b080); }\n",
    );
    text += &mixer_css();
    css.load_from_string(&text);
    if let Some(display) = gdk::Display::default() {
        gtk::style_context_add_provider_for_display(&display, &css, gtk::STYLE_PROVIDER_PRIORITY_APPLICATION);
    }
}
