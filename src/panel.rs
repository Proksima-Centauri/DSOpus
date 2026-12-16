//! Right-hand panel: draggable, collapsible cards that follow what the user is doing.
use crate::{i18n::tr, maskui, App};
use adw::prelude::*;
use gtk::{gdk, glib};
use std::{cell::{Cell, RefCell}, path::PathBuf, rc::Rc, time::Duration};

pub const HISTOGRAM: &str = "histogram";
pub const STATS: &str = "statistics";
pub const STAR: &str = "star";
pub const MASKS: &str = "masks";
pub const ALTAIR: &str = "altair";

struct Card {
    id: &'static str,
    frame: gtk::Box,
    fold: gtk::ToggleButton,
}

pub struct Dock {
    scroll: gtk::ScrolledWindow,
    content: gtk::Box,
    list: gtk::Box,
    cards: Vec<Card>,
    /// Open relevant cards automatically.
    auto: Cell<bool>,
    stats: gtk::Grid,
    values: RefCell<Vec<gtk::Label>>,
    hints: gtk::Label,
}

fn config() -> PathBuf {
    glib::user_config_dir().join("dsopus-panel")
}

/// Layout file: `auto 0|1`, then one `id open` line per card, in order.
fn save(dock: &Dock) {
    let mut text = format!("auto {}\n", dock.auto.get() as u8);
    let mut child = dock.list.first_child();
    while let Some(w) = child {
        if let Some(c) = dock.cards.iter().find(|c| c.frame.upcast_ref::<gtk::Widget>() == &w) {
            text += &format!("{} {}\n", c.id, c.fold.is_active() as u8);
        }
        child = w.next_sibling();
    }
    let _ = std::fs::create_dir_all(glib::user_config_dir());
    let _ = std::fs::write(config(), text);
}

fn card(s: &App, id: &'static str, title: &str, body: &gtk::Box) -> Card {
    let frame = gtk::Box::builder().orientation(gtk::Orientation::Vertical).css_classes(["card"]).build();
    let head = gtk::Box::builder().spacing(8).margin_top(6).margin_bottom(6).margin_start(10).margin_end(6).build();
    head.set_cursor_from_name(Some("grab"));
    head.append(&gtk::Image::from_icon_name("list-drag-handle-symbolic"));
    head.append(&gtk::Label::builder().label(tr(title)).css_classes(["heading"]).hexpand(true).xalign(0.0).build());
    let fold = gtk::ToggleButton::builder().icon_name("pan-down-symbolic").tooltip_text(tr("Show / hide"))
        .css_classes(["flat", "circular"]).active(true).build();
    head.append(&fold);
    body.set_margin_start(8);
    body.set_margin_end(8);
    body.set_margin_bottom(8);
    frame.append(&head);
    frame.append(body);

    let (st, b) = (s.clone(), body.clone());
    fold.connect_toggled(move |f| {
        b.set_visible(f.is_active());
        f.set_icon_name(if f.is_active() { "pan-down-symbolic" } else { "pan-end-symbolic" });
        // A hidden mask editor must not leave the image in painting mode.
        if id == MASKS && !f.is_active() && st.mask_tool.get() != maskui::Tool::HotPixel {
            maskui::set_tool(&st, maskui::Tool::None);
        }
    });

    // Drag by the header only, so sliders and painting inside keep working.
    let drag = gtk::DragSource::builder().actions(gdk::DragAction::MOVE).build();
    drag.connect_prepare(move |_, _, _| Some(gdk::ContentProvider::for_value(&id.to_value())));
    let f = frame.clone();
    drag.connect_drag_begin(move |src, _| src.set_icon(Some(&gtk::WidgetPaintable::new(Some(&f))), 0, 0));
    head.add_controller(drag);

    let drop = gtk::DropTarget::new(glib::Type::STRING, gdk::DragAction::MOVE);
    let st = s.clone();
    drop.connect_drop(move |t, value, _, y| {
        let dock = st.dock.borrow().clone();
        let (Some(dock), Ok(from), Some(target)) = (dock, value.get::<String>(), t.widget()) else { return false };
        let Some(src) = dock.cards.iter().find(|c| c.id == from) else { return false };
        if src.frame.upcast_ref::<gtk::Widget>() == &target {
            return false;
        }
        // Upper half: insert before the target; lower half: after it.
        let after = if y > target.height() as f64 / 2.0 { Some(target.clone()) } else { target.prev_sibling() };
        if after.as_ref() != Some(src.frame.upcast_ref()) {
            dock.list.reorder_child_after(&src.frame, after.as_ref());
            save(&dock);
        }
        true
    });
    frame.add_controller(drop);
    Card { id, frame, fold }
}

/// Builds the panel into `content`. `histogram`, `star` and `masks` are the card bodies.
pub fn build(s: &App, scroll: &gtk::ScrolledWindow, content: &gtk::Box, histogram: gtk::Box, star: gtk::Box, masks: gtk::Box, altair: gtk::Box) {
    let stats = gtk::Grid::builder().column_spacing(12).row_spacing(4).column_homogeneous(true).build();
    let mut values = Vec::new();
    for (col, name) in ["", "R", "G", "B"].iter().enumerate() {
        stats.attach(&gtk::Label::builder().label(*name).css_classes(["heading"]).build(), col as i32, 0, 1, 1);
    }
    for (row, name) in ["Mean", "Median", "Std dev", "Black %", "White %"].iter().enumerate() {
        stats.attach(&gtk::Label::builder().label(tr(name)).xalign(0.0).css_classes(["dim-label"]).build(), 0, row as i32 + 1, 1, 1);
        for col in 1..4 {
            let v = gtk::Label::builder().label("–").css_classes(["numeric"]).build();
            stats.attach(&v, col, row as i32 + 1, 1, 1);
            values.push(v);
        }
    }
    let hints = gtk::Label::builder().wrap(true).xalign(0.0).visible(false).margin_top(8).build();
    let stats_body = gtk::Box::new(gtk::Orientation::Vertical, 0);
    stats_body.append(&stats);
    stats_body.append(&hints);

    let auto = gtk::CheckButton::builder().label(tr("Open relevant widgets automatically")).active(true).build();
    content.append(&auto);
    let list = gtk::Box::new(gtk::Orientation::Vertical, 12);
    content.append(&list);
    let cards = vec![
        card(s, HISTOGRAM, "Histogram", &histogram),
        card(s, STATS, "Image Statistics", &stats_body),
        card(s, STAR, "Star Inspector", &star),
        card(s, MASKS, "Masks", &masks),
        card(s, ALTAIR, "Altair AI", &altair),
    ];
    cards.iter().for_each(|c| list.append(&c.frame));

    // Restore the saved order and state; unknown lines are ignored.
    let mut last: Option<gtk::Box> = None;
    for line in std::fs::read_to_string(config()).unwrap_or_default().lines() {
        let Some((id, on)) = line.split_once(' ') else { continue };
        if id == "auto" {
            auto.set_active(on == "1");
        } else if let Some(c) = cards.iter().find(|c| c.id == id) {
            list.reorder_child_after(&c.frame, last.as_ref());
            c.fold.set_active(on == "1");
            last = Some(c.frame.clone());
        }
    }
    let dock = Rc::new(Dock {
        scroll: scroll.clone(), content: content.clone(), list, cards,
        auto: Cell::new(auto.is_active()), stats, values: RefCell::new(values), hints,
    });
    for c in &dock.cards {
        let st = s.clone();
        // "clicked" = by the user only, so automatic opening is not saved as a preference.
        c.fold.connect_clicked(move |_| {
            if let Some(d) = st.dock.borrow().as_ref() {
                save(d);
            }
        });
    }
    let st = s.clone();
    auto.connect_toggled(move |b| {
        if let Some(d) = st.dock.borrow().as_ref() {
            d.auto.set(b.is_active());
            save(d);
        }
    });
    // Scroll while a card is dragged near the top or bottom edge.
    let motion = gtk::DropControllerMotion::new();
    let sc = scroll.clone();
    motion.connect_motion(move |_, _, y| {
        let adj = sc.vadjustment();
        if y < 48.0 {
            adj.set_value(adj.value() - 16.0);
        } else if y > sc.height() as f64 - 48.0 {
            adj.set_value(adj.value() + 16.0);
        }
    });
    scroll.add_controller(motion);
    *s.dock.borrow_mut() = Some(dock);
}

/// Context hint: open a card, unless the user turned that off.
pub fn suggest(s: &App, id: &str) {
    let dock = s.dock.borrow().clone();
    if let Some(c) = dock.as_ref().filter(|d| d.auto.get()).and_then(|d| d.cards.iter().find(|c| c.id == id)) {
        c.fold.set_active(true);
    }
}

/// Explicit request: show the panel, open the card and scroll to it.
pub fn show(s: &App, id: &'static str) {
    let Some(dock) = s.dock.borrow().clone() else { return };
    let Some(c) = dock.cards.iter().find(|c| c.id == id) else { return };
    dock.scroll.set_visible(true);
    c.fold.set_active(true);
    let (frame, d) = (c.frame.clone(), dock.clone());
    // After layout, when the card has its new position.
    glib::timeout_add_local_once(Duration::from_millis(60), move || {
        if let Some(p) = frame.compute_point(&d.content, &gtk::graphene::Point::new(0.0, 0.0)) {
            d.scroll.vadjustment().set_value(p.y() as f64);
        }
    });
}

/// Mean, median, standard deviation (0..255) and the share of pure black / white pixels (%).
fn measure(h: &[u32; 256]) -> [f64; 5] {
    let n = h.iter().map(|&v| v as f64).sum::<f64>().max(1.0);
    let mean = h.iter().enumerate().map(|(i, &v)| i as f64 * v as f64).sum::<f64>() / n;
    let var = h.iter().enumerate().map(|(i, &v)| (i as f64 - mean).powi(2) * v as f64).sum::<f64>() / n;
    let mut seen = 0.0;
    let median = h.iter().position(|&v| {
        seen += v as f64;
        seen >= n / 2.0
    });
    [mean, median.unwrap_or(0) as f64, var.sqrt(), h[0] as f64 * 100.0 / n, h[255] as f64 * 100.0 / n]
}

/// Refreshes the statistics and advice from the output histogram.
pub fn update_stats(s: &App) {
    let Some(dock) = s.dock.borrow().clone() else { return };
    let m = s.hist.borrow().map(|h| measure(&h));
    for (i, label) in dock.values.borrow().iter().enumerate() {
        let (row, c) = (i / 3, i % 3);
        label.set_label(&format!("{:.*}", if row == 1 { 0 } else { 1 }, m[c][row]));
    }
    let linear = s.controls.borrow().as_ref().is_some_and(|c| !c.stretch.is_active());
    let max = |k: usize| m.iter().map(|c| c[k]).fold(0.0, f64::max);
    let min = |k: usize| m.iter().map(|c| c[k]).fold(255.0, f64::min);
    let mut tips = Vec::new();
    if linear && max(1) < 10.0 {
        tips.push(tr("• Very dark, possibly linear data: try Auto-stretch."));
    }
    if max(4) > 0.5 {
        tips.push(tr("• Highlights are clipping: lower Exposure or Whites."));
    }
    if max(3) > 1.0 {
        tips.push(tr("• Shadows are clipping: raise Blacks or the black point."));
    }
    if max(1) - min(1) > 8.0 {
        tips.push(tr("• Background colour cast: adjust Temperature / Tint."));
    }
    dock.hints.set_label(&tips.join("\n"));
    dock.hints.set_visible(!tips.is_empty());
    dock.stats.set_visible(true);
}

#[cfg(test)]
mod tests {
    #[test]
    fn histogram_statistics() {
        let mut h = [0u32; 256];
        h[0] = 1;
        h[100] = 2;
        h[255] = 1;
        let m = super::measure(&h);
        assert_eq!((m[0], m[1], m[3], m[4]), (113.75, 100.0, 25.0, 25.0));
    }
}
