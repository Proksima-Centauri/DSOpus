//! Mask editor panel, the small per-adjustment mask buttons and the on-image mask tools.
//! The mask model itself lives in `mask.rs`; everything here only edits `State::bank`
//! (copy-on-write, so running background renders keep a consistent snapshot) and then
//! calls `refresh`, which re-renders because the bank revision is part of the render key.
use crate::{
    i18n::tr,
    mask::{Bank, Combine, Layer, MaskDef, Overlay, Preview, Shape, Stroke, KINDS, SLOT_NAMES},
    origin, panel, refresh, ui, App,
};
use adw::prelude::*;
use gtk::glib;
use std::{cell::RefCell, rc::Rc, sync::Arc};

/// What dragging on the image does. `None` = normal view (pan, select star).
#[derive(Clone, Copy, PartialEq, Default, Debug)]
pub enum Tool {
    #[default]
    None,
    Pick,
    Brush,
    Eraser,
    /// Set the geometry of the selected shape / gradient layer.
    Draw,
    /// Median brush of step 3 (see `hotpixel.rs`).
    HotPixel,
}

pub struct SlotUi {
    slot: usize,
    btn: gtk::MenuButton,
    dd: gtk::DropDown,
    list: gtk::StringList,
}

pub struct Editor {
    masks: adw::ComboRow,
    list: gtk::StringList,
    name: adw::EntryRow,
    enabled: adw::SwitchRow,
    preview: adw::ComboRow,
    used: gtk::Label,
    layers: gtk::ListBox,
    params: gtk::Box,
    refine: Vec<gtk::Adjustment>,
    invert: adw::SwitchRow,
    /// Everything that needs a selected mask.
    parts: Vec<gtk::Widget>,
    tools: RefCell<Vec<(Tool, gtk::ToggleButton)>>,
}

// ---------------------------------------------------------------- editing helpers

/// Edits the bank copy-on-write, then re-renders.
pub fn change(s: &App, f: impl FnOnce(&mut Bank)) {
    {
        let mut b = s.bank.borrow_mut();
        let b = Arc::make_mut(&mut b);
        f(b);
        b.rev += 1;
    }
    refresh(s);
}

fn edit_mask(s: &App, f: impl FnOnce(&mut MaskDef)) {
    let Some(id) = s.edit_mask.get() else { return };
    change(s, |b| {
        if let Some(d) = b.def_mut(id) {
            f(d);
            d.rev += 1;
        }
    });
}

fn edit_layer(s: &App, f: impl FnOnce(&mut Layer)) {
    let Some(i) = s.sel_layer.get() else { return };
    edit_mask(s, |d| {
        if let Some(l) = d.layers.get_mut(i) {
            f(l)
        }
    });
}

fn selected_layer(s: &App) -> Option<Layer> {
    let (id, i) = (s.edit_mask.get()?, s.sel_layer.get()?);
    s.bank.borrow().def(id)?.layers.get(i).cloned()
}

/// Runs `f` once the current signal emission is over (safe place to rebuild widgets).
fn defer(s: &App, f: impl FnOnce(&App) + 'static) {
    let s = s.clone();
    glib::idle_add_local_once(move || f(&s));
}

fn op_name(op: Combine) -> &'static str {
    match op {
        Combine::Add => "Add",
        Combine::Subtract => "Subtract",
        Combine::Intersect => "Intersect",
    }
}

// ---------------------------------------------------------------- syncing widgets with the bank

/// Mask lists (editor and per-adjustment pop-overs), selections and button highlights.
pub fn sync_lists(s: &App) {
    let bank = s.bank.borrow().clone();
    let was = s.ui_busy.replace(true);
    let names: Vec<&str> = bank.defs.iter().map(|d| d.name.as_str()).collect();
    if let Some(ed) = s.maskui.borrow().as_ref() {
        ed.list.splice(0, ed.list.n_items(), &names);
        let sel = s.edit_mask.get().and_then(|id| bank.defs.iter().position(|d| d.id == id));
        ed.masks.set_selected(sel.map_or(gtk::INVALID_LIST_POSITION, |i| i as u32));
    }
    let with_none: Vec<&str> = std::iter::once(tr("None")).chain(names.iter().copied()).collect();
    for u in s.slot_ui.borrow().iter() {
        u.list.splice(0, u.list.n_items(), &with_none);
        let assigned = bank.slots[u.slot];
        let sel = assigned.and_then(|id| bank.defs.iter().position(|d| d.id == id));
        u.dd.set_selected(sel.map_or(0, |i| i as u32 + 1));
        if assigned.is_some() {
            u.btn.add_css_class("accent");
        } else {
            u.btn.remove_css_class("accent");
        }
        let tip = assigned.and_then(|id| bank.def(id)).map_or(tr("Mask…").to_owned(), |d| tr("Mask: {}").replace("{}", &d.name));
        u.btn.set_tooltip_text(Some(&tip));
    }
    s.ui_busy.set(was);
}

fn fill_layers(s: &App, ed: &Editor, d: &MaskDef) {
    while let Some(c) = ed.layers.first_child() {
        ed.layers.remove(&c);
    }
    for (i, l) in d.layers.iter().enumerate() {
        let row = gtk::Box::builder().spacing(8).margin_top(4).margin_bottom(4).margin_start(6).margin_end(6).build();
        let on = gtk::CheckButton::builder().active(l.on).tooltip_text(tr("Layer on / off")).build();
        let st = s.clone();
        on.connect_toggled(move |b| {
            if !st.ui_busy.get() {
                let v = b.is_active();
                edit_mask(&st, move |d| {
                    if let Some(l) = d.layers.get_mut(i) {
                        l.on = v
                    }
                });
            }
        });
        row.append(&on);
        let text = format!("{} · {}{}", tr(op_name(l.op)), tr(l.shape.label()), if l.invert { tr(" (inverted)") } else { "" });
        row.append(&gtk::Label::builder().label(text).xalign(0.0).hexpand(true).build());
        ed.layers.append(&row);
    }
    match s.sel_layer.get().filter(|i| *i < d.layers.len()) {
        Some(i) => {
            if let Some(r) = ed.layers.row_at_index(i as i32) {
                ed.layers.select_row(Some(&r));
            }
        }
        None => s.sel_layer.set(None),
    }
}

/// Redraws the layer list (labels) without touching the parameter widgets.
fn refill(s: &App) {
    let Some(ed) = s.maskui.borrow().clone() else { return };
    let Some(def) = s.edit_mask.get().and_then(|id| s.bank.borrow().def(id).cloned()) else { return };
    let was = s.ui_busy.replace(true);
    fill_layers(s, &ed, &def);
    s.ui_busy.set(was);
}

/// Brings the whole editor in line with the bank and the selected mask.
pub fn rebuild(s: &App) {
    sync_lists(s);
    let Some(ed) = s.maskui.borrow().clone() else { return };
    let bank = s.bank.borrow().clone();
    let cur = s.edit_mask.get().filter(|id| bank.def(*id).is_some());
    s.edit_mask.set(cur);
    let def = cur.and_then(|id| bank.def(id).cloned());
    set_tool(s, Tool::None);
    let was = s.ui_busy.replace(true);
    for p in &ed.parts {
        p.set_sensitive(def.is_some());
    }
    match &def {
        Some(d) => {
            ed.name.set_text(&d.name);
            ed.enabled.set_active(d.enabled);
            let r = &d.refine;
            let vals = [r.grow, r.smooth, r.edge * 100.0, r.edge_r, r.contrast * 100.0, r.feather];
            for (adj, v) in ed.refine.iter().zip(vals) {
                adj.set_value(v as f64);
            }
            ed.invert.set_active(r.invert);
            let used = bank.used_by(d.id);
            ed.used.set_label(&if used.is_empty() {
                tr("Not used by any adjustment yet.").to_owned()
            } else {
                tr("Used by: {}").replace("{}", &used.iter().map(|n| tr(n)).collect::<Vec<_>>().join(", "))
            });
            fill_layers(s, &ed, d);
        }
        None => {
            ed.name.set_text("");
            ed.used.set_label(tr("No mask yet: press + or use the mask button next to a slider."));
            while let Some(c) = ed.layers.first_child() {
                ed.layers.remove(&c);
            }
            s.sel_layer.set(None);
        }
    }
    s.ui_busy.set(was);
    build_params(s);
    update_overlay(s);
}

/// Sets the "Preview on image" row (and with it the overlay) from outside the editor.
pub fn set_preview(s: &App, mode: Preview) {
    if let Some(ed) = s.maskui.borrow().clone() {
        ed.preview.set_selected(match mode { Preview::Off => 0, Preview::Red => 1, Preview::Gray => 2 });
    }
    update_overlay(s);
}

fn update_overlay(s: &App) {
    let Some(ed) = s.maskui.borrow().clone() else { return };
    let cur = s.edit_mask.get();
    let mode = match (cur, ed.preview.selected()) {
        (Some(_), 1) => Preview::Red,
        (Some(_), 2) => Preview::Gray,
        _ => Preview::Off,
    };
    let (old, new) = (s.overlay.get(), Overlay { mode, mask: cur.unwrap_or(0) });
    if old != new {
        s.overlay.set(new);
        refresh(s);
    }
}

// ---------------------------------------------------------------- tools

pub fn set_tool(s: &App, tool: Tool) {
    s.mask_tool.set(tool);
    if tool != Tool::None {
        s.crop_toggle.set_active(false);
    }
    s.hot_toggle.set_active(tool == Tool::HotPixel);
    if let Some(ed) = s.maskui.borrow().clone() {
        let was = s.ui_busy.replace(true);
        for (t, b) in ed.tools.borrow().iter() {
            b.set_active(*t == tool);
        }
        s.ui_busy.set(was);
    }
    s.main.queue_draw();
}

fn tool_toggle(s: &App, ed: &Editor, label: &str, tooltip: &str, tool: Tool) -> gtk::ToggleButton {
    let b = gtk::ToggleButton::builder().label(tr(label)).tooltip_text(tr(tooltip)).hexpand(true).build();
    let st = s.clone();
    b.connect_toggled(move |b| {
        if st.ui_busy.get() {
            return;
        }
        if b.is_active() {
            set_tool(&st, tool);
        } else if st.mask_tool.get() == tool {
            set_tool(&st, Tool::None);
        }
    });
    ed.tools.borrow_mut().push((tool, b.clone()));
    b
}

/// A parameter slider of the selected layer; `set` writes the value into its shape.
fn param(
    g: &adw::PreferencesGroup,
    s: &App,
    title: &str,
    range: (f64, f64, f64),
    set: impl Fn(&mut Shape, f32) + 'static,
) {
    let (adj, _) = ui::slider(g, title, range, 0, || {});
    let st = s.clone();
    adj.connect_value_changed(move |a| {
        if st.ui_busy.get() {
            return;
        }
        let v = a.value() as f32;
        edit_layer(&st, |l| set(&mut l.shape, v));
    });
}

/// Parameter widgets for the selected layer.
fn build_params(s: &App) {
    let Some(ed) = s.maskui.borrow().clone() else { return };
    while let Some(c) = ed.params.first_child() {
        ed.params.remove(&c);
    }
    ed.tools.borrow_mut().clear();
    let Some(layer) = selected_layer(s) else {
        let hint = if s.edit_mask.get().is_some() { tr("Select a layer, or add one above.") } else { "" };
        ed.params.append(&gtk::Label::builder().label(hint).css_classes(["dim-label"]).xalign(0.0).build());
        return;
    };
    // Operator and per-layer invert.
    let ops = gtk::DropDown::from_strings(&["Add", "Subtract", "Intersect"].map(tr));
    ops.set_selected(match layer.op {
        Combine::Add => 0,
        Combine::Subtract => 1,
        Combine::Intersect => 2,
    });
    ops.set_hexpand(true);
    ops.set_tooltip_text(Some(tr("How this layer combines with the layers above it")));
    let st = s.clone();
    ops.connect_selected_notify(move |dd| {
        if st.ui_busy.get() {
            return;
        }
        let op = [Combine::Add, Combine::Subtract, Combine::Intersect][(dd.selected() as usize).min(2)];
        edit_layer(&st, move |l| l.op = op);
        defer(&st, refill);
    });
    let inv = gtk::CheckButton::builder().label(tr("Invert layer")).active(layer.invert).build();
    let st = s.clone();
    inv.connect_toggled(move |b| {
        if st.ui_busy.get() {
            return;
        }
        let v = b.is_active();
        edit_layer(&st, move |l| l.invert = v);
        defer(&st, refill);
    });
    let head = gtk::Box::builder().spacing(8).build();
    head.append(&ops);
    head.append(&inv);
    ed.params.append(&head);

    let g = adw::PreferencesGroup::new();
    ed.params.append(&g);
    match &layer.shape {
        Shape::Color { rgb, tol, soft } => {
            let swatch = gtk::DrawingArea::builder().content_width(36).content_height(24).valign(gtk::Align::Center).build();
            let c = *rgb;
            swatch.set_draw_func(move |_, cr, w, h| {
                cr.set_source_rgb(c[0] as f64, c[1] as f64, c[2] as f64);
                cr.rectangle(0.0, 0.0, w as f64, h as f64);
                let _ = cr.fill();
            });
            let row = gtk::Box::builder().spacing(8).build();
            row.append(&tool_toggle(s, &ed, "Pick colour", "Click the image to sample the colour", Tool::Pick));
            row.append(&gtk::Frame::builder().child(&swatch).build());
            g.add(&row);
            param(&g, s, "Tolerance (%)", (1.0, 100.0, *tol as f64 * 100.0), |sh, v| {
                if let Shape::Color { tol, .. } = sh {
                    *tol = v / 100.0
                }
            });
            param(&g, s, "Softness (%)", (0.0, 100.0, *soft as f64 * 100.0), |sh, v| {
                if let Shape::Color { soft, .. } = sh {
                    *soft = v / 100.0
                }
            });
        }
        Shape::Saturation { lo, hi, soft } | Shape::Brightness { lo, hi, soft } | Shape::Luminance { lo, hi, soft } => {
            // The three range selections share one editor; the setter keeps the variant.
            fn set(sh: &mut Shape, f: impl Fn(&mut f32, &mut f32, &mut f32)) {
                match sh {
                    Shape::Saturation { lo, hi, soft } | Shape::Brightness { lo, hi, soft } | Shape::Luminance { lo, hi, soft } => {
                        f(lo, hi, soft)
                    }
                    _ => {}
                }
            }
            param(&g, s, "Low (%)", (0.0, 100.0, *lo as f64 * 100.0), |sh, v| set(sh, |lo, _, _| *lo = v / 100.0));
            param(&g, s, "High (%)", (0.0, 100.0, *hi as f64 * 100.0), |sh, v| set(sh, |_, hi, _| *hi = v / 100.0));
            param(&g, s, "Softness (%)", (0.0, 100.0, *soft as f64 * 100.0), |sh, v| set(sh, |_, _, so| *so = v / 100.0));
        }
        Shape::Brush { .. } => {
            let row = gtk::Box::builder().spacing(8).homogeneous(true).build();
            row.append(&tool_toggle(s, &ed, "Brush", "Paint into the mask", Tool::Brush));
            row.append(&tool_toggle(s, &ed, "Eraser", "Erase from the mask", Tool::Eraser));
            g.add(&row);
            let [size, hard] = s.brush.get();
            let (adj, _) = ui::slider(&g, "Size (% of long side)", (0.2, 25.0, size as f64 * 100.0), 1, || {});
            let st = s.clone();
            adj.connect_value_changed(move |a| {
                let b = st.brush.get();
                st.brush.set([a.value() as f32 / 100.0, b[1]]);
            });
            let (adj, _) = ui::slider(&g, "Hardness (%)", (0.0, 100.0, hard as f64 * 100.0), 0, || {});
            let st = s.clone();
            adj.connect_value_changed(move |a| {
                let b = st.brush.get();
                st.brush.set([b[0], a.value() as f32 / 100.0]);
            });
            let clear = gtk::Button::with_label(tr("Clear strokes"));
            let st = s.clone();
            clear.connect_clicked(move |_| {
                edit_layer(&st, |l| {
                    if let Shape::Brush { strokes } = &mut l.shape {
                        strokes.clear()
                    }
                })
            });
            g.add(&clear);
        }
        Shape::Ellipse { .. } | Shape::Rect { .. } | Shape::Linear { .. } | Shape::Radial { .. } => {
            let what = match &layer.shape {
                Shape::Ellipse { .. } => "Drag a box on the image",
                Shape::Rect { .. } => "Drag a rectangle on the image",
                Shape::Linear { .. } => "Drag from the full end to the empty end",
                _ => "Drag from the centre outwards",
            };
            g.add(&tool_toggle(s, &ed, "Draw on image", what, Tool::Draw));
            let reset = gtk::Button::with_label(tr("Reset shape"));
            let (st, kind) = (s.clone(), KINDS.iter().position(|k| *k == layer.shape.label()).unwrap_or(5));
            reset.connect_clicked(move |_| edit_layer(&st, |l| l.shape = Shape::default_for(kind)));
            g.add(&reset);
        }
    }
}

// ---------------------------------------------------------------- per-adjustment button

/// Small button for one adjustment slot: choose, create or edit its mask.
pub fn slot_button(s: &App, slot: usize) -> gtk::MenuButton {
    let list = gtk::StringList::new(&[tr("None")]);
    let dd = gtk::DropDown::builder().model(&list).build();
    let btn = gtk::MenuButton::builder()
        .icon_name("edit-select-all-symbolic")
        .css_classes(["flat", "circular"])
        .valign(gtk::Align::Center)
        .tooltip_text(tr("Mask…"))
        .build();
    let body = gtk::Box::builder().orientation(gtk::Orientation::Vertical).spacing(8).build();
    body.set_margin_top(10);
    body.set_margin_bottom(10);
    body.set_margin_start(10);
    body.set_margin_end(10);
    body.append(&gtk::Label::builder().label(tr("Mask for {}").replace("{}", tr(SLOT_NAMES[slot]))).css_classes(["heading"]).xalign(0.0).build());
    body.append(&dd);
    let row = gtk::Box::builder().spacing(6).homogeneous(true).build();
    let (new, edit) = (gtk::Button::with_label(tr("New mask")), gtk::Button::with_label(tr("Edit mask")));
    row.append(&new);
    row.append(&edit);
    body.append(&row);
    let pop = gtk::Popover::builder().child(&body).build();
    btn.set_popover(Some(&pop));

    let st = s.clone();
    dd.connect_selected_notify(move |dd| {
        if st.ui_busy.get() {
            return;
        }
        let i = dd.selected() as usize;
        let id = if i == 0 { None } else { st.bank.borrow().defs.get(i - 1).map(|d| d.id) };
        change(&st, |b| b.slots[slot] = id);
        if id.is_some() {
            st.edit_mask.set(id);
            st.sel_layer.set(None);
        }
        rebuild(&st);
    });
    let (st, p) = (s.clone(), pop.clone());
    new.connect_clicked(move |_| {
        let mut id = 0;
        change(&st, |b| {
            id = b.add(MaskDef::new(tr("Mask {}").replace("{}", &(b.defs.len() + 1).to_string())));
            b.slots[slot] = Some(id);
        });
        st.edit_mask.set(Some(id));
        st.sel_layer.set(None);
        rebuild(&st);
        p.popdown();
        panel::show(&st, panel::MASKS);
    });
    let (st, p) = (s.clone(), pop);
    edit.connect_clicked(move |_| {
        let assigned = st.bank.borrow().slots[slot];
        if assigned.is_some() {
            st.edit_mask.set(assigned);
            st.sel_layer.set(None);
            rebuild(&st);
            panel::show(&st, panel::MASKS);
        }
        p.popdown();
    });
    s.slot_ui.borrow_mut().push(SlotUi { slot, btn: btn.clone(), dd, list });
    btn
}

// ---------------------------------------------------------------- editor panel

fn icon_button(icon: &str, tip: &str) -> gtk::Button {
    gtk::Button::builder().icon_name(icon).tooltip_text(tr(tip)).valign(gtk::Align::Center).css_classes(["flat"]).build()
}

pub fn build(s: &App, parent: &gtk::Box) {
    let list = gtk::StringList::new(&[]);
    let g = ui::group(parent, "Mask Editor");
    g.set_description(Some(
        tr("Limit where an adjustment applies. Use the mask button next to a slider, Levels or Curves; one mask can serve several adjustments."),
    ));
    let masks = adw::ComboRow::builder().title(tr("Mask")).model(&list).build();
    let (new, dup, del) = (
        icon_button("list-add-symbolic", "New mask"),
        icon_button("edit-copy-symbolic", "Duplicate mask"),
        icon_button("user-trash-symbolic", "Delete mask"),
    );
    for b in [&new, &dup, &del] {
        masks.add_suffix(b);
    }
    g.add(&masks);
    let name = adw::EntryRow::builder().title(tr("Name")).build();
    let enabled = adw::SwitchRow::builder().title(tr("Mask enabled")).subtitle(tr("Off: adjustments using it apply everywhere")).active(true).build();
    let preview = adw::ComboRow::builder()
        .title(tr("Preview on image"))
        .model(&gtk::StringList::new(&["Off", "Red overlay", "Grayscale"].map(tr)))
        .build();
    g.add(&name);
    g.add(&enabled);
    g.add(&preview);
    let used = gtk::Label::builder().xalign(0.0).wrap(true).css_classes(["dim-label"]).build();
    g.add(&used);

    // Layers
    let gl = ui::group(parent, "Layers");
    let layers = gtk::ListBox::builder().selection_mode(gtk::SelectionMode::Single).css_classes(["boxed-list"]).build();
    gl.add(&layers);
    let kind = gtk::DropDown::from_strings(&KINDS.map(tr));
    kind.set_hexpand(true);
    let add = gtk::Button::with_label(tr("Add layer"));
    let (rm, up, down) = (
        icon_button("list-remove-symbolic", "Remove layer"),
        icon_button("go-up-symbolic", "Move up"),
        icon_button("go-down-symbolic", "Move down"),
    );
    let bar = gtk::Box::builder().spacing(6).margin_top(8).build();
    bar.append(&kind);
    bar.append(&add);
    bar.append(&rm);
    bar.append(&up);
    bar.append(&down);
    gl.add(&bar);
    let params = gtk::Box::builder().orientation(gtk::Orientation::Vertical).spacing(8).margin_top(8).build();
    gl.add(&params);

    // Refinement
    let gr = ui::group(parent, "Refine");
    gr.set_description(Some(tr("Pixel values are full-resolution pixels; previews scale them.")));
    let specs: [(&str, (f64, f64, f64)); 6] = [
        ("Grow / shrink (px)", (-100.0, 100.0, 0.0)),
        ("Smooth (px)", (0.0, 50.0, 0.0)),
        ("Edge-aware (%)", (0.0, 100.0, 0.0)),
        ("Edge radius (px)", (1.0, 100.0, 16.0)),
        ("Contrast (%)", (-100.0, 100.0, 0.0)),
        ("Feather (px)", (0.0, 300.0, 0.0)),
    ];
    let mut refine = Vec::new();
    for (i, (title, range)) in specs.into_iter().enumerate() {
        let (adj, _) = ui::slider(&gr, title, range, 0, || {});
        let st = s.clone();
        adj.connect_value_changed(move |a| {
            if st.ui_busy.get() {
                return;
            }
            let v = a.value() as f32;
            edit_mask(&st, move |d| {
                let r = &mut d.refine;
                match i {
                    0 => r.grow = v,
                    1 => r.smooth = v,
                    2 => r.edge = v / 100.0,
                    3 => r.edge_r = v,
                    4 => r.contrast = v / 100.0,
                    _ => r.feather = v,
                }
            });
        });
        refine.push(adj);
    }
    let invert = adw::SwitchRow::builder().title(tr("Invert mask")).build();
    gr.add(&invert);

    // ---- signals
    let st = s.clone();
    masks.connect_selected_notify(move |row| {
        if st.ui_busy.get() {
            return;
        }
        let id = st.bank.borrow().defs.get(row.selected() as usize).map(|d| d.id);
        st.edit_mask.set(id);
        st.sel_layer.set(None);
        rebuild(&st);
    });
    let st = s.clone();
    new.connect_clicked(move |_| {
        let mut id = 0;
        change(&st, |b| id = b.add(MaskDef::new(tr("Mask {}").replace("{}", &(b.defs.len() + 1).to_string()))));
        st.edit_mask.set(Some(id));
        st.sel_layer.set(None);
        rebuild(&st);
    });
    let st = s.clone();
    dup.connect_clicked(move |_| {
        let Some(src) = st.edit_mask.get().and_then(|id| st.bank.borrow().def(id).cloned()) else { return };
        let mut id = None;
        change(&st, |b| {
            let mut d = src;
            d.name = tr("{} copy").replace("{}", &d.name);
            d.rev = 0;
            id = Some(b.add(d));
        });
        st.edit_mask.set(id);
        rebuild(&st);
    });
    let st = s.clone();
    del.connect_clicked(move |_| {
        let Some(id) = st.edit_mask.get() else { return };
        change(&st, |b| b.remove(id));
        st.edit_mask.set(st.bank.borrow().defs.first().map(|d| d.id));
        st.sel_layer.set(None);
        rebuild(&st);
    });
    let st = s.clone();
    name.connect_changed(move |e| {
        if st.ui_busy.get() {
            return;
        }
        let (Some(id), text) = (st.edit_mask.get(), e.text().to_string()) else { return };
        // A rename changes no pixels: no revision bump, no re-render.
        if let Some(d) = Arc::make_mut(&mut st.bank.borrow_mut()).def_mut(id) {
            d.name = text;
        }
        sync_lists(&st);
    });
    let st = s.clone();
    enabled.connect_active_notify(move |r| {
        if !st.ui_busy.get() {
            let v = r.is_active();
            edit_mask(&st, move |d| d.enabled = v);
        }
    });
    let st = s.clone();
    preview.connect_selected_notify(move |_| update_overlay(&st));
    let st = s.clone();
    invert.connect_active_notify(move |r| {
        if !st.ui_busy.get() {
            let v = r.is_active();
            edit_mask(&st, move |d| d.refine.invert = v);
        }
    });
    let st = s.clone();
    layers.connect_row_selected(move |_, row| {
        if st.ui_busy.get() {
            return;
        }
        st.sel_layer.set(row.map(|r| r.index() as usize));
        set_tool(&st, Tool::None);
        build_params(&st);
    });
    let st = s.clone();
    add.connect_clicked(move |_| {
        let Some(id) = st.edit_mask.get() else { return };
        let k = kind.selected() as usize;
        let n = st.bank.borrow().def(id).map_or(0, |d| d.layers.len());
        edit_mask(&st, move |d| d.layers.push(Layer::new(Shape::default_for(k))));
        st.sel_layer.set(Some(n));
        rebuild(&st);
    });
    let st = s.clone();
    rm.connect_clicked(move |_| {
        let Some(i) = st.sel_layer.get() else { return };
        edit_mask(&st, move |d| {
            if i < d.layers.len() {
                d.layers.remove(i);
            }
        });
        st.sel_layer.set(None);
        rebuild(&st);
    });
    for (button, delta) in [(&up, -1i32), (&down, 1)] {
        let st = s.clone();
        button.connect_clicked(move |_| {
            let Some(i) = st.sel_layer.get() else { return };
            let j = i as i32 + delta;
            let n = st.edit_mask.get().and_then(|id| st.bank.borrow().def(id).map(|d| d.layers.len())).unwrap_or(0) as i32;
            if j < 0 || j >= n {
                return;
            }
            edit_mask(&st, move |d| d.layers.swap(i, j as usize));
            st.sel_layer.set(Some(j as usize));
            rebuild(&st);
        });
    }

    let parts: Vec<gtk::Widget> = vec![
        name.clone().upcast(),
        enabled.clone().upcast(),
        preview.clone().upcast(),
        gl.clone().upcast(),
        gr.clone().upcast(),
    ];
    *s.maskui.borrow_mut() =
        Some(Rc::new(Editor { masks, list, name, enabled, preview, used, layers, params, refine, invert, parts, tools: RefCell::new(vec![]) }));
    rebuild(s);
}

// ---------------------------------------------------------------- on-image interaction

/// Pointer position as a fraction of the image.
fn to_norm(s: &App, px: f64, py: f64) -> Option<[f32; 2]> {
    let d = s.doc.borrow().clone()?;
    let z = s.controls.borrow().as_ref().map(|c| c.zoom.value() / 100.0)?;
    let (x, y) = origin(s, &d, z, s.main.width(), s.main.height());
    Some([
        ((px - x) / (d.full.w as f64 * z)).clamp(0.0, 1.0) as f32,
        ((py - y) / (d.full.h as f64 * z)).clamp(0.0, 1.0) as f32,
    ])
}

fn pick(s: &App, p: [f32; 2]) {
    let Some((_, st, d)) = crate::current(s) else { return };
    let (w, h) = (d.full.w, d.full.h);
    let (cx, cy) = (((p[0] * w as f32) as usize).min(w - 1), ((p[1] * h as f32) as usize).min(h - 1));
    // Mean of a small neighbourhood, so one noisy pixel does not decide.
    let (mut acc, mut n) = ([0.0f32; 3], 0.0);
    for y in cy.saturating_sub(2)..(cy + 3).min(h) {
        for x in cx.saturating_sub(2)..(cx + 3).min(w) {
            let px = d.full.px[y * w + x];
            for c in 0..3 {
                acc[c] += st.apply(c, px[c]);
            }
            n += 1.0;
        }
    }
    let rgb = acc.map(|v| v / n);
    edit_layer(s, move |l| {
        if let Shape::Color { rgb: c, .. } = &mut l.shape {
            *c = rgb
        }
    });
    // Deferred: the pan / select gesture must still see the tool during this press.
    defer(s, |s| {
        set_tool(s, Tool::None);
        build_params(s);
    });
}

/// Sets the selected shape layer's geometry from a drag from `a` to `b`.
fn shape_to(s: &App, a: [f32; 2], b: [f32; 2]) {
    let Some(d) = s.doc.borrow().clone() else { return };
    let (w, h) = (d.full.w as f32, d.full.h as f32);
    edit_layer(s, move |l| match &mut l.shape {
        Shape::Ellipse { c, r } => {
            *c = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
            *r = [((b[0] - a[0]).abs() / 2.0).max(0.002), ((b[1] - a[1]).abs() / 2.0).max(0.002)];
        }
        Shape::Rect { a: p, b: q } => {
            *p = [a[0].min(b[0]), a[1].min(b[1])];
            *q = [a[0].max(b[0]), a[1].max(b[1])];
        }
        Shape::Linear { a: p, b: q } => {
            *p = a;
            *q = b;
        }
        Shape::Radial { c, r } => {
            *c = a;
            *r = (((b[0] - a[0]) * w).hypot((b[1] - a[1]) * h) / w.max(h)).max(0.002);
        }
        _ => {}
    });
}

/// Brush, eraser, shape and colour-pick tools. Only active while a tool is selected;
/// `gestures` and `crop_gesture` in main.rs stand down in that case.
pub fn gesture(s: &App) {
    let drag = gtk::GestureDrag::new();
    let st = s.clone();
    drag.connect_drag_begin(move |_, px, py| {
        let tool = st.mask_tool.get();
        let Some(p) = to_norm(&st, px, py).filter(|_| tool != Tool::None) else { return };
        match tool {
            Tool::Pick => pick(&st, p),
            Tool::Brush | Tool::Eraser => {
                st.painting.set(true);
                let [radius, hardness] = st.brush.get();
                let erase = tool == Tool::Eraser;
                edit_layer(&st, move |l| {
                    if let Shape::Brush { strokes } = &mut l.shape {
                        strokes.push(Stroke { pts: vec![p], radius, hardness, erase })
                    }
                });
            }
            Tool::Draw => {
                st.painting.set(true);
                shape_to(&st, p, p);
            }
            Tool::HotPixel | Tool::None => {}
        }
    });
    let st = s.clone();
    drag.connect_drag_update(move |g, dx, dy| {
        let tool = st.mask_tool.get();
        if !st.painting.get() {
            return;
        }
        let Some((sx, sy)) = g.start_point() else { return };
        let Some(p) = to_norm(&st, sx + dx, sy + dy) else { return };
        match tool {
            Tool::Brush | Tool::Eraser => edit_layer(&st, move |l| {
                if let Shape::Brush { strokes } = &mut l.shape {
                    if let Some(last) = strokes.last_mut() {
                        last.pts.push(p)
                    }
                }
            }),
            Tool::Draw => {
                if let Some(a) = to_norm(&st, sx, sy) {
                    shape_to(&st, a, p);
                }
            }
            _ => {}
        }
    });
    let st = s.clone();
    drag.connect_drag_end(move |_, _, _| {
        if st.painting.replace(false) {
            refresh(&st); // histograms and crop preview catch up
        }
    });
    s.main.add_controller(drag);
}
