//! What the Altair assistant can do. Every tool runs on the UI thread (the app state is not
//! thread-safe) and reports through a callback, because some of them finish later (loading an
//! image, rendering a preview). Masks are edited through the same `maskui::change` path as the
//! editor itself, so the editor, the render cache and undo-free "copy-on-write" snapshots stay
//! consistent.
use crate::{
    fitshdr,
    mask::{self, Bank, Combine, Layer, MaskDef, Preview, Refine, Shape, Stroke, SLOT_NAMES},
    maskui, panel, ui, App, Doc,
};
use gtk::prelude::*;
use serde_json::{json, Value};
use std::{path::PathBuf, sync::Arc};

pub enum Out {
    Text(String),
    /// Text plus a JPEG (base64) the model should look at.
    Image(String, String),
}

pub type Reply = Box<dyn FnOnce(Result<Out, String>)>;

const IMAGE_EXT: [&str; 8] = ["fit", "fits", "fts", "tif", "tiff", "png", "jpg", "jpeg"];

// ---------------------------------------------------------------- schemas

fn layer_schema() -> Value {
    json!({
        "type": "object",
        "description": "One mask layer. Coordinates are normalised 0..1 with (0,0) at the image's top-left corner.",
        "properties": {
            "type": {"type": "string", "enum": ["color", "saturation", "brightness", "luminance", "brush", "ellipse", "rect", "linear", "radial"]},
            "op": {"type": "string", "enum": ["add", "subtract", "intersect"], "description": "How the layer combines with the layers above it. Default add."},
            "invert": {"type": "boolean"},
            "on": {"type": "boolean"},
            "rgb": {"type": "array", "items": {"type": "number"}, "description": "color: reference colour as displayed, [r,g,b] 0..1"},
            "tolerance": {"type": "number", "description": "color: 0..1"},
            "softness": {"type": "number", "description": "color / saturation / brightness / luminance: 0..1 edge softness"},
            "lo": {"type": "number", "description": "saturation / brightness / luminance: lower bound 0..1"},
            "hi": {"type": "number", "description": "saturation / brightness / luminance: upper bound 0..1"},
            "center": {"type": "array", "items": {"type": "number"}, "description": "ellipse / radial: [x,y]"},
            "radius": {"description": "ellipse: [rx,ry] as fractions of width and height; radial: one number, fraction of the long side"},
            "a": {"type": "array", "items": {"type": "number"}, "description": "rect: one corner; linear: point where the mask is 1"},
            "b": {"type": "array", "items": {"type": "number"}, "description": "rect: opposite corner; linear: point where the mask is 0"},
            "strokes": {"type": "array", "description": "brush: strokes", "items": {"type": "object", "properties": {
                "pts": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                "radius": {"type": "number", "description": "fraction of the long side, e.g. 0.01"},
                "hardness": {"type": "number"},
                "erase": {"type": "boolean"}}, "required": ["pts"]}}
        },
        "required": ["type"]
    })
}

fn refine_schema() -> Value {
    json!({
        "type": "object",
        "description": "Refinement chain. Lengths in full-resolution pixels.",
        "properties": {
            "grow": {"type": "number", "description": "-100..100, negative shrinks"},
            "smooth": {"type": "number", "description": "0..50"},
            "edge": {"type": "number", "description": "edge-aware strength 0..1"},
            "edge_radius": {"type": "number", "description": "1..100"},
            "contrast": {"type": "number", "description": "-1..1"},
            "invert": {"type": "boolean"},
            "feather": {"type": "number", "description": "0..300"}
        }
    })
}

pub fn definitions() -> Value {
    let f = |name: &str, description: &str, properties: Value, required: &[&str]| {
        json!({"type": "function", "function": {
            "name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required}}})
    };
    json!([
        f("get_app_state", "Current state of DSOpus: loaded image (path, size), display stretch, masks and which adjustment slots use them.", json!({}), &[]),
        f("list_images", "List sub-folders and image files (FITS, TIFF, PNG, JPEG) in a folder. Defaults to the folder of the current image, else the home folder.",
          json!({"directory": {"type": "string"}}), &[]),
        f("open_image", "Open an image as the working image. Replaces the current image (unsaved destructive edits are lost; mask definitions are kept).",
          json!({"path": {"type": "string", "description": "Absolute path, or starting with ~/"}}), &["path"]),
        f("image_stats", "Per-channel statistics (min, median, mean, p99, max, MAD) of the current image at preview size, in linear 0..1 values before any display stretch.", json!({}), &[]),
        f("view_image", "Look at the current image (auto-stretched so faint detail is visible), optionally with a mask overlaid. Needed before placing mask geometry on specific objects. Returns a picture.",
          json!({"mask_id": {"type": "integer", "description": "Overlay this mask"}, "overlay": {"type": "string", "enum": ["red", "gray"], "description": "Default red"}, "size": {"type": "integer", "description": "Longest side in px, 256..1280, default 900"}}), &[]),
        f("read_fits_header", "Read the FITS header cards of the current image (structural keywords such as NAXIS and BITPIX are managed by the program and not listed). Works for any open image; non-FITS images simply have no cards yet.", json!({}), &[]),
        f("modify_fits_header", "Set, add or delete FITS header cards of the current image. Values keep their JSON type: string, number or boolean. COMMENT and HISTORY cards are appended. The edited header is written the next time the image is saved as FITS.",
          json!({
              "set": {"type": "array", "items": {"type": "object", "properties": {"key": {"type": "string"}, "value": {}, "comment": {"type": "string"}}, "required": ["key", "value"]}},
              "delete": {"type": "array", "items": {"type": "string"}}
          }), &[]),
        f("list_masks", "All masks with layers, refinement and the adjustment slots they drive.", json!({}), &[]),
        f("create_mask", "Create a mask from layers and optionally assign it to adjustment slots. Mask value 255 = adjustment fully applied.",
          json!({
              "name": {"type": "string"},
              "layers": {"type": "array", "items": layer_schema()},
              "refine": refine_schema(),
              "assign_to": {"type": "array", "items": {"type": "string", "enum": SLOT_NAMES}, "description": "Adjustment slots that should use this mask"}
          }), &["name", "layers"]),
        f("update_mask", "Change a mask: rename, enable / disable, replace all layers (`layers`), append layers (`add_layers`) or adjust refinement.",
          json!({
              "mask_id": {"type": "integer"},
              "name": {"type": "string"},
              "enabled": {"type": "boolean"},
              "layers": {"type": "array", "items": layer_schema()},
              "add_layers": {"type": "array", "items": layer_schema()},
              "refine": refine_schema()
          }), &["mask_id"]),
        f("assign_mask", "Make an adjustment slot use a mask, or clear it.",
          json!({"slot": {"type": "string", "enum": SLOT_NAMES}, "mask_id": {"type": ["integer", "null"], "description": "null clears the slot"}}), &["slot"]),
        f("preview_mask", "Show a mask on the image in the app (and select it in the Masks card).",
          json!({"mask_id": {"type": "integer"}, "mode": {"type": "string", "enum": ["off", "red", "gray"]}}), &["mask_id", "mode"]),
        f("delete_mask", "Delete a mask; slots that used it go back to applying everywhere.", json!({"mask_id": {"type": "integer"}}), &["mask_id"])
    ])
}

/// Text for the Allow / Deny prompt, for tools that overwrite or discard something.
pub fn approval(s: &App, name: &str, args: &Value) -> Option<String> {
    match name {
        "open_image" if s.doc.borrow().is_some() => Some(format!(
            "Open {}? The current image is replaced; unsaved pixel edits (crop, hot pixels, …) are lost.",
            args["path"].as_str().unwrap_or("?")
        )),
        "modify_fits_header" => {
            let n = |k: &str| args[k].as_array().map_or(0, Vec::len);
            Some(format!("Edit the FITS header: {} to set, {} to delete.", n("set"), n("delete")))
        }
        "delete_mask" => {
            let id = args["mask_id"].as_u64().unwrap_or(u64::MAX) as u32;
            let label = s.bank.borrow().def(id).map_or("?".to_owned(), |d| d.name.clone());
            Some(format!("Delete mask “{label}”?"))
        }
        _ => None,
    }
}

// ---------------------------------------------------------------- helpers

fn doc(s: &App) -> Result<Arc<Doc>, String> {
    s.doc.borrow().clone().ok_or_else(|| "no image is open; use open_image first".to_owned())
}

fn num(v: &Value, key: &str) -> Option<f32> {
    v.get(key)?.as_f64().map(|x| x as f32)
}

fn nums<const N: usize>(v: &Value) -> Option<[f32; N]> {
    let a = v.as_array()?;
    (a.len() == N).then(|| ()).and_then(|_| {
        let mut out = [0.0; N];
        for (o, x) in out.iter_mut().zip(a) {
            *o = x.as_f64()? as f32;
        }
        Some(out)
    })
}

fn unit(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}

fn pt(p: [f32; 2]) -> [f32; 2] {
    p.map(unit)
}

fn slot_index(name: &str) -> Result<usize, String> {
    let want = name.trim().to_lowercase();
    SLOT_NAMES.iter().position(|n| n.to_lowercase() == want).ok_or_else(|| format!("unknown slot '{name}'; valid: {}", SLOT_NAMES.join(", ")))
}

fn layer_from_json(v: &Value) -> Result<Layer, String> {
    let kind = v["type"].as_str().ok_or("a layer needs a 'type'")?.to_lowercase();
    let index = match kind.as_str() {
        "color" => 0,
        "saturation" => 1,
        "brightness" => 2,
        "luminance" => 3,
        "brush" => 4,
        "ellipse" => 5,
        "rect" | "rectangle" => 6,
        "linear" => 7,
        "radial" => 8,
        other => return Err(format!("unknown layer type '{other}'")),
    };
    let mut shape = Shape::default_for(index);
    match &mut shape {
        Shape::Color { rgb, tol, soft } => {
            if let Some(c) = v.get("rgb").and_then(nums::<3>) {
                *rgb = c.map(unit);
            }
            *tol = num(v, "tolerance").map_or(*tol, unit);
            *soft = num(v, "softness").map_or(*soft, unit);
        }
        Shape::Saturation { lo, hi, soft } | Shape::Brightness { lo, hi, soft } | Shape::Luminance { lo, hi, soft } => {
            let (a, b) = (num(v, "lo").map_or(*lo, unit), num(v, "hi").map_or(*hi, unit));
            (*lo, *hi) = (a.min(b), a.max(b));
            *soft = num(v, "softness").map_or(*soft, unit);
        }
        Shape::Brush { strokes } => {
            let mut total = 0;
            for st in v.get("strokes").and_then(Value::as_array).into_iter().flatten() {
                let pts: Vec<[f32; 2]> = st.get("pts").and_then(Value::as_array).into_iter().flatten().filter_map(nums::<2>).map(pt).collect();
                total += pts.len();
                if pts.is_empty() || total > 20_000 {
                    return Err("brush strokes need 1..20000 points [x,y] in total".into());
                }
                strokes.push(Stroke {
                    pts,
                    radius: num(st, "radius").unwrap_or(0.01).clamp(0.0005, 0.5),
                    hardness: num(st, "hardness").map_or(0.5, unit),
                    erase: st["erase"].as_bool().unwrap_or(false),
                });
            }
        }
        Shape::Ellipse { c, r } => {
            if let Some(p) = v.get("center").and_then(nums::<2>) {
                *c = pt(p);
            }
            if let Some(p) = v.get("radius").and_then(nums::<2>) {
                *r = p.map(|x| x.clamp(0.002, 1.0));
            }
        }
        Shape::Rect { a, b } => {
            *a = v.get("a").and_then(nums::<2>).map_or(*a, pt);
            *b = v.get("b").and_then(nums::<2>).map_or(*b, pt);
            let (p, q) = (*a, *b);
            *a = [p[0].min(q[0]), p[1].min(q[1])];
            *b = [p[0].max(q[0]), p[1].max(q[1])];
        }
        Shape::Linear { a, b } => {
            *a = v.get("a").and_then(nums::<2>).map_or(*a, pt);
            *b = v.get("b").and_then(nums::<2>).map_or(*b, pt);
        }
        Shape::Radial { c, r } => {
            if let Some(p) = v.get("center").and_then(nums::<2>) {
                *c = pt(p);
            }
            if let Some(x) = v.get("radius").and_then(Value::as_f64) {
                *r = (x as f32).clamp(0.002, 2.0);
            }
        }
    }
    let op = match v["op"].as_str().unwrap_or("add") {
        "add" => Combine::Add,
        "subtract" => Combine::Subtract,
        "intersect" => Combine::Intersect,
        other => return Err(format!("unknown op '{other}'")),
    };
    Ok(Layer { shape, op, on: v["on"].as_bool().unwrap_or(true), invert: v["invert"].as_bool().unwrap_or(false) })
}

fn layers_from_json(v: &Value) -> Result<Vec<Layer>, String> {
    v.as_array().ok_or("'layers' must be an array")?.iter().map(layer_from_json).collect()
}

fn round(x: f32) -> f64 {
    (x as f64 * 1000.0).round() / 1000.0
}

fn layer_to_json(l: &Layer) -> Value {
    let mut o = match &l.shape {
        Shape::Color { rgb, tol, soft } => json!({"type": "color", "rgb": rgb.map(round), "tolerance": round(*tol), "softness": round(*soft)}),
        Shape::Saturation { lo, hi, soft } => json!({"type": "saturation", "lo": round(*lo), "hi": round(*hi), "softness": round(*soft)}),
        Shape::Brightness { lo, hi, soft } => json!({"type": "brightness", "lo": round(*lo), "hi": round(*hi), "softness": round(*soft)}),
        Shape::Luminance { lo, hi, soft } => json!({"type": "luminance", "lo": round(*lo), "hi": round(*hi), "softness": round(*soft)}),
        Shape::Brush { strokes } => json!({"type": "brush", "strokes": strokes.len(), "points": strokes.iter().map(|s| s.pts.len()).sum::<usize>()}),
        Shape::Ellipse { c, r } => json!({"type": "ellipse", "center": c.map(round), "radius": r.map(round)}),
        Shape::Rect { a, b } => json!({"type": "rect", "a": a.map(round), "b": b.map(round)}),
        Shape::Linear { a, b } => json!({"type": "linear", "a": a.map(round), "b": b.map(round)}),
        Shape::Radial { c, r } => json!({"type": "radial", "center": c.map(round), "radius": round(*r)}),
    };
    o["op"] = json!(format!("{:?}", l.op).to_lowercase());
    o["invert"] = json!(l.invert);
    o["on"] = json!(l.on);
    o
}

fn patch_refine(r: &mut Refine, v: &Value) {
    let set = |dst: &mut f32, key: &str, lo: f32, hi: f32| {
        if let Some(x) = num(v, key) {
            *dst = x.clamp(lo, hi);
        }
    };
    set(&mut r.grow, "grow", -100.0, 100.0);
    set(&mut r.smooth, "smooth", 0.0, 50.0);
    set(&mut r.edge, "edge", 0.0, 1.0);
    set(&mut r.edge_r, "edge_radius", 1.0, 100.0);
    set(&mut r.contrast, "contrast", -1.0, 1.0);
    set(&mut r.feather, "feather", 0.0, 300.0);
    if let Some(b) = v["invert"].as_bool() {
        r.invert = b;
    }
}

fn mask_json(bank: &Bank, d: &MaskDef) -> Value {
    let r = &d.refine;
    json!({
        "id": d.id, "name": d.name, "enabled": d.enabled,
        "layers": d.layers.iter().map(layer_to_json).collect::<Vec<_>>(),
        "refine": {"grow": r.grow, "smooth": r.smooth, "edge": r.edge, "edge_radius": r.edge_r, "contrast": r.contrast, "invert": r.invert, "feather": r.feather},
        "used_by": bank.used_by(d.id),
    })
}

fn pretty(v: &Value) -> String {
    serde_json::to_string_pretty(v).unwrap_or_default()
}

fn mask_id(s: &App, args: &Value) -> Result<u32, String> {
    let id = args["mask_id"].as_u64().ok_or("'mask_id' is required")? as u32;
    s.bank.borrow().def(id).map(|d| d.id).ok_or_else(|| format!("no mask with id {id}; see list_masks"))
}

/// Edits the bank, selects `id` in the editor and rebuilds the editor from the bank.
fn commit(s: &App, id: Option<u32>, f: impl FnOnce(&mut Bank)) {
    maskui::change(s, f);
    if let Some(id) = id {
        s.edit_mask.set(Some(id));
        s.sel_layer.set(None);
    }
    maskui::rebuild(s);
    panel::suggest(s, panel::MASKS);
}

fn expand(path: &str) -> PathBuf {
    match path.strip_prefix("~/") {
        Some(rest) => gtk::glib::home_dir().join(rest),
        None => PathBuf::from(path),
    }
}

fn is_image(p: &std::path::Path) -> bool {
    p.extension().and_then(|e| e.to_str()).is_some_and(|e| IMAGE_EXT.contains(&e.to_lowercase().as_str()))
}

fn app_state(s: &App) -> Value {
    let bank = s.bank.borrow().clone();
    let image = s.doc.borrow().as_ref().map(|d| {
        json!({"path": s.path.borrow().display().to_string(), "width": d.full.w, "height": d.full.h, "loaded_from_fits": d.meta.fits, "header_cards": d.meta.cards().len()})
    });
    let display = s.controls.borrow().as_ref().map(|c| json!({"auto_stretch": c.stretch.is_active(), "linked_channels": c.linked.is_active(), "show_original": c.original.is_active()}));
    json!({
        "image": image, "display": display,
        "masks": bank.defs.iter().map(|d| json!({"id": d.id, "name": d.name, "enabled": d.enabled, "layers": d.layers.len(), "used_by": bank.used_by(d.id)})).collect::<Vec<_>>(),
        "selected_mask": s.edit_mask.get(),
    })
}

fn base64(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            out.push(if i <= c.len() { T[(n >> (18 - 6 * i) & 63) as usize] as char } else { '=' });
        }
    }
    out
}

// ---------------------------------------------------------------- execution

pub fn run(s: &App, name: &str, args: Value, reply: Reply) {
    let text = |r: Result<Value, String>| Ok(Out::Text(pretty(&r?)));
    match name {
        "open_image" => {
            let Some(path) = args["path"].as_str().map(expand) else { return reply(Err("'path' is required".into())) };
            if !path.is_file() || !is_image(&path) {
                return reply(Err(format!("{} is not an existing FITS / TIFF / PNG / JPEG file", path.display())));
            }
            crate::open_path_then(s, path, move |s, r| reply(r.map(|()| Out::Text(pretty(&app_state(s))))));
        }
        "view_image" => view_image(s, &args, reply),
        _ => reply(match name {
            "get_app_state" => text(Ok(app_state(s))),
            "list_images" => text(list_images(s, &args)),
            "image_stats" => text(image_stats(s)),
            "read_fits_header" => text(read_header(s)),
            "modify_fits_header" => text(modify_header(s, &args)),
            "list_masks" => text(Ok({
                let bank = s.bank.borrow().clone();
                json!({"masks": bank.defs.iter().map(|d| mask_json(&bank, d)).collect::<Vec<_>>(), "slots": SLOT_NAMES})
            })),
            "create_mask" => text(create_mask(s, &args)),
            "update_mask" => text(update_mask(s, &args)),
            "assign_mask" => text(assign_mask(s, &args)),
            "preview_mask" => text(preview_mask(s, &args)),
            "delete_mask" => text(delete_mask(s, &args)),
            other => Err(format!("unknown tool '{other}'")),
        }),
    }
}

fn list_images(s: &App, args: &Value) -> Result<Value, String> {
    let dir = match args["directory"].as_str() {
        Some(d) => expand(d),
        None => s.path.borrow().parent().filter(|p| p.is_dir()).map_or_else(gtk::glib::home_dir, PathBuf::from),
    };
    let mut dirs = Vec::new();
    let mut files = Vec::new();
    for e in std::fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?.flatten() {
        let p = e.path();
        let name = e.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        if p.is_dir() {
            dirs.push(format!("{name}/"));
        } else if is_image(&p) {
            let mb = e.metadata().map_or(0.0, |m| m.len() as f64 / 1e6);
            files.push(json!({"name": name, "size_mb": (mb * 10.0).round() / 10.0}));
        }
    }
    dirs.sort();
    files.sort_by_key(|f| f["name"].as_str().unwrap_or("").to_lowercase());
    files.truncate(300);
    Ok(json!({"directory": dir.display().to_string(), "folders": dirs, "images": files}))
}

fn image_stats(s: &App) -> Result<Value, String> {
    let d = doc(s)?;
    let step = (d.proxy.px.len() / 200_000).max(1);
    let mut channels = serde_json::Map::new();
    for (c, name) in ["R", "G", "B"].iter().enumerate() {
        let mut v: Vec<f32> = d.proxy.px.iter().step_by(step).map(|p| p[c]).collect();
        v.sort_by(f32::total_cmp);
        let at = |q: f32| v[((v.len() - 1) as f32 * q) as usize];
        let med = at(0.5);
        let mut dev: Vec<f32> = v.iter().map(|x| (x - med).abs()).collect();
        dev.sort_by(f32::total_cmp);
        channels.insert((*name).into(), json!({
            "min": round(at(0.0)), "median": round(med), "mean": round(v.iter().sum::<f32>() / v.len() as f32),
            "p99": round(at(0.99)), "max": round(at(1.0)), "mad": round(dev[dev.len() / 2]),
        }));
    }
    Ok(json!({"width": d.full.w, "height": d.full.h, "values": "linear 0..1, no display stretch", "channels": channels}))
}

fn read_header(s: &App) -> Result<Value, String> {
    let d = doc(s)?;
    let cards = d.meta.cards();
    Ok(json!({
        "source_is_fits": d.meta.fits, "width": d.full.w, "height": d.full.h,
        "note": "Structural keywords (SIMPLE, BITPIX, NAXIS*, BZERO, BSCALE, EXTEND, BLANK) are written by the program and not listed.",
        "cards": cards.iter().map(|c| fitshdr::describe(c)).collect::<Vec<_>>(),
    }))
}

fn modify_header(s: &App, args: &Value) -> Result<Value, String> {
    let d = doc(s)?;
    let mut set = Vec::new();
    for e in args["set"].as_array().into_iter().flatten() {
        let key = e["key"].as_str().ok_or("each 'set' entry needs a 'key'")?;
        let value = e.get("value").cloned().ok_or_else(|| format!("{key}: 'value' is required"))?;
        set.push((key.to_owned(), value, e["comment"].as_str().map(str::to_owned)));
    }
    let delete: Vec<String> = args["delete"].as_array().into_iter().flatten().filter_map(|v| v.as_str().map(str::to_owned)).collect();
    if set.is_empty() && delete.is_empty() {
        return Err("nothing to do: give 'set' and / or 'delete'".into());
    }
    let mut cards = d.meta.cards();
    let log = fitshdr::apply(&mut cards, &set, &delete)?;
    d.meta.set_cards(cards.clone());
    Ok(json!({"changes": log, "cards_now": cards.len(), "note": "Kept in memory; written when the image is saved as FITS."}))
}

fn create_mask(s: &App, args: &Value) -> Result<Value, String> {
    let name = args["name"].as_str().unwrap_or("Mask").trim();
    let mut def = MaskDef::new(if name.is_empty() { "Mask" } else { name });
    def.layers = layers_from_json(args.get("layers").ok_or("'layers' is required")?)?;
    if let Some(r) = args.get("refine") {
        patch_refine(&mut def.refine, r);
    }
    let slots = args["assign_to"].as_array().into_iter().flatten().filter_map(Value::as_str).map(slot_index).collect::<Result<Vec<_>, _>>()?;
    let mut id = 0;
    commit(s, None, |b| {
        id = b.add(def);
        slots.iter().for_each(|&i| b.slots[i] = Some(id));
    });
    s.edit_mask.set(Some(id));
    maskui::rebuild(s);
    let bank = s.bank.borrow().clone();
    Ok(bank.def(id).map(|d| mask_json(&bank, d)).unwrap_or_default())
}

fn update_mask(s: &App, args: &Value) -> Result<Value, String> {
    let id = mask_id(s, args)?;
    let replace = args.get("layers").map(layers_from_json).transpose()?;
    let extra = args.get("add_layers").map(layers_from_json).transpose()?;
    let (name, enabled, refine) = (args["name"].as_str().map(str::to_owned), args["enabled"].as_bool(), args.get("refine").cloned());
    commit(s, Some(id), move |b| {
        if let Some(d) = b.def_mut(id) {
            if let Some(n) = name {
                d.name = n;
            }
            if let Some(e) = enabled {
                d.enabled = e;
            }
            if let Some(l) = replace {
                d.layers = l;
            }
            d.layers.extend(extra.into_iter().flatten());
            if let Some(r) = refine {
                patch_refine(&mut d.refine, &r);
            }
            d.rev += 1;
        }
    });
    let bank = s.bank.borrow().clone();
    Ok(bank.def(id).map(|d| mask_json(&bank, d)).unwrap_or_default())
}

fn assign_mask(s: &App, args: &Value) -> Result<Value, String> {
    let slot = slot_index(args["slot"].as_str().ok_or("'slot' is required")?)?;
    let id = if args["mask_id"].is_null() { None } else { Some(mask_id(s, args)?) };
    commit(s, id, move |b| b.slots[slot] = id);
    Ok(json!({"slot": SLOT_NAMES[slot], "mask_id": id}))
}

fn preview_mask(s: &App, args: &Value) -> Result<Value, String> {
    let id = mask_id(s, args)?;
    let mode = match args["mode"].as_str().unwrap_or("red") {
        "off" => Preview::Off,
        "gray" => Preview::Gray,
        _ => Preview::Red,
    };
    s.edit_mask.set(Some(id));
    maskui::rebuild(s);
    maskui::set_preview(s, mode);
    panel::suggest(s, panel::MASKS);
    Ok(json!({"previewing": id, "mode": format!("{mode:?}")}))
}

fn delete_mask(s: &App, args: &Value) -> Result<Value, String> {
    let id = mask_id(s, args)?;
    commit(s, None, move |b| b.remove(id));
    if s.edit_mask.get() == Some(id) {
        s.edit_mask.set(None);
    }
    maskui::rebuild(s);
    Ok(json!({"deleted": id}))
}

/// Preview-size picture (auto-stretched, optional mask overlay) as a small JPEG.
fn view_image(s: &App, args: &Value, reply: Reply) {
    let Some((key, st, d)) = crate::current(s) else { return reply(Err("no image is open; use open_image first".into())) };
    let mask_id = match args.get("mask_id").filter(|v| !v.is_null()) {
        Some(_) => match mask_id(s, args) {
            Ok(id) => Some(id),
            Err(e) => return reply(Err(e)),
        },
        None => None,
    };
    let mode = if args["overlay"].as_str() == Some("gray") { Preview::Gray } else { Preview::Red };
    let size = args["size"].as_u64().unwrap_or(900).clamp(256, 1280) as usize;
    let (bank, cache) = (s.bank.borrow().clone(), s.cache.clone());
    ui::background(
        move || -> Result<Out, String> {
            let show = d.stretch[1];
            let mut img = d.proxy.crop(0, 0, d.proxy.w, d.proxy.h);
            img.px.iter_mut().for_each(|p| *p = [0, 1, 2].map(|c| show.apply(c, p[c])));
            if let Some(id) = mask_id {
                let src = crate::mask_source(&d, true, &key, st);
                if let Some(m) = mask::mask_for(&bank, id, &src, &cache, true) {
                    mask::overlay(&mut img, &m, mode);
                }
            }
            let f = img.w.max(img.h).div_ceil(size).max(1);
            let img = if f > 1 { img.downscale(f) } else { img };
            let raw: Vec<u8> = img.px.iter().flat_map(|p| p.map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8)).collect();
            let mut jpeg = Vec::new();
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 82)
                .encode(&raw, img.w as u32, img.h as u32, image::ExtendedColorType::Rgb8)
                .map_err(|e| e.to_string())?;
            Ok(Out::Image(
                format!("Picture attached: {}x{} px, auto-stretched for visibility{}. Coordinates for masks are fractions of width and height, (0,0) = top-left.", img.w, img.h, if mask_id.is_some() { ", mask overlaid" } else { "" }),
                base64(&jpeg),
            ))
        },
        reply,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_matches_reference() {
        assert_eq!(base64(b"Man"), "TWFu");
        assert_eq!(base64(b"Ma"), "TWE=");
        assert_eq!(base64(b"M"), "TQ==");
    }

    #[test]
    fn layers_round_trip_and_validate() {
        let l = layer_from_json(&json!({"type": "luminance", "lo": 0.9, "hi": 0.2, "op": "subtract"})).unwrap();
        let j = layer_to_json(&l);
        assert_eq!((j["lo"].as_f64(), j["hi"].as_f64(), j["op"].as_str()), (Some(0.2), Some(0.9), Some("subtract")));
        assert!(layer_from_json(&json!({"type": "blob"})).is_err());
        assert!(layer_from_json(&json!({"type": "brush", "strokes": [{"pts": []}]})).is_err());
    }
}
