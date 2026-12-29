//! Non-destructive masks, independent of the GUI so other tools can reuse them.
//!
//! * A `MaskDef` is a small description: layers (colour / saturation / brightness /
//!   luminance ranges, brush strokes, shapes, gradients), a combine operator per layer
//!   and a refinement chain. Geometry is stored in normalised (0..1) image coordinates
//!   and radii are fractions of the long side, so one definition renders at any
//!   resolution (proxy preview or full-resolution export).
//! * Rendered masks are 8-bit (`Mask`), never f32, and live in a bounded LRU `Cache`
//!   keyed by (mask id, mask revision, source tag, size).
//! * Pixel radii (grow, smooth, feather, edge radius) are given in full-resolution
//!   pixels and divided by the preview reduction factor when rendering a proxy.
//! * Automatic selections read the image as `develop` sees it before any Develop
//!   adjustment (only the display stretch applied), never the adjusted result.
use crate::processing::{Img, Stretch};
use rayon::prelude::*;
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
};

/// Adjustment slots that can carry a mask: the thirteen Develop sliders, then Levels, Curves,
/// Color Mixer, Local Contrast.
pub const SLOTS: usize = 17;
pub const SLOT_NAMES: [&str; SLOTS] = [
    "Exposure", "Contrast", "Highlights", "Shadows", "Whites", "Blacks", "Temperature", "Tint", "Vibrance",
    "Saturation", "Texture", "Clarity", "Dehaze", "Levels", "Curves", "Color Mixer", "Local Contrast",
];
pub const TEXTURE: usize = 10;
pub const CLARITY: usize = 11;
pub const DEHAZE: usize = 12;
pub const LEVELS: usize = 13;
pub const CURVES: usize = 14;
pub const MIXER: usize = 15;
pub const LOCAL_CONTRAST: usize = 16;

pub type MaskId = u32;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Combine {
    Add,
    Subtract,
    Intersect,
}

/// One brush or eraser stroke. Points are normalised to the image, `radius` to the long side.
#[derive(Clone, PartialEq)]
pub struct Stroke {
    pub pts: Vec<[f32; 2]>,
    pub radius: f32,
    pub hardness: f32,
    pub erase: bool,
}

#[derive(Clone, PartialEq)]
pub enum Shape {
    /// Reference colour (as displayed, 0..1), tolerance 0..1 of the RGB cube diagonal.
    Color { rgb: [f32; 3], tol: f32, soft: f32 },
    Saturation { lo: f32, hi: f32, soft: f32 },
    /// HSV value (max channel).
    Brightness { lo: f32, hi: f32, soft: f32 },
    Luminance { lo: f32, hi: f32, soft: f32 },
    Brush { strokes: Vec<Stroke> },
    /// Centre and radii as fractions of width / height.
    Ellipse { c: [f32; 2], r: [f32; 2] },
    Rect { a: [f32; 2], b: [f32; 2] },
    /// 1 at `a`, 0 at `b`.
    Linear { a: [f32; 2], b: [f32; 2] },
    /// `r` as a fraction of the long side.
    Radial { c: [f32; 2], r: f32 },
}

pub const KINDS: [&str; 9] =
    ["Color", "Saturation", "Brightness", "Luminance", "Brush", "Ellipse", "Rectangle", "Linear gradient", "Radial gradient"];

impl Shape {
    pub fn default_for(kind: usize) -> Shape {
        match kind {
            0 => Shape::Color { rgb: [0.5; 3], tol: 0.2, soft: 0.5 },
            1 => Shape::Saturation { lo: 0.4, hi: 1.0, soft: 0.3 },
            2 => Shape::Brightness { lo: 0.5, hi: 1.0, soft: 0.3 },
            3 => Shape::Luminance { lo: 0.5, hi: 1.0, soft: 0.3 },
            4 => Shape::Brush { strokes: vec![] },
            5 => Shape::Ellipse { c: [0.5, 0.5], r: [0.3, 0.3] },
            6 => Shape::Rect { a: [0.2, 0.2], b: [0.8, 0.8] },
            7 => Shape::Linear { a: [0.5, 0.2], b: [0.5, 0.8] },
            _ => Shape::Radial { c: [0.5, 0.5], r: 0.4 },
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Shape::Color { .. } => KINDS[0],
            Shape::Saturation { .. } => KINDS[1],
            Shape::Brightness { .. } => KINDS[2],
            Shape::Luminance { .. } => KINDS[3],
            Shape::Brush { .. } => KINDS[4],
            Shape::Ellipse { .. } => KINDS[5],
            Shape::Rect { .. } => KINDS[6],
            Shape::Linear { .. } => KINDS[7],
            Shape::Radial { .. } => KINDS[8],
        }
    }
}

#[derive(Clone, PartialEq)]
pub struct Layer {
    pub shape: Shape,
    pub op: Combine,
    pub on: bool,
    pub invert: bool,
}

impl Layer {
    pub fn new(shape: Shape) -> Self {
        Layer { shape, op: Combine::Add, on: true, invert: false }
    }
}

/// Refinement chain, applied in this order: grow/shrink, smooth, edge-aware,
/// contrast, invert, feather. Lengths are full-resolution pixels.
#[derive(Clone, PartialEq)]
pub struct Refine {
    /// > 0 grows, < 0 shrinks.
    pub grow: f32,
    pub smooth: f32,
    /// Edge-aware strength 0..1 (guided filter on the image luminance).
    pub edge: f32,
    pub edge_r: f32,
    /// -1..1
    pub contrast: f32,
    pub invert: bool,
    pub feather: f32,
}

impl Default for Refine {
    fn default() -> Self {
        Refine { grow: 0.0, smooth: 0.0, edge: 0.0, edge_r: 16.0, contrast: 0.0, invert: false, feather: 0.0 }
    }
}

#[derive(Clone)]
pub struct MaskDef {
    pub id: MaskId,
    pub name: String,
    pub enabled: bool,
    pub layers: Vec<Layer>,
    pub refine: Refine,
    /// Bumped on every change of this mask; part of the cache key.
    pub rev: u64,
}

impl MaskDef {
    pub fn new(name: impl Into<String>) -> Self {
        MaskDef { id: 0, name: name.into(), enabled: true, layers: vec![], refine: Refine::default(), rev: 0 }
    }
}

/// All masks plus which mask each adjustment slot uses (one mask can serve several slots).
#[derive(Clone, Default)]
pub struct Bank {
    pub defs: Vec<MaskDef>,
    pub slots: [Option<MaskId>; SLOTS],
    /// Bumped on any change that can alter a rendered image; part of the render key.
    pub rev: u64,
    next: MaskId,
}

impl Bank {
    pub fn def(&self, id: MaskId) -> Option<&MaskDef> {
        self.defs.iter().find(|d| d.id == id)
    }

    pub fn def_mut(&mut self, id: MaskId) -> Option<&mut MaskDef> {
        self.defs.iter_mut().find(|d| d.id == id)
    }

    pub fn add(&mut self, mut d: MaskDef) -> MaskId {
        d.id = self.next;
        self.next += 1;
        let id = d.id;
        self.defs.push(d);
        self.rev += 1;
        id
    }

    pub fn remove(&mut self, id: MaskId) {
        self.defs.retain(|d| d.id != id);
        for s in self.slots.iter_mut().filter(|s| **s == Some(id)) {
            *s = None;
        }
        self.rev += 1;
    }

    pub fn used_by(&self, id: MaskId) -> Vec<&'static str> {
        SLOT_NAMES.iter().zip(&self.slots).filter(|(_, s)| **s == Some(id)).map(|(n, _)| *n).collect()
    }
}

/// 8-bit mask: 0 = adjustment off, 255 = fully applied.
pub struct Mask {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

/// A mask seen through an image region: pixel (x, y) of the image is
/// `data[(y0 + y) * stride + x0 + x]`.
#[derive(Clone, Copy)]
pub struct View<'a> {
    pub data: &'a [u8],
    pub stride: usize,
    pub x0: usize,
    pub y0: usize,
}

/// The image masks are computed from, as `develop` sees it before adjusting.
pub struct Source<'a> {
    pub img: &'a Img,
    /// Display stretch that `develop` applies first.
    pub st: Stretch,
    /// Identifies the document and stretch variant (cache key).
    pub tag: u64,
    /// Preview reduction: pixel radii are divided by this.
    pub factor: usize,
}

#[derive(Clone, Copy, PartialEq, Default, Debug)]
pub enum Preview {
    #[default]
    Off,
    Red,
    Gray,
}

/// Which mask is previewed on the image, and how. Part of the render key.
#[derive(Clone, Copy, PartialEq, Default)]
pub struct Overlay {
    pub mode: Preview,
    pub mask: MaskId,
}

// ---------------------------------------------------------------- cache

#[derive(Clone, Copy, PartialEq, Eq)]
struct CKey {
    id: MaskId,
    rev: u64,
    src: u64,
    w: usize,
    h: usize,
}

const CACHE_LIMIT: usize = 512 << 20;

/// Bounded LRU of rendered masks. Stale revisions of a mask are dropped on insert.
#[derive(Default)]
pub struct Cache {
    items: Vec<(CKey, Arc<Mask>)>,
    bytes: usize,
}

impl Cache {
    fn get(&mut self, k: CKey) -> Option<Arc<Mask>> {
        let i = self.items.iter().position(|(c, _)| *c == k)?;
        let item = self.items.remove(i);
        let m = item.1.clone();
        self.items.push(item);
        Some(m)
    }

    fn put(&mut self, k: CKey, m: Arc<Mask>) {
        self.items.retain(|(c, _)| !(c.id == k.id && c.rev != k.rev));
        self.items.retain(|(c, _)| *c != k);
        self.items.push((k, m));
        self.bytes = self.items.iter().map(|(_, m)| m.data.len()).sum();
        while self.bytes > CACHE_LIMIT && self.items.len() > 1 {
            let (_, old) = self.items.remove(0);
            self.bytes -= old.data.len();
        }
    }

    pub fn clear(&mut self) {
        self.items.clear();
        self.bytes = 0;
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.items.len()
    }
}

/// Rendered mask for `id`; computes and caches it unless `build` is false.
pub fn mask_for(bank: &Bank, id: MaskId, src: &Source, cache: &Mutex<Cache>, build: bool) -> Option<Arc<Mask>> {
    let def = bank.def(id)?;
    let key = CKey { id, rev: def.rev, src: src.tag, w: src.img.w, h: src.img.h };
    if let Some(m) = cache.lock().ok()?.get(key) {
        return Some(m);
    }
    if !build {
        return None;
    }
    let m = Arc::new(compute(def, src));
    if let Ok(mut c) = cache.lock() {
        c.put(key, m.clone());
    }
    Some(m)
}

/// The masks of all slots for one render.
pub struct Resolved {
    slots: [Option<Arc<Mask>>; SLOTS],
}

impl Resolved {
    pub fn views(&self, x0: usize, y0: usize) -> [Option<View<'_>>; SLOTS] {
        let mut out = [None; SLOTS];
        for (o, m) in out.iter_mut().zip(&self.slots) {
            *o = m.as_ref().map(|m| View { data: &m.data, stride: m.w, x0, y0 });
        }
        out
    }
}

fn collect(bank: &Bank, src: &Source, cache: &Mutex<Cache>, build: bool) -> Option<Resolved> {
    let mut slots: [Option<Arc<Mask>>; SLOTS] = Default::default();
    for (k, id) in bank.slots.iter().enumerate() {
        let Some(id) = id else { continue };
        if !bank.def(*id).is_some_and(|d| d.enabled) {
            continue;
        }
        slots[k] = Some(mask_for(bank, *id, src, cache, build)?);
    }
    Some(Resolved { slots })
}

/// Builds (or fetches) every mask in use.
pub fn resolve(bank: &Bank, src: &Source, cache: &Mutex<Cache>) -> Resolved {
    collect(bank, src, cache, true).unwrap_or(Resolved { slots: Default::default() })
}

/// Only what is already cached; `None` if something is missing.
pub fn peek(bank: &Bank, src: &Source, cache: &Mutex<Cache>) -> Option<Resolved> {
    collect(bank, src, cache, false)
}

// ---------------------------------------------------------------- rendering

pub fn compute(def: &MaskDef, src: &Source) -> Mask {
    let (w, h) = (src.img.w, src.img.h);
    let mut acc: Option<Vec<u8>> = None;
    for l in def.layers.iter().filter(|l| l.on) {
        let mut layer = raster(&l.shape, src);
        if l.invert {
            layer.par_iter_mut().for_each(|v| *v = 255 - *v);
        }
        match acc.as_mut() {
            None => acc = Some(layer), // the first layer is the base whatever its operator
            Some(a) => a.par_iter_mut().zip(&layer).for_each(|(a, &b)| *a = combine(l.op, *a, b)),
        }
    }
    // No active layer: nothing is excluded.
    let mut data = acc.unwrap_or_else(|| vec![255; w * h]);
    refine(&mut data, w, h, &def.refine, src);
    Mask { w, h, data }
}

fn combine(op: Combine, a: u8, b: u8) -> u8 {
    match op {
        Combine::Add => a.max(b),
        Combine::Subtract => ((a as u16 * (255 - b as u16) + 127) / 255) as u8,
        Combine::Intersect => a.min(b),
    }
}

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 1 inside [lo, hi], fading out over `soft` (0..1) of the unit range around each edge.
fn band(x: f32, lo: f32, hi: f32, soft: f32) -> f32 {
    let e = (soft * 0.5).max(0.0025);
    smooth((x - (lo - e)) / (2.0 * e)) * smooth(((hi + e) - x) / (2.0 * e))
}

fn feature(src: &Source, f: impl Fn([f32; 3]) -> f32 + Sync) -> Vec<u8> {
    src.img
        .px
        .par_iter()
        .map(|p| {
            let v = [src.st.apply(0, p[0]), src.st.apply(1, p[1]), src.st.apply(2, p[2])];
            (f(v).clamp(0.0, 1.0) * 255.0 + 0.5) as u8
        })
        .collect()
}

fn raster(shape: &Shape, src: &Source) -> Vec<u8> {
    let (w, h) = (src.img.w, src.img.h);
    let (fw, fh) = (w as f32, h as f32);
    let px = |i: usize| ((i % w) as f32 + 0.5, (i / w) as f32 + 0.5);
    let gen = |f: &(dyn Fn(f32, f32) -> f32 + Sync)| -> Vec<u8> {
        (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (x, y) = px(i);
                (f(x, y).clamp(0.0, 1.0) * 255.0 + 0.5) as u8
            })
            .collect()
    };
    match shape {
        Shape::Color { rgb, tol, soft } => {
            let (rgb, tol, soft) = (*rgb, *tol, *soft);
            feature(src, move |v| {
                let d = ((v[0] - rgb[0]).powi(2) + (v[1] - rgb[1]).powi(2) + (v[2] - rgb[2]).powi(2)).sqrt() / 3f32.sqrt();
                smooth((tol - d) / (tol * soft).max(0.002))
            })
        }
        Shape::Saturation { lo, hi, soft } => {
            let (lo, hi, soft) = (*lo, *hi, *soft);
            feature(src, move |v| {
                let (mx, mn) = (v[0].max(v[1]).max(v[2]), v[0].min(v[1]).min(v[2]));
                band(if mx > 0.0 { (mx - mn) / mx } else { 0.0 }, lo, hi, soft)
            })
        }
        Shape::Brightness { lo, hi, soft } => {
            let (lo, hi, soft) = (*lo, *hi, *soft);
            feature(src, move |v| band(v[0].max(v[1]).max(v[2]), lo, hi, soft))
        }
        Shape::Luminance { lo, hi, soft } => {
            let (lo, hi, soft) = (*lo, *hi, *soft);
            feature(src, move |v| band(0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2], lo, hi, soft))
        }
        Shape::Brush { strokes } => paint(strokes, w, h),
        Shape::Ellipse { c, r } => {
            let (c, r) = (*c, *r);
            let edge = (r[0] * fw).min(r[1] * fh).max(1.0);
            gen(&move |x, y| {
                let d = (((x / fw - c[0]) / r[0].max(1e-6)).powi(2) + ((y / fh - c[1]) / r[1].max(1e-6)).powi(2)).sqrt();
                (1.0 - d) * edge
            })
        }
        Shape::Rect { a, b } => {
            let (x0, x1) = (a[0].min(b[0]) * fw, a[0].max(b[0]) * fw);
            let (y0, y1) = (a[1].min(b[1]) * fh, a[1].max(b[1]) * fh);
            gen(&move |x, y| (x - x0).min(x1 - x).min(y - y0).min(y1 - y) + 0.5)
        }
        Shape::Linear { a, b } => {
            let (ax, ay, bx, by) = (a[0] * fw, a[1] * fh, b[0] * fw, b[1] * fh);
            let (dx, dy) = (bx - ax, by - ay);
            let len2 = dx * dx + dy * dy;
            gen(&move |x, y| if len2 < 1e-3 { 1.0 } else { 1.0 - ((x - ax) * dx + (y - ay) * dy) / len2 })
        }
        Shape::Radial { c, r } => {
            let (cx, cy, rp) = (c[0] * fw, c[1] * fh, (r * fw.max(fh)).max(1.0));
            gen(&move |x, y| 1.0 - (x - cx).hypot(y - cy) / rp)
        }
    }
}

/// Strokes in order; eraser strokes remove what was painted so far.
fn paint(strokes: &[Stroke], w: usize, h: usize) -> Vec<u8> {
    let mut m = vec![0u8; w * h];
    let long = w.max(h) as f32;
    for s in strokes {
        let r = (s.radius * long).max(0.5);
        let step = (r * 0.2).max(1.0);
        let mut last: Option<[f32; 2]> = None;
        for p in &s.pts {
            let c = [p[0] * w as f32, p[1] * h as f32];
            match last {
                None => dab(&mut m, w, h, c, r, s.hardness, s.erase),
                Some(l) => {
                    let (dx, dy) = (c[0] - l[0], c[1] - l[1]);
                    let n = (dx.hypot(dy) / step).ceil().max(1.0) as usize;
                    for k in 1..=n {
                        let t = k as f32 / n as f32;
                        dab(&mut m, w, h, [l[0] + dx * t, l[1] + dy * t], r, s.hardness, s.erase);
                    }
                }
            }
            last = Some(c);
        }
    }
    m
}

fn dab(m: &mut [u8], w: usize, h: usize, c: [f32; 2], r: f32, hard: f32, erase: bool) {
    let lo = |v: f32, n: usize| (v.floor().max(0.0) as usize).min(n);
    let hi = |v: f32, n: usize| (v.ceil().max(0.0) as usize).min(n);
    let hard = hard.clamp(0.0, 0.999);
    for y in lo(c[1] - r, h)..hi(c[1] + r, h) {
        for x in lo(c[0] - r, w)..hi(c[0] + r, w) {
            let d = (x as f32 + 0.5 - c[0]).hypot(y as f32 + 0.5 - c[1]) / r;
            if d >= 1.0 {
                continue;
            }
            let a = if d <= hard { 1.0 } else { smooth(1.0 - (d - hard) / (1.0 - hard)) };
            let cov = (a * 255.0 + 0.5) as u16;
            let v = &mut m[y * w + x];
            *v = if erase { ((*v as u16 * (255 - cov) + 127) / 255) as u8 } else { (*v).max(cov as u8) };
        }
    }
}

// ---------------------------------------------------------------- refinement

/// Full-resolution pixels -> pixels at this preview reduction (at least 1 if non-zero).
fn scaled(px: f32, factor: usize) -> usize {
    if px <= 0.0 {
        return 0;
    }
    ((px / factor.max(1) as f32).round() as usize).max(1)
}

fn refine(m: &mut Vec<u8>, w: usize, h: usize, r: &Refine, src: &Source) {
    let f = src.factor;
    let g = scaled(r.grow.abs(), f);
    if g > 0 && r.grow > 0.0 {
        dilate(m, w, h, g);
    } else if g > 0 {
        m.par_iter_mut().for_each(|v| *v = 255 - *v);
        dilate(m, w, h, g);
        m.par_iter_mut().for_each(|v| *v = 255 - *v);
    }
    let s = scaled(r.smooth, f);
    if s > 0 {
        blur(m, w, h, s, 1);
        let lut = contrast_lut(0.8); // re-sharpen so the contour stays crisp but rounded
        m.par_iter_mut().for_each(|v| *v = lut[*v as usize]);
    }
    let e = scaled(r.edge_r, f);
    if r.edge > 0.0 && e > 0 {
        let guide: Vec<u8> = src
            .img
            .px
            .par_iter()
            .map(|p| {
                let l = 0.2126 * src.st.apply(0, p[0]) + 0.7152 * src.st.apply(1, p[1]) + 0.0722 * src.st.apply(2, p[2]);
                (l * 255.0 + 0.5) as u8
            })
            .collect();
        guided(m, &guide, w, h, e, r.edge.clamp(0.0, 1.0));
    }
    if r.contrast != 0.0 {
        let lut = contrast_lut(r.contrast);
        m.par_iter_mut().for_each(|v| *v = lut[*v as usize]);
    }
    if r.invert {
        m.par_iter_mut().for_each(|v| *v = 255 - *v);
    }
    let fe = scaled(r.feather, f);
    if fe > 0 {
        // Two box passes of radius feather / 2 give a triangular kernel of width `feather`.
        let rad = ((r.feather / f.max(1) as f32) / 2.0).round().max(1.0) as usize;
        blur(m, w, h, rad, 2);
    }
}

/// c in -1..1: 0 is the identity, > 0 steepens around 50 %, < 0 flattens.
fn contrast_lut(c: f32) -> [u8; 256] {
    let k = if c >= 0.0 { 1.0 + 9.0 * c } else { 1.0 + 0.9 * c };
    let mut lut = [0u8; 256];
    for (i, o) in lut.iter_mut().enumerate() {
        *o = (((i as f32 / 255.0 - 0.5) * k + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    }
    lut
}

fn transpose<T: Copy + Default + Send + Sync>(src: &[T], w: usize, h: usize) -> Vec<T> {
    let mut out = vec![T::default(); src.len()];
    out.par_chunks_mut(h).enumerate().for_each(|(x, col)| {
        for (y, v) in col.iter_mut().enumerate() {
            *v = src[y * w + x];
        }
    });
    out
}

/// Separable pass helper: runs `row` over every row, then over every column.
fn separable<T: Copy + Default + Send + Sync>(
    data: &mut Vec<T>,
    w: usize,
    h: usize,
    row: impl Fn(&[T], &mut [T]) + Sync,
) {
    let mut a = vec![T::default(); data.len()];
    a.par_chunks_mut(w).zip(data.par_chunks(w)).for_each(|(o, l)| row(l, o));
    let t = transpose(&a, w, h);
    let mut b = vec![T::default(); t.len()];
    b.par_chunks_mut(h).zip(t.par_chunks(h)).for_each(|(o, l)| row(l, o));
    *data = transpose(&b, h, w);
}

fn max_row(line: &[u8], out: &mut [u8], r: usize) {
    let n = line.len();
    let mut dq: VecDeque<usize> = VecDeque::new();
    let mut next = 0;
    for i in 0..n {
        let hi = (i + r + 1).min(n);
        while next < hi {
            while dq.back().is_some_and(|&b| line[b] <= line[next]) {
                dq.pop_back();
            }
            dq.push_back(next);
            next += 1;
        }
        while dq.front().is_some_and(|&f| f + r < i) {
            dq.pop_front();
        }
        out[i] = line[*dq.front().unwrap_or(&i)];
    }
}

/// Grow by `r` pixels (square structuring element).
fn dilate(m: &mut Vec<u8>, w: usize, h: usize, r: usize) {
    separable(m, w, h, |l, o| max_row(l, o, r));
}

fn blur_row(line: &[u8], out: &mut [u8], r: usize) {
    let n = line.len();
    let mut sum: u32 = line.iter().take(r).map(|&v| v as u32).sum();
    for i in 0..n {
        if i + r < n {
            sum += line[i + r] as u32;
        }
        if i > r {
            sum -= line[i - r - 1] as u32;
        }
        let cnt = ((i + r + 1).min(n) - i.saturating_sub(r)) as u32;
        out[i] = ((sum + cnt / 2) / cnt) as u8;
    }
}

fn blur(m: &mut Vec<u8>, w: usize, h: usize, r: usize, passes: usize) {
    for _ in 0..passes {
        separable(m, w, h, |l, o| blur_row(l, o, r));
    }
}

pub(crate) fn box_f32(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let mut v = src.to_vec();
    separable(&mut v, w, h, |line, out| {
        let n = line.len();
        let mut sum: f64 = line.iter().take(r).map(|&x| x as f64).sum();
        for i in 0..n {
            if i + r < n {
                sum += line[i + r] as f64;
            }
            if i > r {
                sum -= line[i - r - 1] as f64;
            }
            out[i] = (sum / ((i + r + 1).min(n) - i.saturating_sub(r)) as f64) as f32;
        }
    });
    v
}

/// Edge-aware refinement: guided filter (He et al.) with the image luminance as guide,
/// blended in by `amount`. Processed in horizontal bands so memory stays bounded.
fn guided(mask: &mut [u8], guide: &[u8], w: usize, h: usize, r: usize, amount: f32) {
    const EPS: f32 = 0.0025;
    let orig = mask.to_vec();
    let margin = 2 * r;
    let band = 256.max(margin);
    let mut y0 = 0;
    while y0 < h {
        let y1 = (y0 + band).min(h);
        let (ys, ye) = (y0.saturating_sub(margin), (y1 + margin).min(h));
        let rows = ye - ys;
        let sl = ys * w..ye * w;
        let i_: Vec<f32> = guide[sl.clone()].par_iter().map(|&v| v as f32 / 255.0).collect();
        let p: Vec<f32> = orig[sl].par_iter().map(|&v| v as f32 / 255.0).collect();
        let ii: Vec<f32> = i_.par_iter().map(|v| v * v).collect();
        let ip: Vec<f32> = i_.par_iter().zip(&p).map(|(a, b)| a * b).collect();
        let (mi, mp) = (box_f32(&i_, w, rows, r), box_f32(&p, w, rows, r));
        let (cii, cip) = (box_f32(&ii, w, rows, r), box_f32(&ip, w, rows, r));
        let (a, b): (Vec<f32>, Vec<f32>) = (0..w * rows)
            .into_par_iter()
            .map(|k| {
                let var = cii[k] - mi[k] * mi[k];
                let cov = cip[k] - mi[k] * mp[k];
                let a = cov / (var + EPS);
                (a, mp[k] - a * mi[k])
            })
            .unzip();
        let (ma, mb) = (box_f32(&a, w, rows, r), box_f32(&b, w, rows, r));
        mask[y0 * w..y1 * w].par_chunks_mut(w).enumerate().for_each(|(dy, row)| {
            let base = (y0 + dy - ys) * w;
            for (x, v) in row.iter_mut().enumerate() {
                let q = (ma[base + x] * i_[base + x] + mb[base + x]).clamp(0.0, 1.0);
                let o = *v as f32 / 255.0;
                *v = ((o + (q - o) * amount) * 255.0 + 0.5) as u8;
            }
        });
        y0 = y1;
    }
}

/// Red tint or grey-scale view of a mask over a rendered preview.
pub fn overlay(img: &mut Img, m: &Mask, mode: Preview) {
    if mode == Preview::Off || m.w != img.w || m.h != img.h {
        return;
    }
    img.px.par_iter_mut().zip(&m.data).for_each(|(p, &a)| {
        let a = a as f32 / 255.0;
        match mode {
            Preview::Red => *p = [p[0] + (1.0 - p[0]) * 0.6 * a, p[1] * (1.0 - 0.6 * a), p[2] * (1.0 - 0.6 * a)],
            Preview::Gray => *p = [a; 3],
            Preview::Off => {}
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(w: usize, h: usize, v: [f32; 3]) -> Img {
        Img { w, h, px: vec![v; w * h] }
    }

    fn src(img: &Img, factor: usize) -> Source<'_> {
        Source { img, st: Stretch::default(), tag: 1, factor }
    }

    fn def(layers: Vec<Layer>) -> MaskDef {
        let mut d = MaskDef::new("t");
        d.layers = layers;
        d
    }

    fn coverage(m: &Mask) -> f32 {
        m.data.iter().map(|&v| v as f64).sum::<f64>() as f32 / (255.0 * m.data.len() as f32)
    }

    #[test]
    fn empty_mask_selects_everything() {
        let img = flat(8, 8, [0.2; 3]);
        assert!(compute(&def(vec![]), &src(&img, 1)).data.iter().all(|&v| v == 255));
    }

    #[test]
    fn combine_operators() {
        let img = flat(40, 40, [0.5; 3]);
        let rect = |a, b| Layer::new(Shape::Rect { a, b });
        let add = def(vec![rect([0.0, 0.0], [0.5, 1.0]), Layer { op: Combine::Add, ..rect([0.5, 0.0], [1.0, 1.0]) }]);
        assert!(coverage(&compute(&add, &src(&img, 1))) > 0.98);
        let sub = def(vec![rect([0.0, 0.0], [1.0, 1.0]), Layer { op: Combine::Subtract, ..rect([0.0, 0.0], [0.5, 1.0]) }]);
        let c = coverage(&compute(&sub, &src(&img, 1)));
        assert!((c - 0.5).abs() < 0.03, "{c}");
        let int = def(vec![rect([0.0, 0.0], [0.6, 1.0]), Layer { op: Combine::Intersect, ..rect([0.4, 0.0], [1.0, 1.0]) }]);
        let c = coverage(&compute(&int, &src(&img, 1)));
        assert!((c - 0.2).abs() < 0.03, "{c}");
    }

    #[test]
    fn automatic_selections_use_unadjusted_pixels() {
        let mut img = flat(10, 10, [0.1, 0.1, 0.1]);
        for x in 0..5 {
            for y in 0..10 {
                img.px[y * 10 + x] = [0.9, 0.2, 0.2]; // saturated red half
            }
        }
        let s = src(&img, 1);
        let col = compute(&def(vec![Layer::new(Shape::Color { rgb: [0.9, 0.2, 0.2], tol: 0.1, soft: 0.3 })]), &s);
        assert_eq!((col.data[0], col.data[9]), (255, 0));
        let sat = compute(&def(vec![Layer::new(Shape::Saturation { lo: 0.5, hi: 1.0, soft: 0.1 })]), &s);
        assert_eq!((sat.data[0], sat.data[9]), (255, 0));
        let lum = compute(&def(vec![Layer::new(Shape::Luminance { lo: 0.0, hi: 0.2, soft: 0.05 })]), &s);
        assert_eq!((lum.data[0], lum.data[9]), (0, 255));
        let br = compute(&def(vec![Layer::new(Shape::Brightness { lo: 0.5, hi: 1.0, soft: 0.05 })]), &s);
        assert_eq!((br.data[0], br.data[9]), (255, 0));
    }

    #[test]
    fn brush_is_resolution_independent() {
        let stroke = Stroke { pts: vec![[0.2, 0.5], [0.8, 0.5]], radius: 0.05, hardness: 0.5, erase: false };
        let d = def(vec![Layer::new(Shape::Brush { strokes: vec![stroke] })]);
        let (a, b) = (flat(100, 100, [0.; 3]), flat(300, 300, [0.; 3]));
        let (ca, cb) = (coverage(&compute(&d, &src(&a, 1))), coverage(&compute(&d, &src(&b, 1))));
        assert!(ca > 0.02 && (ca - cb).abs() / ca < 0.08, "{ca} {cb}");
    }

    #[test]
    fn eraser_removes_paint() {
        let paint = Stroke { pts: vec![[0.1, 0.5], [0.9, 0.5]], radius: 0.08, hardness: 1.0, erase: false };
        let erase = Stroke { pts: vec![[0.5, 0.5]], radius: 0.2, hardness: 1.0, erase: true };
        let img = flat(100, 100, [0.; 3]);
        let m = compute(&def(vec![Layer::new(Shape::Brush { strokes: vec![paint, erase] })]), &src(&img, 1));
        assert_eq!((m.data[50 * 100 + 20], m.data[50 * 100 + 50]), (255, 0));
    }

    #[test]
    fn gradients() {
        let img = flat(100, 10, [0.; 3]);
        let lin = compute(&def(vec![Layer::new(Shape::Linear { a: [0.0, 0.5], b: [1.0, 0.5] })]), &src(&img, 1));
        assert!(lin.data[0] > 250 && lin.data[99] < 5 && (lin.data[50] as i32 - 128).abs() < 6);
        let rad = compute(&def(vec![Layer::new(Shape::Radial { c: [0.5, 0.5], r: 0.3 })]), &src(&img, 1));
        assert!(rad.data[5 * 100 + 50] > 240 && rad.data[5 * 100 + 95] == 0);
    }

    #[test]
    fn grow_shrink_invert() {
        let img = flat(60, 60, [0.; 3]);
        let base = Layer::new(Shape::Rect { a: [0.4, 0.4], b: [0.6, 0.6] });
        let mut d = def(vec![base]);
        let c0 = coverage(&compute(&d, &src(&img, 1)));
        d.refine.grow = 5.0;
        let c1 = coverage(&compute(&d, &src(&img, 1)));
        d.refine.grow = -3.0;
        let c2 = coverage(&compute(&d, &src(&img, 1)));
        assert!(c1 > c0 * 2.0 && c2 < c0 * 0.6, "{c0} {c1} {c2}");
        d.refine.grow = 0.0;
        d.refine.invert = true;
        assert!((coverage(&compute(&d, &src(&img, 1))) - (1.0 - c0)).abs() < 0.01);
    }

    #[test]
    fn feather_scales_with_proxy_factor() {
        let full = flat(200, 40, [0.; 3]);
        let proxy = flat(100, 20, [0.; 3]);
        let mut d = def(vec![Layer::new(Shape::Rect { a: [0.0, 0.0], b: [0.5, 1.0] })]);
        d.refine.feather = 20.0; // full-resolution pixels
        let width = |m: &Mask| m.data[(m.h / 2) * m.w..(m.h / 2 + 1) * m.w].iter().filter(|&&v| v > 10 && v < 245).count() as f32 / m.w as f32;
        let (a, b) = (width(&compute(&d, &src(&full, 1))), width(&compute(&d, &src(&proxy, 2))));
        assert!(a > 0.05 && (a - b).abs() < 0.03, "{a} {b}");
    }

    #[test]
    fn edge_aware_follows_image_edges() {
        // Image edge at x = 20; mask edge at x = 25: guided filtering pulls the mask to the image edge.
        let mut img = flat(60, 30, [0.1; 3]);
        for y in 0..30 {
            for x in 20..60 {
                img.px[y * 60 + x] = [0.9; 3];
            }
        }
        let mut d = def(vec![Layer::new(Shape::Rect { a: [25.0 / 60.0, 0.0], b: [1.0, 1.0] })]);
        let before = compute(&d, &src(&img, 1));
        d.refine.edge = 1.0;
        d.refine.edge_r = 6.0;
        let after = compute(&d, &src(&img, 1));
        let at = |m: &Mask| m.data[15 * 60 + 22];
        assert!(at(&after) > at(&before) + 60, "{} {}", at(&before), at(&after));
    }

    #[test]
    fn guided_bands_match_single_pass() {
        // A tall image forces several bands; the result must not show seams.
        let mut img = flat(40, 700, [0.3; 3]);
        for (i, p) in img.px.iter_mut().enumerate() {
            let v = ((i * 7919) % 100) as f32 / 100.0;
            *p = [v; 3];
        }
        let mut d = def(vec![Layer::new(Shape::Rect { a: [0.2, 0.1], b: [0.8, 0.9] })]);
        d.refine.edge = 0.7;
        d.refine.edge_r = 5.0;
        let m = compute(&d, &src(&img, 1));
        let mut whole = compute(&def(d.layers.clone()), &src(&img, 1)).data;
        let guide: Vec<u8> = img.px.iter().map(|p| (p[1] * 255.0 + 0.5) as u8).collect();
        guided_whole(&mut whole, &guide, 40, 700, 5, 0.7);
        let diff = m.data.iter().zip(&whole).map(|(a, b)| (*a as i32 - *b as i32).abs()).max().unwrap();
        assert!(diff <= 2, "{diff}");
    }

    /// Reference: same filter over one band covering the whole image.
    fn guided_whole(mask: &mut [u8], guide: &[u8], w: usize, h: usize, r: usize, amount: f32) {
        let o = mask.to_vec();
        let i_: Vec<f32> = guide.iter().map(|&v| v as f32 / 255.0).collect();
        let p: Vec<f32> = o.iter().map(|&v| v as f32 / 255.0).collect();
        let ii: Vec<f32> = i_.iter().map(|v| v * v).collect();
        let ip: Vec<f32> = i_.iter().zip(&p).map(|(a, b)| a * b).collect();
        let (mi, mp, cii, cip) = (box_f32(&i_, w, h, r), box_f32(&p, w, h, r), box_f32(&ii, w, h, r), box_f32(&ip, w, h, r));
        let (a, b): (Vec<f32>, Vec<f32>) = (0..w * h)
            .map(|k| {
                let a = (cip[k] - mi[k] * mp[k]) / (cii[k] - mi[k] * mi[k] + 0.0025);
                (a, mp[k] - a * mi[k])
            })
            .unzip();
        let (ma, mb) = (box_f32(&a, w, h, r), box_f32(&b, w, h, r));
        for k in 0..w * h {
            let q = (ma[k] * i_[k] + mb[k]).clamp(0.0, 1.0);
            let ov = o[k] as f32 / 255.0;
            mask[k] = ((ov + (q - ov) * amount) * 255.0 + 0.5) as u8;
        }
    }

    #[test]
    fn cache_invalidates_on_revision_and_is_shared() {
        let img = flat(20, 20, [0.4; 3]);
        let cache = Mutex::new(Cache::default());
        let mut bank = Bank::default();
        let mut d = MaskDef::new("a");
        d.layers = vec![Layer::new(Shape::Rect { a: [0.0, 0.0], b: [0.5, 1.0] })];
        let id = bank.add(d);
        bank.slots[0] = Some(id);
        bank.slots[9] = Some(id); // reused by a second adjustment
        let s = src(&img, 1);
        assert!(peek(&bank, &s, &cache).is_none());
        let r = resolve(&bank, &s, &cache);
        assert!(Arc::ptr_eq(r.slots[0].as_ref().unwrap(), r.slots[9].as_ref().unwrap()));
        assert_eq!(cache.lock().unwrap().len(), 1);
        assert!(peek(&bank, &s, &cache).is_some());
        let def = bank.def_mut(id).unwrap();
        def.layers.push(Layer::new(Shape::Rect { a: [0.5, 0.0], b: [1.0, 1.0] }));
        def.rev += 1;
        assert!(peek(&bank, &s, &cache).is_none(), "edited mask must not hit the stale entry");
        resolve(&bank, &s, &cache);
        assert_eq!(cache.lock().unwrap().len(), 1, "stale revision is dropped");
        bank.def_mut(id).unwrap().enabled = false;
        assert!(resolve(&bank, &s, &cache).slots.iter().all(|m| m.is_none()));
    }

    #[test]
    fn views_index_regions() {
        let m = Mask { w: 4, h: 4, data: (0..16).collect() };
        let r = Resolved { slots: { let mut s: [Option<Arc<Mask>>; SLOTS] = Default::default(); s[3] = Some(Arc::new(m)); s } };
        let v = r.views(1, 2)[3].unwrap();
        assert_eq!(v.data[(v.y0 + 1) * v.stride + v.x0 + 1], 14);
    }
}
