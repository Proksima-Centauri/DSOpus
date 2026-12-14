//! Text watermark, drawn on the final image: in the preview and in saved files.
//! Size and margin are fractions of the long side, so preview and full resolution match.
use crate::processing::Img;
use gtk::cairo;

#[derive(Clone, PartialEq)]
pub struct Watermark {
    pub on: bool,
    pub text: String,
    /// 3 x 3 grid, row by row: 0 = top left ... 8 = bottom right.
    pub pos: usize,
    /// Text height, % of the long side.
    pub size: f32,
    /// 0..1
    pub opacity: f32,
    /// Distance from the edges, % of the long side.
    pub margin: f32,
    pub white: bool,
    /// Bumped on every change; part of the render key.
    pub rev: u64,
}

impl Default for Watermark {
    fn default() -> Self {
        Self { on: false, text: "© DSOpus".into(), pos: 8, size: 3.0, opacity: 0.6, margin: 2.0, white: true, rev: 0 }
    }
}

/// Draws `text` at font size `size` with its origin at `origin`; returns the 8-bit coverage.
fn render(text: &str, size: f64, (cw, ch): (i32, i32), origin: (f64, f64)) -> Option<Vec<u8>> {
    let mut surface = cairo::ImageSurface::create(cairo::Format::A8, cw, ch).ok()?;
    {
        let cr = cairo::Context::new(&surface).ok()?;
        cr.select_font_face("Sans", cairo::FontSlant::Normal, cairo::FontWeight::Bold);
        cr.set_font_size(size);
        cr.set_source_rgba(0.0, 0.0, 0.0, 1.0);
        cr.move_to(origin.0, origin.1);
        cr.show_text(text).ok()?;
    }
    let stride = surface.stride() as usize;
    let data = surface.data().ok()?;
    let out: Vec<u8> = (0..ch as usize).flat_map(|y| data[y * stride..y * stride + cw as usize].iter().copied()).collect();
    Some(out)
}

/// Bounding box (x0, y0, x1, y1) of the inked pixels.
fn bounds(a: &[u8], w: usize) -> Option<(usize, usize, usize, usize)> {
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
    for (i, _) in a.iter().enumerate().filter(|(_, v)| **v > 8) {
        let (x, y) = (i % w, i / w);
        (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
    }
    (x0 != usize::MAX).then_some((x0, y0, x1, y1))
}

/// Coverage of `text` in a tight box: measured at a fixed size, then drawn once at the real size.
fn text_mask(text: &str, size: f64) -> Option<(usize, usize, Vec<u8>)> {
    const REF: f64 = 48.0;
    let n = text.chars().count().max(1) as f64;
    let (cw, ch) = ((n * REF * 1.2 + REF * 2.0).ceil() as i32, (REF * 3.0) as i32);
    let (ox, oy) = (REF, REF * 2.0);
    let probe = render(text, REF, (cw, ch), (ox, oy))?;
    let (x0, y0, x1, y1) = bounds(&probe, cw as usize)?;
    let (k, pad) = (size / REF, 3.0);
    let w = ((x1 - x0 + 1) as f64 * k + 2.0 * pad).ceil() as i32 + 2;
    let h = ((y1 - y0 + 1) as f64 * k + 2.0 * pad).ceil() as i32 + 2;
    if w as i64 * h as i64 > 60_000_000 {
        return None;
    }
    let origin = (pad - (x0 as f64 - ox) * k, pad - (y0 as f64 - oy) * k);
    let alpha = render(text, size, (w, h), origin)?;
    Some((w as usize, h as usize, alpha))
}

pub fn apply(img: &mut Img, wm: &Watermark) {
    let text = wm.text.trim();
    if !wm.on || text.is_empty() || wm.opacity <= 0.0 {
        return;
    }
    let long = img.w.max(img.h) as f32;
    let Some((tw, th, alpha)) = text_mask(text, ((wm.size / 100.0 * long).max(6.0)) as f64) else { return };
    let (w, h, m) = (img.w as i64, img.h as i64, (wm.margin / 100.0 * long) as i64);
    let (tw, th) = (tw as i64, th as i64);
    let x0 = match wm.pos % 3 { 0 => m, 1 => (w - tw) / 2, _ => w - tw - m };
    let y0 = match wm.pos / 3 { 0 => m, 1 => (h - th) / 2, _ => h - th - m };
    let shade = if wm.white { 1.0 } else { 0.0 };
    for ty in 0..th {
        let y = y0 + ty;
        if !(0..h).contains(&y) {
            continue;
        }
        for tx in 0..tw {
            let x = x0 + tx;
            if !(0..w).contains(&x) {
                continue;
            }
            let a = alpha[(ty * tw + tx) as usize] as f32 / 255.0 * wm.opacity;
            if a > 0.0 {
                for c in img.px[(y * w + x) as usize].iter_mut() {
                    *c += (shade - *c) * a;
                }
            }
        }
    }
}
