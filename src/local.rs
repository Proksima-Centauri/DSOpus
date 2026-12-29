//! Texture, Clarity and Dehaze: the Develop adjustments that are not a plain per-pixel
//! mapping. They run on the developed (display-referred) image.
//!
//! * Texture changes fine detail (between about 1 and 6 full-resolution pixels), so
//!   single-pixel noise is left mostly alone.
//! * Clarity changes midtone contrast at a larger scale.
//!   Both measure detail against an edge-preserving base, so stars get no dark rings.
//! * Dehaze removes (or adds) a uniform veil: the sky glow level of the whole image.
use crate::mask::{box_f32, View, CLARITY, DEHAZE, TEXTURE};
use rayon::prelude::*;

/// Radii in full-resolution pixels.
const TEXTURE_FINE: f32 = 1.0;
const TEXTURE_COARSE: f32 = 6.0;
const CLARITY_R: f32 = 40.0;

/// Full-resolution pixels -> pixels at this preview reduction.
fn scaled(px: f32, factor: usize) -> usize {
    (px / factor.max(1) as f32).round() as usize
}

/// How far (full-resolution pixels) these adjustments look around a pixel.
pub fn margin(texture: f32, clarity: f32) -> usize {
    let t = if texture != 0.0 { TEXTURE_FINE as usize + 2 * TEXTURE_COARSE as usize } else { 0 };
    let c = if clarity != 0.0 { 2 * CLARITY_R as usize } else { 0 };
    t + c
}

/// Sky glow level of a developed sample: median of the darkest channel, empty pixels ignored.
pub fn veil(sample: &[[f32; 3]]) -> f32 {
    let mut v: Vec<f32> = sample.iter().map(|p| p[0].min(p[1]).min(p[2])).filter(|v| *v > 1e-5).collect();
    if v.is_empty() {
        return 0.0;
    }
    let mid = v.len() / 2;
    v.select_nth_unstable_by(mid, f32::total_cmp).1.min(0.9)
}

fn luminance(px: &[[f32; 3]]) -> Vec<f32> {
    px.par_iter().map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).collect()
}

/// Keeps small differences and compresses large ones (star edges) towards `limit`.
fn soft(d: f32, limit: f32) -> f32 {
    d / (1.0 + d.abs() / limit)
}

/// Slot weight of pixel `i` of a `w` wide image: 1 without a mask.
pub(crate) fn weight(mask: &Option<View>, i: usize, w: usize) -> f32 {
    mask.map_or(1.0, |m| m.data[(m.y0 + i / w) * m.stride + m.x0 + i % w] as f32 / 255.0)
}

fn add(px: &mut [[f32; 3]], delta: impl Fn(usize) -> f32 + Sync) {
    px.par_iter_mut().enumerate().for_each(|(i, p)| {
        let d = delta(i);
        if d != 0.0 {
            *p = p.map(|v| (v + d).clamp(0.0, 1.0));
        }
    });
}

/// `amount` -1..1; positive removes `veil`, negative lays a grey veil over the image.
pub fn dehaze(px: &mut [[f32; 3]], w: usize, amount: f32, veil: f32, mask: &Option<View>) {
    px.par_iter_mut().enumerate().for_each(|(i, p)| {
        let a = amount * weight(mask, i, w);
        if a > 0.0 {
            let h = 0.8 * a * veil;
            *p = p.map(|v| ((v - h) / (1.0 - h)).clamp(0.0, 1.0));
        } else if a < 0.0 {
            let h = -0.3 * a;
            *p = p.map(|v| v + h * (1.0 - v));
        }
    });
}

/// Self-guided filter (He et al.): a blur of radius `r` that keeps variations much
/// stronger than `sqrt(eps)`, such as stars, so they do not bleed into the sky around them.
fn guided_base(l: &[f32], w: usize, h: usize, r: usize, eps: f32) -> Vec<f32> {
    let mean = box_f32(l, w, h, r);
    let square: Vec<f32> = l.par_iter().map(|v| v * v).collect();
    let square = box_f32(&square, w, h, r);
    let (a, b): (Vec<f32>, Vec<f32>) = mean
        .par_iter()
        .zip(&square)
        .map(|(m, s)| {
            let var = (s - m * m).max(0.0);
            let a = var / (var + eps);
            (a, (1.0 - a) * m)
        })
        .unzip();
    let (a, b) = (box_f32(&a, w, h, r), box_f32(&b, w, h, r));
    l.par_iter().enumerate().map(|(i, v)| a[i] * v + b[i]).collect()
}

/// `amount` -1..1.
pub fn clarity(px: &mut [[f32; 3]], w: usize, h: usize, amount: f32, factor: usize, mask: &Option<View>) {
    let r = scaled(CLARITY_R, factor).max(1);
    let l = luminance(px);
    let base = guided_base(&l, w, h, r, 0.04);
    add(px, |i| {
        let v = l[i];
        amount * weight(mask, i, w) * 4.0 * v * (1.0 - v) * soft(v - base[i], 0.2)
    });
}

/// `amount` -1..1.
pub fn texture(px: &mut [[f32; 3]], w: usize, h: usize, amount: f32, factor: usize, mask: &Option<View>) {
    // Rounded down: on a reduced preview the box average has already removed this scale.
    let fine = TEXTURE_FINE as usize / factor.max(1);
    let coarse = scaled(TEXTURE_COARSE, factor).max(1);
    // On a strongly reduced preview the band is below one pixel: show a weaker effect.
    let amount = amount * (TEXTURE_COARSE / factor.max(1) as f32).min(1.0);
    let l = luminance(px);
    let near = if fine > 0 { box_f32(&l, w, h, fine) } else { l };
    let far = guided_base(&near, w, h, coarse, 0.004);
    add(px, |i| amount * weight(mask, i, w) * soft(near[i] - far[i], 0.08));
}

/// Runs the active adjustments in order. Amounts are -1..1.
#[allow(clippy::too_many_arguments)]
pub fn apply(
    px: &mut [[f32; 3]],
    w: usize,
    h: usize,
    [tex, clar, haze]: [f32; 3],
    veil_level: f32,
    factor: usize,
    masks: &[Option<View>],
) {
    if haze != 0.0 {
        dehaze(px, w, haze, veil_level, &masks[DEHAZE]);
    }
    if clar != 0.0 {
        clarity(px, w, h, clar, factor, &masks[CLARITY]);
    }
    if tex != 0.0 {
        texture(px, w, h, tex, factor, &masks[TEXTURE]);
    }
}
