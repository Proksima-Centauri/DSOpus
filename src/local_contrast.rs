//! Local Contrast for astronomical images: a multiscale, structure-aware enhancement of the
//! developed (display-referred) luminance. Independent of the GUI.
//!
//! 1. **Star separation.** Compact bright sources are found with a white top-hat whose
//!    openings use *line* elements in four directions, so filaments (which survive along
//!    their own direction) are not mistaken for stars. Saturated compact cores get a second,
//!    wider test. The stars are filled in from their surroundings *before* the decomposition,
//!    so they cannot leave dark rings in the wavelet planes.
//! 2. **Edge-avoiding à trous decomposition** (B3 spline, separable approximation). Strong
//!    edges are not smoothed across, which limits halos. At the image border a tap is only
//!    used together with its mirror partner, so linear gradients are reproduced exactly.
//! 3. **Selective gain.** Each plane is added on top of the unchanged image with a gain that
//!    depends on its physical scale (fine, medium, large), weighted by the local signal to
//!    noise ratio and the detail threshold, and compressed for large coefficients. The
//!    smoothest residual is never touched.
//! 4. The new luminance keeps inside 0..1 by construction, and colour follows it.
//!
//! Radii are full-resolution pixels; on a preview reduced by `factor` the plane with
//! dilation `d` stands for the scale `d * factor`, so preview and export agree.
use crate::{
    mask::{box_f32, View},
    processing::Img,
};
use rayon::prelude::*;

/// All values are fractions: 1.0 is 100 %.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Params {
    /// Overall strength, 0..2.
    pub amount: f32,
    /// Structures of about 1-6 full-resolution pixels, 0..2.
    pub fine: f32,
    /// About 8-24 pixels, 0..2.
    pub medium: f32,
    /// About 32-90 pixels, 0..2.
    pub large: f32,
    /// 0..1.
    pub noise_protection: f32,
    /// 0..1.
    pub star_protection: f32,
    /// Faint variations below this are enhanced less, 0..1.
    pub detail_threshold: f32,
}

impl Default for Params {
    fn default() -> Self {
        Self { amount: 0.5, fine: 0.5, medium: 0.5, large: 0.0, noise_protection: 0.5, star_protection: 0.5, detail_threshold: 0.2 }
    }
}

impl Params {
    /// Values forced into their ranges; NaN becomes 0.
    fn sanitized(self) -> Self {
        let c = |v: f32, hi: f32| if v.is_nan() { 0.0 } else { v.clamp(0.0, hi) };
        Self {
            amount: c(self.amount, 2.0),
            fine: c(self.fine, 2.0),
            medium: c(self.medium, 2.0),
            large: c(self.large, 2.0),
            noise_protection: c(self.noise_protection, 1.0),
            star_protection: c(self.star_protection, 1.0),
            detail_threshold: c(self.detail_threshold, 1.0),
        }
    }

    pub fn is_active(&self) -> bool {
        let p = self.sanitized();
        p.amount > 0.0 && (p.fine > 0.0 || p.medium > 0.0 || p.large > 0.0)
    }
}

/// Decomposition levels at full resolution (dilations 1..64).
const LEVELS: usize = 7;
/// Added gain at Amount 100 % and band 100 %.
const GAIN: f32 = 1.5;
/// Coefficients well beyond this (display units) are strong edges: their boost saturates.
const SOFT_LIMIT: f32 = 0.1;
/// Luminance difference at which the smoothing starts to stop at an edge.
const EDGE: f32 = 0.12;
/// Star sizes (full-resolution radius) for the general and the saturated-core test.
const STAR_R: f32 = 7.0;
const CORE_R: f32 = 24.0;
const SATURATED: f32 = 0.85;
/// Lowest top-hat height (display units) that counts as a star.
const STAR_MIN: f32 = 0.05;

// ---------------------------------------------------------------- noise model

/// Planes whose noise is measured. Coarser planes hold mostly real structure, so their noise
/// is derived from the finer ones.
const MEASURED: usize = 2;
/// Noise of plane j + 1 relative to plane j beyond the measured ones (B3 spline, white noise).
const DECAY: [f32; LEVELS - MEASURED] = [0.43, 0.48, 0.5, 0.5, 0.5];
const TILE: usize = 128;
/// Tiles per axis.
const GRID: usize = 6;
const BINS: usize = 32;

/// Pixel noise of linear (undeveloped) data in each wavelet plane. Measured on the image
/// that will be processed (full resolution or proxy), so correlated noise is included.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Noise {
    sigma: [f32; LEVELS],
}

impl Noise {
    /// Median absolute wavelet coefficient on a grid of tiles; the quieter quarter of the
    /// tiles stands for the sky.
    pub fn measure(img: &Img) -> Self {
        let (tw, th) = (TILE.min(img.w), TILE.min(img.h));
        let tiles: Vec<[f32; MEASURED]> = (0..GRID * GRID)
            .into_par_iter()
            .map(|i| {
                let x0 = (img.w - tw) * (i % GRID) / (GRID - 1);
                let y0 = (img.h - th) * (i / GRID) / (GRID - 1);
                let mut c: Vec<f32> = (0..tw * th)
                    .map(|k| {
                        let p = img.px[(y0 + k / tw) * img.w + x0 + k % tw];
                        let v = (p[0] + p[1] + p[2]) / 3.0;
                        if v.is_finite() { v } else { 0.0 }
                    })
                    .collect();
                let mut out = [0.0; MEASURED];
                for (j, s) in out.iter_mut().enumerate() {
                    let next = smooth_plane(&c, tw, th, 1 << j, None);
                    let mut d: Vec<f32> = c.iter().zip(&next).map(|(a, b)| (a - b).abs()).collect();
                    let mid = d.len() / 2;
                    *s = *d.select_nth_unstable_by(mid, f32::total_cmp).1 * 1.4826;
                    c = next;
                }
                out
            })
            .collect();
        let mut sigma = [0.0; LEVELS];
        for j in 0..MEASURED {
            // Constant tiles (empty stacking borders) say nothing about the noise.
            let mut v: Vec<f32> = tiles.iter().map(|t| t[j]).filter(|v| *v > 0.0).collect();
            v.sort_by(f32::total_cmp);
            sigma[j] = v.get(v.len() / 4).copied().unwrap_or(0.0);
        }
        for j in MEASURED..LEVELS {
            sigma[j] = sigma[j - 1] * DECAY[j - MEASURED];
        }
        Self { sigma }
    }
}

/// How the linear noise appears after development: the slope of the whole per-pixel
/// pipeline, as a function of the developed luminance.
pub struct Model {
    noise: Noise,
    slope: [f32; BINS],
}

impl Model {
    /// `develop` maps a linear pixel to its developed luminance. `sample` is the whole image.
    pub fn new(noise: Noise, sample: &Img, develop: impl Fn(&[f32; 3]) -> f32) -> Self {
        let h = noise.sigma[0].max(1e-4);
        let step = (sample.px.len() / 20_000).max(1);
        let (mut sum, mut n) = ([0.0f64; BINS], [0u32; BINS]);
        for p in sample.px.iter().step_by(step) {
            let y = develop(p);
            let slope = (develop(&p.map(|v| v + h)) - y) / h;
            if y.is_finite() && slope.is_finite() {
                let k = ((y * BINS as f32) as usize).min(BINS - 1);
                sum[k] += slope.abs() as f64;
                n[k] += 1;
            }
        }
        // Luminances that do not occur in the sample take the nearest measured slope.
        let slope = std::array::from_fn(|k| {
            (0..BINS)
                .filter(|&i| n[i] > 0)
                .min_by_key(|&i| i.abs_diff(k))
                .map_or(1.0, |i| (sum[i] / n[i] as f64) as f32)
        });
        Self { noise, slope }
    }

    /// Developed-luminance noise of plane `level` where the luminance is `y`.
    fn sigma(&self, level: usize, y: f32) -> f32 {
        let at = (y * BINS as f32 - 0.5).clamp(0.0, (BINS - 1) as f32);
        let i = (at as usize).min(BINS - 2);
        let slope = self.slope[i] + (self.slope[i + 1] - self.slope[i]) * (at - i as f32);
        self.noise.sigma[level] * slope
    }
}

// ---------------------------------------------------------------- scales

fn smoothstep(lo: f32, hi: f32, x: f32) -> f32 {
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Strength of the plane that stands for a scale of `scale` full-resolution pixels.
/// Piecewise linear in log2(scale); single pixels get only part of Fine.
fn band(p: &Params, scale: f32) -> f32 {
    let knots = [0.35 * p.fine, p.fine, p.fine, p.medium, p.medium, p.large, p.large, 0.0];
    let at = scale.max(1.0).log2().min(7.0);
    let i = (at as usize).min(6);
    knots[i] + (knots[i + 1] - knots[i]) * (at - i as f32)
}

/// Added gain of each plane of a preview reduced by `factor`, up to the last one in use.
fn gains(p: &Params, factor: usize) -> Vec<f32> {
    let mut g: Vec<f32> = (0..LEVELS)
        .map(|j| GAIN * p.amount * band(p, ((1usize << j) * factor.max(1)) as f32))
        .collect();
    while g.last() == Some(&0.0) {
        g.pop();
    }
    g
}

/// Full-resolution pixels -> pixels at this preview reduction, at least 1.
fn scaled(px: f32, factor: usize) -> usize {
    ((px / factor.max(1) as f32).round() as usize).max(1)
}

/// Radius of the window over which the signal energy of plane `j` is measured.
fn energy_radius(j: usize) -> usize {
    (1usize << j).min(16)
}

/// How far (full-resolution pixels) a result pixel depends on its neighbours.
pub fn margin(p: &Params, factor: usize) -> usize {
    if !p.is_active() {
        return 0;
    }
    let p = p.sanitized();
    let n = gains(&p, factor).len();
    if n == 0 {
        return 0;
    }
    let wavelet = 2 * ((1usize << n) - 1) + energy_radius(n - 1);
    let stars = if p.star_protection > 0.0 {
        4 * scaled(STAR_R, factor).max(scaled(CORE_R, factor))
    } else {
        0
    };
    (wavelet + stars) * factor.max(1)
}

// ---------------------------------------------------------------- decomposition

/// Weights of the B3 spline taps at offsets 1 and 2, relative to the centre.
const TAPS: [f32; 2] = [2.0 / 3.0, 1.0 / 6.0];

#[inline]
fn range_weight(diff: f32, edge: Option<f32>) -> f32 {
    edge.map_or(1.0, |e| {
        let t = diff / e;
        1.0 / (1.0 + t * t * t * t)
    })
}

/// One à trous smoothing step with dilation `d`, as a horizontal and a vertical pass.
/// Taps come in mirrored pairs; a pair that would leave the image is dropped.
fn smooth_plane(src: &[f32], w: usize, h: usize, d: usize, edge: Option<f32>) -> Vec<f32> {
    let mut rows = vec![0.0; src.len()];
    rows.par_chunks_mut(w).zip(src.par_chunks(w)).for_each(|(out, line)| {
        for (x, o) in out.iter_mut().enumerate() {
            let c = line[x];
            let (mut sum, mut total) = (0.0, 1.0);
            for (k, tap) in TAPS.iter().enumerate() {
                let r = (k + 1) * d;
                if x >= r && x + r < w {
                    for v in [line[x - r], line[x + r]] {
                        let weight = tap * range_weight(v - c, edge);
                        sum += weight * (v - c);
                        total += weight;
                    }
                }
            }
            *o = c + sum / total;
        }
    });
    let mut out = vec![0.0; src.len()];
    out.par_chunks_mut(w).enumerate().for_each(|(y, out)| {
        for (x, o) in out.iter_mut().enumerate() {
            let c = rows[y * w + x];
            let (mut sum, mut total) = (0.0, 1.0);
            for (k, tap) in TAPS.iter().enumerate() {
                let r = (k + 1) * d;
                if y >= r && y + r < h {
                    for v in [rows[(y - r) * w + x], rows[(y + r) * w + x]] {
                        let weight = tap * range_weight(v - c, edge);
                        sum += weight * (v - c);
                        total += weight;
                    }
                }
            }
            *o = c + sum / total;
        }
    });
    out
}

// ---------------------------------------------------------------- stars

const DIRECTIONS: [(isize, isize); 4] = [(1, 0), (0, 1), (1, 1), (1, -1)];

/// Minimum (`erode`) or maximum along a line of half-length `r`, clipped to the image.
/// Only pixels where `wanted` is true are computed; the others are 0.
#[allow(clippy::too_many_arguments)]
fn line_filter(
    src: &[f32],
    w: usize,
    h: usize,
    (dx, dy): (isize, isize),
    r: usize,
    erode: bool,
    wanted: impl Fn(usize) -> bool + Sync,
    out: &mut [f32],
) {
    out.par_iter_mut().enumerate().for_each(|(i, o)| {
        if !wanted(i) {
            *o = 0.0;
            return;
        }
        let (x, y) = ((i % w) as isize, (i / w) as isize);
        let mut v = src[i];
        for k in -(r as isize)..=r as isize {
            let (xx, yy) = (x + dx * k, y + dy * k);
            if xx >= 0 && yy >= 0 && xx < w as isize && yy < h as isize {
                let s = src[yy as usize * w + xx as usize];
                v = if erode { v.min(s) } else { v.max(s) };
            }
        }
        *o = v;
    });
}

/// Largest opening over the four line directions: what is left when compact sources go.
fn line_opening(src: &[f32], w: usize, h: usize, r: usize, wanted: impl Fn(usize) -> bool + Sync + Copy) -> Vec<f32> {
    let mut best = vec![0.0f32; src.len()];
    let mut eroded = vec![0.0; src.len()];
    let mut opened = vec![0.0; src.len()];
    for dir in DIRECTIONS {
        line_filter(src, w, h, dir, r, true, wanted, &mut eroded);
        line_filter(&eroded, w, h, dir, r, false, wanted, &mut opened);
        best.par_iter_mut().zip(&opened).for_each(|(b, v)| *b = b.max(*v));
    }
    best
}

/// Soft mask of compact sources (0..1) and the luminance with them filled in.
fn separate_stars(l: &[f32], w: usize, h: usize, factor: usize, model: &Model) -> (Vec<f32>, Vec<f32>) {
    let r = scaled(STAR_R, factor);
    let opened = line_opening(l, w, h, r, |_| true);
    let mut core: Vec<f32> = l
        .par_iter()
        .zip(&opened)
        .map(|(v, o)| {
            let lo = STAR_MIN.max(6.0 * model.sigma(0, *o));
            smoothstep(lo, 2.0 * lo, v - o)
        })
        .collect();
    // Large saturated stars: compact even at the wider size.
    if l.par_iter().any(|v| *v > SATURATED) {
        let bright: Vec<f32> = l.par_iter().map(|v| if *v > SATURATED { 1.0 } else { 0.0 }).collect();
        let wide = line_opening(&bright, w, h, scaled(CORE_R, factor), |i| bright[i] > 0.0);
        core.par_iter_mut().zip(&bright).zip(&wide).for_each(|((c, b), o)| *c = c.max(b - o));
    }
    // Grow over the wings of the profile, then soften the outline.
    let grow = scaled(3.0, factor);
    let mut wide = vec![0.0; l.len()];
    let mut grown = vec![0.0; l.len()];
    line_filter(&core, w, h, (1, 0), grow, false, |_| true, &mut wide);
    line_filter(&wide, w, h, (0, 1), grow, false, |_| true, &mut grown);
    let mask = box_f32(&grown, w, h, 1);

    let weight: Vec<f32> = mask.par_iter().map(|m| (1.0 - m).max(0.0)).collect();
    let weighted: Vec<f32> = l.par_iter().zip(&weight).map(|(v, k)| v * k).collect();
    let (sum, total) = (box_f32(&weighted, w, h, 2 * r), box_f32(&weight, w, h, 2 * r));
    // A wider window for the middle of large stars, which the narrow one cannot see past.
    let far = scaled(CORE_R, factor).max(2 * r);
    let (far_sum, far_total) = (box_f32(&weighted, w, h, far), box_f32(&weight, w, h, far));
    let filled: Vec<f32> = (0..l.len())
        .into_par_iter()
        .map(|i| {
            if mask[i] <= 0.0 {
                return l[i];
            }
            let narrow = smoothstep(0.02, 0.2, total[i]);
            // With no sky in reach at all, fall back to the opening.
            let wide = if far_total[i] > 0.02 { far_sum[i] / far_total[i] } else { opened[i] };
            let near = if total[i] > 0.02 { sum[i] / total[i] } else { wide };
            let around = wide + (near - wide) * narrow;
            l[i] + (around.min(l[i]) - l[i]) * mask[i].min(1.0)
        })
        .collect();
    (mask, filled)
}

// ---------------------------------------------------------------- enhancement

/// The luminance change for every pixel, before masking.
fn detail(l: &[f32], w: usize, h: usize, p: &Params, factor: usize, model: &Model) -> Vec<f32> {
    let gains = gains(p, factor);
    // 1 - (1 - s)^2: the default already removes most of a star from the decomposition.
    let protect = 1.0 - (1.0 - p.star_protection).powi(2);
    let stars = (protect > 0.0).then(|| separate_stars(l, w, h, factor, model));
    let mut current: Vec<f32> = match &stars {
        Some((_, filled)) => l.par_iter().zip(filled).map(|(v, f)| v + (f - v) * protect).collect(),
        None => l.to_vec(),
    };
    // 0..4 standard deviations.
    let k2 = (4.0 * p.noise_protection).powi(2);
    let t2 = (0.05 * p.detail_threshold * p.detail_threshold).powi(2);
    let mut delta = vec![0.0f32; l.len()];
    for (j, &gain) in gains.iter().enumerate() {
        let next = smooth_plane(&current, w, h, 1 << j, Some(EDGE));
        if gain > 0.0 {
            let plane: Vec<f32> = current.par_iter().zip(&next).map(|(a, b)| a - b).collect();
            let square: Vec<f32> = plane.par_iter().map(|d| d * d).collect();
            let energy = box_f32(&square, w, h, energy_radius(j));
            delta.par_iter_mut().enumerate().for_each(|(i, out)| {
                let (d, e) = (plane[i], energy[i].max(0.0));
                let mut weight = 1.0;
                if k2 > 0.0 {
                    let sigma = model.sigma(j, next[i]);
                    if sigma > 0.0 {
                        // Signal above what noise alone would give in this window.
                        let snr = (e / (sigma * sigma) - 1.5).max(0.0);
                        weight *= snr / (snr + k2);
                    }
                }
                if t2 > 0.0 {
                    weight *= e / (e + t2);
                }
                *out += gain * weight * d / (1.0 + d.abs() / SOFT_LIMIT);
            });
        }
        current = next;
    }
    if let Some((mask, _)) = &stars {
        delta.par_iter_mut().zip(mask).for_each(|(d, m)| *d *= 1.0 - protect * m.min(1.0));
    }
    delta
}

fn luminance([r, g, b]: [f32; 3]) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// `v` (0..1) moved by `change` in luminance without leaving 0..1.
fn recolour(v: [f32; 3], change: f32) -> [f32; 3] {
    let y = luminance(v);
    let room = if change > 0.0 { 1.0 - y } else { y };
    if room <= 0.0 {
        return v;
    }
    let target = y + change / (1.0 + change.abs() / room);
    // Scaling keeps the colour; near black it would amplify colour noise, so add there.
    let t = smoothstep(0.02, 0.2, y);
    let k = if y > 0.0 { target / y } else { 1.0 };
    let out = v.map(|c| (c + target - y) * (1.0 - t) + c * k * t);
    // Outside the range: lose saturation, not luminance.
    let mut s = 1.0f32;
    for c in out {
        if c > 1.0 {
            s = s.min((1.0 - target) / (c - target));
        } else if c < 0.0 {
            s = s.min(target / (target - c));
        }
    }
    out.map(|c| (target + (c - target) * s).clamp(0.0, 1.0))
}

/// Enhances `px` (developed values, 0..1) in place. `mask` limits the effect.
pub fn apply(px: &mut [[f32; 3]], w: usize, h: usize, p: &Params, factor: usize, model: &Model, mask: &Option<View>) {
    if !p.is_active() || px.is_empty() {
        return;
    }
    let p = p.sanitized();
    let l: Vec<f32> = px
        .par_iter()
        .map(|&v| {
            let y = luminance(v);
            if y.is_finite() { y.clamp(0.0, 1.0) } else { 0.0 }
        })
        .collect();
    let delta = detail(&l, w, h, &p, factor, model);
    px.par_iter_mut().enumerate().for_each(|(i, v)| {
        let change = delta[i] * crate::local::weight(mask, i, w);
        if change != 0.0 && change.is_finite() && v.iter().all(|c| c.is_finite()) {
            *v = recolour(*v, change);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Gray image from a function of the pixel position.
    fn gray(w: usize, h: usize, f: impl Fn(usize, usize) -> f32) -> Img {
        Img { w, h, px: (0..w * h).map(|i| [f(i % w, i / w).clamp(0.0, 1.0); 3]).collect() }
    }

    /// Deterministic, roughly Gaussian noise with unit standard deviation.
    fn noise(x: usize, y: usize) -> f32 {
        let mut s = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        let mut sum = 0.0;
        for _ in 0..12 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s ^= s >> 29;
            sum += (s >> 40) as f32 / (1u64 << 24) as f32;
        }
        sum - 6.0
    }

    fn run(img: &Img, p: Params, factor: usize) -> Img {
        let model = Model::new(Noise::measure(img), img, |v| luminance(*v));
        let mut px = img.px.clone();
        apply(&mut px, img.w, img.h, &p, factor, &model, &None);
        Img { w: img.w, h: img.h, px }
    }

    fn strong() -> Params {
        Params { amount: 2.0, fine: 2.0, medium: 2.0, large: 2.0, ..Default::default() }
    }

    fn rms_change(a: &Img, b: &Img) -> f32 {
        (a.px.iter().zip(&b.px).map(|(a, b)| (a[1] - b[1]).powi(2)).sum::<f32>() / a.px.len() as f32).sqrt()
    }

    fn std_dev(i: &Img) -> f32 {
        let mean = i.px.iter().map(|p| p[1]).sum::<f32>() / i.px.len() as f32;
        (i.px.iter().map(|p| (p[1] - mean).powi(2)).sum::<f32>() / i.px.len() as f32).sqrt()
    }

    fn valid(i: &Img) -> bool {
        i.px.iter().flatten().all(|v| (0.0..=1.0).contains(v))
    }

    #[test]
    fn defaults_and_ranges() {
        let d = Params::default();
        assert_eq!(
            [d.amount, d.fine, d.medium, d.large, d.noise_protection, d.star_protection, d.detail_threshold],
            [0.5, 0.5, 0.5, 0.0, 0.5, 0.5, 0.2]
        );
        let wild = Params { amount: 9.0, fine: -1.0, medium: f32::NAN, ..d }.sanitized();
        assert_eq!([wild.amount, wild.fine, wild.medium], [2.0, 0.0, 0.0]);
    }

    #[test]
    fn zero_amount_is_bit_exact() {
        let img = gray(96, 80, |x, y| 0.3 + 0.1 * noise(x, y));
        assert_eq!(run(&img, Params { amount: 0.0, ..strong() }, 1).px, img.px);
        assert_eq!(run(&img, Params { fine: 0.0, medium: 0.0, large: 0.0, ..strong() }, 1).px, img.px);
        assert_eq!(margin(&Params { amount: 0.0, ..strong() }, 1), 0);
    }

    #[test]
    fn uniform_images_do_not_change() {
        for v in [0.0, 0.002, 0.37, 0.9, 1.0] {
            let img = gray(150, 130, |_, _| v);
            assert!(rms_change(&img, &run(&img, strong(), 1)) < 1e-6, "{v}");
        }
    }

    #[test]
    fn linear_gradients_are_preserved_up_to_the_border() {
        let img = gray(600, 400, |x, y| 0.1 + 0.6 * x as f32 / 600.0 + 0.2 * y as f32 / 400.0);
        let out = run(&img, strong(), 1);
        let worst = img.px.iter().zip(&out.px).map(|(a, b)| (a[1] - b[1]).abs()).fold(0.0, f32::max);
        assert!(worst < 2e-4, "{worst}");
    }

    #[test]
    fn each_band_enhances_its_own_scale() {
        let wave = |period: f32| gray(512, 128, move |x, _| 0.4 + 0.03 * (x as f32 * std::f32::consts::TAU / period).sin());
        let gain = |period: f32, p: Params| {
            let img = wave(period);
            std_dev(&run(&img, p, 1)) / std_dev(&img)
        };
        let only = |fine, medium, large| Params { amount: 1.0, fine, medium, large, star_protection: 0.0, noise_protection: 0.0, ..Default::default() };
        let (fine, medium, large) = (only(1.0, 0.0, 0.0), only(0.0, 1.0, 0.0), only(0.0, 0.0, 1.0));
        assert!(gain(6.0, fine) > 1.3, "{}", gain(6.0, fine));
        assert!(gain(32.0, medium) > 1.3, "{}", gain(32.0, medium));
        assert!(gain(128.0, large) > 1.3, "{}", gain(128.0, large));
        assert!(gain(6.0, fine) > gain(6.0, large) + 0.2);
        assert!(gain(128.0, large) > gain(128.0, fine) + 0.2);
    }

    #[test]
    fn nebula_structures_gain_contrast() {
        // A bright cloud with a thin filament across it.
        let img = gray(320, 320, |x, y| {
            let (dx, dy) = (x as f32 - 160.0, y as f32 - 160.0);
            let cloud = 0.25 * (-(dx * dx + dy * dy) / 7000.0).exp();
            let filament = 0.08 * (-(dy - 0.3 * dx).powi(2) / 12.0).exp() * (-(dx * dx) / 9000.0).exp();
            0.2 + cloud + filament
        });
        let out = run(&img, Params { amount: 1.0, fine: 1.0, medium: 1.0, ..Default::default() }, 1);
        let ridge = |i: &Img| i.px[160 * 320 + 160][1] - i.px[180 * 320 + 160][1];
        assert!(ridge(&out) > 1.1 * ridge(&img), "{} {}", ridge(&out), ridge(&img));
        assert!(valid(&out));
    }

    #[test]
    fn filaments_are_not_taken_for_stars() {
        let img = gray(128, 128, |x, y| {
            let line = if y.abs_diff(40) <= 1 { 0.4 } else { 0.0 };
            let star = if (x as f32 - 64.0).hypot(y as f32 - 90.0) < 3.0 { 0.6 } else { 0.0 };
            0.2 + line + star
        });
        let model = Model::new(Noise::measure(&img), &img, |v| luminance(*v));
        let l: Vec<f32> = img.px.iter().map(|&v| luminance(v)).collect();
        let (mask, filled) = separate_stars(&l, 128, 128, 1, &model);
        assert!(mask[90 * 128 + 64] > 0.9 && filled[90 * 128 + 64] < 0.25, "{}", filled[90 * 128 + 64]);
        assert!(mask[40 * 128 + 64] < 0.05, "{}", mask[40 * 128 + 64]);
    }

    #[test]
    fn stars_get_no_dark_rings_or_bloating() {
        for radius in [2.5f32, 5.0, 14.0] {
            let img = gray(256, 256, |x, y| {
                let r = (x as f32 - 128.0).hypot(y as f32 - 128.0);
                0.2 + 0.8 * (1.0 - smoothstep(radius - 1.5, radius + 1.5, r))
            });
            let out = run(&img, Params { star_protection: 1.0, ..strong() }, 1);
            for (a, b) in img.px.iter().zip(&out.px) {
                assert!((a[1] - b[1]).abs() < 0.03, "radius {radius}: {} -> {}", a[1], b[1]);
            }
        }
    }

    #[test]
    fn star_protection_reduces_the_change_around_stars() {
        let img = gray(128, 128, |x, y| 0.2 + 0.5 * (-((x as f32 - 64.0).powi(2) + (y as f32 - 64.0).powi(2)) / 8.0).exp());
        let change = |s: f32| rms_change(&img, &run(&img, Params { star_protection: s, ..strong() }, 1));
        assert!(change(1.0) < 0.3 * change(0.0), "{} {}", change(1.0), change(0.0));
    }

    #[test]
    fn noise_protection_holds_back_the_background() {
        let img = gray(256, 256, |x, y| 0.2 + 0.01 * noise(x, y));
        let amplified = |k: f32| std_dev(&run(&img, Params { noise_protection: k, star_protection: 0.0, detail_threshold: 0.0, ..strong() }, 1)) / std_dev(&img);
        let (none, half, full) = (amplified(0.0), amplified(0.5), amplified(1.0));
        assert!(none > 2.0 && half < 1.35 && full <= half && full < 1.2, "{none} {half} {full}");
    }

    #[test]
    fn faint_structure_survives_noise_protection() {
        let clean = |x: usize, y: usize| 0.2 + 0.02 * ((x as f32 / 24.0 * std::f32::consts::TAU).sin() * (y as f32 / 24.0 * std::f32::consts::TAU).sin());
        let img = gray(256, 256, |x, y| clean(x, y) + 0.008 * noise(x, y));
        // Correlation of the change with the noise-free structure.
        let enhanced = |noise_protection: f32| {
            let out = run(&img, Params { amount: 1.0, fine: 0.0, medium: 1.0, noise_protection, ..Default::default() }, 1);
            let along: f32 = (0..256 * 256).map(|i| (out.px[i][1] - img.px[i][1]) * (clean(i % 256, i / 256) - 0.2)).sum();
            let power: f32 = (0..256 * 256).map(|i| (clean(i % 256, i / 256) - 0.2).powi(2)).sum();
            along / power
        };
        let (open, guarded) = (enhanced(0.0), enhanced(0.5));
        println!("faint structure: unprotected {open}, protected {guarded}");
        assert!(guarded > 0.1 && guarded > 0.7 * open, "{guarded} of {open}");
    }

    #[test]
    fn detail_threshold_holds_back_faint_variations() {
        let img = gray(128, 128, |x, _| 0.4 + 0.004 * (x as f32).sin());
        let change = |t: f32| rms_change(&img, &run(&img, Params { detail_threshold: t, noise_protection: 0.0, ..strong() }, 1));
        assert!(change(1.0) < 0.2 * change(0.0));
    }

    #[test]
    fn extreme_values_stay_in_range() {
        let img = gray(128, 128, |x, y| if (x / 3 + y / 5) % 2 == 0 { 1.0 } else { 0.0 });
        assert!(valid(&run(&img, strong(), 1)));
        let coloured = Img { w: 64, h: 64, px: (0..4096).map(|i| if i % 7 < 3 { [1.0, 0.0, 0.0] } else { [0.0, 0.3, 1.0] }).collect() };
        assert!(valid(&run(&coloured, strong(), 1)));
        // Non-finite input neither spreads nor panics.
        let mut bad = gray(64, 64, |x, y| 0.3 + 0.05 * noise(x, y));
        bad.px[100] = [f32::NAN; 3];
        bad.px[2000] = [f32::INFINITY; 3];
        let out = run(&bad, strong(), 1);
        assert!(out.px.iter().enumerate().all(|(i, p)| i == 100 || i == 2000 || p.iter().all(|v| v.is_finite())));
        // Images smaller than the widest filter.
        for (w, h) in [(1, 1), (3, 200), (200, 3)] {
            assert!(valid(&run(&gray(w, h, |x, y| 0.5 + 0.1 * noise(x, y)), strong(), 1)));
        }
    }

    #[test]
    fn colour_keeps_its_hue() {
        let out = recolour([0.6, 0.3, 0.15], 0.1);
        assert!((out[0] / out[1] - 2.0).abs() < 1e-4 && (out[1] / out[2] - 2.0).abs() < 1e-4, "{out:?}");
        assert!(luminance(out) > luminance([0.6, 0.3, 0.15]));
    }

    #[test]
    fn output_is_deterministic_across_thread_counts() {
        let img = gray(200, 160, |x, y| 0.3 + 0.05 * noise(x, y) + if x % 50 == 25 && y % 40 == 20 { 0.6 } else { 0.0 });
        let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| run(&img, strong(), 1));
        assert_eq!(one.px, run(&img, strong(), 1).px);
    }

    #[test]
    fn a_crop_with_the_margin_matches_the_whole_image() {
        let img = gray(700, 600, |x, y| {
            let star = if (x % 61).abs_diff(30) < 3 && (y % 53).abs_diff(26) < 3 { 0.6 } else { 0.0 };
            0.25 + 0.05 * ((x as f32 / 9.0).sin() * (y as f32 / 13.0).cos()) + 0.01 * noise(x, y) + star
        });
        let p = Params { amount: 1.0, ..Default::default() };
        let model = Model::new(Noise::measure(&img), &img, |v| luminance(*v));
        let process = |i: &Img| {
            let mut px = i.px.clone();
            apply(&mut px, i.w, i.h, &p, 1, &model, &None);
            Img { w: i.w, h: i.h, px }
        };
        let m = margin(&p, 1);
        let (x0, y0, size) = (300, 250, 80);
        let whole = process(&img).crop(x0, y0, size, size);
        let part = process(&img.crop(x0 - m, y0 - m, size + 2 * m, size + 2 * m)).crop(m, m, size, size);
        let worst = whole.px.iter().zip(&part.px).map(|(a, b)| (a[1] - b[1]).abs()).fold(0.0, f32::max);
        assert!(worst < 1e-4, "{worst}, margin {m}");
    }
}
