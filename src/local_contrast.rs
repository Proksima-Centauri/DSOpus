//! Local Contrast for astronomical images: a multiscale, structure-aware enhancement of the
//! developed (display-referred) luminance. Independent of the GUI.
//!
//! 1. **Star separation.** Compact bright sources are found with a white top-hat whose
//!    openings use *line* elements, so filaments (which survive along their own direction)
//!    are not mistaken for stars. Four directions find candidates; those are then checked in
//!    sixteen, for being equally compact all round and as sharp as a star. Saturated compact
//!    cores get a second, wider test of compactness and protection over their halo. The stars are filled in
//!    from their surroundings *before* the decomposition, so they cannot leave dark rings.
//! 2. **Edge-avoiding à trous decomposition** (B3 spline, separable approximation). Strong
//!    edges are not smoothed across, which limits halos. At the image border a tap is only
//!    used together with its mirror partner, so linear gradients are reproduced exactly.
//! 3. **Selective gain.** Each plane is added on top of the unchanged image with a gain that
//!    depends on its physical scale (fine, medium, large), weighted by the local signal to
//!    noise ratio and the detail threshold, and compressed for large coefficients. The
//!    smoothest residual is never touched.
//! 4. The new luminance keeps inside 0..1 by construction, and colour follows it.
//!
//! Large images are processed in horizontal bands that overlap by the reach of all filters,
//! so working memory does not grow with the height and the result is that of one pass.
//!
//! Radii are full-resolution pixels; on a preview reduced by `factor` the plane with
//! dilation `d` stands for the scale `d * factor`, so preview and export agree.
use crate::{mask::View, processing::Img};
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
/// Halo protected around a large saturated star (full-resolution pixels).
const HALO_R: f32 = 16.0;
/// A saturated star is compact: its longest chord over its shortest stays below this.
/// Filaments, at any angle, are far more elongated.
const ELONGATED: (f32, f32) = (3.0, 4.5);
/// ...and it is at least this wide in every direction (full-resolution pixels).
const LARGE: (f32, f32) = (3.0, 6.0);
/// Lowest top-hat height (display units) that counts as a star.
const STAR_MIN: f32 = 0.05;

// ---------------------------------------------------------------- noise model

/// Planes whose noise is measured. Coarser planes hold mostly real structure, so their noise
/// is derived from the finer ones.
const MEASURED: usize = 2;
/// Noise of plane j + 1 relative to plane j beyond the measured ones (B3 spline, white noise).
const DECAY: [f32; LEVELS - MEASURED] = [0.43, 0.48, 0.5, 0.5, 0.5];
const TILE: usize = 96;
/// Tiles per axis.
const GRID: usize = 10;
/// Brightness groups of the tiles; each has its own noise.
const GROUPS: usize = 4;
const BINS: usize = 32;

/// Pixel noise of linear (undeveloped) data in each measured wavelet plane, as a function of
/// the linear brightness. Measured on the image that will be processed (full resolution or
/// proxy), so correlated noise is included.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Noise {
    /// Linear level of each brightness group, ascending.
    level: [f32; GROUPS],
    sigma: [[f32; MEASURED]; GROUPS],
}

/// [level, noise of each measured plane] of one tile; `None` if it is mostly empty.
fn measure_tile(img: &Img, x0: usize, y0: usize, tw: usize, th: usize) -> Option<(f32, [f32; MEASURED])> {
    let mut current: Vec<f32> = (0..tw * th)
        .map(|k| {
            let p = img.px[(y0 + k / tw) * img.w + x0 + k % tw];
            let v = (p[0] + p[1] + p[2]) / 3.0;
            if v.is_finite() { v } else { 0.0 }
        })
        .collect();
    // Exact zeros are the empty borders of a stack. Coefficients that reach into them
    // would read the edge as noise, or the border as noiseless.
    let empty: Vec<bool> = current.iter().map(|v| *v == 0.0).collect();
    let valid: Vec<bool> = (0..tw * th)
        .map(|i| {
            let (x, y) = (i % tw, i / tw);
            !(empty[i]
                || empty[y * tw + x.saturating_sub(4)]
                || empty[y * tw + (x + 4).min(tw - 1)]
                || empty[y.saturating_sub(4) * tw + x]
                || empty[(y + 4).min(th - 1) * tw + x])
        })
        .collect();
    let count = valid.iter().filter(|v| **v).count();
    if count * 4 < tw * th {
        return None;
    }
    let median = |mut v: Vec<f32>| {
        let mid = v.len() / 2;
        *v.select_nth_unstable_by(mid, f32::total_cmp).1
    };
    let keep = |v: &[f32]| v.iter().zip(&valid).filter(|(_, k)| **k).map(|(v, _)| *v).collect::<Vec<f32>>();
    let level = median(keep(&current));
    let (mut rows, mut next) = (vec![0.0; tw * th], vec![0.0; tw * th]);
    let mut sigma = [0.0; MEASURED];
    for (j, s) in sigma.iter_mut().enumerate() {
        smooth_plane(&current, tw, th, 1 << j, None, &mut rows, &mut next);
        let d: Vec<f32> = current.iter().zip(&next).map(|(a, b)| (a - b).abs()).collect();
        *s = median(keep(&d)) * 1.4826;
        std::mem::swap(&mut current, &mut next);
    }
    Some((level, sigma))
}

impl Noise {
    /// Median absolute wavelet coefficient on a grid of tiles. The tiles are grouped by
    /// brightness, and the quieter quarter of each group stands for its noise.
    pub fn measure(img: &Img) -> Self {
        let (tw, th) = (TILE.min(img.w), TILE.min(img.h));
        let mut tiles: Vec<(f32, [f32; MEASURED])> = (0..GRID * GRID)
            .into_par_iter()
            .filter_map(|i| {
                let x0 = (img.w - tw) * (i % GRID) / (GRID - 1);
                let y0 = (img.h - th) * (i / GRID) / (GRID - 1);
                measure_tile(img, x0, y0, tw, th)
            })
            .collect();
        tiles.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut noise = Self::default();
        if tiles.is_empty() {
            return noise;
        }
        for g in 0..GROUPS {
            let a = (g * tiles.len() / GROUPS).min(tiles.len() - 1);
            let group = &tiles[a..((g + 1) * tiles.len() / GROUPS).max(a + 1)];
            noise.level[g] = group[group.len() / 2].0;
            for j in 0..MEASURED {
                // Constant tiles say nothing about the noise.
                let mut v: Vec<f32> = group.iter().map(|t| t.1[j]).filter(|v| *v > 0.0).collect();
                v.sort_by(f32::total_cmp);
                noise.sigma[g][j] = v.get(v.len() / 4).copied().unwrap_or(0.0);
            }
        }
        // A group full of fine structure must not pass for a very noisy one.
        for j in 0..MEASURED {
            let least = noise.sigma.iter().map(|s| s[j]).filter(|v| *v > 0.0).fold(f32::INFINITY, f32::min);
            noise.sigma.iter_mut().for_each(|s| s[j] = s[j].min(4.0 * least));
        }
        noise
    }

    /// Noise of the measured planes at linear brightness `v`.
    fn at(&self, v: f32) -> [f32; MEASURED] {
        let i = (1..GROUPS).find(|&i| v < self.level[i]).unwrap_or(GROUPS - 1);
        let span = self.level[i] - self.level[i - 1];
        let t = if span > 0.0 { ((v - self.level[i - 1]) / span).clamp(0.0, 1.0) } else { 1.0 };
        std::array::from_fn(|j| self.sigma[i - 1][j] + (self.sigma[i][j] - self.sigma[i - 1][j]) * t)
    }
}

/// How the linear noise appears after development: noise at the matching linear brightness
/// times the slope of the whole per-pixel pipeline, by developed luminance.
pub struct Model {
    sigma: [[f32; MEASURED]; BINS],
}

impl Model {
    /// `develop` maps a linear pixel to its developed luminance. `sample` is the whole image.
    pub fn new(noise: Noise, sample: &Img, develop: impl Fn(&[f32; 3]) -> f32) -> Self {
        let h = noise.sigma[0][0].max(1e-4);
        let step = (sample.px.len() / 20_000).max(1);
        let (mut slopes, mut levels, mut n) = ([0.0f64; BINS], [0.0f64; BINS], [0u32; BINS]);
        for p in sample.px.iter().step_by(step) {
            let y = develop(p);
            let slope = (develop(&p.map(|v| v + h)) - y) / h;
            let level = (p[0] + p[1] + p[2]) / 3.0;
            if y.is_finite() && slope.is_finite() && level.is_finite() {
                let k = ((y * BINS as f32) as usize).min(BINS - 1);
                slopes[k] += slope.abs() as f64;
                levels[k] += level as f64;
                n[k] += 1;
            }
        }
        // Luminances that do not occur in the sample take the nearest measured bin.
        let sigma = std::array::from_fn(|k| {
            (0..BINS)
                .filter(|&i| n[i] > 0)
                .min_by_key(|&i| i.abs_diff(k))
                .map_or(noise.sigma[0], |i| {
                    let slope = (slopes[i] / n[i] as f64) as f32;
                    noise.at((levels[i] / n[i] as f64) as f32).map(|s| s * slope)
                })
        });
        Self { sigma }
    }

    /// Developed-luminance noise of plane `level` where the luminance is `y`.
    fn sigma(&self, level: usize, y: f32) -> f32 {
        let at = (y * BINS as f32 - 0.5).clamp(0.0, (BINS - 1) as f32);
        let i = (at as usize).min(BINS - 2);
        let j = level.min(MEASURED - 1);
        let base = self.sigma[i][j] + (self.sigma[i + 1][j] - self.sigma[i][j]) * (at - i as f32);
        DECAY[..level.saturating_sub(MEASURED - 1)].iter().fold(base, |s, d| s * d)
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

/// How far, in pixels of the processed image, a result depends on its neighbours.
fn reach(p: &Params, factor: usize) -> usize {
    let p = p.sanitized();
    let n = gains(&p, factor).len();
    if !p.is_active() || n == 0 {
        return 0;
    }
    let wavelet = 2 * ((1usize << n) - 1) + energy_radius(n - 1);
    let stars = if p.star_protection > 0.0 {
        4 * scaled(STAR_R, factor).max(scaled(CORE_R, factor))
    } else {
        0
    };
    wavelet + stars
}

/// The same in full-resolution pixels: how much a crop needs around it.
pub fn margin(p: &Params, factor: usize) -> usize {
    reach(p, factor) * factor.max(1)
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

/// Edge-avoiding average of `c` and the mirrored pairs around it: [-d, +d, -2d, +2d].
#[inline]
fn average<const N: usize>(c: f32, v: [f32; N], edge: Option<f32>) -> f32 {
    let (mut sum, mut total) = (0.0, 1.0);
    for (k, v) in v.into_iter().enumerate() {
        let weight = TAPS[k / 2] * range_weight(v - c, edge);
        sum += weight * (v - c);
        total += weight;
    }
    c + sum / total
}

/// One à trous smoothing step with dilation `d`, as a horizontal pass into `rows` and a
/// vertical pass into `out`. A pair of taps that would leave the image is dropped.
fn smooth_plane(src: &[f32], w: usize, h: usize, d: usize, edge: Option<f32>, rows: &mut [f32], out: &mut [f32]) {
    rows.par_chunks_mut(w).zip(src.par_chunks(w)).for_each(|(out, line)| {
        let border = |x: usize| {
            let c = line[x];
            if x >= d && x + d < w { average(c, [line[x - d], line[x + d]], edge) } else { c }
        };
        // Where all four taps exist: a loop without bounds tests, which vectorises.
        let (a, b) = if w > 4 * d { (2 * d, w - 2 * d) } else { (w, w) };
        for x in (0..a).chain(b..w) {
            out[x] = if x >= 2 * d && x + 2 * d < w {
                average(line[x], [line[x - d], line[x + d], line[x - 2 * d], line[x + 2 * d]], edge)
            } else {
                border(x)
            };
        }
        if a < b {
            let n = b - a;
            let (c, l1, r1) = (&line[a..b], &line[a - d..][..n], &line[a + d..][..n]);
            let (l2, r2) = (&line[..n], &line[a + 2 * d..][..n]);
            for (i, o) in out[a..b].iter_mut().enumerate() {
                *o = average(c[i], [l1[i], r1[i], l2[i], r2[i]], edge);
            }
        }
    });
    let rows = &*rows;
    out.par_chunks_mut(w).enumerate().for_each(|(y, out)| {
        let row = |y: usize| &rows[y * w..(y + 1) * w];
        let c = row(y);
        if y >= 2 * d && y + 2 * d < h {
            let (u1, l1, u2, l2) = (row(y - d), row(y + d), row(y - 2 * d), row(y + 2 * d));
            for (x, o) in out.iter_mut().enumerate() {
                *o = average(c[x], [u1[x], l1[x], u2[x], l2[x]], edge);
            }
        } else if y >= d && y + d < h {
            let (u1, l1) = (row(y - d), row(y + d));
            for (x, o) in out.iter_mut().enumerate() {
                *o = average(c[x], [u1[x], l1[x]], edge);
            }
        } else {
            out.copy_from_slice(c);
        }
    });
}

/// Mean of `value` over windows of radius `r` clipped to the image, into `out`. The same
/// result as `mask::box_f32`, without its copies and transposes.
fn box_mean(value: impl Fn(usize) -> f32 + Sync, w: usize, h: usize, r: usize, rows: &mut [f32], out: &mut [f32]) {
    rows.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
        let at = y * w;
        let mut sum: f64 = (0..r.min(w)).map(|x| value(at + x) as f64).sum();
        for (x, o) in o.iter_mut().enumerate() {
            if x + r < w {
                sum += value(at + x + r) as f64;
            }
            if x > r {
                sum -= value(at + x - r - 1) as f64;
            }
            *o = (sum / ((x + r + 1).min(w) - x.saturating_sub(r)) as f64) as f32;
        }
    });
    // Running column sums, restarted for each strip of rows so that strips run in parallel.
    let rows = &*rows;
    let strip = (4 * r).max(64);
    out.par_chunks_mut(w * strip).enumerate().for_each(|(s, out)| {
        let y0 = s * strip;
        let mut sum = vec![0.0f64; w];
        for y in y0.saturating_sub(r + 1)..(y0 + r).min(h) {
            sum.iter_mut().zip(&rows[y * w..(y + 1) * w]).for_each(|(s, v)| *s += *v as f64);
        }
        for (dy, o) in out.chunks_mut(w).enumerate() {
            let y = y0 + dy;
            if y + r < h {
                sum.iter_mut().zip(&rows[(y + r) * w..(y + r + 1) * w]).for_each(|(s, v)| *s += *v as f64);
            }
            if y > r {
                sum.iter_mut().zip(&rows[(y - r - 1) * w..(y - r) * w]).for_each(|(s, v)| *s -= *v as f64);
            }
            let n = ((y + r + 1).min(h) - y.saturating_sub(r)) as f64;
            o.iter_mut().zip(&sum).for_each(|(o, s)| *o = (s / n) as f32);
        }
    });
}

// ---------------------------------------------------------------- stars

/// Line directions of the candidate search.
const DIRECTIONS: [(isize, isize); 4] = [(1, 0), (0, 1), (1, 1), (1, -1)];
/// Directions (over half a turn) in which a candidate is checked.
const ANGLES: usize = 16;
/// A star is this equally compact all round: its smallest top-hat over its largest.
const ROUND: (f32, f32) = (0.3, 0.55);
/// ...and this sharp: the part of its top-hat that a window of half the size already finds.
/// Soft knots of nebulosity from about 12 px (FWHM) are partly kept out, wider ones mostly. It leans towards
/// stars: a stretched star is broad too, and missing one costs more than missing a knot.
const SHARP: (f32, f32) = (0.38, 0.45);
/// Longest line profile: 4 r + 1 samples.
const PROFILE: usize = 4 * CORE_R as usize + 1;

/// Minimum (`erode`) or maximum along a line of half-length `r`, clipped to the image.
/// Rows in which `rows` is false are set to 0.
#[allow(clippy::too_many_arguments)]
fn line_filter(
    src: &[f32],
    w: usize,
    h: usize,
    (dx, dy): (isize, isize),
    r: usize,
    erode: bool,
    rows: impl Fn(usize) -> bool + Sync,
    out: &mut [f32],
) {
    out.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
        if !rows(y) {
            o.fill(0.0);
            return;
        }
        o.copy_from_slice(&src[y * w..(y + 1) * w]);
        for k in -(r as isize)..=r as isize {
            let (yy, shift) = (y as isize + dy * k, dx * k);
            let n = w as isize - shift.abs();
            if yy < 0 || yy >= h as isize || n <= 0 {
                continue;
            }
            let (to, from) = ((-shift).max(0) as usize, yy as usize * w + shift.max(0) as usize);
            let pairs = o[to..to + n as usize].iter_mut().zip(&src[from..from + n as usize]);
            if erode {
                pairs.for_each(|(o, s)| *o = o.min(*s));
            } else {
                pairs.for_each(|(o, s)| *o = o.max(*s));
            }
        }
    });
}

/// Largest opening over the four line directions: what is left when compact sources go.
fn line_opening(src: &[f32], w: usize, h: usize, r: usize, rows: impl Fn(usize) -> bool + Sync + Copy) -> Vec<f32> {
    let mut best = vec![0.0f32; src.len()];
    let mut eroded = vec![0.0; src.len()];
    let mut opened = vec![0.0; src.len()];
    for dir in DIRECTIONS {
        // The dilation reads eroded values up to `r` rows away.
        let near = |y: usize| (y.saturating_sub(r)..(y + r + 1).min(h)).any(rows);
        line_filter(src, w, h, dir, r, true, near, &mut eroded);
        line_filter(&eroded, w, h, dir, r, false, rows, &mut opened);
        best.par_iter_mut().zip(&opened).for_each(|(b, v)| *b = b.max(*v));
    }
    best
}

/// One sample of a line profile: offset of its upper left pixel and bilinear fractions.
#[derive(Clone, Copy)]
struct Tap {
    x: isize,
    y: isize,
    fx: f32,
    fy: f32,
}

/// Profiles of 4 r + 1 samples, one pixel apart, in `ANGLES` directions.
fn profiles(r: usize) -> Vec<Vec<Tap>> {
    let split = |v: f32| {
        let v = if (v - v.round()).abs() < 1e-3 { v.round() } else { v };
        (v.floor() as isize, v - v.floor())
    };
    (0..ANGLES)
        .map(|a| {
            let (sin, cos) = (std::f32::consts::PI * a as f32 / ANGLES as f32).sin_cos();
            (-2 * r as isize..=2 * r as isize)
                .map(|k| {
                    let ((x, fx), (y, fy)) = (split(k as f32 * cos), split(k as f32 * sin));
                    Tap { x, y, fx, fy }
                })
                .collect()
        })
        .collect()
}

/// Grey opening of a profile at its middle: the best minimum of any window of `len`
/// consecutive samples (prefix and suffix minima of blocks of `len`).
fn open_1d(s: &[f32], len: usize) -> f32 {
    let (mut head, mut tail) = ([0.0f32; PROFILE], [0.0f32; PROFILE]);
    for (i, v) in s.iter().enumerate() {
        head[i] = if i % len == 0 { *v } else { head[i - 1].min(*v) };
    }
    for i in (0..s.len()).rev() {
        tail[i] = if i % len == len - 1 || i + 1 == s.len() { s[i] } else { tail[i + 1].min(s[i]) };
    }
    (0..=s.len() - len).fold(f32::MIN, |best, i| best.max(tail[i].min(head[i + len - 1])))
}

/// Openings of the neighbourhood of one pixel over all profile directions.
struct Openings {
    /// Largest and smallest over the directions, window of 2 r + 1.
    most: f32,
    least: f32,
    /// Largest with a window of about half that.
    small: f32,
}

fn openings(src: &[f32], w: usize, h: usize, i: usize, r: usize, lines: &[Vec<Tap>]) -> Openings {
    let (x, y) = ((i % w) as isize, (i / w) as isize);
    let at = |x: isize, y: isize| {
        // Outside the image a sample does not limit a minimum.
        if x >= 0 && y >= 0 && x < w as isize && y < h as isize { src[y as usize * w + x as usize] } else { f32::INFINITY }
    };
    let half = r.div_ceil(2);
    let mut found = Openings { most: f32::MIN, least: f32::MAX, small: f32::MIN };
    let mut s = [0.0f32; PROFILE];
    for line in lines {
        for (s, t) in s.iter_mut().zip(line) {
            let (x, y) = (x + t.x, y + t.y);
            let mix = |a: f32, b: f32, f: f32| if f == 0.0 { a } else { a + (b - a) * f };
            let top = if t.fx == 0.0 { at(x, y) } else { mix(at(x, y), at(x + 1, y), t.fx) };
            *s = if t.fy == 0.0 {
                top
            } else {
                let low = if t.fx == 0.0 { at(x, y + 1) } else { mix(at(x, y + 1), at(x + 1, y + 1), t.fx) };
                mix(top, low, t.fy)
            };
            if s.is_nan() {
                *s = f32::INFINITY;
            }
        }
        let open = open_1d(&s[..line.len()], 2 * r + 1);
        found.most = found.most.max(open);
        found.least = found.least.min(open);
        found.small = found.small.max(open_1d(&s[2 * r - 2 * half..=2 * r + 2 * half], 2 * half + 1));
    }
    found
}

/// How much the saturated region around pixel `i` is compact: chords through it in `ANGLES`
/// directions must all be shorter than 2 r + 1 and of similar length.
fn compact(bright: &[f32], w: usize, h: usize, i: usize, (r, factor): (usize, usize), lines: &[Vec<Tap>]) -> f32 {
    let (x, y) = ((i % w) as isize, (i / w) as isize);
    let lit = |t: &Tap| {
        // The nearest pixel to the sample.
        let (x, y) = (x + t.x + (t.fx >= 0.5) as isize, y + t.y + (t.fy >= 0.5) as isize);
        x >= 0 && y >= 0 && x < w as isize && y < h as isize && bright[y as usize * w + x as usize] > 0.0
    };
    let (mut longest, mut shortest) = (0, usize::MAX);
    for line in lines {
        let middle = 2 * r;
        let ahead = line[middle + 1..].iter().take_while(|t| lit(t)).count();
        let behind = line[..middle].iter().rev().take_while(|t| lit(t)).count();
        let chord = 1 + ahead + behind;
        longest = longest.max(chord);
        shortest = shortest.min(chord);
        if longest > 2 * r {
            return 0.0;
        }
    }
    // Smaller ones are the business of the general test; a thin saturated ridge breaks into
    // short dashes on the pixel grid, which must not count.
    let large = smoothstep(LARGE.0, LARGE.1, (shortest * factor.max(1)) as f32);
    large * (1.0 - smoothstep(ELONGATED.0, ELONGATED.1, longest as f32 / shortest as f32))
}

/// Grey dilation by a square of half-side `r`, in place (`scratch` holds the row pass).
fn grow(v: &mut [f32], w: usize, h: usize, r: usize, scratch: &mut [f32]) {
    line_filter(v, w, h, (1, 0), r, false, |_| true, scratch);
    line_filter(scratch, w, h, (0, 1), r, false, |_| true, v);
}

/// Soft mask of compact sources (0..1) and the luminance with them filled in.
fn separate_stars(l: &[f32], w: usize, h: usize, factor: usize, model: &Model) -> (Vec<f32>, Vec<f32>) {
    let n = l.len();
    let r = scaled(STAR_R, factor);
    let opened = line_opening(l, w, h, r, |_| true);
    let lines = profiles(r);
    let mut core: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| {
            let (v, o) = (l[i], opened[i]);
            let lo = STAR_MIN.max(6.0 * model.sigma(0, o));
            if v - o <= lo {
                return 0.0;
            }
            // A candidate: look in many directions.
            let found = openings(l, w, h, i, r, &lines);
            let top = v - found.most.max(o);
            if top <= lo {
                return 0.0;
            }
            let round = smoothstep(ROUND.0, ROUND.1, top / (v - found.least).max(top));
            // On a strongly reduced preview the half window is too small to say anything.
            let sharp = if r < 4 { 1.0 } else { smoothstep(SHARP.0, SHARP.1, (v - found.small) / top) };
            smoothstep(lo, 2.0 * lo, top) * round * sharp
        })
        .collect();
    let mut scratch = vec![0.0; n];
    // Grow over the wings of the profile.
    grow(&mut core, w, h, scaled(3.0, factor), &mut scratch);
    // Large saturated stars: compact even at the wider size, and with a wider halo.
    if l.par_iter().any(|v| *v > SATURATED) {
        let bright: Vec<f32> = l.par_iter().map(|v| if *v > SATURATED { 1.0 } else { 0.0 }).collect();
        let wide_r = scaled(CORE_R, factor);
        let lines = profiles(wide_r);
        let mut large: Vec<f32> = (0..n)
            .into_par_iter()
            .map(|i| if bright[i] > 0.0 { compact(&bright, w, h, i, (wide_r, factor), &lines) } else { 0.0 })
            .collect();
        grow(&mut large, w, h, scaled(HALO_R, factor), &mut scratch);
        core.par_iter_mut().zip(&large).for_each(|(c, l)| *c = c.max(*l));
    }
    let mut mask = vec![0.0; n];
    box_mean(|i| core[i], w, h, 1, &mut scratch, &mut mask);

    // Surroundings: mean of what is not covered, in a narrow window where it sees enough.
    let free = |i: usize| (1.0 - mask[i]).max(0.0);
    let (mut sum, mut total) = (core, vec![0.0; n]);
    box_mean(|i| l[i] * free(i), w, h, 2 * r, &mut scratch, &mut sum);
    box_mean(free, w, h, 2 * r, &mut scratch, &mut total);
    // A wider window for the middle of large stars, which the narrow one cannot see past.
    let far = scaled(CORE_R, factor).max(2 * r);
    let (mut far_sum, mut far_total) = (vec![0.0; n], vec![0.0; n]);
    box_mean(|i| l[i] * free(i), w, h, far, &mut scratch, &mut far_sum);
    box_mean(free, w, h, far, &mut scratch, &mut far_total);
    sum.par_iter_mut().enumerate().for_each(|(i, out)| {
        if mask[i] <= 0.0 {
            *out = l[i];
            return;
        }
        let narrow = smoothstep(0.02, 0.2, total[i]);
        // With no sky in reach at all, fall back to the opening.
        let wide = if far_total[i] > 0.02 { far_sum[i] / far_total[i] } else { opened[i] };
        let near = if total[i] > 0.02 { *out / total[i] } else { wide };
        let around = wide + (near - wide) * narrow;
        *out = l[i] + (around.min(l[i]) - l[i]) * mask[i].min(1.0);
    });
    (mask, sum)
}

// ---------------------------------------------------------------- enhancement

/// The luminance change for every pixel, before masking.
fn detail(l: &[f32], w: usize, h: usize, p: &Params, factor: usize, model: &Model) -> Vec<f32> {
    let gains = gains(p, factor);
    let n = l.len();
    // 1 - (1 - s)^2: the default already removes most of a star from the decomposition.
    let protect = 1.0 - (1.0 - p.star_protection).powi(2);
    let (mask, mut current) = if protect > 0.0 {
        let (mask, mut filled) = separate_stars(l, w, h, factor, model);
        filled.par_iter_mut().zip(l).for_each(|(f, v)| *f = v + (*f - v) * protect);
        (Some(mask), filled)
    } else {
        (None, l.to_vec())
    };
    // 0..4 standard deviations.
    let k2 = (4.0 * p.noise_protection).powi(2);
    let t2 = (0.05 * p.detail_threshold * p.detail_threshold).powi(2);
    let (mut next, mut rows, mut energy) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let mut delta = vec![0.0f32; n];
    for (j, &gain) in gains.iter().enumerate() {
        smooth_plane(&current, w, h, 1 << j, Some(EDGE), &mut rows, &mut next);
        if gain > 0.0 {
            // `current` becomes the wavelet plane: it is not needed afterwards.
            current.par_iter_mut().zip(&next).for_each(|(c, s)| *c -= s);
            let plane = &current;
            box_mean(|i| plane[i] * plane[i], w, h, energy_radius(j), &mut rows, &mut energy);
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
        std::mem::swap(&mut current, &mut next);
    }
    if let Some(mask) = &mask {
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

/// Rows of a band that are kept, at least; and in multiples of the overlap.
const BAND_MIN: usize = 512;
const BAND_REACH: usize = 6;

/// Enhances `px` (developed values, 0..1) in place. `mask` limits the effect.
pub fn apply(px: &mut [[f32; 3]], w: usize, h: usize, p: &Params, factor: usize, model: &Model, mask: &Option<View>) {
    let band = BAND_MIN.max(BAND_REACH * reach(p, factor));
    apply_banded(px, w, h, p, factor, model, mask, band);
}

/// `apply` keeping `band` rows of each pass.
#[allow(clippy::too_many_arguments)]
fn apply_banded(px: &mut [[f32; 3]], w: usize, h: usize, p: &Params, factor: usize, model: &Model, mask: &Option<View>, band: usize) {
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
    let overlap = reach(&p, factor);
    for y0 in (0..h).step_by(band) {
        let y1 = (y0 + band).min(h);
        let (top, bottom) = (y0.saturating_sub(overlap), (y1 + overlap).min(h));
        let delta = detail(&l[top * w..bottom * w], w, bottom - top, &p, factor, model);
        px[y0 * w..y1 * w].par_iter_mut().enumerate().for_each(|(k, v)| {
            let i = y0 * w + k;
            let change = delta[i - top * w] * crate::local::weight(mask, i, w);
            if change != 0.0 && change.is_finite() && v.iter().all(|c| c.is_finite()) {
                *v = recolour(*v, change);
            }
        });
    }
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

    // ------------------------------------------------------------ optimisations

    /// Deterministic values in 0..1 for comparing implementations.
    fn random(n: usize) -> Vec<f32> {
        (0..n).map(|i| (i as u32).wrapping_mul(2654435761).rotate_left(7).wrapping_mul(2246822519) as f32 / u32::MAX as f32).collect()
    }

    #[test]
    fn box_mean_equals_the_mask_box_filter() {
        let (w, h) = (131, 397);
        let src = random(w * h);
        let (mut rows, mut out) = (vec![0.0; w * h], vec![0.0; w * h]);
        for r in [1, 2, 16, 48, 200, 500] {
            box_mean(|i| src[i], w, h, r, &mut rows, &mut out);
            let reference = crate::mask::box_f32(&src, w, h, r);
            let worst = out.iter().zip(&reference).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(worst < 1e-6, "radius {r}: {worst}");
        }
    }

    #[test]
    fn smoothing_equals_the_plain_loop() {
        for (w, h) in [(97, 83), (5, 40), (40, 5), (1, 1)] {
            let src = random(w * h);
            let (mut rows, mut out) = (vec![0.0; w * h], vec![0.0; w * h]);
            for d in [1, 2, 4, 16, 64] {
                let pass = |src: &[f32], (dx, dy): (usize, usize)| -> Vec<f32> {
                    (0..w * h)
                        .map(|i| {
                            let (x, y) = (i % w, i / w);
                            let (at, len, step) = if dx == 1 { (x, w, 1) } else { (y, h, w * dy) };
                            let (c, mut sum, mut total) = (src[i], 0.0, 1.0);
                            for (k, tap) in TAPS.iter().enumerate() {
                                let r = (k + 1) * d;
                                if at >= r && at + r < len {
                                    for v in [src[i - r * step], src[i + r * step]] {
                                        let weight = tap * range_weight(v - c, Some(EDGE));
                                        sum += weight * (v - c);
                                        total += weight;
                                    }
                                }
                            }
                            c + sum / total
                        })
                        .collect()
                };
                smooth_plane(&src, w, h, d, Some(EDGE), &mut rows, &mut out);
                assert_eq!(out, pass(&pass(&src, (1, 0)), (0, 1)), "{w} x {h}, dilation {d}");
            }
        }
    }

    #[test]
    fn line_filters_equal_the_plain_loop() {
        let (w, h) = (53, 41);
        let src = random(w * h);
        let mut out = vec![0.0; w * h];
        for dir in DIRECTIONS {
            for (r, erode) in [(3, true), (7, false), (60, true)] {
                line_filter(&src, w, h, dir, r, erode, |_| true, &mut out);
                for (i, got) in out.iter().enumerate() {
                    let mut v = src[i];
                    for k in -(r as isize)..=r as isize {
                        let (x, y) = ((i % w) as isize + dir.0 * k, (i / w) as isize + dir.1 * k);
                        if x >= 0 && y >= 0 && x < w as isize && y < h as isize {
                            let s = src[y as usize * w + x as usize];
                            v = if erode { v.min(s) } else { v.max(s) };
                        }
                    }
                    assert_eq!(*got, v, "{dir:?} {r} at {i}");
                }
            }
        }
        for len in [3, 9, 15, 49] {
            let s = random(97);
            let plain = (0..=s.len() - len).map(|i| s[i..i + len].iter().copied().fold(f32::MAX, f32::min)).fold(f32::MIN, f32::max);
            assert_eq!(open_1d(&s, len), plain, "{len}");
        }
    }

    #[test]
    fn banded_processing_equals_one_pass() {
        let img = gray(500, 1400, |x, y| {
            let star = if (x % 61).abs_diff(30) < 3 && (y % 53).abs_diff(26) < 3 { 0.6 } else { 0.0 };
            let big = if (x as f32 - 250.0).hypot(y as f32 - 700.0) < 14.0 { 0.8 } else { 0.0 };
            0.25 + 0.05 * ((x as f32 / 9.0).sin() * (y as f32 / 13.0).cos()) + 0.01 * noise(x, y) + star + big
        });
        let model = Model::new(Noise::measure(&img), &img, |v| luminance(*v));
        for p in [Params { amount: 1.0, ..Default::default() }, strong()] {
            let with = |band: usize| {
                let mut px = img.px.clone();
                apply_banded(&mut px, img.w, img.h, &p, 1, &model, &None, band);
                px
            };
            let (one, many) = (with(img.h), with(233));
            let worst = one.iter().zip(&many).map(|(a, b)| (a[1] - b[1]).abs()).fold(0.0, f32::max);
            assert!(worst < 1e-5, "{worst}");
        }
    }

    // ------------------------------------------------------------ star detection

    fn luma(img: &Img) -> Vec<f32> {
        img.px.iter().map(|&v| luminance(v)).collect()
    }

    fn star_mask(img: &Img) -> Vec<f32> {
        let model = Model::new(Noise::measure(img), img, |v| luminance(*v));
        separate_stars(&luma(img), img.w, img.h, 1, &model).0
    }

    /// A Gaussian ridge through the middle at `degrees`, and its mean mask value on the crest.
    fn filament_mask(degrees: f32, sigma: f32, peak: f32) -> f32 {
        let (sin, cos) = degrees.to_radians().sin_cos();
        let img = gray(160, 160, |x, y| {
            let (dx, dy) = (x as f32 - 80.0, y as f32 - 80.0);
            let across = -dx * sin + dy * cos;
            0.2 + peak * (-across * across / (2.0 * sigma * sigma)).exp()
        });
        let mask = star_mask(&img);
        let on_crest: Vec<f32> = (-40..=40)
            .map(|k| {
                let (x, y) = (80.0 + k as f32 * cos, 80.0 + k as f32 * sin);
                mask[y.round() as usize * 160 + x.round() as usize]
            })
            .collect();
        on_crest.iter().sum::<f32>() / on_crest.len() as f32
    }

    #[test]
    fn filaments_at_any_orientation_are_not_stars() {
        let mut worst = 0.0f32;
        for step in 0..64 {
            for sigma in [1.0, 2.0, 3.5] {
                for peak in [0.15, 0.4, 0.75] {
                    let degrees = step as f32 * 2.8125;
                    let covered = filament_mask(degrees, sigma, peak);
                    worst = worst.max(covered);
                    if covered >= 0.15 {
                        println!("filament taken for stars: {degrees} degrees, sigma {sigma}, peak {peak}: {covered}");
                    }
                }
            }
        }
        println!("filaments: worst mean mask on a crest {worst}");
        assert!(worst < 0.15, "{worst}");
    }

    /// Gaussian stars at the given places.
    fn stars(w: usize, h: usize, at: &[(usize, usize)], sigma: f32, peak: f32) -> Img {
        gray(w, h, |x, y| {
            let light: f32 = at
                .iter()
                .map(|&(sx, sy)| (-((x as f32 - sx as f32).powi(2) + (y as f32 - sy as f32).powi(2)) / (2.0 * sigma * sigma)).exp())
                .sum();
            0.2 + peak * light + 0.004 * noise(x, y)
        })
    }

    #[test]
    fn dense_star_fields_are_found() {
        for (spacing, sigma) in [(12, 1.2), (16, 2.0), (26, 3.0)] {
            let at: Vec<(usize, usize)> = (0..100)
                .map(|i| (20 + i % 10 * spacing + i * 7 % 3, 20 + i / 10 * spacing + i * 5 % 3))
                .collect();
            let size = 10 * spacing + 40;
            let mask = star_mask(&stars(size, size, &at, sigma, 0.5));
            let found = at.iter().filter(|&&(x, y)| mask[y * size + x] > 0.8).count();
            println!("dense field, sigma {sigma}, spacing {spacing}: {found} of 100 found");
            assert!(found >= 95, "sigma {sigma}: {found}");
        }
    }

    /// Size and sharpness cannot fully separate a soft knot from a stretched star: between
    /// about 12 and 22 px (FWHM) a knot is only partly kept.
    #[test]
    fn soft_nebular_knots_are_kept_and_stars_of_the_same_height_are_not() {
        let at = [(64, 64)];
        for (sigma, limits) in [(1.0, 0.9..1.01), (2.0, 0.9..1.01), (3.0, 0.9..1.01), (4.0, 0.9..1.01), (7.0, 0.0..0.5), (9.0, 0.0..0.25)] {
            let covered = star_mask(&stars(128, 128, &at, sigma, 0.45))[64 * 128 + 64];
            println!("Gaussian sigma {sigma}: mask {covered}");
            assert!(limits.contains(&covered), "sigma {sigma}: {covered}");
        }
    }

    /// Stars are judged after the stretch, which widens them a lot.
    #[test]
    fn stretched_stars_keep_their_protection() {
        for sigma in [1.1f32, 1.8, 2.5] {
            let img = gray(128, 128, |x, y| {
                let d2 = (x as f32 - 64.0).powi(2) + (y as f32 - 64.0).powi(2);
                let v: f32 = 0.02 + 0.25 * (-d2 / (2.0 * sigma * sigma)).exp();
                // Midtones stretch.
                (0.06 - 1.0) * v / ((2.0 * 0.06 - 1.0) * v - 0.06)
            });
            let covered = star_mask(&img)[64 * 128 + 64];
            println!("stretched star, linear sigma {sigma}: mask {covered}");
            assert!(covered > 0.9, "sigma {sigma}: {covered}");
        }
    }

    #[test]
    fn thin_and_extended_structures_are_not_stars() {
        // A ring (planetary nebula), a sharp front between two brightnesses and a wide cloud.
        let img = gray(256, 256, |x, y| {
            let r = (x as f32 - 90.0).hypot(y as f32 - 90.0);
            let ring = 0.35 * (-(r - 40.0).powi(2) / 8.0).exp();
            let front = if y > 200 + x / 8 { 0.3 } else { 0.0 };
            let cloud = 0.3 * (-((x as f32 - 190.0).powi(2) + (y as f32 - 110.0).powi(2)) / 900.0).exp();
            0.2 + ring + front + cloud
        });
        let mask = star_mask(&img);
        let covered = mask.iter().filter(|m| **m > 0.5).count();
        assert!(covered < 40, "{covered} pixels");
    }

    #[test]
    fn large_stars_with_halos_are_protected() {
        let img = gray(320, 320, |x, y| {
            let r = (x as f32 - 160.0).hypot(y as f32 - 160.0);
            0.2 + 0.8 * (1.0 - smoothstep(10.0, 16.0, r)) + 0.35 * (-r * r / (2.0 * 14.0 * 14.0)).exp()
        });
        // Largest change in the halo, outside the saturated core.
        let halo = |s: f32| {
            let out = run(&img, Params { star_protection: s, ..strong() }, 1);
            (0..320 * 320)
                .filter(|i| {
                    let r = ((i % 320) as f32 - 160.0).hypot((i / 320) as f32 - 160.0);
                    (14.0..28.0).contains(&r)
                })
                .map(|i| (out.px[i][1] - img.px[i][1]).abs())
                .fold(0.0, f32::max)
        };
        let (open, guarded) = (halo(0.0), halo(1.0));
        println!("halo change: unprotected {open}, protected {guarded}");
        assert!(guarded < 0.4 * open, "{guarded} of {open}");
    }

    // ------------------------------------------------------------ noise

    /// Noise of the finest plane for unit white noise.
    const WHITE_0: f32 = 0.89;

    #[test]
    fn noise_is_measured_at_every_level_and_on_gradients() {
        for sigma in [0.0005, 0.004, 0.02] {
            for slope in [0.0, 0.3] {
                let flat = gray(960, 960, |x, y| 0.3 + slope * x as f32 / 960.0 + sigma * noise(x, y));
                for level in [0.31, 0.45, 0.58] {
                    let got = Noise::measure(&flat).at(level)[0];
                    assert!((got / (WHITE_0 * sigma) - 1.0).abs() < 0.12, "{sigma} {slope} at {level}: {got}");
                }
            }
        }
    }

    #[test]
    fn noise_follows_a_non_uniform_background() {
        // Shot noise: the bright side is three times as noisy as the dark side.
        let img = gray(960, 960, |x, y| {
            let t = x as f32 / 959.0;
            0.1 + 0.5 * t + 0.003 * (1.0 + 2.0 * t) * noise(x, y)
        });
        let n = Noise::measure(&img);
        let (dark, bright) = (n.at(0.15)[0], n.at(0.55)[0]);
        assert!(bright / dark > 1.7 && bright / dark < 3.0, "{dark} {bright}");
    }

    #[test]
    fn structure_and_empty_borders_do_not_change_the_noise() {
        let clean = gray(960, 960, |x, y| 0.3 + 0.004 * noise(x, y));
        // Filaments and clouds over the whole frame.
        let busy = gray(960, 960, |x, y| {
            0.3 + 0.1 * ((x as f32 / 23.0).sin() * (y as f32 / 31.0).cos()) + 0.004 * noise(x, y)
        });
        // A rotated stack: a quarter of the frame is exact zeros.
        let mut bordered = gray(960, 960, |x, y| 0.3 + 0.004 * noise(x, y));
        bordered.px.iter_mut().enumerate().for_each(|(i, p)| {
            if i % 960 + i / 960 < 500 || i % 960 < 150 {
                *p = [0.0; 3];
            }
        });
        let expected = WHITE_0 * 0.004;
        for (name, img) in [("clean", &clean), ("busy", &busy), ("bordered", &bordered)] {
            let got = Noise::measure(img).at(0.3)[0];
            println!("noise, {name}: {got} (expected {expected})");
            assert!((got / expected - 1.0).abs() < 0.15, "{name}: {got}");
        }
    }
}

