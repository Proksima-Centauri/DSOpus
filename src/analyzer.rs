//! HDR Image Analyzer: measurements of the full-resolution working image. Independent of
//! the GUI, and it only reports numbers; deciding what to do with them comes later.
//!
//! Values are read as they are stored (normalised, normally linear), without any stretch.
//!
//! * A pixel with a NaN or infinite sample is *invalid*; a region of exact zeros connected
//!   to the image border is *empty* (stacking or rotation canvas). Neither enters the
//!   statistics. Zeros inside the picture are data: black clipping or dead pixels.
//! * Percentiles, median and MAD are exact (from sorted samples, not from the histogram).
//!   That costs one temporary `f32` per pixel.
//! * Noise comes from differences of neighbouring pixels, so gradients and nebulosity do
//!   not inflate it. It assumes uncorrelated noise: debayered, resampled or denoised data
//!   read lower than the true value.
//! * `Background::noise_reliability` says whether that noise estimate can be believed:
//!   an estimate of zero means "not measurable", never "noiseless", and quantised data
//!   (whole ADU steps) cannot resolve noise below about two steps.
//! * `Background::sky` says how much of the frame the background estimate can stand for:
//!   the fraction of tiles consistent with a fitted sky surface, the fraction significantly
//!   above it, and whether `Background::level` can be trusted. Nothing here changes the
//!   existing measurements.
// The analysis window does not show every statistic yet (min, mean, standard deviation,
// median, MAD), so those fields are computed but may go unread outside the tests.
#![cfg_attr(not(test), allow(dead_code))]

use crate::{processing::Img, Doc};
use rayon::prelude::*;
use std::sync::Arc;

/// Histogram bins over 0..1. Bin `i` is centred on `i / 65535`: one bin per 16-bit level.
pub const BINS: usize = 65536;
/// The percentiles (in percent) reported in `ChannelStats::percentiles`, in this order.
pub const PERCENTILES: [f64; 10] = [0.1, 1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0, 99.9, 99.99];
/// Turns the MAD of normally distributed data into its standard deviation.
pub const MAD_TO_SIGMA: f64 = 1.482_602_218_505_602;

/// Tolerance of the clipping tests: half a 16-bit step.
const HALF_STEP: f32 = 0.5 / 65535.0;
/// Samples needed at the maximum before it counts as a flat top.
const PLATEAU: usize = 16;
/// Side of the background tiles.
const TILE: usize = 64;
/// Valid pixels (and neighbour pairs) a tile needs to be measured.
const TILE_MIN: usize = 16;

/// Noise estimates below this many quantisation steps can be off by 90 % or read zero; up to
/// 4 steps, by about 35 %; beyond, by about 16 %. Simulated: integer-rounded Gaussian noise,
/// 64 x 64 samples, `measure_tile`'s estimator.
const NOISE_UNRELIABLE_BELOW: f64 = 2.0;
const NOISE_COARSE_BELOW: f64 = 4.0;
/// Standard error of a median is this times sigma / sqrt(n): sqrt(pi / 2).
const MEDIAN_SE: f64 = 1.253_314_137_315_500_3;
/// A tile differs from the sky when its median is this many standard errors away. The
/// one-sided normal tail beyond it is `TAIL`.
const SIGNIFICANCE: f64 = 3.0;
const TAIL: f64 = 0.001_349_898;
/// The sky surface starts as the lowest eighth of the tile medians (the quantile of the median
/// of the darkest quarter, which is what `background` uses), moved up by this quantile's
/// normal z-score to the centre of the sky distribution.
const SKY_QUANTILE: f64 = 0.125;
const SKY_QUANTILE_Z: f64 = 1.150_349_380_376_008;
/// Tiles for a surface of three coefficients, each backed by `SKY_QUANTILE` of the tiles.
const MIN_TILES: usize = 24;
/// Tiles a sky surface can rest on: three per coefficient.
const MIN_SUPPORT: usize = 9;
/// With at least this fraction of the tiles above the sky, the median of the whole image lies
/// in the signal: the image is object-dominated.
const OBJECT_DOMINATED: f64 = 0.5;
/// Tiny pull of the plane's slopes towards zero: a single row or column of tiles stays solvable.
const RIDGE: f64 = 1e-9;
/// Absolute slack for the tile tests, far below any 16-bit step.
const SLACK: f64 = 1e-12;
const QUANTILE_ITERATIONS: usize = 60;
const REFINE_ITERATIONS: usize = 8;
const DESCENTS: usize = 8;
/// Lag of the correlation-aware noise estimate: far enough for the short-range correlation of
/// debayered or resampled data to have died out. `LAG_CHECK` shows whether it has.
const LAG_FAR: usize = 8;
const LAG_CHECK: usize = 4;
/// The quantile of |second difference| used for the empirical tile floor, and the value that
/// quantile has for a standard normal variable. A low quantile ignores edges and objects.
const FLOOR_QUANTILE: f64 = 25.0;
const FLOOR_QUANTILE_Z: f64 = 0.318_639_363_964_375;

#[derive(Clone, Copy, Default)]
pub struct Options {
    /// Sensor saturation level in the image's normalised units, if known (for example
    /// `SATURATE` divided by the file's scale). Float FITS data normalised by its own
    /// maximum always reaches 1.0, so 1.0 is not assumed.
    pub saturation: Option<f32>,
}

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct PixelCounts {
    pub total: usize,
    /// Pixels the statistics are computed from.
    pub valid: usize,
    pub empty: usize,
    /// Pixels with at least one NaN or infinite sample.
    pub invalid: usize,
    pub nan_samples: usize,
    pub infinite_samples: usize,
}

/// Counts among the valid samples of one channel.
#[derive(Clone, Copy, Default, Debug)]
pub struct Clipping {
    pub negative: usize,
    /// Exactly zero, inside the picture.
    pub zero: usize,
    pub above_one: usize,
    /// At or above `Options::saturation`; `None` if that is unknown.
    pub saturated: Option<usize>,
    /// Samples within half a 16-bit step of the channel's maximum.
    pub at_max: usize,
    /// Many samples pile up at a maximum above the median: a likely clipping level.
    /// A hint, not proof.
    pub flat_top: bool,
}

#[derive(Clone)]
pub struct ChannelStats {
    pub min: f32,
    pub max: f32,
    pub mean: f64,
    /// Population standard deviation.
    pub std_dev: f64,
    pub median: f64,
    /// Median absolute deviation from the median, unscaled.
    pub mad: f64,
    /// Linear interpolation between the closest ranks, in the order of `PERCENTILES`.
    pub percentiles: [f64; PERCENTILES.len()],
    /// `BINS` counts over 0..1; samples outside are only in `below` and `above`.
    pub histogram: Vec<u32>,
    pub below: usize,
    pub above: usize,
    pub clipping: Clipping,
}

/// Sky estimate from the darkest quarter of the tiles. Arrays are [R, G, B, luminance].
#[derive(Clone, Copy, Debug)]
pub struct Background {
    pub level: [f64; 4],
    /// Standard deviation of the pixel noise.
    pub noise: [f64; 4],
    /// 95th minus 5th percentile of the tile luminance medians: gradients and large objects.
    pub spread: f64,
    pub tiles_used: usize,
    pub tiles_total: usize,
    /// How far `noise` can be trusted. `noise` itself is as before; 0 there means "not measurable".
    pub noise_reliability: NoiseReliability,
    /// How much of the frame is sky and signal, and whether `level` can be trusted.
    pub sky: SkyCoverage,
    /// Diagnostic only: pixel noise at longer lags. Nothing reads it to make a decision.
    /// `None` if no dark tile is wide enough.
    pub correlation: Option<NoiseCorrelation>,
    /// Diagnostic only: analytic against empirical scatter of the tile medians.
    pub tile_noise: TileNoise,
}

/// Horizontal noise at several lags, on the darkest quarter of the tiles. Arrays are
/// [R, G, B, luminance]. Each sigma is the robust scatter of the pixel differences at that lag
/// divided by sqrt(2); the lag-1 value is `Background::noise`.
///
/// `rho_k = 1 - (sigma_k / sigma_far)^2`, which assumes that the noise is uncorrelated at
/// `LAG_FAR` pixels. It is not a Pearson coefficient of the pixels, so stars and structure
/// within a tile do not raise it.
///
/// Limits: horizontal only; structure finer than `LAG_FAR` pixels counts as correlation;
/// coarsely quantised data give jumpy values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NoiseCorrelation {
    pub sigma_lag2: [f64; 4],
    pub sigma_lag4: [f64; 4],
    /// The correlation-aware noise estimate (lag `LAG_FAR`).
    pub sigma_far: [f64; 4],
    /// `None` where `sigma_far` is zero (not measurable).
    pub rho_lag1: [Option<f64>; 4],
    pub rho_lag2: [Option<f64>; 4],
    /// `sigma_far / Background::noise`; `None` where the lag-1 noise is zero.
    pub ratio: [Option<f64>; 4],
}

/// Scatter of the luminance tile medians: what white noise predicts and what the image shows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TileNoise {
    /// Standard error of a tile median from the lag-1 noise (typical over tiles). Three of
    /// these, or one quantisation step if larger, is `SkyCoverage::tolerance`.
    pub analytic_se: f64,
    /// The same from `NoiseCorrelation::sigma_far`. It still treats pixels as independent.
    pub analytic_se_far: Option<f64>,
    /// Horizontally and vertically adjacent pairs of measured tiles.
    pub adjacent_pairs: usize,
    /// Robust scatter of the differences between adjacent tile medians, divided by sqrt(2).
    /// A linear gradient is removed; curvature and structure are included.
    pub adjacent_sigma: Option<f64>,
    /// Empirical per-tile floor from a low quantile of the second differences of three
    /// consecutive tiles, so that gradients and constant curvature cancel. Faint structure on
    /// the scale of a few tiles still raises it.
    pub floor: Option<f64>,
    /// `3 * max(floor, analytic_se_far or analytic_se)`, at least one quantisation step.
    /// Diagnostic only: the sky classification does not use it.
    pub tolerance: f64,
}

/// How far a noise estimate can be trusted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoiseQuality {
    /// At least 4 quantisation steps (always, for unquantised float data).
    Reliable,
    /// 2 to 4 steps: the estimate moves in coarse jumps and can be off by about a third.
    Coarse,
    /// Zero, or below 2 steps: the true noise can be far from the estimate.
    Unreliable,
}

/// Reliability of `Background::noise`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NoiseReliability {
    pub quality: NoiseQuality,
    /// A noise estimate (any of R, G, B, luminance) is exactly zero: unmeasurable, not noiseless.
    pub zero: bool,
    /// Per channel R, G, B: the smallest non-zero difference between neighbouring samples,
    /// as the median over the darkest tiles. It is the quantisation step of integer data, and
    /// tiny for float data. 0 if every neighbouring pair is equal.
    pub step: [f64; 3],
    /// Noise divided by `step`, the smallest over the channels; 0 if a channel has no step.
    pub resolution: f64,
}

/// Confidence that `Background::level` and `noise` describe the sky.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkyConfidence {
    Reliable,
    /// Usable, but the noise estimate is coarse.
    Uncertain,
    /// At least one of `SkyIssues::{few_tiles, noise_unreliable, no_sky_support, tiles_below, estimate_biased}`.
    Unreliable,
}

/// Why the sky estimate may be wrong. All false means no problem was found, not that none exists.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SkyIssues {
    /// Fewer than `MIN_TILES` measured tiles: no surface can be fitted.
    pub few_tiles: bool,
    /// `NoiseQuality::Unreliable`: the tile tests have no trustworthy yardstick.
    pub noise_unreliable: bool,
    /// `NoiseQuality::Coarse` (not an unreliability by itself).
    pub noise_coarse: bool,
    /// Fewer tiles than the eighth the estimate assumes are consistent with the sky.
    pub no_sky_support: bool,
    /// More tiles lie significantly below the sky surface than noise allows: something lower
    /// than the "sky" exists (a nebula plateau chosen as sky, cold tiles, dead regions).
    pub tiles_below: bool,
    /// `Background::level` differs from the sky surface by more than one noise sigma.
    pub estimate_biased: bool,
}

/// Where the tiles stand relative to the sky, on the luminance tile medians. Fractions are of
/// the tiles that could be measured (`Background::tiles_total`), and add up to one.
///
/// The sky is a plane over the tile grid, so a linear gradient is not signal. It starts from the
/// lowest eighth of the tiles, is centred on the sky's own distribution and refitted on the
/// tiles that agree with it; while clearly more tiles than noise allows lie below it, it
/// moves down to the lowest cluster of at least `MIN_SUPPORT` tiles.
///
/// Limits: with less than `SKY_QUANTILE` of the tiles in the sky, the lowest eighth is not sky
/// and the plane is only a lower envelope. A sky strip at one side and a bright region at the
/// other can then be fitted as a gradient, so `sky_fraction`, `gradient` and `level` are
/// indicative only; `confidence` is then `Unreliable`. Real low-frequency sky structure beyond
/// the tile-median uncertainty counts as signal, and correlated noise (debayered, resampled)
/// makes the tolerance too tight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkyCoverage {
    /// Measured tiles.
    pub tiles: usize,
    /// Tiles within `tolerance` of the sky surface.
    pub sky_fraction: f64,
    /// Tiles more than `tolerance` above it: extended signal.
    pub signal_fraction: f64,
    /// Tiles more than `tolerance` below it. In pure sky this stays near the normal tail, 0.14 %.
    pub below_fraction: f64,
    /// Tile-median tolerance, typical over tiles: 3 standard errors of a median
    /// (1.2533 sigma / sqrt(valid pixels)), but at least one quantisation step of the data.
    pub tolerance: f64,
    /// Peak-to-peak variation of the sky plane over the tile centres, in stored units.
    pub gradient: f64,
    /// The sky plane's value where `Background::level` was measured (median over its tiles).
    pub level: f64,
    /// `Background::level[3]` minus `level`. Large means the existing estimate is not the sky.
    pub estimate_offset: f64,
    pub confidence: SkyConfidence,
    pub issues: SkyIssues,
}

impl SkyCoverage {
    /// At least half the tiles are significantly above the sky, so the median of the whole image
    /// lies in the signal. Trust it only with `confidence != Unreliable` or when the surface was
    /// found below a plateau (see the type notes); with few tiles it means little.
    pub fn object_dominated(&self) -> bool {
        self.signal_fraction >= OBJECT_DOMINATED
    }
}

/// Luminance signal above the background, in units of the background noise.
#[derive(Clone, Copy, Debug)]
pub struct DynamicRange {
    /// Up to the 99.99th percentile, so that single hot pixels do not decide.
    pub ratio: f64,
    /// Up to the maximum.
    pub peak_ratio: f64,
    /// `log2(ratio)`.
    pub stops: f64,
    /// `20 log10(ratio)`.
    pub decibels: f64,
}

#[derive(Clone)]
pub struct Analysis {
    pub width: usize,
    pub height: usize,
    /// R = G = B in every valid pixel.
    pub mono: bool,
    pub pixels: PixelCounts,
    /// R, G, B.
    pub channels: [ChannelStats; 3],
    /// Rec. 709 weights, on the values as stored.
    pub luminance: ChannelStats,
    /// `None` if no tile has enough valid neighbouring pixels.
    pub background: Option<Background>,
    /// `None` without a background, noise or signal above it.
    pub dynamic_range: Option<DynamicRange>,
    /// Pixels with at least one / all three channels saturated; `None` if unknown.
    pub clipped_any: Option<usize>,
    pub clipped_all: Option<usize>,
}

fn luminance([r, g, b]: [f32; 3]) -> f32 {
    // Exact for greys: the weights do not add up to precisely one in f32.
    if r == g && g == b {
        r
    } else {
        0.2126 * r + 0.7152 * g + 0.0722 * b
    }
}

/// Plane 0..=2 is a channel, 3 is luminance.
fn sample(p: [f32; 3], plane: usize) -> f32 {
    if plane < 3 { p[plane] } else { luminance(p) }
}

fn finite(p: &[f32; 3]) -> bool {
    p.iter().all(|v| v.is_finite())
}

/// Marks the zero pixels reachable from the border through zero pixels.
fn empty_region(img: &Img) -> Vec<bool> {
    let (w, h) = (img.w, img.h);
    let mut empty = vec![false; w * h];
    let mut stack = Vec::new();
    let mut visit = |i: usize, stack: &mut Vec<usize>| {
        if !empty[i] && img.px[i] == [0.0; 3] {
            empty[i] = true;
            stack.push(i);
        }
    };
    for x in 0..w {
        visit(x, &mut stack);
        visit((h - 1) * w + x, &mut stack);
    }
    for y in 0..h {
        visit(y * w, &mut stack);
        visit(y * w + w - 1, &mut stack);
    }
    while let Some(i) = stack.pop() {
        let (x, y) = (i % w, i / w);
        if x > 0 {
            visit(i - 1, &mut stack);
        }
        if x + 1 < w {
            visit(i + 1, &mut stack);
        }
        if y > 0 {
            visit(i - w, &mut stack);
        }
        if y + 1 < h {
            visit(i + w, &mut stack);
        }
    }
    empty
}

fn sort(v: &mut [f32]) {
    v.par_sort_unstable_by(f32::total_cmp);
}

/// Percentile `p` (0..100) of sorted, non-empty data.
fn percentile(sorted: &[f32], p: f64) -> f64 {
    let rank = p / 100.0 * (sorted.len() - 1) as f64;
    let i = rank.floor() as usize;
    let (a, b) = (sorted[i] as f64, sorted[(i + 1).min(sorted.len() - 1)] as f64);
    a + (b - a) * (rank - i as f64)
}

/// Median of non-empty data, reordering it. Equal to `percentile(sorted, 50.0)`, but only
/// selects the middle values instead of sorting everything.
fn median(v: &mut [f32]) -> f64 {
    let n = v.len();
    let (_, &mut low, rest) = v.select_nth_unstable_by((n - 1) / 2, f32::total_cmp);
    if n % 2 == 1 {
        return low as f64;
    }
    let high = rest.iter().copied().min_by(f32::total_cmp).unwrap_or(low);
    (low as f64 + high as f64) / 2.0
}

/// Median and MAD; `v` is left holding the deviations from the median.
fn median_mad(v: &mut [f32]) -> (f64, f64) {
    let centre = median(v);
    v.par_iter_mut().for_each(|x| *x = (*x as f64 - centre).abs() as f32);
    (centre, median(v))
}

/// Sum in fixed chunks, so that the result does not depend on the thread scheduling.
fn sum(v: &[f32], f: impl Fn(f64) -> f64 + Sync) -> f64 {
    let parts: Vec<f64> = v.par_chunks(1 << 16).map(|c| c.iter().map(|&x| f(x as f64)).sum()).collect();
    parts.iter().sum()
}

/// `v`: the valid samples of one plane, not empty. It is reordered and overwritten.
fn channel_stats(v: &mut [f32], saturation: Option<f32>) -> ChannelStats {
    sort(v);
    let n = v.len();
    let (min, max) = (v[0], v[n - 1]);
    let mean = sum(v, |x| x) / n as f64;
    let std_dev = (sum(v, |x| (x - mean) * (x - mean)) / n as f64).sqrt();
    let percentiles = PERCENTILES.map(|p| percentile(v, p));
    let middle = percentile(v, 50.0);

    // Counts from the sorted order: `first(t)` = number of samples below `t`.
    let first = |t: f32| v.partition_point(|&x| x < t);
    let up_to = |t: f32| v.partition_point(|&x| x <= t);
    let (below, above) = (first(0.0), n - up_to(1.0));
    let at_max = n - first(max - HALF_STEP);
    let clipping = Clipping {
        negative: below,
        zero: up_to(0.0) - below,
        above_one: above,
        saturated: saturation.map(|s| n - first(s - HALF_STEP)),
        at_max,
        flat_top: at_max >= PLATEAU && max > 0.0 && max as f64 > middle + HALF_STEP as f64,
    };
    let mut histogram = vec![0u32; BINS];
    for &x in &v[below..n - above] {
        histogram[(x * (BINS - 1) as f32 + 0.5) as usize] += 1;
    }

    let mad = median_mad(v).1;
    ChannelStats { min, max, mean, std_dev, median: middle, mad, percentiles, histogram, below, above, clipping }
}

/// One measured tile.
struct Tile {
    /// Top-left pixel, [x, y].
    origin: [usize; 2],
    /// Median, for [R, G, B, luminance].
    level: [f64; 4],
    /// Noise, for [R, G, B, luminance].
    noise: [f64; 4],
    /// Smallest non-zero difference between neighbouring samples, for [R, G, B].
    step: [f64; 3],
    /// Valid pixels in the tile.
    count: usize,
    /// Tile centre in pixels, [x, y].
    centre: [f64; 2],
}

/// `None` if too little of the tile is valid.
fn measure_tile(img: &Img, valid: &[bool], tx: usize, ty: usize) -> Option<Tile> {
    let (x1, y1) = ((tx + TILE).min(img.w), (ty + TILE).min(img.h));
    let (mut level, mut noise, mut step, mut count) = ([0.0; 4], [0.0; 4], [0.0; 3], 0);
    for plane in 0..4 {
        let mut values = Vec::with_capacity(TILE * TILE);
        let mut steps = Vec::with_capacity(TILE * TILE);
        for y in ty..y1 {
            for x in tx..x1 {
                let i = y * img.w + x;
                if !valid[i] {
                    continue;
                }
                let v = sample(img.px[i], plane);
                values.push(v);
                if x + 1 < x1 && valid[i + 1] {
                    steps.push(sample(img.px[i + 1], plane) - v);
                }
            }
        }
        if values.len() < TILE_MIN || steps.len() < TILE_MIN {
            return None;
        }
        // Taken before `median_mad` overwrites the steps. Quantised samples never differ by
        // less than their quantisation step.
        if plane < 3 {
            step[plane] = steps.iter().map(|s| s.abs()).filter(|s| *s > 0.0).min_by(f32::total_cmp).unwrap_or(0.0) as f64;
        }
        count = values.len();
        level[plane] = median(&mut values);
        // The difference of two noisy pixels has sqrt(2) times the noise of one. Taking the
        // MAD about the median step removes a linear gradient.
        noise[plane] = MAD_TO_SIGMA * median_mad(&mut steps).1 / std::f64::consts::SQRT_2;
    }
    Some(Tile { origin: [tx, ty], level, noise, step, count, centre: [(tx + x1) as f64 / 2.0, (ty + y1) as f64 / 2.0] })
}

fn background(img: &Img, valid: &[bool]) -> Option<Background> {
    let origins: Vec<(usize, usize)> =
        (0..img.h).step_by(TILE).flat_map(|y| (0..img.w).step_by(TILE).map(move |x| (x, y))).collect();
    let mut tiles: Vec<_> = origins.par_iter().filter_map(|&(x, y)| measure_tile(img, valid, x, y)).collect();
    if tiles.is_empty() {
        return None;
    }
    tiles.sort_by(|a, b| a.level[3].total_cmp(&b.level[3]));
    let levels: Vec<f32> = tiles.iter().map(|t| t.level[3] as f32).collect();
    let spread = percentile(&levels, 95.0) - percentile(&levels, 5.0);
    let dark = &tiles[..tiles.len().div_ceil(4)];
    let typical = |f: &dyn Fn(&Tile) -> f64| median(&mut dark.iter().map(|t| f(t) as f32).collect::<Vec<_>>());
    let level: [f64; 4] = std::array::from_fn(|c| typical(&|t| t.level[c]));
    let noise: [f64; 4] = std::array::from_fn(|c| typical(&|t| t.noise[c]));
    let step: [f64; 3] = std::array::from_fn(|c| typical(&|t| t.step[c]));
    let noise_reliability = noise_reliability(&noise, step);
    let sky = sky_coverage(&tiles, (img.w, img.h), level[3], noise[3], &noise_reliability);
    let correlation = noise_correlation(img, valid, dark, &noise);
    let far = correlation.map(|c| c.sigma_far[3]);
    let tile_noise = tile_noise(&tiles, (img.w, img.h), noise[3], far, step);
    Some(Background {
        level,
        noise,
        spread,
        tiles_used: dark.len(),
        tiles_total: tiles.len(),
        noise_reliability,
        sky,
        correlation,
        tile_noise,
    })
}

/// Noise of one tile and plane from differences `lag` pixels apart, as in `measure_tile`.
fn lag_noise(img: &Img, valid: &[bool], [tx, ty]: [usize; 2], plane: usize, lag: usize) -> Option<f32> {
    let (x1, y1) = ((tx + TILE).min(img.w), (ty + TILE).min(img.h));
    let mut steps = Vec::with_capacity(TILE * TILE);
    for y in ty..y1 {
        for x in tx..x1.saturating_sub(lag) {
            let i = y * img.w + x;
            if valid[i] && valid[i + lag] {
                steps.push(sample(img.px[i + lag], plane) - sample(img.px[i], plane));
            }
        }
    }
    (steps.len() >= TILE_MIN).then(|| (MAD_TO_SIGMA * median_mad(&mut steps).1 / std::f64::consts::SQRT_2) as f32)
}

/// Only the dark tiles are read again, so the cost is a fraction of the tile pass.
fn noise_correlation(img: &Img, valid: &[bool], dark: &[Tile], noise: &[f64; 4]) -> Option<NoiseCorrelation> {
    // [lag][plane], the typical value over the tiles that could be measured.
    let mut sigma = [[0.0f64; 4]; 3];
    for (out, lag) in sigma.iter_mut().zip([2, LAG_CHECK, LAG_FAR]) {
        for (plane, out) in out.iter_mut().enumerate() {
            let mut v: Vec<f32> = dark.par_iter().filter_map(|t| lag_noise(img, valid, t.origin, plane, lag)).collect();
            if v.is_empty() {
                return None;
            }
            *out = median(&mut v);
        }
    }
    let [sigma_lag2, sigma_lag4, sigma_far] = sigma;
    // `noise` went through f32 in the same way, so equal inputs compare equal.
    let rho = |s: [f64; 4]| std::array::from_fn(|c| (sigma_far[c] > 0.0).then(|| 1.0 - (s[c] / sigma_far[c]).powi(2)));
    Some(NoiseCorrelation {
        sigma_lag2,
        sigma_lag4,
        sigma_far,
        rho_lag1: rho(*noise),
        rho_lag2: rho(sigma_lag2),
        ratio: std::array::from_fn(|c| (noise[c] > 0.0).then(|| sigma_far[c] / noise[c])),
    })
}

/// Works on the tile medians that are already measured; no pixel is read.
fn tile_noise(tiles: &[Tile], (w, h): (usize, usize), noise: f64, noise_far: Option<f64>, step: [f64; 3]) -> TileNoise {
    let (cols, rows) = (w.div_ceil(TILE), h.div_ceil(TILE));
    let mut grid = vec![None; cols * rows];
    for t in tiles {
        grid[t.origin[1] / TILE * cols + t.origin[0] / TILE] = Some(t.level[3]);
    }
    // First and second differences, per direction (x, then y).
    let mut first: [Vec<f64>; 2] = Default::default();
    let mut second: [Vec<f64>; 2] = Default::default();
    for y in 0..rows {
        for x in 0..cols {
            let i = y * cols + x;
            let Some(a) = grid[i] else { continue };
            for (axis, (stride, left)) in [(1, cols - x), (cols, rows - y)].into_iter().enumerate() {
                let Some(b) = (left > 1).then(|| grid[i + stride]).flatten() else { continue };
                first[axis].push(b - a);
                if let Some(c) = (left > 2).then(|| grid[i + 2 * stride]).flatten() {
                    second[axis].push(a - 2.0 * b + c);
                }
            }
        }
    }
    // |difference - median of its direction|, pooled and sorted.
    let spread = |d: [Vec<f64>; 2]| {
        let mut out = Vec::new();
        for mut v in d {
            v.sort_by(f64::total_cmp);
            if let Some(&middle) = v.get(v.len() / 2) {
                out.extend(v.iter().map(|x| (x - middle).abs() as f32));
            }
        }
        out.sort_by(f32::total_cmp);
        out
    };
    let adjacent_pairs = first[0].len() + first[1].len();
    let (first, second) = (spread(first), spread(second));
    let adjacent_sigma =
        (!first.is_empty()).then(|| MAD_TO_SIGMA * percentile(&first, 50.0) / std::f64::consts::SQRT_2);
    // The variance of a second difference of independent values is 6 times theirs.
    let floor = (!second.is_empty()).then(|| percentile(&second, FLOOR_QUANTILE) / (FLOOR_QUANTILE_Z * 6f64.sqrt()));

    let mut inverse_root: Vec<f32> = tiles.iter().map(|t| (1.0 / (t.count as f64).sqrt()) as f32).collect();
    let per_sigma = MEDIAN_SE * median(&mut inverse_root);
    let analytic_se = per_sigma * noise;
    let analytic_se_far = noise_far.map(|s| per_sigma * s);
    let scale = floor.unwrap_or(0.0).max(analytic_se_far.unwrap_or(analytic_se));
    TileNoise {
        analytic_se,
        analytic_se_far,
        adjacent_pairs,
        adjacent_sigma,
        floor,
        tolerance: (SIGNIFICANCE * scale).max(lattice(step)) + SLACK,
    }
}

/// One quantisation step of the luminance, or 0 if a channel has none.
fn lattice(step: [f64; 3]) -> f64 {
    if step.iter().all(|s| *s > 0.0) { 0.2126 * step[0] + 0.7152 * step[1] + 0.0722 * step[2] } else { 0.0 }
}

fn noise_reliability(noise: &[f64; 4], step: [f64; 3]) -> NoiseReliability {
    let zero = noise.iter().any(|n| *n <= 0.0);
    // Noise in quantisation steps; a channel without any step carries no information.
    let resolution = step.iter().zip(noise).map(|(s, n)| if *s > 0.0 { n / s } else { 0.0 }).fold(f64::INFINITY, f64::min);
    let quality = if zero || resolution < NOISE_UNRELIABLE_BELOW {
        NoiseQuality::Unreliable
    } else if resolution < NOISE_COARSE_BELOW {
        NoiseQuality::Coarse
    } else {
        NoiseQuality::Reliable
    };
    NoiseReliability { quality, zero, step, resolution }
}

/// z = p[0] + p[1] x + p[2] y over the tile grid, with x and y in 0..1.
type Plane = [f64; 3];

fn plane_at(p: &Plane, x: f64, y: f64) -> f64 {
    p[0] + p[1] * x + p[2] * y
}

/// Weighted least squares plane through `pts` = [x, y, z]. A ridge on the slopes keeps a single
/// row or column of tiles solvable (the missing slope is zero). All weights zero gives zeros.
fn fit_plane(pts: &[[f64; 3]], weight: impl Fn(usize) -> f64) -> Plane {
    let mut m = [[0.0f64; 4]; 3];
    let mut total = 0.0;
    for (i, p) in pts.iter().enumerate() {
        let w = weight(i);
        if w <= 0.0 {
            continue;
        }
        total += w;
        let row = [1.0, p[0], p[1]];
        for (r, line) in m.iter_mut().enumerate() {
            for (c, cell) in line.iter_mut().take(3).enumerate() {
                *cell += w * row[r] * row[c];
            }
            line[3] += w * row[r] * p[2];
        }
    }
    if total <= 0.0 {
        return [0.0; 3];
    }
    m[1][1] += RIDGE * total;
    m[2][2] += RIDGE * total;
    // Gauss-Jordan with partial pivoting; the sum of weights and the ridge keep the pivots non-zero.
    for col in 0..3 {
        let pivot = (col..3).max_by(|&a, &b| m[a][col].abs().total_cmp(&m[b][col].abs())).unwrap_or(col);
        m.swap(col, pivot);
        let (d, row) = (m[col][col], m[col]);
        for (r, other) in m.iter_mut().enumerate() {
            if r != col {
                let f = other[col] / d;
                other.iter_mut().zip(row).for_each(|(o, p)| *o -= f * p);
            }
        }
    }
    [m[0][3] / m[0][0], m[1][3] / m[1][1], m[2][3] / m[2][2]]
}

/// The plane with a fraction `tau` of the points below it (quantile regression by iteratively
/// reweighted least squares, a fixed number of steps, so the result is deterministic).
fn lower_plane(pts: &[[f64; 3]], tau: f64) -> Plane {
    let (lo, hi) = pts.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| (lo.min(p[2]), hi.max(p[2])));
    let floor = ((hi - lo) * 1e-9).max(1e-12);
    let mut plane = fit_plane(pts, |_| 1.0);
    for _ in 0..QUANTILE_ITERATIONS {
        let weights: Vec<f64> = pts
            .iter()
            .map(|p| {
                let r = p[2] - plane_at(&plane, p[0], p[1]);
                (if r >= 0.0 { tau } else { 1.0 - tau }) / r.abs().max(floor)
            })
            .collect();
        plane = fit_plane(pts, |i| weights[i]);
    }
    plane
}

/// A sky plane resting on the tiles of `subset`: their lower eighth, moved up by `shift` to the
/// centre of the sky distribution, then refitted on every tile that agrees with it.
fn settle(pts: &[[f64; 3]], tolerance: &[f64], subset: &[usize], shift: f64) -> Plane {
    let chosen: Vec<[f64; 3]> = subset.iter().map(|&i| pts[i]).collect();
    let mut plane = lower_plane(&chosen, SKY_QUANTILE);
    plane[0] += shift;
    for _ in 0..REFINE_ITERATIONS {
        let agrees = |i: usize| (pts[i][2] - plane_at(&plane, pts[i][0], pts[i][1])).abs() <= tolerance[i];
        if (0..pts.len()).filter(|&i| agrees(i)).count() < MIN_SUPPORT.min(pts.len()) {
            break;
        }
        let next = fit_plane(pts, |i| if agrees(i) { 1.0 } else { 0.0 });
        if next == plane {
            break;
        }
        plane = next;
    }
    plane
}

/// Most tiles that may lie significantly below the sky in a fraction of `n`: the normal tail,
/// three binomial standard deviations and one tile.
fn below_limit(n: usize) -> f64 {
    let n = n as f64;
    TAIL + 3.0 * (TAIL * (1.0 - TAIL) / n).sqrt() + 1.0 / n
}

fn sky_surface(pts: &[[f64; 3]], tolerance: &[f64], shift: f64) -> Plane {
    let n = pts.len();
    let all: Vec<usize> = (0..n).collect();
    let mut plane = settle(pts, tolerance, &all, shift);
    for _ in 0..DESCENTS {
        let lower: Vec<usize> =
            (0..n).filter(|&i| pts[i][2] - plane_at(&plane, pts[i][0], pts[i][1]) < -tolerance[i]).collect();
        if lower.len() < MIN_SUPPORT || lower.len() as f64 <= below_limit(n) * n as f64 {
            break;
        }
        let next = settle(pts, tolerance, &lower, shift);
        if next == plane {
            break;
        }
        plane = next;
    }
    plane
}

/// `tiles` are sorted by luminance level, as in `background`; `estimate` and `noise` are its
/// luminance level and noise.
fn sky_coverage(tiles: &[Tile], (w, h): (usize, usize), estimate: f64, noise: f64, check: &NoiseReliability) -> SkyCoverage {
    let n = tiles.len();
    // Medians of quantised data sit on a lattice; one step of it is the least a tile can be told apart by.
    let lattice = lattice(check.step);
    let tolerance: Vec<f64> =
        tiles.iter().map(|t| (SIGNIFICANCE * MEDIAN_SE * noise / (t.count as f64).sqrt()).max(lattice) + SLACK).collect();
    let pts: Vec<[f64; 3]> = tiles.iter().map(|t| [t.centre[0] / w as f64, t.centre[1] / h as f64, t.level[3]]).collect();
    let mut sorted = tolerance.clone();
    sorted.sort_by(f64::total_cmp);
    let typical = sorted[n / 2];
    let plane = sky_surface(&pts, &tolerance, SKY_QUANTILE_Z * typical / SIGNIFICANCE);

    let (mut sky, mut signal, mut below) = (0usize, 0usize, 0usize);
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut model = Vec::with_capacity(n);
    for (p, t) in pts.iter().zip(&tolerance) {
        let m = plane_at(&plane, p[0], p[1]);
        let r = p[2] - m;
        if r > *t {
            signal += 1;
        } else if r < -*t {
            below += 1;
        } else {
            sky += 1;
        }
        (lo, hi) = (lo.min(m), hi.max(m));
        model.push(m as f32);
    }
    // Where `Background::level` was taken: the darkest quarter of the tiles.
    let level = median(&mut model[..n.div_ceil(4)]);
    let offset = estimate - level;
    let fraction = |count: usize| count as f64 / n as f64;
    let (sky_fraction, signal_fraction, below_fraction) = (fraction(sky), fraction(signal), fraction(below));

    let issues = SkyIssues {
        few_tiles: n < MIN_TILES,
        noise_unreliable: check.quality == NoiseQuality::Unreliable,
        noise_coarse: check.quality == NoiseQuality::Coarse,
        no_sky_support: sky_fraction < SKY_QUANTILE,
        tiles_below: below_fraction > below_limit(n),
        estimate_biased: offset.abs() > noise.max(typical),
    };
    let confidence = if issues.few_tiles || issues.noise_unreliable || issues.no_sky_support || issues.tiles_below || issues.estimate_biased {
        SkyConfidence::Unreliable
    } else if issues.noise_coarse {
        SkyConfidence::Uncertain
    } else {
        SkyConfidence::Reliable
    };
    SkyCoverage {
        tiles: n,
        sky_fraction,
        signal_fraction,
        below_fraction,
        tolerance: typical,
        gradient: hi - lo,
        level,
        estimate_offset: offset,
        confidence,
        issues,
    }
}

fn dynamic_range(lum: &ChannelStats, bg: &Background) -> Option<DynamicRange> {
    let (floor, noise) = (bg.level[3], bg.noise[3]);
    let signal = lum.percentiles[PERCENTILES.len() - 1] - floor;
    if noise <= 0.0 || signal <= 0.0 {
        return None;
    }
    let ratio = signal / noise;
    Some(DynamicRange {
        ratio,
        peak_ratio: (lum.max as f64 - floor) / noise,
        stops: ratio.log2(),
        decibels: 20.0 * ratio.log10(),
    })
}

/// `None` if the image has no valid pixel or its buffer does not match its size.
pub fn analyze(img: &Img, options: &Options) -> Option<Analysis> {
    let total = img.w.checked_mul(img.h)?;
    if total == 0 || img.px.len() != total {
        return None;
    }
    let saturation = options.saturation.filter(|s| s.is_finite() && *s > 0.0);
    let empty = empty_region(img);
    let valid: Vec<bool> = img.px.par_iter().zip(&empty).map(|(p, &e)| !e && finite(p)).collect();
    let count = |f: fn(f32) -> bool| img.px.par_iter().map(|p| p.iter().filter(|v| f(**v)).count()).sum::<usize>();
    let pixels = PixelCounts {
        total,
        valid: valid.par_iter().filter(|v| **v).count(),
        empty: empty.par_iter().filter(|v| **v).count(),
        invalid: img.px.par_iter().filter(|p| !finite(p)).count(),
        nan_samples: count(f32::is_nan),
        infinite_samples: count(f32::is_infinite),
    };
    if pixels.valid == 0 {
        return None;
    }
    let good = || img.px.par_iter().zip(&valid).filter(|(_, v)| **v).map(|(p, _)| *p);
    let mono = good().all(|[r, g, b]| r == g && g == b);

    // One plane at a time, to keep the temporary memory at one value per pixel.
    let stats = |plane: usize| {
        let mut values: Vec<f32> = good().map(|p| sample(p, plane)).collect();
        channel_stats(&mut values, saturation)
    };
    let (channels, lum) = if mono {
        let s = stats(0);
        ([s.clone(), s.clone(), s.clone()], s)
    } else {
        ([stats(0), stats(1), stats(2)], stats(3))
    };

    let clipped = |all: bool| {
        saturation.map(|s| {
            let at = move |v: &f32| *v >= s - HALF_STEP;
            good().filter(|p| if all { p.iter().all(at) } else { p.iter().any(at) }).count()
        })
    };
    let background = background(img, &valid);
    let dynamic_range = background.as_ref().and_then(|b| dynamic_range(&lum, b));
    Some(Analysis {
        width: img.w,
        height: img.h,
        mono,
        pixels,
        dynamic_range,
        background,
        clipped_any: clipped(false),
        clipped_all: clipped(true),
        channels,
        luminance: lum,
    })
}

/// Analyses the full-resolution pixels of a working image, never its preview proxy
/// (`Doc::proxy` is a box-averaged copy: it loses hot pixels and lowers the noise).
pub fn analyze_doc(doc: &Doc, options: &Options) -> Option<Analysis> {
    analyze(&doc.full, options)
}

/// `analyze_doc` off the UI thread; `done` runs back on it. Takes a shared handle, so the
/// image is not copied and later edits of the working image do not disturb the analysis.
pub fn analyze_in_background(doc: Arc<Doc>, options: Options, done: impl FnOnce(Option<Analysis>) + 'static) {
    crate::ui::background(move || analyze_doc(&doc, &options), done);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grey(w: usize, h: usize, f: impl Fn(usize, usize) -> f32) -> Img {
        Img { w, h, px: (0..w * h).map(|i| [f(i % w, i / w); 3]).collect() }
    }

    fn run(img: &Img) -> Analysis {
        analyze(img, &Options::default()).expect("valid image")
    }

    fn close(a: f64, b: f64, tolerance: f64) {
        assert!((a - b).abs() <= tolerance, "{a} != {b} (tolerance {tolerance})");
    }

    /// Deterministic standard normal noise (SplitMix64 and Box-Muller).
    fn gauss(i: usize) -> f64 {
        let uniform = |n: u64| {
            let mut z = n.wrapping_add(0x9e37_79b9_7f4a_7c15);
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        };
        let n = i as u64 * 2;
        (-2.0 * (1.0 - uniform(n)).ln()).sqrt() * (std::f64::consts::TAU * uniform(n + 1)).cos()
    }

    #[test]
    fn ramp_has_known_statistics() {
        // 0.001, 0.002, ... 0.101
        let s = run(&grey(101, 1, |x, _| (x + 1) as f32 / 1000.0)).luminance;
        close(s.min as f64, 0.001, 1e-9);
        close(s.max as f64, 0.101, 1e-8);
        close(s.mean, 0.051, 1e-8);
        close(s.median, 0.051, 1e-8);
        close(s.mad, 0.025, 1e-8);
        close(s.std_dev, 850f64.sqrt() / 1000.0, 1e-8);
        for (p, v) in PERCENTILES.iter().zip(s.percentiles) {
            close(v, 0.001 + p / 1000.0, 1e-8);
        }
    }

    #[test]
    fn even_counts_interpolate() {
        let s = run(&grey(4, 1, |x, _| [0.4, 0.1, 0.3, 0.2][x])).luminance;
        close(s.median, 0.25, 1e-7);
        close(s.mad, 0.1, 1e-7);
        close(s.percentiles[3], 0.175, 1e-7);
        assert_eq!(median_mad(&mut [1.0, 2.0, 3.0, 4.0, 100.0]), (3.0, 1.0));
    }

    #[test]
    fn selection_matches_sorting() {
        for n in [1, 2, 5, 100, 1001] {
            let v: Vec<f32> = (0..n).map(|i| gauss(i) as f32).collect();
            let mut sorted = v.clone();
            sort(&mut sorted);
            assert_eq!(median(&mut v.clone()), percentile(&sorted, 50.0), "{n}");
        }
    }

    #[test]
    fn channels_and_luminance_are_separate() {
        let a = run(&Img { w: 100, h: 80, px: vec![[0.2, 0.4, 0.6]; 8000] });
        assert!(!a.mono);
        assert_eq!((a.width, a.height), (100, 80));
        for (c, v) in [0.2, 0.4, 0.6].into_iter().enumerate() {
            close(a.channels[c].median, v, 1e-7);
            assert_eq!((a.channels[c].mad, a.channels[c].std_dev), (0.0, 0.0));
            assert!(!a.channels[c].clipping.flat_top);
        }
        close(a.luminance.median, 0.2126 * 0.2 + 0.7152 * 0.4 + 0.0722 * 0.6, 1e-7);
        // No noise: no dynamic range, and no division by zero.
        assert!(a.dynamic_range.is_none());
        assert_eq!(a.background.unwrap().noise, [0.0; 4]);
    }

    #[test]
    fn histogram_keeps_every_16_bit_level() {
        let a = run(&grey(256, 256, |x, y| (y * 256 + x) as f32 / 65535.0));
        // The single zero is in the corner, so it is empty canvas.
        assert!(a.mono);
        assert_eq!((a.pixels.empty, a.pixels.valid), (1, 65535));
        let h = &a.luminance.histogram;
        assert_eq!(h.len(), BINS);
        assert_eq!(h[0], 0);
        assert!(h[1..].iter().all(|&n| n == 1));
    }

    #[test]
    fn invalid_samples_are_counted_and_left_out() {
        let mut img = grey(20, 20, |_, _| 0.5);
        img.px[0] = [f32::NAN, 0.5, 0.5];
        img.px[1] = [f32::INFINITY, f32::NEG_INFINITY, 0.5];
        img.px[2] = [f32::NAN; 3];
        let a = run(&img);
        let p = a.pixels;
        assert_eq!((p.total, p.valid, p.invalid, p.empty), (400, 397, 3, 0));
        assert_eq!((p.nan_samples, p.infinite_samples), (4, 2));
        for s in a.channels.iter().chain([&a.luminance]) {
            assert_eq!((s.min, s.max, s.mean, s.median), (0.5, 0.5, 0.5, 0.5));
        }
    }

    #[test]
    fn empty_canvas_differs_from_black_pixels() {
        let mut img = grey(32, 32, |x, y| if x.min(y) < 4 || x.max(y) >= 28 { 0.0 } else { 0.3 });
        img.px[16 * 32 + 16] = [0.0; 3];
        let a = run(&img);
        assert_eq!((a.pixels.empty, a.pixels.valid), (32 * 32 - 24 * 24, 24 * 24));
        assert_eq!(a.channels[0].clipping.zero, 1);
        assert_eq!(a.channels[0].min, 0.0);
    }

    #[test]
    fn clipping_with_a_known_saturation_level() {
        let mut img = grey(100, 100, |x, _| 0.1 + x as f32 * 0.001);
        for p in &mut img.px[..50] {
            p[0] = 0.9; // red only
        }
        for p in &mut img.px[50..70] {
            *p = [0.9; 3];
        }
        img.px[100] = [-0.01, 0.2, 0.2];
        img.px[101] = [0.2, 1.5, 0.2];
        let a = analyze(&img, &Options { saturation: Some(0.9) }).unwrap();
        let [r, g, b] = [0, 1, 2].map(|c| a.channels[c].clipping);
        assert_eq!((r.saturated, g.saturated, b.saturated), (Some(70), Some(21), Some(20)));
        assert_eq!((r.negative, r.zero, g.above_one), (1, 0, 1));
        assert!(r.flat_top && r.at_max == 70 && !g.flat_top);
        assert_eq!((a.clipped_any, a.clipped_all), (Some(71), Some(20)));
        assert_eq!((a.channels[0].below, a.channels[1].above), (1, 1));
        let inside: u32 = a.channels[1].histogram.iter().sum();
        assert_eq!(inside as usize, a.pixels.valid - 1);
    }

    #[test]
    fn unknown_saturation_is_not_guessed() {
        // As float data normalised by one hot pixel.
        let mut img = grey(100, 100, |x, _| 0.001 + x as f32 * 1e-5);
        img.px[5050] = [1.0; 3];
        let a = run(&img);
        let c = a.luminance.clipping;
        assert_eq!((c.saturated, a.clipped_any, c.at_max, c.flat_top), (None, None, 1, false));
        // A nonsense level counts as unknown.
        let a = analyze(&img, &Options { saturation: Some(f32::NAN) }).unwrap();
        assert_eq!(a.clipped_any, None);
    }

    #[test]
    fn noise_and_background_of_gaussian_sky() {
        let (level, sigma) = (0.1, 0.01);
        let a = run(&grey(512, 512, |x, y| (level + sigma * gauss(y * 512 + x)) as f32));
        let s = &a.luminance;
        close(s.median, level, 1e-4);
        close(s.std_dev, sigma, 0.01 * sigma);
        close(s.mad * MAD_TO_SIGMA, sigma, 0.02 * sigma);
        // Percentiles of a normal distribution.
        close(s.percentiles[1], level - 2.3263 * sigma, 0.05 * sigma);
        close(s.percentiles[7], level + 2.3263 * sigma, 0.05 * sigma);
        let bg = a.background.unwrap();
        assert_eq!((bg.tiles_used, bg.tiles_total), (16, 64));
        close(bg.level[3], level, 0.1 * sigma);
        close(bg.noise[3], sigma, 0.03 * sigma);
    }

    #[test]
    fn gradient_and_stars_do_not_inflate_the_noise() {
        let sigma = 0.002;
        let a = run(&grey(512, 512, |x, y| {
            let star = if x % 61 < 3 && y % 53 < 3 { 0.6 } else { 0.0 };
            (0.05 + 0.1 * x as f64 / 512.0 + star + sigma * gauss(y * 512 + x)) as f32
        }));
        let bg = a.background.unwrap();
        close(bg.noise[3], sigma, 0.05 * sigma);
        assert!(a.luminance.std_dev > 10.0 * sigma);
        // The darkest quarter of the tiles is the left end of the gradient.
        close(bg.level[3], 0.05 + 0.1 * 64.0 / 512.0, 0.002);
        close(bg.spread, 0.1 * 7.0 / 8.0, 0.005);
    }

    #[test]
    fn dynamic_range_of_a_known_signal() {
        let sigma = 0.001;
        // 1 % of the pixels at 0.9, well above the 0.01 % the range ignores.
        let a = run(&grey(500, 400, |x, y| {
            if x % 10 == 5 && y % 10 == 5 { 0.9 } else { (0.1 + sigma * gauss(y * 500 + x)) as f32 }
        }));
        let d = a.dynamic_range.unwrap();
        close(d.ratio, 0.8 / sigma, 0.04 * 0.8 / sigma);
        close(d.peak_ratio, d.ratio, 1e-6);
        close(d.stops, d.ratio.log2(), 1e-12);
        close(d.decibels, 20.0 * d.ratio.log10(), 1e-12);
    }

    #[test]
    fn unusable_and_tiny_images() {
        let none = |img: Img| analyze(&img, &Options::default()).is_none();
        assert!(none(grey(16, 16, |_, _| 0.0)));
        assert!(none(grey(8, 8, |_, _| f32::NAN)));
        assert!(none(Img { w: 0, h: 0, px: vec![] }));
        assert!(none(Img { w: 4, h: 4, px: vec![[0.5; 3]; 3] }));
        let a = run(&grey(1, 1, |_, _| 0.5));
        assert_eq!((a.luminance.median, a.luminance.mad), (0.5, 0.0));
        assert!(a.background.is_none() && a.dynamic_range.is_none());
    }

    #[test]
    fn repeated_runs_are_identical() {
        let img = grey(700, 300, |x, y| (0.2 + 0.05 * gauss(y * 700 + x)) as f32);
        let (a, b) = (run(&img).luminance, run(&img).luminance);
        assert_eq!((a.mean, a.std_dev, a.median, a.mad), (b.mean, b.std_dev, b.median, b.mad));
    }

    // ------------------------------------------------------------- sky coverage and noise reliability

    /// Float sky with Gaussian noise, plus `extra(x, y)`.
    fn sky(w: usize, h: usize, level: f64, sigma: f64, extra: impl Fn(usize, usize) -> f64) -> Img {
        grey(w, h, |x, y| (level + sigma * gauss(y * w + x) + extra(x, y)) as f32)
    }

    /// Integer 16-bit levels, around `level` ADU, with Gaussian noise of `sigma` ADU.
    fn adu(w: usize, h: usize, level: f64, sigma: f64) -> Img {
        grey(w, h, |x, y| ((level + sigma * gauss(y * w + x)).round() / 65535.0) as f32)
    }

    fn background_of(img: &Img) -> Background {
        run(img).background.expect("background")
    }

    fn sums_to_one(s: &SkyCoverage) {
        assert!(s.sky_fraction.is_finite() && s.signal_fraction.is_finite() && s.below_fraction.is_finite());
        close(s.sky_fraction + s.signal_fraction + s.below_fraction, 1.0, 1e-12);
    }

    #[test]
    fn sky_dominated_frame_is_reliable() {
        let (level, sigma) = (0.1, 0.01);
        let bg = background_of(&sky(1280, 640, level, sigma, |_, _| 0.0));
        let s = bg.sky;
        sums_to_one(&s);
        assert_eq!(s.tiles, 200);
        assert!(s.sky_fraction >= 0.985, "{s:?}");
        assert!(s.signal_fraction <= 0.015 && s.below_fraction <= below_limit(200), "{s:?}");
        assert!(!s.object_dominated());
        assert_eq!((s.confidence, s.issues), (SkyConfidence::Reliable, SkyIssues::default()));
        close(s.level, level, 3e-4);
        assert!(s.estimate_offset.abs() < s.tolerance, "{s:?}");
        assert!(s.gradient < 1e-3, "{s:?}");
        // Three standard errors of a median of 64 x 64 samples.
        close(s.tolerance, SIGNIFICANCE * MEDIAN_SE * sigma / 64.0, 0.05 * s.tolerance);
        let n = bg.noise_reliability;
        assert_eq!((n.quality, n.zero), (NoiseQuality::Reliable, false));
        assert!(n.resolution > 100.0, "{n:?}");
    }

    #[test]
    fn eighty_percent_nebula_leaves_a_trustworthy_sky() {
        // 16 of 20 tile columns lie 5 sigma above the sky.
        let bg = background_of(&sky(1280, 640, 0.1, 0.01, |x, _| if x < 1024 { 0.05 } else { 0.0 }));
        let s = bg.sky;
        sums_to_one(&s);
        close(s.signal_fraction, 0.8, 0.02);
        close(s.sky_fraction, 0.2, 0.02);
        assert!(s.below_fraction <= below_limit(s.tiles), "{s:?}");
        assert!(s.object_dominated());
        assert_eq!((s.confidence, s.issues), (SkyConfidence::Reliable, SkyIssues::default()), "{s:?}");
        // The existing estimate is still right here, and unchanged.
        close(bg.level[3], 0.1, 3e-4);
        close(s.level, 0.1, 3e-4);
    }

    #[test]
    fn ninety_percent_nebula_is_object_dominated_and_the_old_estimate_is_flagged() {
        let bg = background_of(&sky(1280, 640, 0.1, 0.01, |x, _| if x < 1152 { 0.05 } else { 0.0 }));
        let s = bg.sky;
        sums_to_one(&s);
        close(s.signal_fraction, 0.9, 0.02);
        close(s.sky_fraction, 0.1, 0.02);
        assert!(s.object_dominated());
        // The existing darkest-quarter estimate sits in the nebula, unchanged, and is flagged.
        // (The fitted plane leans from the sky strip at the edge to the nebula's far edge, so
        // `level` and `gradient` are only indicative below `SKY_QUANTILE` of sky; see `SkyCoverage`.)
        assert!(bg.level[3] - 0.1 > 0.02, "level {}", bg.level[3]);
        close(s.estimate_offset, bg.level[3] - s.level, 1e-6);
        assert!(s.issues.estimate_biased && s.issues.no_sky_support, "{s:?}");
        assert!(!s.issues.few_tiles && !s.issues.noise_unreliable && !s.issues.tiles_below, "{s:?}");
        assert_eq!(s.confidence, SkyConfidence::Unreliable);
    }

    #[test]
    fn a_sloping_nebula_is_not_mistaken_for_sky() {
        // The nebula brightens from +3 to +7 sigma across 90 % of the frame.
        let bg = background_of(&sky(1280, 640, 0.1, 0.01, |x, _| if x < 1152 { 0.03 + 0.04 * x as f64 / 1152.0 } else { 0.0 }));
        let s = bg.sky;
        sums_to_one(&s);
        assert!(s.object_dominated(), "{s:?}");
        assert_eq!(s.confidence, SkyConfidence::Unreliable);
    }

    #[test]
    fn sky_in_the_middle_of_a_plateau_is_found_below_it() {
        // 90 % nebula with the sky as two tile columns in the middle: no plane can pass through
        // both, so the first surface sits on the plateau and the tiles below it pull it down.
        let bg = background_of(&sky(1280, 640, 0.1, 0.01, |x, _| if (576..704).contains(&x) { 0.0 } else { 0.05 }));
        let s = bg.sky;
        sums_to_one(&s);
        close(s.sky_fraction, 0.1, 0.02);
        close(s.signal_fraction, 0.9, 0.02);
        assert!(s.below_fraction <= below_limit(s.tiles), "{s:?}");
        assert!(s.object_dominated());
        // The strip is narrow, so its slope is loosely determined: `level` is good to 0.3 sigma.
        close(s.level, 0.1, 3e-3);
        assert!(bg.level[3] - 0.1 > 0.02, "the existing estimate sits in the nebula: {}", bg.level[3]);
        assert!(s.issues.no_sky_support && s.issues.estimate_biased, "{s:?}");
        assert_eq!(s.confidence, SkyConfidence::Unreliable);
    }

    #[test]
    fn gradients_are_not_signal() {
        let flat = |gradient: f64, f: &dyn Fn(usize, usize) -> f64| {
            let s = background_of(&sky(1280, 640, 0.05, 0.002, |x, y| gradient * f(x, y))).sky;
            sums_to_one(&s);
            s
        };
        // 0.1 across the width; the tile centres span 1216 of its 1280 pixels.
        let s = flat(0.1, &|x, _| x as f64 / 1280.0);
        assert!(s.sky_fraction >= 0.97 && !s.object_dominated(), "{s:?}");
        close(s.gradient, 0.1 * 1216.0 / 1280.0, 0.004);
        assert_eq!(s.confidence, SkyConfidence::Reliable, "{s:?}");
        assert!(s.estimate_offset.abs() <= s.tolerance.max(0.002), "{s:?}");
        // A diagonal ramp: 0.05 in x and 0.05 in y.
        let s = flat(0.05, &|x, y| x as f64 / 1280.0 + y as f64 / 640.0);
        assert!(s.sky_fraction >= 0.97 && !s.object_dominated(), "{s:?}");
        close(s.gradient, 0.05 * (1216.0 / 1280.0 + 576.0 / 640.0), 0.004);
        assert_eq!(s.confidence, SkyConfidence::Reliable, "{s:?}");
    }

    #[test]
    fn a_gradient_under_a_large_nebula_fails_safe() {
        // Known limit. The darkest tiles are the nebula's left edge, below the sky on the right,
        // and one plane fits both about as well as a gradient does, so the sky is
        // under-counted (10 % found, 20 % true) and the slope is wrong. What matters is that it is
        // never reported as reliable, and that the frame still reads as object-dominated.
        let bg = background_of(&sky(1280, 640, 0.05, 0.002, |x, _| 0.1 * x as f64 / 1280.0 + if x < 1024 { 0.05 } else { 0.0 }));
        let s = bg.sky;
        sums_to_one(&s);
        assert!(s.object_dominated(), "{s:?}");
        assert_ne!(s.confidence, SkyConfidence::Reliable, "{s:?}");
    }

    #[test]
    fn stars_are_not_extended_signal() {
        let stars = |x: usize, y: usize| if x % 61 < 5 && y % 53 < 5 { 0.6 } else { 0.0 };
        let bg = background_of(&sky(1280, 640, 0.05, 0.002, stars));
        let s = bg.sky;
        sums_to_one(&s);
        assert!(s.sky_fraction >= 0.97 && !s.object_dominated(), "{s:?}");
        assert_eq!(s.confidence, SkyConfidence::Reliable, "{s:?}");
        close(bg.noise[3], 0.002, 0.1 * 0.002);
    }

    #[test]
    fn low_adu_noise_is_never_taken_for_no_noise() {
        for sigma in [0.3, 0.5, 0.8, 1.0, 1.5] {
            let a = run(&adu(512, 512, 1000.0, sigma));
            let bg = a.background.unwrap();
            let (n, s) = (bg.noise_reliability, bg.sky);
            // One ADU is 1 / 65535: the quantisation step of the data.
            close(n.step[0] * 65535.0, 1.0, 1e-3);
            assert_eq!(n.quality, NoiseQuality::Unreliable, "sigma {sigma}: {n:?}");
            assert!(n.resolution < NOISE_UNRELIABLE_BELOW, "sigma {sigma}: {n:?}");
            assert!(s.issues.noise_unreliable && s.confidence == SkyConfidence::Unreliable, "sigma {sigma}: {s:?}");
            sums_to_one(&s);
            // The estimate itself is as before, and may be zero; the flag says what that means.
            assert_eq!(n.zero, bg.noise[3] == 0.0 || bg.noise[..3].contains(&0.0), "sigma {sigma}");
            if sigma <= 0.5 {
                assert!(n.zero && bg.noise[3] == 0.0 && a.dynamic_range.is_none(), "sigma {sigma}");
            }
        }
    }

    #[test]
    fn coarse_and_reliable_adu_noise() {
        // Between 2 and 4 steps the estimate moves in jumps of 1.05 ADU.
        let bg = background_of(&adu(512, 512, 1000.0, 2.5));
        let n = bg.noise_reliability;
        assert_eq!(n.quality, NoiseQuality::Coarse, "{n:?}");
        assert!(!n.zero && n.resolution >= NOISE_UNRELIABLE_BELOW && n.resolution < NOISE_COARSE_BELOW, "{n:?}");
        assert!(bg.sky.issues.noise_coarse && !bg.sky.issues.noise_unreliable, "{:?}", bg.sky);
        assert_eq!(bg.sky.confidence, SkyConfidence::Uncertain, "{:?}", bg.sky);
        // From 4 steps on the estimate is within about 16 %.
        let bg = background_of(&adu(512, 512, 1000.0, 8.0));
        let n = bg.noise_reliability;
        assert_eq!(n.quality, NoiseQuality::Reliable, "{n:?}");
        close(bg.noise[3] * 65535.0, 8.0, 0.16 * 8.0);
        assert_eq!(bg.sky.confidence, SkyConfidence::Reliable, "{:?}", bg.sky);
    }

    #[test]
    fn noise_reliability_follows_the_noisiest_resolved_channel() {
        // Quantised per channel: the cleanest channel decides.
        let rgb = |sigma: [f64; 3]| Img {
            w: 512,
            h: 512,
            px: (0..512 * 512).map(|i| [0, 1, 2].map(|c| ((1000.0 + sigma[c] * gauss(i * 3 + c)).round() / 65535.0) as f32)).collect(),
        };
        let n = background_of(&rgb([8.0, 10.0, 12.0])).noise_reliability;
        assert_eq!(n.quality, NoiseQuality::Reliable, "{n:?}");
        let bg = background_of(&rgb([8.0, 10.0, 0.5]));
        assert_eq!((bg.noise_reliability.quality, bg.noise_reliability.zero), (NoiseQuality::Unreliable, true));
        assert_eq!(bg.sky.confidence, SkyConfidence::Unreliable);
    }

    #[test]
    fn float_data_is_not_mistaken_for_quantised() {
        // Very low noise, but a continuous scale: no quantisation step to be limited by.
        let n = background_of(&sky(512, 512, 0.01, 1e-6, |_, _| 0.0)).noise_reliability;
        assert_eq!(n.quality, NoiseQuality::Reliable, "{n:?}");
    }

    #[test]
    fn constant_and_noiseless_images_have_unmeasurable_noise() {
        let a = run(&grey(512, 512, |_, _| 0.5));
        let bg = a.background.unwrap();
        assert_eq!(bg.noise, [0.0; 4]);
        let (n, s) = (bg.noise_reliability, bg.sky);
        assert_eq!((n.quality, n.zero, n.resolution, n.step), (NoiseQuality::Unreliable, true, 0.0, [0.0; 3]));
        sums_to_one(&s);
        assert_eq!((s.sky_fraction, s.signal_fraction, s.below_fraction), (1.0, 0.0, 0.0));
        assert_eq!((s.confidence, s.gradient), (SkyConfidence::Unreliable, 0.0));
        assert!(s.issues.noise_unreliable && !s.issues.estimate_biased, "{s:?}");
        assert!(a.dynamic_range.is_none());
    }

    #[test]
    fn too_few_tiles_cannot_support_a_surface() {
        // 2 x 2 tiles.
        let s = background_of(&sky(128, 128, 0.1, 0.01, |_, _| 0.0)).sky;
        sums_to_one(&s);
        assert_eq!(s.tiles, 4);
        assert!(s.issues.few_tiles && s.confidence == SkyConfidence::Unreliable, "{s:?}");
        // Just enough tiles.
        let s = background_of(&sky(6 * 64, 4 * 64, 0.1, 0.01, |_, _| 0.0)).sky;
        assert_eq!(s.tiles, MIN_TILES);
        assert!(!s.issues.few_tiles, "{s:?}");
    }

    #[test]
    fn a_single_row_or_column_of_tiles_is_solvable() {
        for (w, h) in [(2048, 64), (64, 2048)] {
            let s = background_of(&sky(w, h, 0.05, 0.002, |x, y| 0.1 * (x + y) as f64 / (w + h - 64) as f64)).sky;
            sums_to_one(&s);
            assert_eq!(s.tiles, 32);
            assert!(s.sky_fraction >= 0.95 && s.gradient.is_finite(), "{w}x{h}: {s:?}");
            close(s.gradient, 0.1 * (2048.0 - 64.0) / (2048.0 + 64.0 - 64.0), 0.005);
        }
    }

    #[test]
    fn empty_borders_are_not_tiles() {
        let mut img = sky(1280, 640, 0.1, 0.01, |_, _| 0.0);
        for (i, p) in img.px.iter_mut().enumerate() {
            let (x, y) = (i % 1280, i / 1280);
            if !(128..1152).contains(&x) || !(128..512).contains(&y) {
                *p = [0.0; 3];
            }
        }
        let s = background_of(&img).sky;
        sums_to_one(&s);
        // 16 x 6 tiles are inside the picture.
        assert_eq!(s.tiles, 96);
        assert!(s.sky_fraction >= 0.97 && s.confidence == SkyConfidence::Reliable, "{s:?}");
    }

    #[test]
    fn sky_measurements_are_deterministic() {
        let img = sky(1280, 640, 0.1, 0.01, |x, _| if x < 1024 { 0.05 } else { 0.0 });
        let (a, b) = (background_of(&img), background_of(&img));
        assert_eq!(a.sky, b.sky);
        assert_eq!(a.noise_reliability, b.noise_reliability);
        assert_eq!(a.sky.level.to_bits(), b.sky.level.to_bits());
        assert_eq!(a.sky.gradient.to_bits(), b.sky.gradient.to_bits());
    }

    #[test]
    fn plane_fits_are_exact_where_they_can_be() {
        let pts: Vec<[f64; 3]> = (0..10).flat_map(|y| (0..10).map(move |x| [x as f64 / 10.0, y as f64 / 10.0, 2.0 + 3.0 * x as f64 / 10.0 - y as f64 / 10.0])).collect();
        let p = fit_plane(&pts, |_| 1.0);
        close(p[0], 2.0, 1e-6);
        close(p[1], 3.0, 1e-6);
        close(p[2], -1.0, 1e-6);
        // A quantile plane through points with one-sided outliers stays on the bulk.
        let mut noisy = pts.clone();
        noisy.iter_mut().step_by(3).for_each(|p| p[2] += 5.0);
        let q = lower_plane(&noisy, 0.125);
        assert!((q[0] - 2.0).abs() < 0.1 && (q[1] - 3.0).abs() < 0.1 && (q[2] + 1.0).abs() < 0.1, "{q:?}");
        // No weight at all, and a degenerate layout, do not blow up.
        assert_eq!(fit_plane(&pts, |_| 0.0), [0.0; 3]);
        let row: Vec<[f64; 3]> = (0..8).map(|x| [x as f64 / 8.0, 0.5, 1.0]).collect();
        assert!(fit_plane(&row, |_| 1.0).iter().all(|v| v.is_finite()));
    }

    /// Timing on a 24 Mpx colour frame: `cargo test --release -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn full_size_timing() {
        let (w, h) = (6000, 4000);
        let px = (0..w * h).into_par_iter().map(|i| [0, 1, 2].map(|c| (0.1 + 0.01 * gauss(i * 3 + c)) as f32)).collect();
        let img = Img { w, h, px };
        let start = std::time::Instant::now();
        run(&img);
        println!("24 Mpx RGB: {:.2?}", start.elapsed());
    }

    // ------------------------------------------------------------- stage 4.8a diagnostics

    /// Unit-variance noise averaged over three horizontal neighbours: rho1 = 2/3, rho2 = 1/3,
    /// uncorrelated from lag 3 on.
    fn correlated(x: usize, y: usize, w: usize) -> f64 {
        let i = y * (w + 2) + x;
        (gauss(i) + gauss(i + 1) + gauss(i + 2)) / 3f64.sqrt()
    }

    #[test]
    fn white_noise_keeps_the_old_results_and_shows_no_correlation() {
        let sigma = 0.01;
        let bg = background_of(&sky(1280, 640, 0.1, sigma, |_, _| 0.0));
        // Recorded with the code from before the diagnostics were added.
        close(bg.level[3], 0.09976557642221451, 1e-12);
        close(bg.noise[3], 0.009999134112149477, 1e-12);
        close(bg.spread, 0.0006376232951879474, 1e-12);
        close(bg.sky.tolerance, 0.0005874401327345599, 1e-12);
        close(bg.sky.level, 0.0999777615070343, 1e-12);
        close(bg.sky.gradient, 0.00010760049596141019, 1e-12);
        assert_eq!((bg.sky.sky_fraction, bg.sky.signal_fraction, bg.sky.below_fraction), (0.995, 0.005, 0.0));
        assert_eq!(bg.sky.confidence, SkyConfidence::Reliable);

        let c = bg.correlation.expect("correlation");
        for plane in 0..4 {
            close(c.rho_lag1[plane].unwrap(), 0.0, 0.03);
            close(c.rho_lag2[plane].unwrap(), 0.0, 0.03);
            close(c.ratio[plane].unwrap(), 1.0, 0.02);
            close(c.sigma_far[plane], sigma, 0.02 * sigma);
        }
        let t = bg.tile_noise;
        close(t.analytic_se, MEDIAN_SE * sigma / 64.0, 0.02 * t.analytic_se);
        // Two independent routes to the same quantity agree when the noise model is right.
        close(t.floor.unwrap(), t.analytic_se, 0.25 * t.analytic_se);
        close(t.adjacent_sigma.unwrap(), t.analytic_se, 0.25 * t.analytic_se);
        // 19 x 10 horizontal and 20 x 9 vertical neighbours.
        assert_eq!(t.adjacent_pairs, 370);
    }

    #[test]
    fn correlated_noise_is_understated_at_lag_one_and_detected() {
        let sigma = 0.01;
        let bg = background_of(&grey(1280, 640, |x, y| (0.1 + sigma * correlated(x, y, 1280)) as f32));
        // The existing estimate is low by sqrt(1 - 2/3).
        close(bg.noise[3], sigma / 3f64.sqrt(), 0.03 * sigma);
        let c = bg.correlation.unwrap();
        close(c.sigma_far[3], sigma, 0.02 * sigma);
        close(c.sigma_lag4[3], sigma, 0.02 * sigma);
        close(c.rho_lag1[3].unwrap(), 2.0 / 3.0, 0.03);
        close(c.rho_lag2[3].unwrap(), 1.0 / 3.0, 0.03);
        close(c.ratio[3].unwrap(), 3f64.sqrt(), 0.05);
        // The tile medians scatter more than the lag-1 noise predicts.
        let t = bg.tile_noise;
        assert!(t.floor.unwrap() > 1.7 * t.analytic_se, "{t:?}");
        assert!(t.tolerance > 1.7 * bg.sky.tolerance, "{t:?} {:?}", bg.sky);
    }

    #[test]
    fn a_curved_background_exposes_the_limits_of_the_plane_model() {
        let (w, h, sigma) = (1280, 640, 0.002);
        // The same faint diffuse emission (two sigma at its peak) on a flat and on a curved sky.
        let faint = |x: usize, y: usize| {
            let (dx, dy) = (x as f64 - 640.0, y as f64 - 320.0);
            0.004 * (-(dx * dx + dy * dy) / (2.0 * 150.0 * 150.0)).exp()
        };
        let bowl = |amplitude: f64| {
            background_of(&sky(w, h, 0.1, sigma, |x, y| {
                let (u, v) = (2.0 * x as f64 / w as f64 - 1.0, 2.0 * y as f64 / h as f64 - 1.0);
                faint(x, y) + amplitude * (u * u + v * v)
            }))
        };
        let (flat, mild, bent) = (bowl(0.0), bowl(0.001), bowl(0.02));
        assert_eq!(flat.sky.confidence, SkyConfidence::Reliable, "{:?}", flat.sky);
        // About half the frame: the rest is the emission itself.
        close(flat.sky.sky_fraction, 0.47, 0.02);
        // Strong curvature: the plane loses the sky, and the existing issues say so.
        let s = bent.sky;
        assert!(s.sky_fraction < 0.1, "{s:?}");
        assert_eq!(s.confidence, SkyConfidence::Unreliable, "{s:?}");
        assert!(s.issues.no_sky_support, "{s:?}");
        // KNOWN GAP, pinned as current behaviour: a mild bowl (one noise sigma from centre to
        // corner) loses most of the sky and is still reported as reliable.
        let s = mild.sky;
        close(s.sky_fraction, 0.14, 0.02);
        assert_eq!((s.confidence, s.issues), (SkyConfidence::Reliable, SkyIssues::default()), "{s:?}");
        // The noise is not the cause, and the second differences are blind to the curvature
        // while adjacent differences are not.
        let t = bent.tile_noise;
        close(bent.noise[3], sigma, 0.03 * sigma);
        assert!(t.floor.unwrap() < 2.0 * t.analytic_se, "{t:?}");
        assert!(t.adjacent_sigma.unwrap() > 5.0 * t.floor.unwrap(), "{t:?}");
    }

    #[test]
    fn rgb_channels_with_different_backgrounds_are_measured_separately() {
        let (w, h) = (640, 640);
        let (level, sigma) = ([0.10, 0.11, 0.13], [0.002, 0.003, 0.004]);
        let px: Vec<[f32; 3]> =
            (0..w * h).map(|i| std::array::from_fn(|c| (level[c] + sigma[c] * gauss(i * 3 + c)) as f32)).collect();
        let a = run(&Img { w, h, px: px.clone() });
        let bg = a.background.unwrap();
        let corr = bg.correlation.unwrap();
        for c in 0..3 {
            let mut v: Vec<f32> = px.iter().map(|p| p[c]).collect();
            sort(&mut v);
            let s = &a.channels[c];
            assert_eq!((s.min, s.max), (v[0], v[v.len() - 1]));
            assert_eq!(s.median, percentile(&v, 50.0));
            close(s.mean, level[c], 0.02 * sigma[c]);
            close(s.std_dev, sigma[c], 0.02 * sigma[c]);
            close(bg.level[c], level[c], 0.5 * sigma[c]);
            close(bg.noise[c], sigma[c], 0.03 * sigma[c]);
            close(corr.sigma_far[c], sigma[c], 0.03 * sigma[c]);
            close(corr.rho_lag1[c].unwrap(), 0.0, 0.04);
        }
        let weights = [0.2126, 0.7152, 0.0722];
        close(bg.level[3], (0..3).map(|c| weights[c] * level[c]).sum(), 5e-4);
        close(bg.noise[3], (0..3).map(|c| (weights[c] * sigma[c]).powi(2)).sum::<f64>().sqrt(), 1e-4);
    }

    #[test]
    fn diagnostics_are_absent_rather_than_wrong_when_unmeasurable() {
        let bg = background_of(&grey(256, 256, |_, _| 0.5));
        let c = bg.correlation.unwrap();
        assert_eq!((c.rho_lag1, c.rho_lag2, c.ratio), ([None; 4], [None; 4], [None; 4]));
        // Too narrow for a lag of 8.
        let bg = background_of(&sky(8, 256, 0.1, 0.01, |_, _| 0.0));
        assert!(bg.correlation.is_none() && bg.tile_noise.analytic_se_far.is_none());
        // One tile: no neighbours.
        let t = background_of(&sky(64, 64, 0.1, 0.01, |_, _| 0.0)).tile_noise;
        assert_eq!((t.adjacent_pairs, t.adjacent_sigma, t.floor), (0, None, None));
        assert!(t.tolerance.is_finite() && t.tolerance > 0.0);
    }

    // ------------------------------------------------------------- NGC 281 reference

    /// Tile statistics of a 3840 x 2160 OSC stack of NGC 281 (65 x 180 s), written by
    /// `ngc281_fits_validation`. Luminance only; no pixels.
    const NGC281: &str = include_str!("../tests/fixtures/ngc281_tiles.txt");

    struct Fixture {
        size: (usize, usize),
        /// `Background::level[3]` and `noise[3]`.
        estimate: f64,
        noise: f64,
        noise_far: f64,
        step: [f64; 3],
        tiles: Vec<Tile>,
    }

    fn fixture_text(size: (usize, usize), bg: &Background, tiles: &[Tile]) -> String {
        let step = bg.noise_reliability.step;
        let mut out = format!(
            "# width height level noise noise_lag8 step_r step_g step_b, then: x y median count\n{} {} {:?} {:?} {:?} {:?} {:?} {:?}\n",
            size.0, size.1, bg.level[3], bg.noise[3], bg.correlation.unwrap().sigma_far[3], step[0], step[1], step[2]
        );
        for t in tiles {
            out += &format!("{} {} {:?} {}\n", t.origin[0], t.origin[1], t.level[3], t.count);
        }
        out
    }

    fn fixture() -> Fixture {
        let mut lines = NGC281.lines().filter(|l| !l.starts_with('#')).map(|l| l.split_whitespace().collect::<Vec<_>>());
        let head: Vec<f64> = lines.next().unwrap().iter().map(|v| v.parse().unwrap()).collect();
        let tiles = lines
            .map(|f| {
                let origin: [usize; 2] = [f[0].parse().unwrap(), f[1].parse().unwrap()];
                let median: f64 = f[2].parse().unwrap();
                Tile {
                    origin,
                    level: [median; 4],
                    noise: [0.0; 4],
                    step: [0.0; 3],
                    count: f[3].parse().unwrap(),
                    centre: [0, 1].map(|a| (origin[a] + (origin[a] + TILE).min(head[a] as usize)) as f64 / 2.0),
                }
            })
            .collect();
        Fixture {
            size: (head[0] as usize, head[1] as usize),
            estimate: head[2],
            noise: head[3],
            noise_far: head[4],
            step: [head[5], head[6], head[7]],
            tiles,
        }
    }

    /// Locks what the current plane model and the diagnostics say about real data. A later
    /// stage that changes the sky model is expected to change the first half.
    #[test]
    fn ngc281_tile_fixture() {
        let mut f = fixture();
        assert_eq!(f.tiles.len(), 2040);
        let t = tile_noise(&f.tiles, f.size, f.noise, Some(f.noise_far), f.step);
        close(f.noise, 1.089e-4, 1e-7);
        close(f.noise_far, 1.555e-4, 1e-7);
        close(t.analytic_se, 2.132e-6, 1e-9);
        close(t.adjacent_sigma.unwrap(), 2.068e-5, 1e-8);
        close(t.floor.unwrap(), 1.596e-5, 1e-8);
        close(t.tolerance, 4.789e-5, 1e-8);

        f.tiles.sort_by(|a, b| a.level[3].total_cmp(&b.level[3]));
        let resolution = f.noise / f.step.iter().copied().fold(0.0, f64::max);
        let check = NoiseReliability { quality: NoiseQuality::Reliable, zero: false, step: f.step, resolution };
        let s = sky_coverage(&f.tiles, f.size, f.estimate, f.noise, &check);
        close(s.sky_fraction, 0.007, 0.0005);
        close(s.signal_fraction, 0.991, 0.0005);
        close(s.tolerance, 6.397e-6, 1e-9);
        assert_eq!(s.confidence, SkyConfidence::Unreliable);
        assert!(s.issues.no_sky_support, "{s:?}");
    }

    /// The real file through the application's loader and analyzer:
    /// `DSOPUS_NGC281_FITS=/path/to.fits cargo test ngc281_fits -- --ignored --nocapture`.
    /// With `DSOPUS_WRITE_FIXTURE=1` it rewrites the tile fixture instead of checking it.
    #[test]
    #[ignore]
    fn ngc281_fits_validation() {
        let path = std::env::var("DSOPUS_NGC281_FITS").expect("set DSOPUS_NGC281_FITS to the NGC 281 stack");
        let (img, _) = crate::io::load(std::path::Path::new(&path)).unwrap();
        let start = std::time::Instant::now();
        let a = run(&img);
        println!("analyze: {:.2?}", start.elapsed());
        assert_eq!((a.width, a.height), (3840, 2160));
        let bg = a.background.unwrap();
        let c = bg.correlation.unwrap();
        println!("noise {:?}\n{c:?}\n{:?}\n{:?}", bg.noise, bg.tile_noise, bg.sky);
        assert_eq!(bg.tiles_total, 2040);
        close(bg.noise[3], 1.08e-4, 3e-6);
        close(c.sigma_far[3], 1.52e-4, 6e-6);
        // The 4.7.2 report gave 0.72; difference-based noise correlation is about 0.51.
        close(c.rho_lag1[3].unwrap(), 0.51, 0.03);
        close(bg.sky.sky_fraction, 0.007, 0.001);

        // Cost of the two new steps alone.
        let empty = empty_region(&img);
        let valid: Vec<bool> = img.px.par_iter().zip(&empty).map(|(p, &e)| !e && finite(p)).collect();
        let origins: Vec<(usize, usize)> =
            (0..img.h).step_by(TILE).flat_map(|y| (0..img.w).step_by(TILE).map(move |x| (x, y))).collect();
        let mut tiles: Vec<Tile> = origins.par_iter().filter_map(|&(x, y)| measure_tile(&img, &valid, x, y)).collect();
        let text = fixture_text((img.w, img.h), &bg, &tiles);
        if std::env::var_os("DSOPUS_WRITE_FIXTURE").is_some() {
            std::fs::write(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/ngc281_tiles.txt"), text).unwrap();
        } else {
            assert_eq!(text, NGC281, "the tile fixture does not match this file");
        }

        // The right third is the cleanest sky by eye; the report measured about 1.35e-5 there.
        let right: Vec<Tile> = tiles.drain(..).filter(|t| t.origin[0] >= 40 * TILE).collect();
        let clean = tile_noise(&right, (img.w, img.h), bg.noise[3], Some(c.sigma_far[3]), bg.noise_reliability.step);
        println!("right third: {clean:?}");
        close(clean.floor.unwrap(), 1.35e-5, 2e-6);
        close(clean.adjacent_sigma.unwrap(), 1.35e-5, 2e-6);
    }
}
