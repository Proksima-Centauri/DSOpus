//! Deterministic estimator of the midtones transfer function (MTF) AutoStretch parameters.
//!
//! The estimator turns the full-resolution measurements of [`crate::analyzer`] into a black point, a
//! reference white level and one midtone balance `m` for the curve of [`crate::stretch_curves::Mtf`].
//! It measures nothing itself, renders nothing and applies nothing: the result is a plain value that a
//! later stage may apply to pixels. Every decision is a pure function of the `Analysis` and the `Policy`.
//!
//! # Mathematics
//!
//! All statistics are those of the **luminance** channel, so mono and RGB images take the same path
//! (the `mono` flag is never read). Let `M` be the median, `W` the white level and `b` the black point.
//!
//! 1. **White** `W = max(1, P99.99)`. Pixels in `[0, 1]` keep their meaning, and HDR data above one is
//!    mapped into the output range by its own 99.99 % level instead of being clipped.
//! 2. **Sky level** `B = min(level_lum, sky.level)`: the lower of the analyzer's tile estimate and its
//!    plane-fitted sky surface, so a nebula can only ever move the estimate down, never up.
//! 3. **Black point** `b = clamp(B - k*sigma - tolerance, min(0, min), P0.1)`.
//!    Clipping a Gaussian background at `b = B - k*sigma` biases the mean of the clipped pixels by
//!    `sigma*(phi(k) - k*Q(k))` (`phi` density, `Q` upper tail). Two limits on `k`:
//!    * bias: `phi(k) - k*Q(k) <= clip_bias` (1e-3 of a sigma, `k ~ 2.718`);
//!    * budget: `Q(k) <= 0.1 %`, the share of pixels that may be clipped (`k ~ 3.090`), the finest
//!      percentile the analyzer reports exactly.
//!
//!    `k` is the larger of the two. The `tolerance` is the analyzer's own uncertainty of the sky level,
//!    so the black point errs towards keeping data. The upper bound `P0.1` guarantees the measured
//!    clip budget: at most 0.1 % of pixels lie below `b`, whatever the sky estimate says. The lower
//!    bound only lets `b` go negative for data that already is negative (background-extracted frames),
//!    where a non-negative `b` would clip the sky itself.
//! 4. **Anchor** `q = (M - b)/(W - b)`, the median in curve input units.
//! 5. **Target median** `t`, the output of `q`. Policy default 0.25 (the repository's AutoStretch and
//!    PixInsight STF convention). With a usable sky, `t` is the largest value in `(q, target]` whose
//!    *display noise* stays within `max_display_noise`; the noise is `sigma_u` times the mean slope of
//!    the curve over `[u_B - sigma_u, u_B + sigma_u]`, evaluated with `Mtf::apply` (no curve maths
//!    is repeated here). For a Gaussian sky and `q ~ k*sigma_u`, the slope gives `t(1-t)/k`, i.e.
//!    0.061 at `t = 0.25`, `k = 3.09`; the cap 0.07 is the display noise the existing AutoStretch
//!    produces (about 0.069 to 0.071), so the estimator never amplifies noise more than it does.
//!    The search scans 256 steps downward from the target (the noise is not monotone in `t`) and then
//!    bisects 60 times inside the first feasible step.
//! 6. **Curve** `m` from `Mtf::solve(q, t)`. If `q >= t` no brightening is needed and the curve is
//!    the identity (`m = 0.5`): the estimator never darkens.
//!
//! # Safety rules and fallbacks
//!
//! * The stored median at or above the target means the image already is bright enough: identity.
//!   No claim is made about whether the data are linear.
//! * `P99.99 <= M` (constant images) leaves no dynamic range: identity.
//! * The sky is *usable* only if the analyzer's confidence is not `Unreliable` and the luminance
//!   noise is positive. Otherwise the black point stays at `min(0, min)` (nothing is subtracted)
//!   and the target is the gentle `min(target, sRGB_OETF(q))`: the brightness an sRGB display
//!   would give the median anyway. It lifts a dark image by the same amount a display gamma would,
//!   never beyond the target, and needs no noise.
//! * `Uncertain` confidence (coarse, 2 to 4 quantisation steps of noise) inflates the noise by 1.25,
//!   the inverse of the worst measured underestimation (about 20 %).
//! * With a usable sky, `(P99.99 - B)/sigma < z + 1` (`Q(z) = 1e-4`, `z ~ 3.72`) means the brightest
//!   pixels are indistinguishable from the noise tail: nothing to stretch, identity.
//! * Non-finite or disordered measurements, or an invalid policy, give the identity and a note.
//! * Object-dominated frames (80 to 90 % extended signal) work through the same rules: the analyzer
//!   decides whether the sky is still found; if it is, the black point comes from it, if not the
//!   fallback applies. An `ObjectDominated` note is attached either way.
//!
//! Cost: constant. Only the analyzer result is read (one `Analysis` by reference, no pixel access),
//! a few hundred `Mtf::apply` calls and no allocation apart from the notes.
#![cfg_attr(not(test), allow(dead_code))]

use crate::analyzer::{Analysis, Background, NoiseQuality, PERCENTILES, SkyConfidence};
use crate::stretch_curves::{MTF_IDENTITY, MTF_TARGET_MEDIAN, Mtf};

/// Share of pixels the black point may clip: the finest percentile the analyzer reports (P0.1).
const CLIP_BUDGET: f64 = PERCENTILES[0] / 100.0;
/// Upper tail of the highest reported percentile (P99.99).
const TOP_TAIL: f64 = (100.0 - PERCENTILES[PERCENTILES.len() - 1]) / 100.0;
/// Noise inflation for coarse noise: 1 / (1 - 0.2), worst underestimation seen in simulation.
const COARSE_INFLATION: f64 = 1.25;
/// Sigmas the brightest pixels must exceed the noise tail by.
const NO_SIGNAL_MARGIN: f64 = 1.0;
/// Output level from which a highlight counts as saturated: one 8-bit code below white.
const HIGHLIGHT_LIMIT: f64 = 1.0 - 1.0 / 255.0;
/// Steps of the downward target scan.
const TARGET_GRID: usize = 256;
/// Bisection steps inside the first feasible target step.
const TARGET_BISECTIONS: usize = 60;
/// Largest `clip_bias`: below `phi(0)`, where `k` is still defined.
const MAX_CLIP_BIAS: f64 = 0.39;

/// The tunable choices of the estimator. All have a documented default.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Policy {
    /// Output level of the median, in `(0, 1)`.
    pub target_median: f64,
    /// Largest bias of the clipped background, in sigmas, in `(0, 0.39]`.
    pub clip_bias: f64,
    /// Largest display noise (sigma of the background after the curve), in `(0, 1]`.
    pub max_display_noise: f64,
    /// Subtract a black point derived from the sky. When `false` the black point stays at
    /// `min(0, min)` (nothing is clipped) even if the sky is usable; the sky then still serves the
    /// no-signal test and the display-noise limit.
    pub subtract_black: bool,
}

impl Default for Policy {
    fn default() -> Self {
        Policy { target_median: MTF_TARGET_MEDIAN, clip_bias: 1e-3, max_display_noise: 0.07, subtract_black: true }
    }
}

impl Policy {
    pub fn is_valid(&self) -> bool {
        let open = |x: f64, hi: f64| x.is_finite() && x > 0.0 && x < hi;
        open(self.target_median, 1.0)
            && open(self.clip_bias, MAX_CLIP_BIAS + f64::EPSILON)
            && self.max_display_noise.is_finite()
            && self.max_display_noise > 0.0
            && self.max_display_noise <= 1.0
    }
}

/// Where the black point came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlackSource {
    /// Derived from the measured sky level and noise.
    Sky,
    /// Nothing subtracted (`min(0, min)`) or no stretch at all.
    Default,
}

/// Why the estimator decided as it did. Informational, never an error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Note {
    InvalidPolicy,
    InvalidMeasurements,
    NoBackground,
    BackgroundInvalid,
    /// The median already reaches the target: nothing to brighten.
    AlreadyBright,
    /// `P99.99 <= median`: constant or nearly constant image.
    NoDynamicRange,
    /// Sky confidence `Unreliable`: no black point subtracted.
    SkyUnreliable,
    /// Noise zero or too coarse to measure: no black point subtracted.
    NoiseUnreliable,
    /// Coarse noise: it was inflated by 1.25.
    CoarseNoise,
    /// Fallback target used instead of the noise-limited one.
    FallbackTarget,
    /// The brightest pixels are indistinguishable from the noise.
    NoSignal,
    /// The 0.1 % clip budget, not the sky estimate, set the black point.
    ClipBudgetBinding,
    /// The black point is negative: the data are.
    NegativeData,
    /// Data above 1: the white level was raised to P99.99.
    HighlightsAboveWhite,
    /// The median does not exceed the black point.
    MedianAtBlack,
    /// The target was lowered to hold the display noise.
    DisplayNoiseLimited,
    /// No target above the anchor keeps the display noise in bounds.
    NoFeasibleTarget,
    /// `Mtf::solve` refused the anchor and target.
    SolveFailed,
    /// 50 % or more of the tiles are extended signal.
    ObjectDominated,
    /// The 99.9 % level maps to within one 8-bit code of white.
    HighlightsSaturated,
}

/// Result of [`estimate`].
#[derive(Clone, Debug, PartialEq)]
pub struct MtfEstimate {
    /// The curve; the identity (`m = 0.5`) when no stretch is wanted.
    pub curve: Mtf,
    /// `curve` is the identity.
    pub curve_identity: bool,
    /// The whole transform is the identity: curve identity, black 0, white 1.
    pub identity: bool,
    /// Black point in image units. Input to the curve is `(x - black)/(white - black)`, clamped.
    pub black_point: f64,
    /// Reference white level in image units.
    pub white: f64,
    /// Median in curve input units, `(M - b)/(W - b)`.
    pub anchor: Option<f64>,
    /// Output level chosen for the median.
    pub target_median: Option<f64>,
    pub black_source: BlackSource,
    /// The measured sky level and noise took part in the decision.
    pub sky_used: bool,
    pub sky_confidence: Option<SkyConfidence>,
    pub noise_quality: Option<NoiseQuality>,
    /// Black point distance below the sky, in sigmas.
    pub clip_sigmas: f64,
    /// Luminance noise used (after any inflation).
    pub sigma_used: Option<f64>,
    /// Output level of the sky.
    pub sky_output: Option<f64>,
    /// Sigma of the sky after the curve.
    pub display_noise: Option<f64>,
    /// Output level of P99.9.
    pub highlight_output: Option<f64>,
    /// Upper bound of the share of pixels below the black point.
    pub clipped_at_most: f64,
    pub notes: Vec<Note>,
}

fn identity_curve() -> Mtf {
    Mtf::new(MTF_IDENTITY).expect("0.5 is a valid midtone balance")
}

impl MtfEstimate {
    fn start() -> Self {
        MtfEstimate {
            curve: identity_curve(),
            curve_identity: true,
            identity: true,
            black_point: 0.0,
            white: 1.0,
            anchor: None,
            target_median: None,
            black_source: BlackSource::Default,
            sky_used: false,
            sky_confidence: None,
            noise_quality: None,
            clip_sigmas: 0.0,
            sigma_used: None,
            sky_output: None,
            display_noise: None,
            highlight_output: None,
            clipped_at_most: 0.0,
            notes: Vec::new(),
        }
    }

    /// The whole transform is the identity.
    fn into_identity(mut self, note: Note) -> Self {
        self.notes.push(note);
        MtfEstimate {
            curve: identity_curve(),
            curve_identity: true,
            identity: true,
            black_point: 0.0,
            white: 1.0,
            target_median: None,
            black_source: BlackSource::Default,
            sky_output: None,
            display_noise: None,
            highlight_output: None,
            clipped_at_most: 0.0,
            ..self
        }
    }
}

/// Probability density of the standard normal distribution.
fn normal_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / std::f64::consts::TAU.sqrt()
}

/// Upper tail `Q(x)` of the standard normal distribution: Abramowitz and Stegun 26.2.17,
/// absolute error below 7.5e-8.
fn normal_tail(x: f64) -> f64 {
    if x < 0.0 {
        return 1.0 - normal_tail(-x);
    }
    const B: [f64; 5] = [0.319_381_530, -0.356_563_782, 1.781_477_937, -1.821_255_978, 1.330_274_429];
    let t = 1.0 / (1.0 + 0.231_641_9 * x);
    let poly = B.iter().rev().fold(0.0, |acc, b| (acc + b) * t);
    (normal_pdf(x) * poly).clamp(0.0, 1.0)
}

/// The `k` in `[0, 12]` at which the decreasing function `f` equals `target`.
fn solve_decreasing(f: impl Fn(f64) -> f64, target: f64) -> f64 {
    let (mut lo, mut hi) = (0.0, 12.0);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if f(mid) > target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Sigmas below the sky at which clipping stays within both the bias and the budget limit.
fn clip_sigmas(clip_bias: f64) -> f64 {
    let bias = solve_decreasing(|k| normal_pdf(k) - k * normal_tail(k), clip_bias);
    let budget = solve_decreasing(normal_tail, CLIP_BUDGET);
    bias.max(budget)
}

/// sRGB opto-electronic transfer function (IEC 61966-2-1) on `[0, 1]`.
fn srgb_oetf(x: f64) -> f64 {
    if x <= 0.003_130_8 { 12.92 * x } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 }
}

/// Sigma of the sky after the curve: `sigma_u` times the mean slope over `u_b +- sigma_u`.
fn display_noise(curve: &Mtf, u_b: f64, sigma_u: f64) -> f64 {
    let hi = (u_b + sigma_u).min(1.0);
    let lo = (u_b - sigma_u).max(0.0);
    if hi <= lo {
        return 0.0;
    }
    sigma_u * (curve.apply(hi) - curve.apply(lo)) / (hi - lo)
}

/// The largest target in `(q, target_median]` with display noise within the policy, and whether it
/// had to be lowered. `None` if there is none.
fn choose_target(q: f64, u_b: f64, sigma_u: f64, policy: &Policy) -> Option<(f64, bool)> {
    let feasible = |t: f64| {
        Mtf::solve(q, t).map(|c| display_noise(&c, u_b, sigma_u) <= policy.max_display_noise).unwrap_or(false)
    };
    let top = policy.target_median;
    if top <= q {
        return None;
    }
    if feasible(top) {
        return Some((top, false));
    }
    let step = (top - q) / TARGET_GRID as f64;
    let mut infeasible = top;
    for i in 1..TARGET_GRID {
        let t = top - step * i as f64;
        if feasible(t) {
            let (mut lo, mut hi) = (t, infeasible);
            for _ in 0..TARGET_BISECTIONS {
                let mid = 0.5 * (lo + hi);
                if feasible(mid) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            return Some((lo, true));
        }
        infeasible = t;
    }
    None
}

fn finite_ordered(values: &[f64]) -> bool {
    values.iter().all(|v| v.is_finite()) && values.windows(2).all(|w| w[0] <= w[1])
}

fn background_valid(bg: &Background) -> bool {
    let s = &bg.sky;
    bg.level[3].is_finite()
        && bg.noise[3].is_finite()
        && bg.noise[3] >= 0.0
        && s.level.is_finite()
        && s.tolerance.is_finite()
        && s.tolerance >= 0.0
        && s.sky_fraction.is_finite()
        && s.signal_fraction.is_finite()
        && s.below_fraction.is_finite()
}

/// Estimates the MTF parameters from an analysis with the default policy.
pub fn estimate_default(analysis: &Analysis) -> MtfEstimate {
    estimate(analysis, &Policy::default())
}

/// Estimates the black point, white level and midtone balance. See the module documentation.
pub fn estimate(analysis: &Analysis, policy: &Policy) -> MtfEstimate {
    let mut e = MtfEstimate::start();
    if !policy.is_valid() {
        return e.into_identity(Note::InvalidPolicy);
    }
    let lum = &analysis.luminance;
    let (min, max) = (lum.min as f64, lum.max as f64);
    let (p_low, p_high, p_top) = (lum.percentiles[0], lum.percentiles[PERCENTILES.len() - 2], lum.percentiles[PERCENTILES.len() - 1]);
    let median = lum.median;
    if analysis.pixels.valid == 0 || !finite_ordered(&[min, p_low, median, p_top, max]) || !finite_ordered(&[p_low, p_high, p_top]) {
        return e.into_identity(Note::InvalidMeasurements);
    }

    let background = match analysis.background.as_ref() {
        None => {
            e.notes.push(Note::NoBackground);
            None
        }
        Some(bg) if !background_valid(bg) => {
            e.notes.push(Note::BackgroundInvalid);
            None
        }
        Some(bg) => {
            e.sky_confidence = Some(bg.sky.confidence);
            e.noise_quality = Some(bg.noise_reliability.quality);
            Some(bg)
        }
    };

    let white = p_top.max(1.0);
    if max > white {
        e.notes.push(Note::HighlightsAboveWhite);
    }
    if median >= policy.target_median {
        return e.into_identity(Note::AlreadyBright);
    }
    if p_top <= median {
        return e.into_identity(Note::NoDynamicRange);
    }

    // Is the measured sky good enough to steer the black point?
    let mut sky = None;
    if let Some(bg) = background {
        let unreliable = bg.sky.confidence == SkyConfidence::Unreliable;
        let noisy = bg.noise_reliability.quality == NoiseQuality::Unreliable || bg.noise[3] <= 0.0;
        if unreliable {
            e.notes.push(Note::SkyUnreliable);
        }
        if noisy {
            e.notes.push(Note::NoiseUnreliable);
        }
        if !unreliable && !noisy {
            let coarse = bg.noise_reliability.quality == NoiseQuality::Coarse || bg.sky.confidence == SkyConfidence::Uncertain;
            if coarse {
                e.notes.push(Note::CoarseNoise);
            }
            let sigma = bg.noise[3] * if coarse { COARSE_INFLATION } else { 1.0 };
            sky = Some((bg.level[3].min(bg.sky.level), sigma, bg.sky.tolerance));
        }
        if bg.sky.object_dominated() {
            e.notes.push(Note::ObjectDominated);
        }
    }

    if let Some((level, sigma, _)) = sky {
        if (p_top - level) / sigma < normal_tail_quantile(TOP_TAIL) + NO_SIGNAL_MARGIN {
            return e.into_identity(Note::NoSignal);
        }
    }

    // Black point.
    let lower = min.min(0.0);
    let mut black = lower;
    if let (Some((level, sigma, tolerance)), true) = (sky, policy.subtract_black) {
        let k = clip_sigmas(policy.clip_bias);
        let candidate = level - k * sigma - tolerance;
        black = candidate.clamp(lower, p_low);
        if candidate > p_low {
            e.notes.push(Note::ClipBudgetBinding);
        }
        e.black_source = BlackSource::Sky;
        e.clip_sigmas = (level - black) / sigma;
        e.clipped_at_most = if black <= min { 0.0 } else { CLIP_BUDGET };
    }
    if black < 0.0 {
        e.notes.push(Note::NegativeData);
    }

    let span = white - black;
    let q = (median - black) / span;
    if !(q.is_finite() && q > 0.0 && q < 1.0) {
        return e.into_identity(Note::MedianAtBlack);
    }

    // Target median.
    let target = match sky {
        Some((level, sigma, _)) => {
            let u_b = ((level - black) / span).clamp(0.0, 1.0);
            match choose_target(q, u_b, sigma / span, policy) {
                Some((t, limited)) => {
                    if limited {
                        e.notes.push(Note::DisplayNoiseLimited);
                    }
                    t
                }
                None => return e.into_identity(Note::NoFeasibleTarget),
            }
        }
        None => {
            e.notes.push(Note::FallbackTarget);
            policy.target_median.min(srgb_oetf(q))
        }
    };
    let curve = match Mtf::solve(q, target) {
        Ok(c) if target > q => c,
        Ok(_) => return e.into_identity(Note::AlreadyBright),
        Err(_) => return e.into_identity(Note::SolveFailed),
    };

    let to_input = |x: f64| ((x - black) / span).clamp(0.0, 1.0);
    let highlight = curve.apply(to_input(p_high));
    if highlight >= HIGHLIGHT_LIMIT {
        e.notes.push(Note::HighlightsSaturated);
    }
    if let Some((level, sigma, _)) = sky {
        e.sky_output = Some(curve.apply(to_input(level)));
        e.display_noise = Some(display_noise(&curve, to_input(level), sigma / span));
        e.sigma_used = Some(sigma);
        e.sky_used = true;
    }
    e.curve_identity = (curve.midtone() - MTF_IDENTITY).abs() < 1e-12;
    e.curve = curve;
    e.identity = false;
    e.black_point = black;
    e.white = white;
    e.anchor = Some(q);
    e.target_median = Some(target);
    e.highlight_output = Some(highlight);
    e
}

/// `z` with `Q(z) = tail`.
fn normal_tail_quantile(tail: f64) -> f64 {
    solve_decreasing(normal_tail, tail)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyzer::{analyze, Options};
    use crate::processing::Img;

    fn grey(w: usize, h: usize, f: impl Fn(usize, usize) -> f32) -> Img {
        Img { w, h, px: (0..w * h).map(|i| [f(i % w, i / w); 3]).collect() }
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

    fn sky(w: usize, h: usize, level: f64, sigma: f64, extra: impl Fn(usize, usize) -> f64) -> Img {
        grey(w, h, |x, y| (level + sigma * gauss(y * w + x) + extra(x, y)) as f32)
    }

    /// Integer 16-bit levels, around `level` ADU, with Gaussian noise of `sigma` ADU.
    fn adu(w: usize, h: usize, level: f64, sigma: f64) -> Img {
        grey(w, h, |x, y| ((level + sigma * gauss(y * w + x)).round() / 65535.0) as f32)
    }

    /// A few Gaussian stars: well above the noise, a handful of pixels above 99.99 %.
    fn stars(x: usize, y: usize) -> f64 {
        [(100.0, 120.0), (300.0, 400.0), (420.0, 90.0), (200.0, 300.0)]
            .iter()
            .map(|(cx, cy)| {
                let (dx, dy) = (x as f64 - cx, y as f64 - cy);
                0.6 * (-(dx * dx + dy * dy) / (2.0 * 3.0 * 3.0)).exp()
            })
            .sum()
    }

    fn analysis(img: &Img) -> Analysis {
        analyze(img, &Options::default()).expect("valid image")
    }

    fn run(img: &Img) -> MtfEstimate {
        estimate_default(&analysis(img))
    }

    fn close(a: f64, b: f64, tolerance: f64) {
        assert!((a - b).abs() <= tolerance, "{a} != {b} (tolerance {tolerance})");
    }

    fn has(e: &MtfEstimate, n: Note) -> bool {
        e.notes.contains(&n)
    }

    /// Whatever the input, the parameters must be usable.
    fn sane(e: &MtfEstimate) {
        assert!(e.black_point.is_finite() && e.white.is_finite() && e.black_point < e.white, "{e:?}");
        let m = e.curve.midtone();
        assert!(m.is_finite() && m > 0.0 && m < 1.0, "{e:?}");
        assert_eq!(e.curve_identity, (m - MTF_IDENTITY).abs() < 1e-12);
        assert_eq!(e.identity, e.curve_identity && e.black_point == 0.0 && e.white == 1.0);
        for v in [e.anchor, e.target_median, e.sigma_used, e.sky_output, e.display_noise, e.highlight_output].into_iter().flatten() {
            assert!(v.is_finite(), "{e:?}");
        }
        assert!((0.0..=1.0).contains(&e.curve.apply(0.0)) && (e.curve.apply(1.0) - 1.0).abs() < 1e-12);
        if !e.curve_identity {
            assert!(e.anchor.unwrap() < e.target_median.unwrap());
        }
    }

    fn below(img: &Img, level: f64) -> f64 {
        img.px.iter().filter(|p| (p[0] as f64) < level).count() as f64 / img.px.len() as f64
    }

    #[test]
    fn normal_helpers_match_known_values() {
        close(normal_tail(0.0), 0.5, 1e-7);
        close(normal_tail(3.0), 0.001_349_898, 1e-7);
        close(normal_tail(-1.0), 0.841_344_746, 1e-7);
        close(normal_tail_quantile(1e-3), 3.090_232, 1e-4);
        close(normal_tail_quantile(1e-4), 3.719_016, 1e-3);
        let bias_k = solve_decreasing(|k| normal_pdf(k) - k * normal_tail(k), 1e-3);
        assert!((2.715..2.722).contains(&bias_k), "{bias_k}");
        close(clip_sigmas(1e-3), 3.090_232, 1e-4);
        // A very loose bias limit leaves the budget as the binding one; a tight one binds the bias.
        close(clip_sigmas(0.39), 3.090_232, 1e-4);
        assert!(clip_sigmas(1e-6) > 4.0);
    }

    #[test]
    fn srgb_function_is_continuous_and_monotone() {
        close(srgb_oetf(0.0), 0.0, 0.0);
        close(srgb_oetf(1.0), 1.0, 1e-12);
        close(srgb_oetf(0.003_130_8), 12.92 * 0.003_130_8, 1e-4);
        let mut last = -1.0;
        for i in 0..=1000 {
            let y = srgb_oetf(i as f64 / 1000.0);
            assert!(y > last);
            last = y;
        }
    }

    #[test]
    fn policy_validation() {
        assert!(Policy::default().is_valid());
        let bad = [
            Policy { target_median: 0.0, ..Policy::default() },
            Policy { target_median: 1.0, ..Policy::default() },
            Policy { target_median: f64::NAN, ..Policy::default() },
            Policy { clip_bias: 0.0, ..Policy::default() },
            Policy { clip_bias: 0.5, ..Policy::default() },
            Policy { max_display_noise: 0.0, ..Policy::default() },
            Policy { max_display_noise: f64::INFINITY, ..Policy::default() },
        ];
        let a = analysis(&sky(512, 512, 0.05, 0.005, stars));
        for p in bad {
            assert!(!p.is_valid());
            let e = estimate(&a, &p);
            assert!(e.identity && has(&e, Note::InvalidPolicy), "{e:?}");
        }
    }

    #[test]
    fn sky_dominated_image_is_stretched_to_the_target() {
        let img = sky(512, 512, 0.05, 0.005, stars);
        let e = run(&img);
        sane(&e);
        assert!(!e.identity && e.sky_used && e.black_source == BlackSource::Sky, "{e:?}");
        assert_eq!(e.sky_confidence, Some(SkyConfidence::Reliable));
        close(e.target_median.unwrap(), 0.25, 1e-12);
        // Black point 3.09 sigma below the sky, inside the clip budget.
        assert!(e.black_point < 0.05 - 3.0 * 0.005 && e.black_point > 0.05 - 4.0 * 0.005, "{e:?}");
        assert!(below(&img, e.black_point) <= 0.0015, "{}", below(&img, e.black_point));
        assert!(e.clipped_at_most <= 0.001 + 1e-12);
        assert_eq!(e.white, 1.0);
        assert!(e.display_noise.unwrap() <= 0.07 && !has(&e, Note::DisplayNoiseLimited), "{e:?}");
        assert!(e.sky_output.unwrap() < 0.25);
        assert!(!has(&e, Note::ObjectDominated));
    }

    #[test]
    fn target_is_met_by_the_median() {
        let img = sky(512, 512, 0.05, 0.005, stars);
        let a = analysis(&img);
        let e = estimate_default(&a);
        let u = (a.luminance.median - e.black_point) / (e.white - e.black_point);
        close(e.curve.apply(u), e.target_median.unwrap(), 1e-9);
    }

    #[test]
    fn faint_nebula_is_stretched_without_clipping_the_sky() {
        let img = sky(512, 512, 0.04, 0.004, |x, y| {
            let (dx, dy) = (x as f64 - 256.0, y as f64 - 256.0);
            stars(x, y) + 0.02 * (-(dx * dx + dy * dy) / (2.0 * 80.0 * 80.0)).exp()
        });
        let e = run(&img);
        sane(&e);
        assert!(e.sky_used && !e.identity, "{e:?}");
        assert!(e.black_point < 0.04 && below(&img, e.black_point) <= 0.0015);
    }

    #[test]
    fn bright_nebula_with_partial_coverage_still_stretches() {
        let img = sky(640, 640, 0.05, 0.005, |x, y| stars(x % 512, y % 512) + if x < 256 { 0.4 } else { 0.0 });
        let e = run(&img);
        sane(&e);
        assert!(!e.identity && e.sky_used, "{e:?}");
        assert!(e.black_point < 0.05, "{e:?}");
        assert!(e.highlight_output.unwrap() > 0.5);
    }

    #[test]
    fn bright_nebula_filling_the_frame_is_already_bright() {
        let img = sky(512, 512, 0.05, 0.005, |x, _| if x < 435 { 0.3 } else { 0.0 });
        let e = run(&img);
        sane(&e);
        assert!(e.identity && has(&e, Note::AlreadyBright), "{e:?}");
        assert_eq!((e.black_point, e.white), (0.0, 1.0));
    }

    #[test]
    fn eighty_percent_coverage_keeps_the_sky() {
        let img = sky(1280, 640, 0.1, 0.01, |x, _| if x < 1024 { 0.05 } else { 0.0 });
        let a = analysis(&img);
        let e = estimate_default(&a);
        sane(&e);
        assert!(a.background.unwrap().sky.signal_fraction > 0.7);
        assert!(has(&e, Note::ObjectDominated), "{e:?}");
        assert!(!e.identity, "{e:?}");
        if e.sky_used {
            assert!(e.black_point < 0.1 - 3.0 * 0.01 && e.black_point > 0.05, "{e:?}");
            assert!(e.sky_output.unwrap() < e.target_median.unwrap());
        }
        // The sky pixels are untouched either way: at most the clip budget of the whole frame.
        assert!(below(&img, e.black_point) <= 0.0015);
    }

    #[test]
    fn ninety_percent_coverage_never_subtracts_a_black_point_blindly() {
        let img = sky(1280, 640, 0.1, 0.01, |x, _| if x < 1152 { 0.05 } else { 0.0 });
        let e = run(&img);
        sane(&e);
        assert!(has(&e, Note::ObjectDominated), "{e:?}");
        if !e.sky_used {
            assert_eq!(e.black_point, 0.0, "{e:?}");
            assert_eq!(e.black_source, BlackSource::Default);
            assert!(has(&e, Note::SkyUnreliable) || e.identity, "{e:?}");
        }
        assert!(below(&img, e.black_point) <= 0.0015);
    }

    #[test]
    fn unreliable_sky_falls_back_to_a_gentle_stretch() {
        // 128 x 128 gives only 4 tiles: too few for a sky estimate.
        let img = sky(128, 128, 0.05, 0.005, |x, y| {
            let (dx, dy) = (x as f64 - 64.0, y as f64 - 64.0);
            0.5 * (-(dx * dx + dy * dy) / (2.0 * 2.0 * 2.0)).exp()
        });
        let a = analysis(&img);
        assert_eq!(a.background.map(|b| b.sky.confidence), Some(SkyConfidence::Unreliable));
        let e = estimate_default(&a);
        sane(&e);
        assert!(!e.sky_used && e.black_point == 0.0 && e.black_source == BlackSource::Default, "{e:?}");
        assert!(has(&e, Note::SkyUnreliable) && has(&e, Note::FallbackTarget), "{e:?}");
        let (q, t) = (e.anchor.unwrap(), e.target_median.unwrap());
        close(t, srgb_oetf(q).min(0.25), 1e-12);
        assert!(t > q && t <= 0.25);
        assert!(e.sigma_used.is_none() && e.display_noise.is_none());
    }

    #[test]
    fn unreliable_noise_is_not_used() {
        // Noise of half an ADU step: the measurement is meaningless.
        let img = adu(512, 512, 2000.0, 0.5);
        let a = analysis(&img);
        let q = a.background.unwrap().noise_reliability.quality;
        assert_eq!(q, NoiseQuality::Unreliable);
        let e = estimate_default(&a);
        sane(&e);
        assert!(!e.sky_used && e.black_point == 0.0, "{e:?}");
        assert_eq!(e.noise_quality, Some(NoiseQuality::Unreliable));
    }

    #[test]
    fn coarse_noise_is_inflated() {
        let img = adu(512, 512, 3000.0, 2.5);
        let a = analysis(&img);
        let bg = a.background.unwrap();
        assert_eq!(bg.noise_reliability.quality, NoiseQuality::Coarse);
        let e = estimate_default(&a);
        sane(&e);
        assert!(has(&e, Note::CoarseNoise) || !e.sky_used, "{e:?}");
        if e.sky_used {
            close(e.sigma_used.unwrap(), bg.noise[3] * 1.25, 1e-15);
            assert!(e.black_point <= bg.level[3] - 3.09 * 1.25 * bg.noise[3] + 1e-12);
        }
    }

    #[test]
    fn high_background_and_bright_images_are_left_alone() {
        for level in [0.26, 0.4, 0.7] {
            let e = run(&sky(512, 512, level, 0.01, stars));
            sane(&e);
            assert!(e.identity && has(&e, Note::AlreadyBright), "{level}: {e:?}");
        }
    }

    #[test]
    fn very_low_signal_is_not_stretched() {
        let e = run(&sky(512, 512, 0.05, 0.005, |_, _| 0.0));
        sane(&e);
        assert!(e.identity, "{e:?}");
        assert!(has(&e, Note::NoSignal) || has(&e, Note::NoFeasibleTarget), "{e:?}");
    }

    #[test]
    fn constant_images_are_the_identity() {
        // An all-zero frame is an empty canvas: the analyzer yields nothing to estimate from.
        assert!(analyze(&grey(256, 256, |_, _| 0.0), &Options::default()).is_none());
        for v in [0.01, 0.5, 1.0] {
            let e = run(&grey(256, 256, |_, _| v));
            sane(&e);
            assert!(e.identity, "{v}: {e:?}");
        }
    }

    #[test]
    fn negative_data_keeps_a_negative_black_point() {
        // A background-extracted frame: the sky sits at zero.
        let img = sky(512, 512, 0.0, 0.005, stars);
        let e = run(&img);
        sane(&e);
        assert!(e.sky_used && e.black_point < 0.0 && has(&e, Note::NegativeData), "{e:?}");
        assert!(below(&img, e.black_point) <= 0.0015);
    }

    #[test]
    fn data_above_one_raises_the_white_level() {
        let img = sky(512, 512, 0.05, 0.005, |x, y| {
            let blob = if (10..18).contains(&x) && (10..18).contains(&y) { 3.0 } else { 0.0 };
            let hot = if (x, y) == (400, 400) { 2.0 } else { 0.0 };
            stars(x, y) + blob + hot
        });
        let a = analysis(&img);
        let e = estimate_default(&a);
        sane(&e);
        assert!(has(&e, Note::HighlightsAboveWhite), "{e:?}");
        assert!(e.white > 1.0);
        close(e.white, a.luminance.percentiles[9], 1e-12);
        assert!(e.highlight_output.unwrap() < 1.0 || has(&e, Note::HighlightsSaturated));
    }

    #[test]
    fn mono_flag_does_not_change_the_result() {
        let a = analysis(&sky(512, 512, 0.05, 0.005, stars));
        let mut b = a.clone();
        b.mono = !a.mono;
        assert_eq!(estimate_default(&a), estimate_default(&b));
    }

    #[test]
    fn colour_image_follows_the_same_path() {
        let rgb = Img {
            w: 512,
            h: 512,
            px: (0..512 * 512)
                .map(|i| {
                    let v = (0.05 + 0.005 * gauss(i) + stars(i % 512, i / 512)) as f32;
                    [v * 0.9, v, v * 1.1]
                })
                .collect(),
        };
        let a = analysis(&rgb);
        assert!(!a.mono);
        let e = estimate_default(&a);
        sane(&e);
        let mono = run(&sky(512, 512, 0.05, 0.005, stars));
        assert_eq!((e.sky_used, e.identity), (mono.sky_used, mono.identity));
        close(e.black_point, mono.black_point, 0.005);
        close(e.target_median.unwrap(), mono.target_median.unwrap(), 1e-12);
    }

    #[test]
    fn display_noise_cap_lowers_the_target() {
        // Noise of 0.005 above a black point only 2 sigma below the sky: the usual 0.25 would
        // amplify it to t(1-t)/2 = 0.094.
        let policy = Policy::default();
        let (q, u_b, sigma_u) = (0.01, 0.01, 0.005);
        let (t, limited) = choose_target(q, u_b, sigma_u, &policy).expect("feasible");
        assert!(limited && t > q && t < 0.25, "{t}");
        let curve = Mtf::solve(q, t).unwrap();
        assert!(display_noise(&curve, u_b, sigma_u) <= 0.07 + 1e-9);
        // A slightly higher target would exceed the cap.
        let higher = Mtf::solve(q, t + 1e-3).unwrap();
        assert!(display_noise(&higher, u_b, sigma_u) > 0.07 - 1e-3);
        // Plenty of room: the target is kept.
        assert_eq!(choose_target(0.05, 0.05, 0.001, &policy), Some((0.25, false)));
        // No lift above the anchor is possible.
        assert_eq!(choose_target(0.3, 0.3, 0.01, &policy), None);
        // A cap below the unstretched noise leaves nothing feasible.
        let tight = Policy { max_display_noise: 1e-4, ..Policy::default() };
        assert_eq!(choose_target(0.1, 0.1, 0.01, &tight), None);
    }

    #[test]
    fn invalid_measurements_give_the_identity() {
        let base = analysis(&sky(512, 512, 0.05, 0.005, stars));
        let mut cases: Vec<Analysis> = Vec::new();
        for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut a = base.clone();
            a.luminance.median = v;
            cases.push(a);
            let mut a = base.clone();
            a.luminance.percentiles[0] = v;
            cases.push(a);
            let mut a = base.clone();
            a.luminance.percentiles[9] = v;
            cases.push(a);
            let mut a = base.clone();
            a.luminance.percentiles[8] = v;
            cases.push(a);
        }
        let mut a = base.clone();
        a.luminance.min = f32::NAN;
        cases.push(a);
        let mut a = base.clone();
        a.luminance.percentiles[0] = 0.5; // above the median: disordered
        cases.push(a);
        let mut a = base.clone();
        a.pixels.valid = 0;
        cases.push(a);
        for a in &cases {
            let e = estimate_default(a);
            sane(&e);
            assert!(e.identity && has(&e, Note::InvalidMeasurements), "{e:?}");
        }
    }

    #[test]
    fn invalid_background_is_ignored_not_trusted() {
        let base = analysis(&sky(512, 512, 0.05, 0.005, stars));
        let mut missing = base.clone();
        missing.background = None;
        let e = estimate_default(&missing);
        sane(&e);
        assert!(has(&e, Note::NoBackground) && !e.sky_used && e.black_point == 0.0, "{e:?}");
        assert!(!e.identity);

        let tweaks: [&dyn Fn(&mut Background); 6] = [
            &|b| b.noise[3] = f64::NAN,
            &|b| b.noise[3] = -1.0,
            &|b| b.level[3] = f64::INFINITY,
            &|b| b.sky.level = f64::NAN,
            &|b| b.sky.tolerance = f64::NAN,
            &|b| b.sky.signal_fraction = f64::NAN,
        ];
        for tweak in tweaks {
            let mut a = base.clone();
            tweak(a.background.as_mut().unwrap());
            let e = estimate_default(&a);
            sane(&e);
            assert!(has(&e, Note::BackgroundInvalid) && !e.sky_used && e.black_point == 0.0, "{e:?}");
        }
        let mut zero = base.clone();
        zero.background.as_mut().unwrap().noise[3] = 0.0;
        let e = estimate_default(&zero);
        sane(&e);
        assert!(has(&e, Note::NoiseUnreliable) && !e.sky_used && e.black_point == 0.0, "{e:?}");
    }

    #[test]
    fn sweep_of_synthetic_analyses_never_gives_invalid_parameters() {
        let base = analysis(&sky(512, 512, 0.05, 0.005, stars));
        let medians: [f64; 12] = [-0.5, -1e-9, 0.0, 1e-12, 1e-6, 0.001, 0.05, 0.2499, 0.25, 0.9, 1.0, 4.0];
        let tops: [f64; 8] = [0.0, 1e-9, 0.01, 0.5, 1.0, 1.5, 100.0, 1e30];
        let sigmas: [f64; 6] = [0.0, 1e-12, 1e-6, 1e-3, 0.05, 1.0];
        for &m in &medians {
            for &top in &tops {
                for &s in &sigmas {
                    let mut a = base.clone();
                    let l = &mut a.luminance;
                    l.min = (m - 1.0).min(0.0) as f32;
                    l.max = (top.max(m) + 1.0).min(3e38) as f32;
                    l.median = m;
                    l.percentiles = [m - 0.5, m - 0.4, m - 0.3, m - 0.2, m - 0.1, m, m, m, top, top];
                    let bg = a.background.as_mut().unwrap();
                    bg.noise = [s; 4];
                    bg.level = [m; 4];
                    bg.sky.level = m;
                    bg.sky.tolerance = s * 0.1;
                    let e = estimate_default(&a);
                    sane(&e);
                    // Same input, same output.
                    assert_eq!(e, estimate_default(&a));
                }
            }
        }
    }

    #[test]
    fn estimator_is_deterministic() {
        let a = analysis(&sky(512, 512, 0.05, 0.005, stars));
        let (x, y) = (estimate_default(&a), estimate_default(&a));
        assert_eq!(x, y);
        assert_eq!(x.black_point.to_bits(), y.black_point.to_bits());
        assert_eq!(x.curve.midtone().to_bits(), y.curve.midtone().to_bits());
        let again = analysis(&sky(512, 512, 0.05, 0.005, stars));
        assert_eq!(x, estimate_default(&again));
    }

    #[test]
    fn black_point_follows_the_noise_not_a_constant() {
        let low = run(&sky(512, 512, 0.05, 0.002, stars));
        let high = run(&sky(512, 512, 0.05, 0.008, stars));
        assert!(low.sky_used && high.sky_used);
        assert!(low.black_point > high.black_point, "{} {}", low.black_point, high.black_point);
        let (dl, dh) = (0.05 - low.black_point, 0.05 - high.black_point);
        assert!(dh / dl > 3.0 && dh / dl < 5.0, "{dl} {dh}");
    }

    #[test]
    fn black_subtraction_can_be_switched_off() {
        let a = analysis(&sky(512, 512, 0.05, 0.005, stars));
        let on = estimate_default(&a);
        let off = estimate(&a, &Policy { subtract_black: false, ..Policy::default() });
        sane(&off);
        assert!(on.black_point > 0.0 && on.black_source == BlackSource::Sky);
        assert_eq!((off.black_point, off.black_source, off.clipped_at_most), (0.0, BlackSource::Default, 0.0));
        // The sky still takes part: the noise limit is evaluated.
        assert!(off.sky_used && off.display_noise.is_some());
        // Negative data keep their own minimum as black point.
        let neg = analysis(&sky(512, 512, 0.0, 0.005, stars));
        let e = estimate(&neg, &Policy { subtract_black: false, ..Policy::default() });
        sane(&e);
        close(e.black_point, neg.luminance.min as f64, 0.0);
    }

    #[test]
    fn target_policy_is_respected() {
        let a = analysis(&sky(512, 512, 0.05, 0.005, stars));
        let e = estimate(&a, &Policy { target_median: 0.18, ..Policy::default() });
        close(e.target_median.unwrap(), 0.18, 1e-12);
        let no_cap = estimate(&a, &Policy { max_display_noise: 1.0, ..Policy::default() });
        assert!(!has(&no_cap, Note::DisplayNoiseLimited));
    }

    #[test]
    fn existing_notes_never_contradict() {
        // Identity results carry no stretch information; stretched ones carry an anchor.
        let a = analysis(&sky(512, 512, 0.05, 0.005, stars));
        let e = estimate_default(&a);
        assert!(!e.identity && e.anchor.is_some() && e.target_median.is_some() && e.highlight_output.is_some());
        let bright = estimate_default(&analysis(&sky(512, 512, 0.5, 0.005, stars)));
        assert!(bright.identity && bright.anchor.is_none() && bright.target_median.is_none());
    }
}
