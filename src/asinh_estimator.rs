//! Deterministic estimator of the normalised asinh stretch strength.
//!
//! Like [`crate::mtf_estimator`] this module only *decides*: it reads one [`Analysis`] (full-resolution
//! statistics, no pixel access) and returns a black point, a white level and an
//! [`Asinh`](crate::stretch_curves::Asinh) curve `f(u) = asinh(a u) / asinh(a)`. Nothing is rendered or
//! applied, there is no GTK, and every decision is a pure function of the `Analysis` and the `Policy`.
//!
//! # What the strength means
//!
//! `f` is linear for `u << 1/a` (slope `a / asinh(a)`) and logarithmic for `u >> 1/a`, where the slope
//! is `1/(u asinh(a))`: equal *relative* steps get equal display steps. The knee `1/a` is where the
//! behaviour changes and `a` is the span in linear light between knee and white, so
//! `asinh(a) ~ ln(2a)` counts the e-folds of logarithmic compression. A larger `a` lifts the shadows
//! more, but squeezes the highlights harder. For a fixed anchor `q` (median in curve input units),
//! `f(q; a)` rises strictly from `q` (a = 0) to 1 (a -> infinity), so
//!
//! > for every target `t` in `(q, 1)` exactly one strength `a(t)` has `f(q; a(t)) = t`.
//!
//! The estimator therefore searches over the *target* `t` and derives `a` from it by bisection on
//! `ln a` (100 steps, range `1e-6 .. ASINH_MAX_STRENGTH`) using `Asinh::apply`; the curve mathematics
//! is never repeated here.
//!
//! # Levels are shared with the MTF estimator
//!
//! Black point, white level, anchor, the "no stretch needed" decisions (already bright, constant,
//! no signal, invalid data, negative data, HDR above 1), the sky/noise usability rules, the coarse
//! noise inflation and the fall-back target are exactly those of [`mtf_estimator::estimate`], called
//! with the display-noise cap switched off (it is applied here, to the asinh curve). Black
//! `b = clamp(B - k sigma - tolerance, min(0, min), P0.1)` and white `W = max(1, P99.99)` are
//! derived there; see that module for the derivation of `k ~ 3.09`, the 0.1 % clip budget and the
//! `1.25` coarse-noise inflation. Estimating both curves from the same levels is what makes them
//! comparable. If those rules say identity, so does this estimator.
//!
//! # Selecting the target
//!
//! The ceiling is the level result's target (`0.25` by default, or `min(0.25, sRGB(q))` if the sky
//! is not usable). The estimator takes the *largest* `t` in `(q, ceiling]` for which both limits hold
//! (the first feasible step of a 256-step downward scan, refined by 60 bisections; the scan is
//! needed because the noise limit is not monotone in `t`):
//!
//! 1. **Highlight contrast** (protects cores, galaxy centres and stars). With `u_r` the reference
//!    level in curve units, the mean slope of the curve over `[u_r, 1]`,
//!    `(1 - f(u_r)) / (1 - u_r)`, must be at least `min_contrast = 0.15` of the linear slope. The slope
//!    of an asinh curve at white is `a / (sqrt(1 + a^2) asinh(a)) ~ 1/asinh(a)`, so 0.15 means at most
//!    `asinh(a) ~ 6.7`, i.e. `a ~ 400`: about 2.6 decades (8.6 stops) of logarithmic range. Below
//!    that, a feature at 5 % of the range above `u_r` would be displayed with under 1 % (two 8-bit
//!    codes), which is where bright structure disappears. The constraint scales with where the
//!    bright pixels sit: a few stars with `u_r` near 0 never bind; a core at 80 % of white does.
//!    * `u_r` is the level of **P99** for a sky-dominated frame (the top 1 % are cores and stars).
//!    * `u_r` is the level of **P95** when the analyzer reports an object-dominated frame
//!      (`signal_fraction >= 0.5`): then P99 is deep inside the object and says nothing about its
//!      brightest part relative to its body; the top 5 % are the structures to keep apart.
//! 2. **Display noise** (only with a usable sky, as in the MTF estimator): `sigma_u` times the mean
//!    slope of the curve over `u_B +- sigma_u` must stay at or below 0.07, the noise the existing
//!    AutoStretch produces. For asinh the slope at the sky is `a / (asinh(a) sqrt(1 + a^2 u_B^2))`,
//!    so a knee `1/a` well above the noise (`1/(a sigma_u)` sigmas, reported as `knee_sigmas`)
//!    keeps the noise in the linear part.
//!
//! P99.9 and P99.99 do not need their own constraint: P99.99 is the white level (mapped to 1 by
//! definition) and P99.9 lies between `u_r` and 1, where the contrast limit already bounds the
//! compression; its output is reported (`p999_output`).
//!
//! The extended-signal coverage enters twice: it selects the reference percentile (above), and the
//! analyzer's sky confidence (which already accounts for 80 to 90 % nebula frames) decides
//! whether the sky is used. With an unreliable sky nothing is subtracted and the fall-back target
//! applies, exactly as in the MTF estimator.
//!
//! The curve is the identity (`a = 0`) when the levels say so or when no `t > q` satisfies both limits.
//! The estimator never darkens and makes no claim about whether the data are linear.
//!
//! # Cost
//!
//! Constant: the `Analysis` is read by reference; about 256 x 100 plus 60 x 100 curve evaluations
//! in the worst case (well under a millisecond) and one small `Vec` of notes.
#![cfg_attr(not(test), allow(dead_code))]

use crate::analyzer::{Analysis, NoiseQuality, PERCENTILES, SkyConfidence};
use crate::mtf_estimator::{self, BlackSource};
use crate::stretch_curves::{ASINH_MAX_STRENGTH, Asinh, MTF_TARGET_MEDIAN};

/// Index of P95, P99 and P99.9 in `PERCENTILES`.
const P95: usize = 6;
const P99: usize = 7;
const P999: usize = 8;
/// Strength range of the search.
const MIN_STRENGTH: f64 = 1e-6;
/// Strengths below this differ from the identity by less than 1e-9 everywhere.
const IDENTITY_BELOW: f64 = 1e-4;
const STRENGTH_ITERATIONS: usize = 100;
const TARGET_GRID: usize = 256;
const TARGET_BISECTIONS: usize = 60;
/// Output level from which a highlight counts as saturated: one 8-bit code below white.
const HIGHLIGHT_LIMIT: f64 = 1.0 - 1.0 / 255.0;

/// The tunable choices of the estimator. All have a documented default.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Policy {
    /// Output level of the median, in `(0, 1)`.
    pub target_median: f64,
    /// Largest bias of the clipped background, in sigmas, in `(0, 0.39]` (see the MTF estimator).
    pub clip_bias: f64,
    /// Largest display noise (sigma of the background after the curve), in `(0, 1]`.
    pub max_display_noise: f64,
    /// Smallest mean slope above the reference level, relative to linear, in `(0, 1)`.
    pub min_contrast: f64,
}

impl Default for Policy {
    fn default() -> Self {
        Policy { target_median: MTF_TARGET_MEDIAN, clip_bias: 1e-3, max_display_noise: 0.07, min_contrast: 0.15 }
    }
}

impl Policy {
    pub fn is_valid(&self) -> bool {
        let noise = self.max_display_noise.is_finite() && self.max_display_noise > 0.0 && self.max_display_noise <= 1.0;
        let contrast = self.min_contrast.is_finite() && self.min_contrast > 0.0 && self.min_contrast < 1.0;
        noise && contrast && self.levels().is_valid()
    }

    /// The policy of the shared level estimation: the noise cap is applied here, not there.
    fn levels(&self) -> mtf_estimator::Policy {
        mtf_estimator::Policy { target_median: self.target_median, clip_bias: self.clip_bias, max_display_noise: 1.0, subtract_black: true }
    }
}

/// Why the estimator decided as it did. Informational, never an error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Note {
    /// A decision of the shared level estimation (black, white, reliability, identity reasons).
    Levels(mtf_estimator::Note),
    InvalidPolicy,
    /// Percentiles not finite or not ordered.
    InvalidMeasurements,
    /// P95 was the highlight reference because the frame is object-dominated.
    ReferenceP95,
    /// The target was lowered to keep the highlight contrast.
    ContrastLimited,
    /// The target was lowered to hold the display noise.
    DisplayNoiseLimited,
    /// The ceiling target is out of reach even at the maximum strength.
    StrengthUnreachable,
    /// No target above the anchor satisfies both limits.
    NoFeasibleStrength,
    /// The curve is flatter than linear at the median: structure there loses contrast.
    MedianContrastBelowLinear,
    /// The 99.9 % level maps to within one 8-bit code of white.
    HighlightsSaturated,
}

/// Result of [`estimate`].
#[derive(Clone, Debug, PartialEq)]
pub struct AsinhEstimate {
    /// The curve; the identity (`a = 0`) when no stretch is wanted.
    pub curve: Asinh,
    /// `curve.strength()`.
    pub strength: f64,
    /// The curve is the identity (strength below 1e-4).
    pub curve_identity: bool,
    /// The whole transform is the identity: curve identity, black 0, white 1.
    pub identity: bool,
    /// Black point in image units. Input to the curve is `(x - black)/(white - black)`, clamped.
    pub black_point: f64,
    /// Reference white level in image units.
    pub white: f64,
    /// Median in curve input units.
    pub anchor: Option<f64>,
    /// The highest target allowed by the levels (0.25 by default).
    pub requested_target: Option<f64>,
    /// Output level of the median actually reached (`<= requested_target`).
    pub target_median: Option<f64>,
    pub black_source: BlackSource,
    pub sky_used: bool,
    pub sky_confidence: Option<SkyConfidence>,
    pub noise_quality: Option<NoiseQuality>,
    /// The analyzer reports 50 % or more extended signal.
    pub object_dominated: bool,
    /// Percentile of the highlight reference: 95 or 99.
    pub reference_percentile: Option<f64>,
    /// Luminance noise used (after any inflation).
    pub sigma_used: Option<f64>,
    /// Output level of the sky.
    pub sky_output: Option<f64>,
    /// Sigma of the sky after the curve.
    pub display_noise: Option<f64>,
    /// Knee `1/a` in sigmas of the noise (sky usable only).
    pub knee_sigmas: Option<f64>,
    /// Output level of the reference percentile.
    pub reference_output: Option<f64>,
    /// Mean slope over `[reference, 1]` relative to linear.
    pub highlight_contrast: Option<f64>,
    /// Output level of P99.9.
    pub p999_output: Option<f64>,
    /// Slope of the curve at the median (1 is linear).
    pub median_slope: Option<f64>,
    /// Upper bound of the share of pixels below the black point.
    pub clipped_at_most: f64,
    pub notes: Vec<Note>,
}

fn identity_curve() -> Asinh {
    Asinh::new(0.0).expect("strength 0 is the identity")
}

impl AsinhEstimate {
    fn start() -> Self {
        AsinhEstimate {
            curve: identity_curve(),
            strength: 0.0,
            curve_identity: true,
            identity: true,
            black_point: 0.0,
            white: 1.0,
            anchor: None,
            requested_target: None,
            target_median: None,
            black_source: BlackSource::Default,
            sky_used: false,
            sky_confidence: None,
            noise_quality: None,
            object_dominated: false,
            reference_percentile: None,
            sigma_used: None,
            sky_output: None,
            display_noise: None,
            knee_sigmas: None,
            reference_output: None,
            highlight_contrast: None,
            p999_output: None,
            median_slope: None,
            clipped_at_most: 0.0,
            notes: Vec::new(),
        }
    }

    fn into_identity(mut self, note: Option<Note>) -> Self {
        self.notes.extend(note);
        AsinhEstimate {
            curve: identity_curve(),
            strength: 0.0,
            curve_identity: true,
            identity: true,
            black_point: 0.0,
            white: 1.0,
            target_median: None,
            black_source: BlackSource::Default,
            sky_output: None,
            display_noise: None,
            knee_sigmas: None,
            reference_output: None,
            highlight_contrast: None,
            p999_output: None,
            median_slope: None,
            clipped_at_most: 0.0,
            ..self
        }
    }
}

/// The curve with `f(q; a) = t`, `0 < q < t < 1`: identity if `t` is within rounding of `q`,
/// `None` if even the maximum strength stays below `t`.
fn curve_for(q: f64, t: f64) -> Option<Asinh> {
    let at = |a: f64| Asinh::new(a).map(|c| c.apply(q)).unwrap_or(f64::NAN);
    if at(MIN_STRENGTH) >= t {
        return Some(identity_curve());
    }
    if at(ASINH_MAX_STRENGTH) < t {
        return None;
    }
    let (mut lo, mut hi) = (MIN_STRENGTH.ln(), ASINH_MAX_STRENGTH.ln());
    for _ in 0..STRENGTH_ITERATIONS {
        let mid = 0.5 * (lo + hi);
        if at(mid.exp()) < t {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Asinh::new((0.5 * (lo + hi)).exp()).ok()
}

/// Mean slope of the curve over `[u, 1]` relative to linear.
fn highlight_contrast(curve: &Asinh, u: f64) -> f64 {
    if u >= 1.0 { 1.0 } else { (1.0 - curve.apply(u)) / (1.0 - u) }
}

/// Sigma of the sky after the curve: `sigma_u` times the mean slope over `u_b +- sigma_u`.
fn display_noise(curve: &Asinh, u_b: f64, sigma_u: f64) -> f64 {
    let hi = (u_b + sigma_u).min(1.0);
    let lo = (u_b - sigma_u).max(0.0);
    if hi <= lo {
        return 0.0;
    }
    sigma_u * (curve.apply(hi) - curve.apply(lo)) / (hi - lo)
}

/// Which limits a target satisfies.
#[derive(Clone, Copy)]
struct Verdict {
    reachable: bool,
    contrast: bool,
    noise: bool,
}

impl Verdict {
    fn ok(self) -> bool {
        self.reachable && self.contrast && self.noise
    }
}

/// Measurements the limits are evaluated against.
#[derive(Clone, Copy)]
struct Limits {
    q: f64,
    u_ref: f64,
    sky: Option<(f64, f64)>,
    policy: Policy,
}

impl Limits {
    fn check(&self, t: f64) -> (Verdict, Option<Asinh>) {
        let Some(curve) = curve_for(self.q, t) else {
            return (Verdict { reachable: false, contrast: false, noise: false }, None);
        };
        let contrast = highlight_contrast(&curve, self.u_ref) >= self.policy.min_contrast;
        let noise = self.sky.is_none_or(|(u_b, sigma_u)| display_noise(&curve, u_b, sigma_u) <= self.policy.max_display_noise);
        (Verdict { reachable: true, contrast, noise }, Some(curve))
    }

    fn feasible(&self, t: f64) -> bool {
        self.check(t).0.ok()
    }

    /// The largest feasible target in `(q, top]`.
    fn choose(&self, top: f64) -> Option<f64> {
        if self.feasible(top) {
            return Some(top);
        }
        let step = (top - self.q) / TARGET_GRID as f64;
        let mut infeasible = top;
        for i in 1..TARGET_GRID {
            let t = top - step * i as f64;
            if self.feasible(t) {
                let (mut lo, mut hi) = (t, infeasible);
                for _ in 0..TARGET_BISECTIONS {
                    let mid = 0.5 * (lo + hi);
                    if self.feasible(mid) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                return Some(lo);
            }
            infeasible = t;
        }
        None
    }
}

fn finite_ordered(values: &[f64]) -> bool {
    values.iter().all(|v| v.is_finite()) && values.windows(2).all(|w| w[0] <= w[1])
}

/// Estimates the black point, white level and asinh strength with the default policy.
pub fn estimate_default(analysis: &Analysis) -> AsinhEstimate {
    estimate(analysis, &Policy::default())
}

/// Estimates the black point, white level and asinh strength. See the module documentation.
pub fn estimate(analysis: &Analysis, policy: &Policy) -> AsinhEstimate {
    let mut e = AsinhEstimate::start();
    if !policy.is_valid() {
        return e.into_identity(Some(Note::InvalidPolicy));
    }
    let levels = mtf_estimator::estimate(analysis, &policy.levels());
    e.sky_confidence = levels.sky_confidence;
    e.noise_quality = levels.noise_quality;
    // Notes about the MTF curve itself say nothing about this one.
    e.notes.extend(
        levels
            .notes
            .iter()
            .filter(|n| !matches!(n, mtf_estimator::Note::HighlightsSaturated | mtf_estimator::Note::DisplayNoiseLimited))
            .map(|n| Note::Levels(*n)),
    );
    if levels.identity {
        return e.into_identity(None);
    }
    let (Some(q), Some(top)) = (levels.anchor, levels.target_median) else {
        return e.into_identity(Some(Note::InvalidMeasurements));
    };

    let p = &analysis.luminance.percentiles;
    if !finite_ordered(&[analysis.luminance.median, p[P95], p[P99], p[P999], p[PERCENTILES.len() - 1]]) {
        return e.into_identity(Some(Note::InvalidMeasurements));
    }
    let (black, white) = (levels.black_point, levels.white);
    let span = white - black;
    let to_input = |x: f64| ((x - black) / span).clamp(0.0, 1.0);

    let object_dominated = analysis.background.as_ref().is_some_and(|b| b.sky.object_dominated())
        && levels.notes.contains(&mtf_estimator::Note::ObjectDominated);
    let (reference_percentile, reference) = if object_dominated { (PERCENTILES[P95], p[P95]) } else { (PERCENTILES[P99], p[P99]) };
    if object_dominated {
        e.notes.push(Note::ReferenceP95);
    }
    let u_ref = to_input(reference);

    let sky = match (levels.sky_used, levels.sigma_used, analysis.background.as_ref()) {
        (true, Some(sigma), Some(bg)) => Some((to_input(bg.level[3].min(bg.sky.level)), sigma / span, sigma)),
        _ => None,
    };
    let limits = Limits { q, u_ref, sky: sky.map(|(u_b, s_u, _)| (u_b, s_u)), policy: *policy };

    // Why the ceiling itself is out of reach.
    let (top_verdict, _) = limits.check(top);
    let Some(target) = limits.choose(top) else {
        if !top_verdict.reachable {
            e.notes.push(Note::StrengthUnreachable);
        }
        return e.into_identity(Some(Note::NoFeasibleStrength));
    };
    if !top_verdict.reachable {
        e.notes.push(Note::StrengthUnreachable);
    }
    if top_verdict.reachable && !top_verdict.contrast {
        e.notes.push(Note::ContrastLimited);
    }
    if top_verdict.reachable && !top_verdict.noise {
        e.notes.push(Note::DisplayNoiseLimited);
    }
    let Some(curve) = curve_for(q, target) else {
        return e.into_identity(Some(Note::NoFeasibleStrength));
    };

    let strength = curve.strength();
    e.curve = curve;
    e.strength = strength;
    e.curve_identity = strength < IDENTITY_BELOW;
    e.identity = false;
    e.black_point = black;
    e.white = white;
    e.anchor = Some(q);
    e.requested_target = Some(top);
    e.target_median = Some(curve.apply(q));
    e.black_source = levels.black_source;
    e.clipped_at_most = levels.clipped_at_most;
    e.sky_used = sky.is_some();
    e.object_dominated = object_dominated;
    e.reference_percentile = Some(reference_percentile);
    e.reference_output = Some(curve.apply(u_ref));
    e.highlight_contrast = Some(highlight_contrast(&curve, u_ref));
    let p999 = curve.apply(to_input(p[P999]));
    e.p999_output = Some(p999);
    if p999 >= HIGHLIGHT_LIMIT {
        e.notes.push(Note::HighlightsSaturated);
    }
    let h = q * 1e-3;
    let slope = (curve.apply(q + h) - curve.apply(q - h)) / (2.0 * h);
    e.median_slope = Some(slope);
    if slope < 1.0 {
        e.notes.push(Note::MedianContrastBelowLinear);
    }
    if let Some((u_b, sigma_u, sigma)) = sky {
        e.sigma_used = Some(sigma);
        e.sky_output = Some(curve.apply(u_b));
        e.display_noise = Some(display_noise(&curve, u_b, sigma_u));
        e.knee_sigmas = Some(1.0 / (strength * sigma_u)).filter(|k| k.is_finite());
    }
    e
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyzer::{analyze, Background, Options};
    use crate::mtf_estimator::estimate_default as mtf_default;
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

    fn adu(w: usize, h: usize, level: f64, sigma: f64) -> Img {
        grey(w, h, |x, y| ((level + sigma * gauss(y * w + x)).round() / 65535.0) as f32)
    }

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

    fn run(img: &Img) -> AsinhEstimate {
        estimate_default(&analysis(img))
    }

    fn close(a: f64, b: f64, tolerance: f64) {
        assert!((a - b).abs() <= tolerance, "{a} != {b} (tolerance {tolerance})");
    }

    fn has(e: &AsinhEstimate, n: Note) -> bool {
        e.notes.contains(&n)
    }

    fn levels_note(e: &AsinhEstimate, n: mtf_estimator::Note) -> bool {
        has(e, Note::Levels(n))
    }

    fn below(img: &Img, level: f64) -> f64 {
        img.px.iter().filter(|p| (p[0] as f64) < level).count() as f64 / img.px.len() as f64
    }

    /// Whatever the input, the parameters must be usable.
    fn sane(e: &AsinhEstimate) {
        assert!(e.black_point.is_finite() && e.white.is_finite() && e.black_point < e.white, "{e:?}");
        let a = e.curve.strength();
        assert!(a.is_finite() && (0.0..=ASINH_MAX_STRENGTH).contains(&a) && a == e.strength, "{e:?}");
        assert_eq!(e.curve_identity, a < IDENTITY_BELOW);
        assert_eq!(e.identity, e.curve_identity && e.black_point == 0.0 && e.white == 1.0, "{e:?}");
        for v in [
            e.anchor,
            e.target_median,
            e.requested_target,
            e.sigma_used,
            e.sky_output,
            e.display_noise,
            e.knee_sigmas,
            e.reference_output,
            e.highlight_contrast,
            e.p999_output,
            e.median_slope,
        ]
        .into_iter()
        .flatten()
        {
            assert!(v.is_finite(), "{e:?}");
        }
        for i in 0..=100 {
            let y = e.curve.apply(i as f64 / 100.0);
            assert!((0.0..=1.0).contains(&y));
        }
        close(e.curve.apply(1.0), 1.0, 1e-12);
        if !e.curve_identity {
            assert!(e.target_median.unwrap() > e.anchor.unwrap() - 1e-9, "{e:?}");
            assert!(e.target_median.unwrap() <= e.requested_target.unwrap() + 1e-9, "{e:?}");
        }
    }

    #[test]
    fn percentile_indices_match_the_analyzer() {
        assert_eq!((PERCENTILES[P95], PERCENTILES[P99], PERCENTILES[P999]), (95.0, 99.0, 99.9));
        assert_eq!(PERCENTILES[PERCENTILES.len() - 1], 99.99);
    }

    #[test]
    fn strength_solver_hits_the_target() {
        for q in [1e-6, 1e-4, 0.001, 0.01, 0.1, 0.2] {
            for t in [q * 1.0001 + 1e-9, 0.05f64.max(q * 1.5), 0.25, 0.5, 0.9] {
                if t <= q {
                    continue;
                }
                let Some(c) = curve_for(q, t) else { continue };
                close(c.apply(q), t, 1e-9);
                assert!(c.strength() <= ASINH_MAX_STRENGTH);
            }
        }
        // Monotone: a higher target needs a stronger curve.
        let a: Vec<f64> = [0.05, 0.1, 0.25, 0.5].iter().map(|&t| curve_for(0.01, t).unwrap().strength()).collect();
        assert!(a.windows(2).all(|w| w[0] < w[1]), "{a:?}");
        // A target within rounding of the anchor is the identity; an unreachable one is refused.
        assert_eq!(curve_for(0.2, 0.2 + 1e-15).unwrap().strength(), 0.0);
        assert!(curve_for(1e-30, 0.9).is_none());
    }

    #[test]
    fn policy_validation() {
        assert!(Policy::default().is_valid());
        let bad = [
            Policy { target_median: 0.0, ..Policy::default() },
            Policy { target_median: f64::NAN, ..Policy::default() },
            Policy { clip_bias: 0.0, ..Policy::default() },
            Policy { max_display_noise: 0.0, ..Policy::default() },
            Policy { max_display_noise: 2.0, ..Policy::default() },
            Policy { min_contrast: 0.0, ..Policy::default() },
            Policy { min_contrast: 1.0, ..Policy::default() },
            Policy { min_contrast: f64::NAN, ..Policy::default() },
        ];
        let a = analysis(&sky(512, 512, 0.05, 0.005, stars));
        for p in bad {
            assert!(!p.is_valid(), "{p:?}");
            let e = estimate(&a, &p);
            sane(&e);
            assert!(e.identity && has(&e, Note::InvalidPolicy));
        }
    }

    #[test]
    fn sky_dominated_image_is_stretched_to_the_target() {
        let img = sky(512, 512, 0.05, 0.005, stars);
        let a = analysis(&img);
        let e = estimate_default(&a);
        sane(&e);
        assert!(!e.identity && e.sky_used && e.black_source == BlackSource::Sky, "{e:?}");
        close(e.target_median.unwrap(), 0.25, 1e-9);
        let u = (a.luminance.median - e.black_point) / (e.white - e.black_point);
        close(e.curve.apply(u), 0.25, 1e-9);
        assert!(e.strength > 10.0 && e.strength < 2000.0, "{}", e.strength);
        assert!(e.display_noise.unwrap() <= 0.07 && e.highlight_contrast.unwrap() >= 0.15, "{e:?}");
        assert!(!has(&e, Note::ContrastLimited) && !has(&e, Note::DisplayNoiseLimited));
        assert_eq!(e.reference_percentile, Some(99.0));
        assert!(e.knee_sigmas.unwrap() > 1.0, "{e:?}");
        assert!(below(&img, e.black_point) <= 0.0015);
        assert!(e.median_slope.unwrap() > 1.0 && !has(&e, Note::MedianContrastBelowLinear));
    }

    #[test]
    fn levels_are_those_of_the_mtf_estimator() {
        let a = analysis(&sky(512, 512, 0.05, 0.005, stars));
        let (m, e) = (mtf_default(&a), estimate_default(&a));
        assert_eq!((m.black_point, m.white, m.anchor), (e.black_point, e.white, e.anchor));
        assert_eq!((m.sky_used, m.sigma_used, m.clipped_at_most), (e.sky_used, e.sigma_used, e.clipped_at_most));
    }

    #[test]
    fn faint_nebula_keeps_the_sky_and_structure() {
        let img = sky(512, 512, 0.04, 0.004, |x, y| {
            let (dx, dy) = (x as f64 - 256.0, y as f64 - 256.0);
            stars(x, y) + 0.02 * (-(dx * dx + dy * dy) / (2.0 * 80.0 * 80.0)).exp()
        });
        let e = run(&img);
        sane(&e);
        assert!(!e.identity && e.sky_used, "{e:?}");
        assert!(below(&img, e.black_point) <= 0.0015);
        assert!(e.sky_output.unwrap() < e.target_median.unwrap());
        // The faint nebula (0.02 above the sky) is lifted well above linear.
        let u = |x: f64| (x - e.black_point) / (e.white - e.black_point);
        assert!(e.curve.apply(u(0.06)) - e.curve.apply(u(0.04)) > 3.0 * (u(0.06) - u(0.04)));
    }

    #[test]
    fn bright_nebula_with_partial_coverage_still_stretches() {
        let img = sky(640, 640, 0.05, 0.005, |x, y| stars(x % 512, y % 512) + if x < 256 { 0.4 } else { 0.0 });
        let e = run(&img);
        sane(&e);
        assert!(!e.identity && e.sky_used, "{e:?}");
        assert!(e.highlight_contrast.unwrap() >= 0.15);
        assert!(e.p999_output.unwrap() > 0.5);
    }

    #[test]
    fn bright_core_limits_the_strength() {
        // A galaxy-like core: 6 % of the pixels near white, the rest faint sky.
        let img = sky(512, 512, 0.02, 0.002, |x, y| {
            let (dx, dy) = (x as f64 - 256.0, y as f64 - 256.0);
            if dx * dx + dy * dy < 70.0 * 70.0 { 0.85 } else { 0.0 }
        });
        let a = analysis(&img);
        let unlimited = estimate(&a, &Policy { min_contrast: 1e-6, ..Policy::default() });
        let strict = Policy { min_contrast: 0.3, ..Policy::default() };
        let e = estimate(&a, &strict);
        sane(&e);
        sane(&unlimited);
        assert!(has(&e, Note::ContrastLimited), "{e:?}");
        assert!(e.strength < unlimited.strength);
        assert!(e.target_median.unwrap() < unlimited.target_median.unwrap());
        assert!(e.highlight_contrast.unwrap() >= 0.3 - 1e-9, "{e:?}");
        assert!(unlimited.highlight_contrast.unwrap() < 0.3);
        // The binding limit is met with equality: the largest feasible target was chosen.
        close(e.highlight_contrast.unwrap(), 0.3, 1e-6);
        // The default policy still keeps the core above its own floor.
        assert!(estimate_default(&a).highlight_contrast.unwrap() >= 0.15);
    }

    #[test]
    fn bright_nebula_filling_the_frame_is_already_bright() {
        let img = sky(512, 512, 0.05, 0.005, |x, _| if x < 435 { 0.3 } else { 0.0 });
        let e = run(&img);
        sane(&e);
        assert!(e.identity && levels_note(&e, mtf_estimator::Note::AlreadyBright), "{e:?}");
    }

    #[test]
    fn eighty_percent_coverage_uses_p95_and_keeps_the_sky() {
        let img = sky(1280, 640, 0.1, 0.01, |x, _| if x < 1024 { 0.05 } else { 0.0 });
        let e = run(&img);
        sane(&e);
        assert!(!e.identity, "{e:?}");
        assert!(e.object_dominated && has(&e, Note::ReferenceP95) && e.reference_percentile == Some(95.0), "{e:?}");
        assert!(levels_note(&e, mtf_estimator::Note::ObjectDominated));
        assert!(below(&img, e.black_point) <= 0.0015);
        if e.sky_used {
            assert!(e.sky_output.unwrap() < e.target_median.unwrap());
        }
    }

    #[test]
    fn ninety_percent_coverage_never_subtracts_a_black_point_blindly() {
        let img = sky(1280, 640, 0.1, 0.01, |x, _| if x < 1152 { 0.05 } else { 0.0 });
        let e = run(&img);
        sane(&e);
        assert!(e.object_dominated, "{e:?}");
        if !e.sky_used {
            assert_eq!(e.black_point, 0.0);
            assert_eq!(e.black_source, BlackSource::Default);
        }
        assert!(below(&img, e.black_point) <= 0.0015);
    }

    #[test]
    fn unreliable_sky_falls_back_to_a_gentle_stretch() {
        let img = sky(128, 128, 0.05, 0.005, |x, y| {
            let (dx, dy) = (x as f64 - 64.0, y as f64 - 64.0);
            0.5 * (-(dx * dx + dy * dy) / (2.0 * 2.0 * 2.0)).exp()
        });
        let a = analysis(&img);
        let e = estimate_default(&a);
        sane(&e);
        assert!(!e.sky_used && e.black_point == 0.0, "{e:?}");
        assert!(levels_note(&e, mtf_estimator::Note::SkyUnreliable) && levels_note(&e, mtf_estimator::Note::FallbackTarget));
        let m = mtf_default(&a);
        // The ceiling is the same gentle fall-back target as the MTF estimator uses.
        close(e.requested_target.unwrap(), m.target_median.unwrap(), 1e-12);
        assert!(e.display_noise.is_none() && e.knee_sigmas.is_none());
        assert!(e.requested_target.unwrap() < 0.25);
    }

    #[test]
    fn unreliable_noise_is_not_used() {
        let a = analysis(&adu(512, 512, 2000.0, 0.5));
        let e = estimate_default(&a);
        sane(&e);
        assert_eq!(e.noise_quality, Some(NoiseQuality::Unreliable));
        assert!(!e.sky_used && e.black_point == 0.0, "{e:?}");
    }

    #[test]
    fn coarse_noise_is_inflated_through_the_levels() {
        let a = analysis(&adu(512, 512, 3000.0, 2.5));
        let bg = a.background.unwrap();
        let e = estimate_default(&a);
        sane(&e);
        assert_eq!(e.noise_quality, Some(NoiseQuality::Coarse));
        if e.sky_used {
            close(e.sigma_used.unwrap(), bg.noise[3] * 1.25, 1e-15);
            assert!(levels_note(&e, mtf_estimator::Note::CoarseNoise));
        }
    }

    #[test]
    fn high_background_and_bright_images_are_left_alone() {
        for level in [0.26, 0.4, 0.7] {
            let e = run(&sky(512, 512, level, 0.01, stars));
            sane(&e);
            assert!(e.identity && levels_note(&e, mtf_estimator::Note::AlreadyBright), "{level}: {e:?}");
            assert_eq!(e.strength, 0.0);
        }
    }

    #[test]
    fn very_low_signal_is_not_stretched() {
        let e = run(&sky(512, 512, 0.05, 0.005, |_, _| 0.0));
        sane(&e);
        assert!(e.identity && levels_note(&e, mtf_estimator::Note::NoSignal), "{e:?}");
    }

    #[test]
    fn constant_images_are_the_identity() {
        assert!(analyze(&grey(256, 256, |_, _| 0.0), &Options::default()).is_none());
        for v in [0.01, 0.5, 1.0] {
            let e = run(&grey(256, 256, |_, _| v));
            sane(&e);
            assert!(e.identity, "{v}: {e:?}");
        }
    }

    #[test]
    fn negative_data_keeps_a_negative_black_point() {
        let img = sky(512, 512, 0.0, 0.005, stars);
        let e = run(&img);
        sane(&e);
        assert!(e.sky_used && e.black_point < 0.0, "{e:?}");
        assert!(levels_note(&e, mtf_estimator::Note::NegativeData));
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
        assert!(e.white > 1.0 && levels_note(&e, mtf_estimator::Note::HighlightsAboveWhite), "{e:?}");
        close(e.white, a.luminance.percentiles[9], 1e-12);
        assert!(e.p999_output.unwrap() <= 1.0);
    }

    #[test]
    fn display_noise_cap_lowers_the_target() {
        // Black only 2 sigma below the sky: the 0.25 target would amplify the noise too much.
        let policy = Policy::default();
        let limits = Limits { q: 0.01, u_ref: 0.0, sky: Some((0.01, 0.005)), policy };
        let t = limits.choose(0.25).expect("feasible");
        assert!(t > 0.01 && t < 0.25, "{t}");
        let c = curve_for(0.01, t).unwrap();
        assert!(display_noise(&c, 0.01, 0.005) <= 0.07 + 1e-9);
        let higher = curve_for(0.01, t + 1e-3).unwrap();
        assert!(display_noise(&higher, 0.01, 0.005) > 0.07 - 1e-3);
        // Plenty of room: the ceiling is kept.
        let roomy = Limits { q: 0.05, u_ref: 0.0, sky: Some((0.05, 0.001)), policy };
        assert_eq!(roomy.choose(0.25), Some(0.25));
        // A cap below what any target gives leaves nothing feasible.
        let tight = Limits { sky: Some((0.1, 0.01)), policy: Policy { max_display_noise: 1e-4, ..policy }, ..roomy };
        assert_eq!(tight.choose(0.25), None);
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
        close(e.target_median.unwrap(), mono.target_median.unwrap(), 1e-9);
    }

    #[test]
    fn invalid_measurements_give_the_identity() {
        let base = analysis(&sky(512, 512, 0.05, 0.005, stars));
        for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for i in [0usize, 6, 7, 8, 9] {
                let mut a = base.clone();
                a.luminance.percentiles[i] = v;
                let e = estimate_default(&a);
                sane(&e);
                assert!(e.identity, "{i} {v}: {e:?}");
            }
            let mut a = base.clone();
            a.luminance.median = v;
            let e = estimate_default(&a);
            sane(&e);
            assert!(e.identity);
        }
        // P95 above P99: disordered although the levels are fine.
        let mut a = base.clone();
        a.luminance.percentiles[P95] = 0.9;
        let e = estimate_default(&a);
        sane(&e);
        assert!(e.identity && has(&e, Note::InvalidMeasurements), "{e:?}");
        let mut a = base.clone();
        a.pixels.valid = 0;
        assert!(estimate_default(&a).identity);
    }

    #[test]
    fn invalid_background_is_ignored_not_trusted() {
        let base = analysis(&sky(512, 512, 0.05, 0.005, stars));
        let mut missing = base.clone();
        missing.background = None;
        let e = estimate_default(&missing);
        sane(&e);
        assert!(levels_note(&e, mtf_estimator::Note::NoBackground) && !e.sky_used && e.black_point == 0.0, "{e:?}");
        let tweaks: [&dyn Fn(&mut Background); 4] =
            [&|b| b.noise[3] = f64::NAN, &|b| b.noise[3] = -1.0, &|b| b.sky.level = f64::NAN, &|b| b.sky.tolerance = f64::NAN];
        for tweak in tweaks {
            let mut a = base.clone();
            tweak(a.background.as_mut().unwrap());
            let e = estimate_default(&a);
            sane(&e);
            assert!(!e.sky_used && e.black_point == 0.0, "{e:?}");
        }
    }

    #[test]
    fn sweep_of_synthetic_analyses_never_gives_invalid_parameters() {
        let base = analysis(&sky(512, 512, 0.05, 0.005, stars));
        let medians: [f64; 11] = [-0.5, -1e-9, 0.0, 1e-12, 1e-6, 0.001, 0.05, 0.2499, 0.25, 0.9, 4.0];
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
                    l.percentiles = [m - 0.5, m - 0.4, m - 0.3, m - 0.2, m - 0.1, m, m + (top - m) * 0.5, m + (top - m) * 0.8, top, top];
                    let bg = a.background.as_mut().unwrap();
                    bg.noise = [s; 4];
                    bg.level = [m; 4];
                    bg.sky.level = m;
                    bg.sky.tolerance = s * 0.1;
                    let e = estimate_default(&a);
                    sane(&e);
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
        assert_eq!(x.strength.to_bits(), y.strength.to_bits());
        assert_eq!(x.black_point.to_bits(), y.black_point.to_bits());
        assert_eq!(x, estimate_default(&analysis(&sky(512, 512, 0.05, 0.005, stars))));
    }

    #[test]
    fn strength_follows_the_data_not_a_constant() {
        let faint = run(&sky(512, 512, 0.02, 0.002, stars));
        let brighter = run(&sky(512, 512, 0.15, 0.01, stars));
        assert!(!faint.identity && !brighter.identity);
        assert!(faint.strength > 2.0 * brighter.strength, "{} {}", faint.strength, brighter.strength);
    }

    // ---- Comparison with the MTF estimator ------------------------------------------------

    fn slope(f: impl Fn(f64) -> f64, u: f64) -> f64 {
        let h = u * 1e-4;
        (f(u + h) - f(u - h)) / (2.0 * h)
    }

    /// Both curves on the same levels and the same anchor: where each lifts and where each holds back.
    fn compare(img: &Img) {
        let a = analysis(img);
        let (m, e) = (mtf_default(&a), estimate_default(&a));
        assert!(!m.identity && !e.identity);
        // Same black point, white level and anchor.
        assert_eq!((m.black_point, m.white, m.anchor), (e.black_point, e.white, e.anchor));
        let q = e.anchor.unwrap();
        let mtf = |u: f64| m.curve.apply(u);
        let asinh = |u: f64| e.curve.apply(u);
        // Both reach the same median output (neither limit binds on these frames).
        close(mtf(q), 0.25, 1e-9);
        close(asinh(q), 0.25, 1e-9);
        // Between black and median asinh is the brighter curve (its slope near black is linear and
        // large); above the median the MTF is the brighter one all the way to white.
        for u in [0.25 * q, 0.5 * q] {
            assert!(asinh(u) > mtf(u), "u={u}: {} vs {}", asinh(u), mtf(u));
        }
        for u in [2.0 * q, 5.0 * q, 0.2, 0.5, 0.8] {
            if u > q && u < 1.0 {
                assert!(asinh(u) < mtf(u), "u={u}: {} vs {}", asinh(u), mtf(u));
            }
        }
        // Highlight separation: the MTF saturates the upper range sooner than asinh does.
        assert!(1.0 - asinh(0.5) > 1.0 - mtf(0.5));
        // Local contrast just above the median (faint extended structure): MTF is steeper;
        // in the bright range (cores, stars): asinh is steeper.
        assert!(slope(mtf, 3.0 * q) > slope(asinh, 3.0 * q), "{} {}", slope(mtf, 3.0 * q), slope(asinh, 3.0 * q));
        assert!(slope(asinh, 0.5) > slope(mtf, 0.5), "{} {}", slope(asinh, 0.5), slope(mtf, 0.5));
        // Both keep the sky noise in bounds.
        assert!(m.display_noise.unwrap() <= 0.07 && e.display_noise.unwrap() <= 0.07);
    }

    #[test]
    fn comparison_sky_dominated_with_stars() {
        compare(&sky(512, 512, 0.05, 0.005, stars));
    }

    #[test]
    fn comparison_faint_nebula() {
        compare(&sky(512, 512, 0.04, 0.004, |x, y| {
            let (dx, dy) = (x as f64 - 256.0, y as f64 - 256.0);
            stars(x, y) + 0.02 * (-(dx * dx + dy * dy) / (2.0 * 80.0 * 80.0)).exp()
        }));
    }

    #[test]
    fn comparison_partly_bright_nebula() {
        compare(&sky(640, 640, 0.05, 0.005, |x, y| stars(x % 512, y % 512) + if x < 256 { 0.4 } else { 0.0 }));
    }

    #[test]
    fn comparison_high_dynamic_range_frame() {
        // 40 % of the frame is a bright nebula at 0.7: the MTF saturates it, asinh keeps it apart.
        let img = sky(640, 640, 0.02, 0.002, |x, _| if x < 256 { 0.7 } else { 0.0 });
        let a = analysis(&img);
        let (m, e) = (mtf_default(&a), estimate_default(&a));
        let u = |x: f64| (x - e.black_point) / (e.white - e.black_point);
        assert!(!m.identity && !e.identity);
        // Output gap between the nebula body and the sky-adjacent faint level.
        let (hi, lo) = (u(0.7), u(0.03));
        assert!(e.curve.apply(hi) < m.curve.apply(hi));
        assert!(e.curve.apply(hi) - e.curve.apply(u(0.5)) > m.curve.apply(hi) - m.curve.apply(u(0.5)));
        assert!(e.curve.apply(lo) > 0.0);
    }
}
