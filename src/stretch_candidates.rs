//! Deterministic generator of four AutoStretch candidates.
//!
//! The generator reads one [`Analysis`] (no pixel access) and asks the two estimators for four
//! curves, each with its own *objective*, expressed as an explicit estimator [`Policy`](
//! crate::mtf_estimator::Policy). No strength or midtone is scaled by a constant: every parameter
//! is still solved by the estimators from the image's own statistics, subject to the candidate's
//! policy. Nothing is rendered or applied, and no claim is made that one candidate looks better:
//! the report carries measurable facts (output levels, noise, contrast, distances) only.
//!
//! # Candidates and policies
//!
//! | | family | target median | black point | noise cap | other |
//! |---|---|---|---|---|---|
//! | Natural | MTF | 0.15 | none (`min(0, min)`) | 0.05 | |
//! | Balanced | MTF | 0.25 | sky, `k ~ 3.09` (bias 1e-3) | 0.07 | P99.9 must stay below `1 - 1/255` |
//! | Deep | Asinh | 0.35 | sky, `k ~ 3.09` | 0.10 | contrast floor 0.10 (`a <~ 11000`) |
//! | HDR Protected | Asinh | 0.20 | sky, `k ~ 3.09` | 0.07 | contrast floor 0.40 (`a <~ 6`) |
//!
//! * **Natural** minimises the change: no black point is subtracted, so nothing is clipped and
//!   the background keeps its natural offset; the median is lifted only to 0.15 and the sky noise
//!   may grow to 0.05 only (0.7 of the standard 0.07, i.e. quieter than the existing AutoStretch).
//!   Images whose median already reaches 0.15 are left alone.
//! * **Balanced** is the repository convention (median 0.25, noise 0.07, clip budget 0.1 %) plus one
//!   guard: if the MTF would push P99.9 to within one 8-bit code of white, the target is lowered
//!   (bisection on the policy target, 40 steps, using the estimator again) to the largest value
//!   that avoids it. The stretched sky is the brightest of the MTF pair.
//! * **Deep** targets a median of 0.35 and tolerates 0.10 display noise (43 % above standard):
//!   it buys faint-structure contrast with noise and highlight room. Asinh is linear below its
//!   knee and logarithmic above, so the lift is spent on the shadows and the cores stay apart.
//!   The contrast floor of 0.10 limits the logarithmic range to `asinh(a) <~ 10`.
//! * **HDR Protected** targets 0.20 and demands that the mean slope above the reference
//!   percentile (P99; P95 when object-dominated) stays at 0.40 of linear: `asinh(a) <~ 2.5`, `a <~ 6`.
//!   Strong stretches are therefore refused whenever bright structure exists, and where none
//!   does the target 0.20 alone applies.
//!
//! No candidate brightens an image the standard stretch would leave alone: Deep and HDR Protected
//! are identity when the stored median is at or above Balanced's target (0.25).
//!
//! # Mathematical differences
//!
//! Natural and Balanced differ in the *levels* (black point 0 versus `B - 3.09 sigma`), the
//! target and the noise cap, but share the hyperbolic MTF. Deep and HDR Protected share the
//! asinh family but differ in the objective: Deep maximises the lift allowed by a loose
//! noise cap, HDR Protected bounds the compression of the top range. At equal levels and
//! median the MTF is brighter above the median and steeper there (faint extended structure),
//! asinh is brighter below it and steeper in the bright range (see the asinh estimator tests).
//!
//! # Measuring diversity
//!
//! A candidate is the transform `T(x) = f(clamp((x - b)/(w - b), 0, 1))`. The distance of two
//! candidates is the RMS of `T_i(x) - T_j(x)` over the luminance statistics of the image itself:
//! the median and the ten reported percentiles (P0.1 ... P99.99). The points are where the pixels
//! are, so the metric weighs the differences by what the image contains; it is deterministic,
//! symmetric, 0 for equal transforms and in output units (1/255 is one 8-bit code). A candidate
//! at distance below `1/255` from an earlier one (in the order Natural, Balanced, Deep, HDR
//! Protected) is flagged `duplicate_of` that one: its output differs by less than a display code
//! on average. Identity candidates are duplicates of each other. Nothing forces four distinct
//! outputs.
//!
//! # Cost
//!
//! Four estimator calls plus at most 41 for the Balanced guard (each a few hundred curve
//! evaluations) and 66 distance evaluations of 11 points. Memory: four small structs.
#![cfg_attr(not(test), allow(dead_code))]

use crate::analyzer::Analysis;
use crate::asinh_estimator::{self, AsinhEstimate};
use crate::mtf_estimator::{self, MtfEstimate};
use crate::stretch_curves::{Asinh, Mtf, MTF_IDENTITY};

/// Number of candidates.
pub const COUNT: usize = 4;
/// Candidates closer than one 8-bit display code (RMS over the image statistics) are duplicates.
pub const DUPLICATE_BELOW: f64 = 1.0 / 255.0;
/// Bisection steps of the Balanced highlight guard.
const GUARD_ITERATIONS: usize = 40;
/// Index of P95, P99 and P99.9 in `PERCENTILES`.
const P95: usize = 6;
const P99: usize = 7;
const P999: usize = 8;

/// The four candidates, in generation order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Name {
    Natural,
    Balanced,
    Deep,
    HdrProtected,
}

impl Name {
    pub const ALL: [Name; COUNT] = [Name::Natural, Name::Balanced, Name::Deep, Name::HdrProtected];

    pub fn label(self) -> &'static str {
        match self {
            Name::Natural => "Natural",
            Name::Balanced => "Balanced",
            Name::Deep => "Deep",
            Name::HdrProtected => "HDR Protected",
        }
    }

    pub fn index(self) -> usize {
        self as usize
    }
}

/// Curve family of a candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Mtf,
    Asinh,
}

/// The curve of a candidate: one of the existing primitives.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CurveKind {
    Mtf(Mtf),
    Asinh(Asinh),
}

impl CurveKind {
    pub fn family(&self) -> Family {
        match self {
            CurveKind::Mtf(_) => Family::Mtf,
            CurveKind::Asinh(_) => Family::Asinh,
        }
    }

    /// Curve on `[0, 1]`; NaN for a non-finite input.
    pub fn apply(&self, u: f64) -> f64 {
        match self {
            CurveKind::Mtf(c) => c.apply(u),
            CurveKind::Asinh(c) => c.apply(u),
        }
    }

    /// MTF midtone or asinh strength.
    pub fn parameter(&self) -> f64 {
        match self {
            CurveKind::Mtf(c) => c.midtone(),
            CurveKind::Asinh(c) => c.strength(),
        }
    }
}

/// Why a candidate is as it is. Estimator notes are kept unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Note {
    Mtf(mtf_estimator::Note),
    Asinh(asinh_estimator::Note),
    /// The median already reaches Balanced's target: no deeper stretch is offered.
    SufficientlyBright,
    /// The Balanced target was lowered to keep P99.9 below white.
    HighlightGuard,
    /// The highlight guard left no lift: the candidate is the identity.
    HighlightGuardIdentity,
    /// The estimator returned unusable parameters; replaced by the identity.
    InvalidParameters,
}

/// The policies of the four candidates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Policies {
    pub natural: mtf_estimator::Policy,
    pub balanced: mtf_estimator::Policy,
    pub deep: asinh_estimator::Policy,
    pub hdr_protected: asinh_estimator::Policy,
}

impl Default for Policies {
    fn default() -> Self {
        Policies {
            natural: mtf_estimator::Policy { target_median: 0.15, max_display_noise: 0.05, subtract_black: false, ..mtf_estimator::Policy::default() },
            balanced: mtf_estimator::Policy::default(),
            deep: asinh_estimator::Policy { target_median: 0.35, max_display_noise: 0.10, min_contrast: 0.10, ..asinh_estimator::Policy::default() },
            hdr_protected: asinh_estimator::Policy { target_median: 0.20, min_contrast: 0.40, ..asinh_estimator::Policy::default() },
        }
    }
}

/// One candidate: the transform and everything needed to compare it.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    pub name: Name,
    pub family: Family,
    pub curve: CurveKind,
    /// Black point in image units; the curve input is `(x - black)/(white - black)`, clamped.
    pub black_point: f64,
    /// Reference white level in image units.
    pub white: f64,
    /// MTF midtone balance or asinh strength.
    pub parameter: f64,
    pub curve_identity: bool,
    /// The whole transform is the identity (curve identity, black 0, white 1).
    pub identity: bool,
    /// The median target the estimator was allowed to reach.
    pub requested_target: Option<f64>,
    pub output_median: Option<f64>,
    pub output_p95: Option<f64>,
    pub output_p99: Option<f64>,
    pub output_p999: Option<f64>,
    /// Sigma of the sky after the curve, where measurable.
    pub display_noise: Option<f64>,
    /// Mean slope of the curve over `[P99, 1]` relative to linear (1 = linear).
    pub highlight_contrast: Option<f64>,
    /// Upper bound of the share of pixels below the black point.
    pub clipped_at_most: f64,
    pub notes: Vec<Note>,
    /// The earlier candidate this one is indistinguishable from (see [`DUPLICATE_BELOW`]).
    pub duplicate_of: Option<Name>,
}

impl Candidate {
    /// The transform on image units.
    pub fn apply(&self, x: f64) -> f64 {
        self.curve.apply(((x - self.black_point) / (self.white - self.black_point)).clamp(0.0, 1.0))
    }

    fn parameters_valid(&self) -> bool {
        let p = self.parameter;
        let ok = match self.curve {
            CurveKind::Mtf(_) => p > 0.0 && p < 1.0,
            CurveKind::Asinh(_) => p >= 0.0,
        };
        ok && p.is_finite() && self.black_point.is_finite() && self.white.is_finite() && self.black_point < self.white
    }
}

/// The four candidates with their pairwise distances.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidates {
    pub items: [Candidate; COUNT],
    /// RMS output distance of every pair over the image statistics (symmetric, zero diagonal).
    pub distances: [[f64; COUNT]; COUNT],
}

impl Candidates {
    pub fn get(&self, name: Name) -> &Candidate {
        &self.items[name.index()]
    }

    /// Candidates that are not duplicates of an earlier one.
    pub fn distinct(&self) -> usize {
        self.items.iter().filter(|c| c.duplicate_of.is_none()).count()
    }

    pub fn all_identity(&self) -> bool {
        self.items.iter().all(|c| c.identity)
    }
}

/// Sample points of the comparison: the median and the reported percentiles that are finite.
fn sample_points(analysis: &Analysis) -> Vec<f64> {
    let l = &analysis.luminance;
    std::iter::once(l.median).chain(l.percentiles.iter().copied()).filter(|x| x.is_finite()).collect()
}

/// RMS output difference of two candidates over `points`.
pub fn distance(a: &Candidate, b: &Candidate, points: &[f64]) -> f64 {
    let diffs: Vec<f64> = points.iter().map(|&x| a.apply(x) - b.apply(x)).filter(|d| d.is_finite()).collect();
    if diffs.is_empty() {
        return 0.0;
    }
    (diffs.iter().map(|d| d * d).sum::<f64>() / diffs.len() as f64).sqrt()
}

/// Fills the measurements shared by both families.
fn measured(analysis: &Analysis, mut c: Candidate) -> Candidate {
    let l = &analysis.luminance;
    let at = |x: f64| Some(c.apply(x)).filter(|y| y.is_finite());
    let (median, p95, p99, p999) = (at(l.median), at(l.percentiles[P95]), at(l.percentiles[P99]), at(l.percentiles[P999]));
    c.output_median = median;
    c.output_p95 = p95;
    c.output_p99 = p99;
    c.output_p999 = p999;
    let u99 = ((l.percentiles[P99] - c.black_point) / (c.white - c.black_point)).clamp(0.0, 1.0);
    c.highlight_contrast = if u99 >= 1.0 { Some(1.0) } else { Some((1.0 - c.curve.apply(u99)) / (1.0 - u99)).filter(|v| v.is_finite()) };
    c
}

fn identity_candidate(name: Name, family: Family, notes: Vec<Note>) -> Candidate {
    let curve = match family {
        Family::Mtf => CurveKind::Mtf(Mtf::new(MTF_IDENTITY).expect("0.5 is a valid midtone balance")),
        Family::Asinh => CurveKind::Asinh(Asinh::new(0.0).expect("strength 0 is the identity")),
    };
    Candidate {
        name,
        family,
        curve,
        black_point: 0.0,
        white: 1.0,
        parameter: curve.parameter(),
        curve_identity: true,
        identity: true,
        requested_target: None,
        output_median: None,
        output_p95: None,
        output_p99: None,
        output_p999: None,
        display_noise: None,
        highlight_contrast: None,
        clipped_at_most: 0.0,
        notes,
        duplicate_of: None,
    }
}

fn from_mtf(name: Name, e: &MtfEstimate, mut notes: Vec<Note>) -> Candidate {
    notes.extend(e.notes.iter().map(|n| Note::Mtf(*n)));
    Candidate {
        name,
        family: Family::Mtf,
        curve: CurveKind::Mtf(e.curve),
        black_point: e.black_point,
        white: e.white,
        parameter: e.curve.midtone(),
        curve_identity: e.curve_identity,
        identity: e.identity,
        requested_target: e.target_median,
        output_median: None,
        output_p95: None,
        output_p99: None,
        output_p999: None,
        display_noise: e.display_noise,
        highlight_contrast: None,
        clipped_at_most: e.clipped_at_most,
        notes,
        duplicate_of: None,
    }
}

fn from_asinh(name: Name, e: &AsinhEstimate, mut notes: Vec<Note>) -> Candidate {
    notes.extend(e.notes.iter().map(|n| Note::Asinh(*n)));
    Candidate {
        name,
        family: Family::Asinh,
        curve: CurveKind::Asinh(e.curve),
        black_point: e.black_point,
        white: e.white,
        parameter: e.strength,
        curve_identity: e.curve_identity,
        identity: e.identity,
        requested_target: e.requested_target,
        output_median: None,
        output_p95: None,
        output_p99: None,
        output_p999: None,
        display_noise: e.display_noise,
        highlight_contrast: None,
        clipped_at_most: e.clipped_at_most,
        notes,
        duplicate_of: None,
    }
}

/// The Balanced estimate with its highlight guard.
fn balanced(analysis: &Analysis, policy: &mtf_estimator::Policy) -> (MtfEstimate, Vec<Note>) {
    let saturated = |e: &MtfEstimate| e.notes.contains(&mtf_estimator::Note::HighlightsSaturated);
    let first = mtf_estimator::estimate(analysis, policy);
    if first.identity || !saturated(&first) {
        return (first, Vec::new());
    }
    // A lower target never raises any output above the anchor, so "not saturated" is monotone;
    // targets at or below the stored median give the identity, which counts as not saturated.
    let (mut lo, mut hi) = (analysis.luminance.median, policy.target_median);
    for _ in 0..GUARD_ITERATIONS {
        let mid = 0.5 * (lo + hi);
        let e = mtf_estimator::estimate(analysis, &mtf_estimator::Policy { target_median: mid, ..*policy });
        if saturated(&e) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let e = mtf_estimator::estimate(analysis, &mtf_estimator::Policy { target_median: lo, ..*policy });
    let note = if e.identity { Note::HighlightGuardIdentity } else { Note::HighlightGuard };
    (e, vec![note])
}

/// Generates the four candidates with the default policies.
pub fn generate(analysis: &Analysis) -> Candidates {
    generate_with(analysis, &Policies::default())
}

/// Generates the four candidates. See the module documentation.
pub fn generate_with(analysis: &Analysis, policies: &Policies) -> Candidates {
    let natural = from_mtf(Name::Natural, &mtf_estimator::estimate(analysis, &policies.natural), Vec::new());
    let (b, b_notes) = balanced(analysis, &policies.balanced);
    let balanced = from_mtf(Name::Balanced, &b, b_notes);

    // No deeper stretch for an image the standard stretch would leave alone.
    let bright = analysis.luminance.median >= policies.balanced.target_median;
    let deep = if bright {
        identity_candidate(Name::Deep, Family::Asinh, vec![Note::SufficientlyBright])
    } else {
        from_asinh(Name::Deep, &asinh_estimator::estimate(analysis, &policies.deep), Vec::new())
    };
    let hdr = if bright {
        identity_candidate(Name::HdrProtected, Family::Asinh, vec![Note::SufficientlyBright])
    } else {
        from_asinh(Name::HdrProtected, &asinh_estimator::estimate(analysis, &policies.hdr_protected), Vec::new())
    };

    let mut items = [natural, balanced, deep, hdr].map(|c| {
        if c.parameters_valid() {
            c
        } else {
            let mut notes = c.notes.clone();
            notes.push(Note::InvalidParameters);
            identity_candidate(c.name, c.family, notes)
        }
    });
    items = items.map(|c| measured(analysis, c));

    let points = sample_points(analysis);
    let mut distances = [[0.0; COUNT]; COUNT];
    for i in 0..COUNT {
        for j in i + 1..COUNT {
            let d = distance(&items[i], &items[j], &points);
            distances[i][j] = d;
            distances[j][i] = d;
        }
    }
    for i in 1..COUNT {
        items[i].duplicate_of = (0..i).find(|&j| distances[j][i] < DUPLICATE_BELOW).map(|j| Name::ALL[j]);
    }
    Candidates { items, distances }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyzer::{analyze, Options, PERCENTILES};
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

    /// A bright galaxy-like core with a compact halo, small enough to leave most of the frame as sky.
    fn galaxy(x: usize, y: usize) -> f64 {
        let (dx, dy) = (x as f64 - 256.0, y as f64 - 256.0);
        let r2 = dx * dx + dy * dy;
        0.9 * (-r2 / (2.0 * 20.0 * 20.0)).exp() + 0.05 * (-r2 / (2.0 * 45.0 * 45.0)).exp()
    }

    /// 400 stars of varied brightness at hashed positions, added to a sky.
    fn star_field() -> Img {
        let (w, h) = (512usize, 512usize);
        let mut img = sky(w, h, 0.03, 0.003, |_, _| 0.0);
        for s in 0..400usize {
            let cx = (gauss(10_000 + 3 * s).abs() * 1e4) as usize % (w - 20) + 10;
            let cy = (gauss(10_001 + 3 * s).abs() * 1e4) as usize % (h - 20) + 10;
            let amp = 0.05 + 0.9 * (gauss(10_002 + 3 * s).abs() / 3.0).min(1.0);
            for y in cy - 6..=cy + 6 {
                for x in cx - 6..=cx + 6 {
                    let (dx, dy) = (x as f64 - cx as f64, y as f64 - cy as f64);
                    let v = amp * (-(dx * dx + dy * dy) / (2.0 * 1.5 * 1.5)).exp();
                    for c in 0..3 {
                        img.px[y * w + x][c] += v as f32;
                    }
                }
            }
        }
        img
    }

    fn analysis(img: &Img) -> Analysis {
        analyze(img, &Options::default()).expect("valid image")
    }

    fn run(img: &Img) -> Candidates {
        generate(&analysis(img))
    }

    fn close(a: f64, b: f64, tolerance: f64) {
        assert!((a - b).abs() <= tolerance, "{a} != {b} (tolerance {tolerance})");
    }

    fn below(img: &Img, level: f64) -> f64 {
        img.px.iter().filter(|p| (p[0] as f64) < level).count() as f64 / img.px.len() as f64
    }

    /// Whatever the input, every candidate must be usable.
    fn sane(set: &Candidates) {
        for (i, c) in set.items.iter().enumerate() {
            assert_eq!(c.name, Name::ALL[i]);
            assert!(c.parameters_valid(), "{c:?}");
            assert_eq!(c.family, c.curve.family());
            assert_eq!(c.curve_identity, c.identity || c.curve_identity);
            assert_eq!(c.identity, c.curve_identity && c.black_point == 0.0 && c.white == 1.0, "{c:?}");
            for y in [c.output_median, c.output_p95, c.output_p99, c.output_p999, c.display_noise, c.highlight_contrast, c.requested_target].into_iter().flatten() {
                assert!(y.is_finite(), "{c:?}");
            }
            for y in [c.output_median, c.output_p95, c.output_p99, c.output_p999].into_iter().flatten() {
                assert!((0.0..=1.0).contains(&y), "{c:?}");
            }
            for k in 0..=50 {
                let y = c.apply(c.black_point + (c.white - c.black_point) * (k as f64 / 50.0));
                assert!((0.0..=1.0).contains(&y), "{c:?}");
            }
            // Output percentiles never fall: the transform is monotone.
            let o = [c.output_median, c.output_p95, c.output_p99, c.output_p999];
            // (Disordered measurements only ever produce identities, whose outputs follow the input.)
            if !c.identity && o.iter().all(Option::is_some) {
                assert!(o[1].unwrap() <= o[2].unwrap() + 1e-12 && o[2].unwrap() <= o[3].unwrap() + 1e-12, "{c:?}");
            }
            assert!(c.clipped_at_most <= 0.001 + 1e-12);
            // The first candidate of an identical pair is the reference; only later ones are flagged.
            if let Some(j) = c.duplicate_of {
                assert!(j.index() < i && set.distances[j.index()][i] < DUPLICATE_BELOW);
            }
        }
        for i in 0..COUNT {
            assert_eq!(set.distances[i][i], 0.0);
            for j in 0..COUNT {
                assert_eq!(set.distances[i][j], set.distances[j][i]);
                assert!(set.distances[i][j].is_finite() && set.distances[i][j] >= 0.0);
            }
        }
        assert!(set.distinct() >= 1 && set.distinct() <= COUNT);
    }

    /// No candidate clips more than the 0.1 % budget of the image.
    fn no_unsafe_clipping(img: &Img, set: &Candidates) {
        for c in &set.items {
            assert!(below(img, c.black_point) <= 0.0015, "{}: {}", c.name.label(), below(img, c.black_point));
        }
    }

    fn has(c: &Candidate, n: Note) -> bool {
        c.notes.contains(&n)
    }

    #[test]
    fn percentile_indices_match_the_analyzer() {
        assert_eq!((PERCENTILES[P95], PERCENTILES[P99], PERCENTILES[P999]), (95.0, 99.0, 99.9));
    }

    #[test]
    fn policies_are_valid_and_documented_values() {
        let p = Policies::default();
        assert!(p.natural.is_valid() && p.balanced.is_valid() && p.deep.is_valid() && p.hdr_protected.is_valid());
        assert_eq!((p.natural.target_median, p.balanced.target_median, p.deep.target_median, p.hdr_protected.target_median), (0.15, 0.25, 0.35, 0.20));
        assert!(!p.natural.subtract_black && p.balanced.subtract_black && p.deep.clip_bias == p.balanced.clip_bias);
        assert_eq!(Name::HdrProtected.label(), "HDR Protected");
    }

    #[test]
    fn sky_dominated_image_gives_four_different_candidates() {
        let img = sky(512, 512, 0.05, 0.005, stars);
        let s = run(&img);
        sane(&s);
        no_unsafe_clipping(&img, &s);
        let [n, b, d, h] = &s.items;
        assert_eq!((n.family, b.family, d.family, h.family), (Family::Mtf, Family::Mtf, Family::Asinh, Family::Asinh));
        assert!(s.items.iter().all(|c| !c.identity && c.duplicate_of.is_none()), "{s:?}");
        assert_eq!(s.distinct(), 4);
        // Natural subtracts nothing; the others take the black point from the sky.
        assert_eq!((n.black_point, n.clipped_at_most), (0.0, 0.0));
        assert!(b.black_point > 0.0 && b.black_point == d.black_point && d.black_point == h.black_point);
        // The objectives are met in order: the targets are the output medians when no limit binds.
        close(n.output_median.unwrap(), 0.15, 1e-6);
        close(b.output_median.unwrap(), 0.25, 1e-6);
        close(d.output_median.unwrap(), 0.35, 1e-6);
        close(h.output_median.unwrap(), 0.20, 1e-6);
        // Quieter than the standard for Natural, within the cap for the rest.
        assert!(n.display_noise.unwrap() <= 0.05 && b.display_noise.unwrap() <= 0.07);
        assert!(d.display_noise.unwrap() <= 0.10 && h.display_noise.unwrap() <= 0.07);
        // Every pair is separated by more than a display code.
        for i in 0..COUNT {
            for j in i + 1..COUNT {
                assert!(s.distances[i][j] > DUPLICATE_BELOW, "{i} {j}: {}", s.distances[i][j]);
            }
        }
    }

    #[test]
    fn estimator_diagnostics_and_warnings_are_preserved() {
        let a = analysis(&sky(1280, 640, 0.1, 0.01, |x, _| if x < 1024 { 0.05 } else { 0.0 }));
        let s = generate(&a);
        let est = mtf_estimator::estimate(&a, &Policies::default().balanced);
        let b = s.get(Name::Balanced);
        for n in &est.notes {
            assert!(has(b, Note::Mtf(*n)), "{n:?}");
        }
        assert_eq!((b.black_point, b.white, b.parameter), (est.black_point, est.white, est.curve.midtone()));
        let d_est = asinh_estimator::estimate(&a, &Policies::default().deep);
        let d = s.get(Name::Deep);
        for n in &d_est.notes {
            assert!(has(d, Note::Asinh(*n)), "{n:?}");
        }
        assert_eq!((d.parameter, d.display_noise), (d_est.strength, d_est.display_noise));
    }

    #[test]
    fn faint_nebula_candidates_are_ordered_by_depth() {
        let img = sky(512, 512, 0.04, 0.004, |x, y| {
            let (dx, dy) = (x as f64 - 256.0, y as f64 - 256.0);
            stars(x, y) + 0.02 * (-(dx * dx + dy * dy) / (2.0 * 80.0 * 80.0)).exp()
        });
        let s = run(&img);
        sane(&s);
        no_unsafe_clipping(&img, &s);
        let m: Vec<f64> = s.items.iter().map(|c| c.output_median.unwrap()).collect();
        assert!(m[0] < m[2] && m[0] < m[1] && m[1] < m[2], "{m:?}");
        assert!(s.distinct() >= 3);
    }

    #[test]
    fn bright_nebula_still_offers_candidates() {
        let img = sky(640, 640, 0.05, 0.005, |x, y| stars(x % 512, y % 512) + if x < 256 { 0.4 } else { 0.0 });
        let s = run(&img);
        sane(&s);
        no_unsafe_clipping(&img, &s);
        assert!(s.distinct() >= 3, "{s:?}");
    }

    #[test]
    fn galaxy_core_is_protected_by_the_hdr_candidate() {
        let img = sky(512, 512, 0.02, 0.002, galaxy);
        let a = analysis(&img);
        let s = generate(&a);
        sane(&s);
        no_unsafe_clipping(&img, &s);
        let (d, h) = (s.get(Name::Deep), s.get(Name::HdrProtected));
        assert!(!d.identity && !h.identity, "{s:?}");
        // The HDR candidate keeps more contrast above P99 and uses the weaker curve.
        assert!(h.highlight_contrast.unwrap() > d.highlight_contrast.unwrap(), "{} {}", h.highlight_contrast.unwrap(), d.highlight_contrast.unwrap());
        assert!(h.highlight_contrast.unwrap() >= 0.4 - 1e-9 || has(h, Note::Asinh(asinh_estimator::Note::ContrastLimited)));
        assert!(h.parameter < d.parameter);
        // The brightest percentiles stay apart: P99 and P99.9 do not both end at white.
        assert!(h.output_p99.unwrap() < 0.999, "{h:?}");
        assert!(s.distinct() >= 3);
    }

    #[test]
    fn star_rich_field_is_handled() {
        let img = star_field();
        let s = run(&img);
        sane(&s);
        no_unsafe_clipping(&img, &s);
        assert!(s.distinct() >= 3, "{s:?}");
        assert!(!s.get(Name::Balanced).identity);
    }

    #[test]
    fn eighty_percent_coverage_keeps_the_candidates_safe() {
        let img = sky(1280, 640, 0.1, 0.01, |x, _| if x < 1024 { 0.05 } else { 0.0 });
        let s = run(&img);
        sane(&s);
        no_unsafe_clipping(&img, &s);
        assert!(s.get(Name::Balanced).notes.contains(&Note::Mtf(mtf_estimator::Note::ObjectDominated)));
        assert!(s.get(Name::Deep).notes.contains(&Note::Asinh(asinh_estimator::Note::ReferenceP95)));
    }

    #[test]
    fn ninety_percent_coverage_never_subtracts_blindly() {
        let img = sky(1280, 640, 0.1, 0.01, |x, _| if x < 1152 { 0.05 } else { 0.0 });
        let s = run(&img);
        sane(&s);
        no_unsafe_clipping(&img, &s);
        for c in &s.items {
            if !c.identity && c.notes.contains(&Note::Mtf(mtf_estimator::Note::SkyUnreliable)) || c.notes.contains(&Note::Asinh(asinh_estimator::Note::Levels(mtf_estimator::Note::SkyUnreliable))) {
                assert_eq!(c.black_point, 0.0, "{c:?}");
            }
        }
    }

    #[test]
    fn unreliable_sky_makes_the_black_points_coincide() {
        let img = sky(128, 128, 0.05, 0.005, |x, y| {
            let (dx, dy) = (x as f64 - 64.0, y as f64 - 64.0);
            0.5 * (-(dx * dx + dy * dy) / (2.0 * 2.0 * 2.0)).exp()
        });
        let s = run(&img);
        sane(&s);
        for c in &s.items {
            assert_eq!(c.black_point, 0.0, "{c:?}");
            assert!(c.display_noise.is_none());
        }
        // Natural has no sky anyway; with the gentle fall-back target the stretches stay mild.
        let b = s.get(Name::Balanced);
        assert!(b.requested_target.unwrap() < 0.25);
    }

    #[test]
    fn unreliable_noise_is_not_used() {
        let img = adu(512, 512, 2000.0, 0.5);
        let s = run(&img);
        sane(&s);
        for c in &s.items {
            assert_eq!(c.black_point, 0.0, "{c:?}");
            assert!(c.display_noise.is_none());
        }
    }

    #[test]
    fn high_background_and_bright_images_are_identity_everywhere() {
        for level in [0.4, 0.7] {
            let s = run(&sky(512, 512, level, 0.01, stars));
            sane(&s);
            assert!(s.all_identity(), "{level}");
            assert_eq!(s.distinct(), 1);
            assert!(s.items[1..].iter().all(|c| c.duplicate_of == Some(Name::Natural)));
        }
    }

    #[test]
    fn deep_candidates_never_brighten_an_image_the_standard_stretch_leaves_alone() {
        // Median about 0.3: Balanced and Natural decline; Deep and HDR must not brighten it either.
        let s = run(&sky(512, 512, 0.3, 0.01, stars));
        sane(&s);
        assert!(s.all_identity());
        for n in [Name::Deep, Name::HdrProtected] {
            assert!(has(s.get(n), Note::SufficientlyBright), "{n:?}");
        }
    }

    #[test]
    fn candidates_merge_when_the_data_cannot_support_four() {
        // Median about 0.2: Natural (0.15) and HDR (0.20) have nothing to lift, Balanced and Deep do.
        let img = sky(512, 512, 0.2, 0.005, stars);
        let s = run(&img);
        sane(&s);
        no_unsafe_clipping(&img, &s);
        let (n, b, d, h) = (s.get(Name::Natural), s.get(Name::Balanced), s.get(Name::Deep), s.get(Name::HdrProtected));
        assert!(n.identity, "{n:?}");
        assert!(!b.identity && !d.identity, "{s:?}");
        assert!(h.identity && h.duplicate_of == Some(Name::Natural), "{h:?}");
        assert_eq!(s.distinct(), 3);
        assert_eq!(s.distances[0][3], 0.0);
    }

    #[test]
    fn low_signal_and_constant_images_are_identity() {
        let s = run(&sky(512, 512, 0.05, 0.005, |_, _| 0.0));
        sane(&s);
        assert!(s.all_identity() && s.distinct() == 1);
        for v in [0.01, 0.5, 1.0] {
            let s = run(&grey(256, 256, |_, _| v));
            sane(&s);
            assert!(s.all_identity(), "{v}");
        }
    }

    #[test]
    fn data_above_one_raises_the_white_of_every_candidate() {
        let img = sky(512, 512, 0.05, 0.005, |x, y| {
            let blob = if (10..18).contains(&x) && (10..18).contains(&y) { 3.0 } else { 0.0 };
            let hot = if (x, y) == (400, 400) { 2.0 } else { 0.0 };
            stars(x, y) + blob + hot
        });
        let a = analysis(&img);
        let s = generate(&a);
        sane(&s);
        for c in &s.items {
            if !c.identity {
                close(c.white, a.luminance.percentiles[9], 1e-12);
                assert!(c.white > 1.0);
            }
        }
        assert!(s.distinct() >= 3);
    }

    #[test]
    fn negative_data_keeps_safe_black_points() {
        let img = sky(512, 512, 0.0, 0.005, stars);
        let s = run(&img);
        sane(&s);
        no_unsafe_clipping(&img, &s);
        let n = s.get(Name::Natural);
        close(n.black_point, analysis(&img).luminance.min as f64, 0.0);
    }

    #[test]
    fn highlight_guard_lowers_the_balanced_target() {
        // Faint sky with a very bright, extended structure: the standard MTF would saturate P99.9.
        let img = sky(512, 512, 0.01, 0.001, |x, y| {
            let (dx, dy) = (x as f64 - 256.0, y as f64 - 256.0);
            if dx * dx + dy * dy < 30.0 * 30.0 { 0.12 } else { 0.0 }
        });
        let a = analysis(&img);
        let plain = mtf_estimator::estimate(&a, &Policies::default().balanced);
        let s = generate(&a);
        sane(&s);
        let b = s.get(Name::Balanced);
        if plain.notes.contains(&mtf_estimator::Note::HighlightsSaturated) {
            assert!(has(b, Note::HighlightGuard) || has(b, Note::HighlightGuardIdentity), "{b:?}");
            assert!(b.output_p999.unwrap() < 1.0 - 1.0 / 255.0 + 1e-9, "{b:?}");
            if !b.identity {
                assert!(b.requested_target.unwrap() < plain.target_median.unwrap());
            }
        } else {
            assert!(!has(b, Note::HighlightGuard));
            assert_eq!(b.parameter, plain.curve.midtone());
        }
    }

    #[test]
    fn unreliable_sky_in_an_object_dominated_frame_merges_deep_and_hdr() {
        // A halo wide enough that no sky is left: both asinh candidates fall back to the same
        // gentle ceiling and the contrast floors do not bind, so they are the same transform.
        let img = sky(512, 512, 0.02, 0.002, |x, y| {
            let (dx, dy) = (x as f64 - 256.0, y as f64 - 256.0);
            let r2 = dx * dx + dy * dy;
            0.9 * (-r2 / (2.0 * 20.0 * 20.0)).exp() + 0.05 * (-r2 / (2.0 * 90.0 * 90.0)).exp()
        });
        let s = run(&img);
        sane(&s);
        no_unsafe_clipping(&img, &s);
        let (d, h) = (s.get(Name::Deep), s.get(Name::HdrProtected));
        assert!(s.items.iter().all(|c| c.black_point == 0.0), "{s:?}");
        assert!(!d.identity && h.duplicate_of == Some(Name::Deep), "{s:?}");
        assert_eq!(s.distances[2][3], 0.0);
        assert!(s.distinct() <= 3);
    }

    #[test]
    fn distance_metric_properties() {
        let a = analysis(&sky(512, 512, 0.05, 0.005, stars));
        let s = generate(&a);
        let pts = sample_points(&a);
        assert_eq!(pts.len(), 11);
        for c in &s.items {
            assert_eq!(distance(c, c, &pts), 0.0);
        }
        // Triangle inequality of an RMS norm.
        for i in 0..COUNT {
            for j in 0..COUNT {
                for k in 0..COUNT {
                    assert!(s.distances[i][k] <= s.distances[i][j] + s.distances[j][k] + 1e-12);
                }
            }
        }
        // No samples: nothing to tell apart.
        assert_eq!(distance(&s.items[0], &s.items[2], &[]), 0.0);
        // A candidate and a copy with a visibly different black point are not duplicates.
        let mut shifted = s.items[1].clone();
        shifted.black_point -= 0.02;
        assert!(distance(&s.items[1], &shifted, &pts) > DUPLICATE_BELOW);
    }

    #[test]
    fn generation_is_deterministic() {
        let a = analysis(&sky(512, 512, 0.05, 0.005, stars));
        let (x, y) = (generate(&a), generate(&a));
        assert_eq!(x, y);
        for (p, q) in x.items.iter().zip(&y.items) {
            assert_eq!(p.parameter.to_bits(), q.parameter.to_bits());
            assert_eq!(p.black_point.to_bits(), q.black_point.to_bits());
        }
        assert_eq!(x, generate(&analysis(&sky(512, 512, 0.05, 0.005, stars))));
        let mut flipped = a.clone();
        flipped.mono = !a.mono;
        assert_eq!(x, generate(&flipped));
    }

    #[test]
    fn invalid_measurements_give_identity_candidates() {
        let base = analysis(&sky(512, 512, 0.05, 0.005, stars));
        for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut a = base.clone();
            a.luminance.median = v;
            let s = generate(&a);
            sane(&s);
            assert!(s.all_identity());
            let mut a = base.clone();
            a.luminance.percentiles[9] = v;
            let s = generate(&a);
            sane(&s);
            assert!(s.all_identity());
        }
        let mut a = base.clone();
        a.background = None;
        let s = generate(&a);
        sane(&s);
        assert!(s.items.iter().all(|c| c.black_point == 0.0));
    }

    #[test]
    fn sweep_of_synthetic_analyses_never_gives_invalid_parameters() {
        let base = analysis(&sky(512, 512, 0.05, 0.005, stars));
        let medians: [f64; 9] = [-0.5, 0.0, 1e-9, 0.001, 0.05, 0.2, 0.2499, 0.3, 4.0];
        let tops: [f64; 6] = [0.0, 0.01, 0.5, 1.0, 100.0, 1e30];
        let sigmas: [f64; 5] = [0.0, 1e-9, 1e-3, 0.05, 1.0];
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
                    let set = generate(&a);
                    sane(&set);
                    assert_eq!(set, generate(&a));
                }
            }
        }
    }
}
