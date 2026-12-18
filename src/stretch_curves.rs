//! Scalar stretch curves for the HDR AutoStretch engine: the midtones transfer function (MTF)
//! and a normalized asinh. Pure `f64` maths, no images, no GUI.
//!
//! Both curves map [0, 1] onto [0, 1], fix the endpoints and increase strictly. A black point,
//! input scaling and colour handling are not part of a curve.
//!
//! Behaviour outside the happy path:
//! * Invalid parameters are rejected by the constructors with `Err`; nothing is silently clamped.
//! * A non-finite input (NaN, +-inf) gives NaN from `apply` and `Err` from `try_apply`.
//! * A finite input outside [0, 1] is clamped, as `processing::Stretch::apply` does today.
//!   Passing values above 1.0 through is a later, separate decision.
#![cfg_attr(not(test), allow(dead_code))]

/// MTF parameter of the identity curve.
pub const MTF_IDENTITY: f64 = 0.5;
/// Where AutoStretch sends the normalized background level.
pub const MTF_TARGET_MEDIAN: f64 = 0.25;
/// Largest accepted asinh strength; keeps `a * x` and `asinh(a)` far from overflow.
pub const ASINH_MAX_STRENGTH: f64 = 1e12;
/// Below this strength asinh is evaluated by its series, since `asinh(a x) / asinh(a)` loses all digits.
const ASINH_SERIES_BELOW: f64 = 1e-6;

fn unit_input(x: f64) -> Option<f64> {
    x.is_finite().then(|| x.clamp(0.0, 1.0))
}

/// Midtones transfer function `f(x; m) = (m - 1) x / ((2m - 1) x - m)`, 0 < m < 1.
///
/// m = 0.5 is the identity, smaller m brightens the shadows, larger m darkens them.
/// It is evaluated as `(1 - m) x / (m (1 - x) + (1 - m) x)`, the same function with only
/// positive terms: no cancellation near x = 1 or m = 1, and the result stays in [0, 1].
/// Both `m` and `1 - m` are kept, each accurate on its own, because the inverse swaps them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mtf {
    m: f64,
    complement: f64,
}

impl Mtf {
    pub fn new(m: f64) -> Result<Self, String> {
        if !(m.is_finite() && m > 0.0 && m < 1.0) {
            return Err(format!("MTF midtone must be finite and in (0, 1), got {m}"));
        }
        Ok(Self { m, complement: 1.0 - m })
    }

    /// The curve that sends `q` to `target`, i.e. `f(q; m) = target`:
    /// `m = q (1 - t) / (t (1 - q) + q (1 - t))`. For `t = 0.25` this is `3q / (2q + 1)`.
    /// Both `q` and `target` must lie strictly inside (0, 1).
    pub fn solve(q: f64, target: f64) -> Result<Self, String> {
        if !(q.is_finite() && q > 0.0 && q < 1.0) {
            return Err(format!("MTF sample must be finite and in (0, 1), got {q}"));
        }
        if !(target.is_finite() && target > 0.0 && target < 1.0) {
            return Err(format!("MTF target must be finite and in (0, 1), got {target}"));
        }
        let d = target * (1.0 - q) + q * (1.0 - target);
        let (m, complement) = (q * (1.0 - target) / d, target * (1.0 - q) / d);
        if !(m > 0.0 && complement > 0.0) {
            return Err(format!("MTF for sample {q} and target {target} is not representable"));
        }
        Ok(Self { m, complement })
    }

    /// [`Mtf::solve`] with the AutoStretch target of 0.25.
    pub fn for_median(q: f64) -> Result<Self, String> {
        Self::solve(q, MTF_TARGET_MEDIAN)
    }

    pub fn midtone(&self) -> f64 {
        self.m
    }

    /// NaN for a non-finite input; see the module notes.
    pub fn apply(&self, x: f64) -> f64 {
        match unit_input(x) {
            Some(x) if self.m == MTF_IDENTITY => x.max(0.0),
            Some(x) => eval(x, self.m, self.complement),
            None => f64::NAN,
        }
    }

    pub fn try_apply(&self, x: f64) -> Result<f64, String> {
        if x.is_finite() { Ok(self.apply(x)) } else { Err(format!("non-finite input {x}")) }
    }

    /// `f(y; 1 - m)`, the exact inverse of `apply` for inputs that were not clamped.
    pub fn invert(&self, y: f64) -> f64 {
        match unit_input(y) {
            Some(y) if self.m == MTF_IDENTITY => y.max(0.0),
            Some(y) => eval(y, self.complement, self.m),
            None => f64::NAN,
        }
    }
}

/// `b x / (a (1 - x) + b x)` for `x` in [0, 1], `a`, `b` > 0.
fn eval(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let num = b * x;
    (num / (a * (1.0 - x) + num)).clamp(0.0, 1.0)
}

/// Normalized asinh `f(x; a) = asinh(a x) / asinh(a)`, 0 <= a <= [`ASINH_MAX_STRENGTH`].
///
/// a = 0 is the identity and larger a lifts the shadows harder. For very small a the series
/// `x (1 + a^2 (1 - x^2) / 6)` is used instead, and the two paths agree to well below 1e-12.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Asinh {
    a: f64,
    norm: f64,
}

impl Asinh {
    pub fn new(a: f64) -> Result<Self, String> {
        if !(a.is_finite() && (0.0..=ASINH_MAX_STRENGTH).contains(&a)) {
            return Err(format!("asinh strength must be finite and in [0, {ASINH_MAX_STRENGTH:e}], got {a}"));
        }
        Ok(Self { a, norm: a.asinh() })
    }

    pub fn strength(&self) -> f64 {
        self.a
    }

    /// NaN for a non-finite input; see the module notes.
    pub fn apply(&self, x: f64) -> f64 {
        let Some(x) = unit_input(x) else { return f64::NAN };
        if x <= 0.0 {
            return 0.0;
        }
        if x >= 1.0 || self.a == 0.0 {
            return x;
        }
        let y = if self.a < ASINH_SERIES_BELOW { x * (1.0 + self.a * self.a * (1.0 - x * x) / 6.0) } else { (self.a * x).asinh() / self.norm };
        y.clamp(0.0, 1.0)
    }

    pub fn try_apply(&self, x: f64) -> Result<f64, String> {
        if x.is_finite() { Ok(self.apply(x)) } else { Err(format!("non-finite input {x}")) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const N: usize = 10_000;

    fn grid() -> impl Iterator<Item = f64> {
        (0..=N).map(|i| i as f64 / N as f64)
    }

    /// The formula exactly as the report and `processing::mtf` write it.
    fn mtf_literal(x: f64, m: f64) -> f64 {
        (m - 1.0) * x / ((2.0 * m - 1.0) * x - m)
    }

    const MIDTONES: [f64; 9] = [1e-9, 1e-3, 0.01, 0.1, 0.25, 0.5, 0.75, 0.99, 1.0 - 1e-9];
    const STRENGTHS: [f64; 12] = [0.0, 5e-324, 1e-300, 1e-9, 1e-6, 1e-3, 0.5, 1.0, 10.0, 1e3, 1e6, ASINH_MAX_STRENGTH];

    #[test]
    fn mtf_identity_at_half() {
        let id = Mtf::new(MTF_IDENTITY).unwrap();
        for x in grid() {
            assert_eq!(id.apply(x), x);
            assert_eq!(id.invert(x), x);
        }
        // The general formula also reduces to the identity.
        for x in grid() {
            assert!((mtf_literal(x, 0.5) - x).abs() < 1e-15);
        }
    }

    #[test]
    fn mtf_endpoints_are_exact() {
        for m in MIDTONES {
            let f = Mtf::new(m).unwrap();
            assert_eq!(f.apply(0.0), 0.0, "m = {m}");
            assert_eq!(f.apply(1.0), 1.0, "m = {m}");
            assert_eq!(f.invert(0.0), 0.0, "m = {m}");
            assert_eq!(f.invert(1.0), 1.0, "m = {m}");
        }
    }

    #[test]
    fn mtf_is_monotone_and_bounded() {
        for m in MIDTONES {
            let f = Mtf::new(m).unwrap();
            let mut last = f.apply(0.0);
            for x in grid().skip(1) {
                let y = f.apply(x);
                assert!((0.0..=1.0).contains(&y), "m = {m}, x = {x}, y = {y}");
                assert!(y >= last, "m = {m}, x = {x}");
                if (0.01..=0.99).contains(&m) {
                    assert!(y > last, "not strictly increasing: m = {m}, x = {x}");
                }
                last = y;
            }
        }
    }

    #[test]
    fn mtf_midtone_sets_direction() {
        let (lift, dark) = (Mtf::new(0.25).unwrap(), Mtf::new(0.75).unwrap());
        for x in grid().filter(|x| *x > 0.0 && *x < 1.0) {
            assert!(lift.apply(x) > x, "x = {x}");
            assert!(dark.apply(x) < x, "x = {x}");
        }
        // Defining property: f(m) = 0.5.
        for m in [0.1, 0.25, 0.9] {
            assert!((Mtf::new(m).unwrap().apply(m) - 0.5).abs() < 1e-15);
        }
    }

    #[test]
    fn mtf_matches_the_literal_formula() {
        for m in [0.01, 0.1, 0.25, 0.4, 0.6, 0.9, 0.99] {
            let f = Mtf::new(m).unwrap();
            for x in grid().filter(|x| *x > 0.0 && *x < 1.0) {
                let (a, b) = (f.apply(x), mtf_literal(x, m));
                assert!((a - b).abs() <= 1e-12 * b.max(1e-3), "m = {m}, x = {x}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn mtf_inverse_round_trips_away_from_the_boundaries() {
        for m in [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99] {
            let f = Mtf::new(m).unwrap();
            for x in grid().filter(|x| (0.001..=0.999).contains(x)) {
                let back = f.invert(f.apply(x));
                assert!((back - x).abs() < 1e-9, "m = {m}, x = {x}, back = {back}");
                let fwd = f.apply(f.invert(x));
                assert!((fwd - x).abs() < 1e-9, "m = {m}, y = {x}, fwd = {fwd}");
            }
        }
    }

    #[test]
    fn mtf_inverse_is_the_curve_with_one_minus_m() {
        for m in [0.1, 0.3, 0.8] {
            let (f, g) = (Mtf::new(m).unwrap(), Mtf::new(1.0 - m).unwrap());
            for x in grid() {
                assert!((f.invert(x) - g.apply(x)).abs() < 1e-12, "m = {m}, x = {x}");
            }
        }
    }

    #[test]
    fn mtf_solves_for_the_target_median() {
        let qs = [1e-5, 1e-3, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999999];
        for q in qs {
            let f = Mtf::for_median(q).unwrap();
            let closed_form = 3.0 * q / (2.0 * q + 1.0);
            assert!((f.midtone() - closed_form).abs() <= 1e-14 * closed_form, "q = {q}");
            assert!((f.apply(q) - MTF_TARGET_MEDIAN).abs() < 1e-12, "q = {q}: {}", f.apply(q));
            // The literal formula agrees, as in `Curve::auto` where the result is mtf(q, 0.25).
            assert!((mtf_literal(q, closed_form) - 0.25).abs() < 1e-9, "q = {q}");
            assert!((mtf_literal(q, 0.25) - closed_form).abs() < 1e-12, "q = {q}");
        }
        for q in grid().filter(|q| *q > 0.0 && *q < 1.0).step_by(37) {
            assert!((Mtf::for_median(q).unwrap().apply(q) - 0.25).abs() < 1e-12, "q = {q}");
        }
    }

    #[test]
    fn mtf_solves_for_other_targets() {
        for target in [0.1, 0.25, 0.5, 0.9] {
            for q in [0.001, 0.05, 0.3, 0.8] {
                let f = Mtf::solve(q, target).unwrap();
                assert!((f.apply(q) - target).abs() < 1e-12, "q = {q}, t = {target}");
            }
        }
        // q = target = 0.5 is the identity.
        assert_eq!(Mtf::solve(0.5, 0.5).unwrap().midtone(), 0.5);
    }

    #[test]
    fn the_superseded_report_formula_is_not_a_valid_parameter() {
        // m = (q - 1) / (2q + 1) is negative for 0 < q < 1.
        for q in [0.01, 0.2, 0.9] {
            assert!(Mtf::new((q - 1.0) / (2.0 * q + 1.0)).is_err());
        }
    }

    #[test]
    fn mtf_rejects_invalid_parameters() {
        for m in [0.0, 1.0, -0.1, 1.1, -0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(Mtf::new(m).is_err(), "m = {m}");
        }
        for q in [0.0, 1.0, -0.5, 1.5, f64::NAN, f64::INFINITY] {
            assert!(Mtf::for_median(q).is_err(), "q = {q}");
        }
        for t in [0.0, 1.0, -0.5, 1.5, f64::NAN, f64::INFINITY] {
            assert!(Mtf::solve(0.3, t).is_err(), "t = {t}");
        }
        assert!(Mtf::new(f64::MIN_POSITIVE).is_ok());
        assert!(Mtf::new(5e-324).is_ok());
    }

    #[test]
    fn mtf_non_finite_input() {
        let f = Mtf::new(0.2).unwrap();
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(f.apply(x).is_nan());
            assert!(f.invert(x).is_nan());
            assert!(f.try_apply(x).is_err());
        }
        assert!(Mtf::new(0.5).unwrap().apply(f64::NAN).is_nan());
        assert_eq!(f.try_apply(0.5).unwrap(), f.apply(0.5));
    }

    #[test]
    fn mtf_clamps_finite_out_of_range_input() {
        for m in [0.2, 0.5, 0.8] {
            let f = Mtf::new(m).unwrap();
            for x in [-1.0, -0.0, -1e-300, f64::MIN] {
                assert_eq!(f.apply(x), 0.0);
            }
            for x in [1.0 + f64::EPSILON, 2.0, 1e300, f64::MAX] {
                assert_eq!(f.apply(x), 1.0);
            }
        }
    }

    #[test]
    fn mtf_survives_extreme_inputs() {
        for m in [5e-324, 1e-300, 1.0 - 1e-16, 1.0 - f64::EPSILON / 2.0] {
            let f = Mtf::new(m).unwrap();
            for x in [5e-324, 1e-300, 1e-100, 0.5, 1.0 - 1e-16, 1.0 - f64::EPSILON / 2.0] {
                let y = f.apply(x);
                assert!(y.is_finite() && (0.0..=1.0).contains(&y), "m = {m}, x = {x}, y = {y}");
            }
        }
    }

    #[test]
    fn asinh_identity_at_zero_strength() {
        let id = Asinh::new(0.0).unwrap();
        for x in grid() {
            assert_eq!(id.apply(x), x);
        }
    }

    #[test]
    fn asinh_endpoints_are_exact() {
        for a in STRENGTHS {
            let f = Asinh::new(a).unwrap();
            assert_eq!(f.apply(0.0), 0.0, "a = {a}");
            assert_eq!(f.apply(1.0), 1.0, "a = {a}");
        }
    }

    #[test]
    fn asinh_is_monotone_bounded_and_finite() {
        for a in STRENGTHS {
            let f = Asinh::new(a).unwrap();
            let mut last = 0.0;
            for x in grid().skip(1) {
                let y = f.apply(x);
                assert!(y.is_finite() && (0.0..=1.0).contains(&y), "a = {a}, x = {x}, y = {y}");
                assert!(y >= last, "a = {a}, x = {x}");
                if (1e-3..=1e3).contains(&a) {
                    assert!(y > last, "not strictly increasing: a = {a}, x = {x}");
                }
                last = y;
            }
        }
    }

    #[test]
    fn asinh_lifts_and_grows_with_strength() {
        let (weak, strong) = (Asinh::new(1.0).unwrap(), Asinh::new(100.0).unwrap());
        for x in grid().filter(|x| *x > 0.0 && *x < 1.0).step_by(7) {
            assert!(weak.apply(x) > x, "x = {x}");
            assert!(strong.apply(x) > weak.apply(x), "x = {x}");
        }
    }

    #[test]
    fn asinh_matches_the_literal_formula() {
        for a in [1e-3, 0.1, 1.0, 10.0, 1e3, 1e6] {
            let f = Asinh::new(a).unwrap();
            for x in grid().filter(|x| *x > 0.0 && *x < 1.0) {
                let literal = (a * x).asinh() / a.asinh();
                assert!((f.apply(x) - literal).abs() <= 1e-12 * literal, "a = {a}, x = {x}");
            }
        }
    }

    #[test]
    fn asinh_small_strength_is_continuous_across_the_series_switch() {
        let below = Asinh::new(ASINH_SERIES_BELOW * (1.0 - 1e-9)).unwrap();
        let above = Asinh::new(ASINH_SERIES_BELOW).unwrap();
        for x in grid() {
            assert!((below.apply(x) - above.apply(x)).abs() < 1e-12, "x = {x}");
        }
        // The series agrees with the closed form just above its range of use.
        let a = ASINH_SERIES_BELOW;
        for x in [0.001, 0.1, 0.5, 0.9] {
            let series = x * (1.0 + a * a * (1.0 - x * x) / 6.0);
            assert!((series - (a * x).asinh() / a.asinh()).abs() < 1e-12, "x = {x}");
        }
    }

    #[test]
    fn asinh_tiny_and_huge_strengths_are_stable() {
        for a in [5e-324, f64::MIN_POSITIVE, 1e-300, 1e-12] {
            let f = Asinh::new(a).unwrap();
            for x in grid() {
                assert!((f.apply(x) - x).abs() < 1e-12, "a = {a}, x = {x}");
            }
        }
        let f = Asinh::new(ASINH_MAX_STRENGTH).unwrap();
        assert!(f.apply(1e-9) > 0.0);
        assert!(f.apply(0.5) > 0.9 && f.apply(0.5) < 1.0);
        assert_eq!(f.apply(1e-300), f.apply(1e-300));
    }

    #[test]
    fn asinh_rejects_invalid_parameters() {
        let bad = [-1.0, -f64::MIN_POSITIVE, -0.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, ASINH_MAX_STRENGTH * 2.0, f64::MAX];
        for a in bad {
            assert!(Asinh::new(a).is_err(), "a = {a}");
        }
        assert!(Asinh::new(0.0).is_ok());
        assert!(Asinh::new(ASINH_MAX_STRENGTH).is_ok());
        assert_eq!(Asinh::new(2.5).unwrap().strength(), 2.5);
    }

    #[test]
    fn asinh_non_finite_input() {
        for a in [0.0, 1e-9, 5.0] {
            let f = Asinh::new(a).unwrap();
            for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                assert!(f.apply(x).is_nan(), "a = {a}, x = {x}");
                assert!(f.try_apply(x).is_err());
            }
            assert_eq!(f.try_apply(0.5).unwrap(), f.apply(0.5));
            assert_eq!(f.apply(-3.0), 0.0);
            assert_eq!(f.apply(3.0), 1.0);
            assert_eq!(f.apply(-0.0), 0.0);
        }
    }

    #[test]
    fn evaluation_is_deterministic() {
        let (m1, m2) = (Mtf::for_median(0.07).unwrap(), Mtf::for_median(0.07).unwrap());
        let (a1, a2) = (Asinh::new(12.5).unwrap(), Asinh::new(12.5).unwrap());
        assert_eq!(m1, m2);
        assert_eq!(a1, a2);
        for x in grid() {
            for _ in 0..3 {
                assert_eq!(m1.apply(x).to_bits(), m2.apply(x).to_bits());
                assert_eq!(m1.invert(x).to_bits(), m2.invert(x).to_bits());
                assert_eq!(a1.apply(x).to_bits(), a2.apply(x).to_bits());
            }
        }
    }
}
