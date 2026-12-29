//! Geometry (crop, rotate), stretch/correction pipeline and the GraXpert bridge.
use crate::{progress, i18n::tr, io, local, local_contrast, mask::{View, CURVES, LEVELS, LOCAL_CONTRAST, MIXER, SLOTS}, processing::{Img, Stretch}};
use rayon::prelude::*;
use std::{f32::consts::{FRAC_PI_2, PI, TAU}, path::Path, process::Command, sync::OnceLock};

pub const MAX_POINTS: usize = 16;
/// Last index of the tone lookup tables.
const LUT: usize = 65535;

/// Value of table `t` at input `x`. Entries are spaced by the square root of the input and
/// interpolated: a strong stretch of linear data is very steep near black and would band.
fn lookup(t: &[f32], x: f32) -> f32 {
    let at = x.clamp(0.0, 1.0).sqrt() * LUT as f32;
    let i = (at as usize).min(LUT - 1);
    t[i] + (t[i + 1] - t[i]) * (at - i as f32)
}

fn table(f: impl Fn(f32) -> f32) -> Vec<f32> {
    (0..=LUT).map(|i| f((i as f32 / LUT as f32).powi(2))).collect()
}

/// Tone curve with user points, sorted by x.
#[derive(Clone, Copy, PartialEq)]
pub struct Curve {
    pub pts: [[f32; 2]; MAX_POINTS],
    pub n: usize,
}

impl Default for Curve {
    fn default() -> Self {
        let mut pts = [[0.0; 2]; MAX_POINTS];
        pts[1] = [1.0, 1.0];
        Self { pts, n: 2 }
    }
}

impl Curve {
    pub fn eval(&self, x: f32) -> f32 {
        let p = &self.pts[..self.n];
        if x <= p[0][0] {
            return p[0][1];
        }
        if x >= p[self.n - 1][0] {
            return p[self.n - 1][1];
        }
        let i = p.iter().rposition(|q| q[0] <= x).unwrap_or(0).min(self.n - 2);
        let slope = |k: usize| {
            let (a, b) = (p[k.saturating_sub(1)], p[(k + 1).min(self.n - 1)]);
            (b[1] - a[1]) / (b[0] - a[0]).max(1e-4)
        };
        let h = (p[i + 1][0] - p[i][0]).max(1e-4);
        let t = (x - p[i][0]) / h;
        let (t2, t3) = (t * t, t * t * t);
        ((2.0 * t3 - 3.0 * t2 + 1.0) * p[i][1] + (t3 - 2.0 * t2 + t) * h * slope(i)
            + (3.0 * t2 - 2.0 * t3) * p[i + 1][1] + (t3 - t2) * h * slope(i + 1)).clamp(0.0, 1.0)
    }
}

/// Levels and curves; index 0 = RGB, then R, G, B.
#[derive(Clone, Copy, PartialEq)]
pub struct Tone {
    /// [black, gamma, white]
    pub levels: [[f32; 3]; 4],
    pub curves: [Curve; 4],
}

impl Default for Tone {
    fn default() -> Self {
        Self { levels: [[0.0, 1.0, 1.0]; 4], curves: [Curve::default(); 4] }
    }
}

impl Tone {
    fn level(&self, i: usize, v: f32) -> f32 {
        let [black, gamma, white] = self.levels[i];
        ((v - black) / (white - black).max(0.004)).clamp(0.0, 1.0).powf(1.0 / gamma)
    }

    fn map(&self, i: usize, v: f32) -> f32 {
        self.curves[i].eval(self.level(i, v))
    }
}

#[derive(Clone, Copy, PartialEq, Default)]
pub struct Dev {
    pub tone: Tone,
    pub exposure: f32, pub contrast: f32, pub highlights: f32, pub shadows: f32, pub whites: f32,
    pub blacks: f32, pub temp: f32, pub tint: f32, pub vibrance: f32, pub saturation: f32,
    pub texture: f32, pub clarity: f32, pub dehaze: f32,
    /// Colour mixer, -1..1 per colour range (see `CENTRES`): [hue, saturation, luminance].
    pub mixer: [[f32; 3]; 8],
    /// Multiscale Local Contrast; `None` = switched off.
    pub local_contrast: Option<local_contrast::Params>,
}

/// Hue (OKLCh degrees) at the centre of each mixer range: red, orange, yellow, green, aqua,
/// blue, purple, magenta. They are the hues of the swatches that colour the sliders in the UI
/// (`ui::MIXER_COLORS`), so a slider track shows what its range selects.
pub const CENTRES: [f32; 8] = [26.0, 58.0, 97.0, 146.0, 195.0, 258.0, 299.0, 336.0];

/// Largest hue rotation of a range (degrees, at slider = 1).
const MAX_SHIFT: f32 = 30.0;
/// Entries of the per-hue table of mixer settings (a step of 0.09 degrees).
const HUES: usize = 4096;
/// Entries of the sRGB transfer tables.
const GAMMA: usize = 16384;
/// Tolerance of the sRGB gamut test (linear light).
const GAMUT_EPS: f32 = 1e-4;

fn smooth(lo: f32, hi: f32, x: f32) -> f32 {
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// sRGB transfer function, tabulated: one table per direction, interpolated.
struct Gamma {
    decode: Vec<f32>,
    /// Entries are spaced by the square root of the linear value (steep near black).
    encode: Vec<f32>,
}

fn gamma() -> &'static Gamma {
    static TABLES: OnceLock<Gamma> = OnceLock::new();
    TABLES.get_or_init(|| {
        let n = GAMMA as f32;
        let to_linear = |v: f32| if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) };
        let to_srgb = |l: f32| if l <= 0.003_130_8 { l * 12.92 } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
        Gamma {
            decode: (0..=GAMMA).map(|i| to_linear(i as f32 / n)).collect(),
            encode: (0..=GAMMA).map(|i| to_srgb((i as f32 / n).powi(2))).collect(),
        }
    })
}

fn interpolate(t: &[f32], at: f32) -> f32 {
    let i = (at as usize).min(GAMMA - 1);
    t[i] + (t[i + 1] - t[i]) * (at - i as f32)
}

impl Gamma {
    fn linear(&self, v: f32) -> f32 {
        interpolate(&self.decode, v.clamp(0.0, 1.0) * GAMMA as f32)
    }

    fn srgb(&self, l: f32) -> f32 {
        interpolate(&self.encode, l.clamp(0.0, 1.0).sqrt() * GAMMA as f32)
    }
}

/// Cube root of `x` >= 0 to full f32 precision: a bit-level estimate, then two Halley steps
/// (the library `cbrt` is the main cost of a pixel).
fn cbrt(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let mut y = f32::from_bits(x.to_bits() / 3 + 0x2a55_5556);
    for _ in 0..2 {
        let y3 = y * y * y;
        y *= (y3 + 2.0 * x) / (2.0 * y3 + x);
    }
    y
}

/// sRGB (display values) -> OKLab [L, a, b] (Ottosson).
fn to_oklab(g: &Gamma, v: [f32; 3]) -> [f32; 3] {
    let [r, gr, b] = v.map(|c| g.linear(c));
    let l = cbrt(0.412_221_47 * r + 0.536_332_54 * gr + 0.051_445_99 * b);
    let m = cbrt(0.211_903_5 * r + 0.680_699_55 * gr + 0.107_396_96 * b);
    let s = cbrt(0.088_302_46 * r + 0.281_718_84 * gr + 0.629_978_7 * b);
    [
        0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    ]
}

/// OKLab -> linear sRGB, not limited to the gamut.
fn to_linear(l: f32, a: f32, b: f32) -> [f32; 3] {
    let lc = l + 0.396_337_78 * a + 0.215_803_76 * b;
    let mc = l - 0.105_561_346 * a - 0.063_854_17 * b;
    let sc = l - 0.089_484_18 * a - 1.291_485_5 * b;
    let (l, m, s) = (lc * lc * lc, mc * mc * mc, sc * sc * sc);
    [
        4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_93 * s,
        -1.268_438 * l + 2.609_757_4 * m - 0.341_319_4 * s,
        -0.004_196_086_3 * l - 0.703_418_6 * m + 1.707_614_7 * s,
    ]
}

/// OKLab -> sRGB display values. A colour outside the gamut keeps its lightness and hue and
/// loses chroma until it fits, instead of being clipped per channel (which tints and rings).
/// The chroma limit is the first place where the ray from the grey axis leaves the gamut:
/// near the blue primary the gamut is not star-shaped, and a plain bisection could land on
/// the far side of a gap.
fn to_srgb(g: &Gamma, l: f32, a: f32, b: f32) -> [f32; 3] {
    let l = l.clamp(0.0, 1.0);
    let inside = |c: [f32; 3]| c.iter().all(|v| (-GAMUT_EPS..=1.0 + GAMUT_EPS).contains(v));
    let mut rgb = to_linear(l, a, b);
    if !inside(rgb) {
        let (mut fit, mut over) = (0.0f32, 1.0f32);
        for i in 1..=8 {
            let s = i as f32 / 8.0;
            if inside(to_linear(l, a * s, b * s)) {
                fit = s;
            } else {
                over = s;
                break;
            }
        }
        for _ in 0..9 {
            let mid = 0.5 * (fit + over);
            if inside(to_linear(l, a * mid, b * mid)) { fit = mid } else { over = mid }
        }
        rgb = to_linear(l, a * fit, b * fit);
    }
    rgb.map(|c| g.srgb(c))
}

/// Arctangent of y / x in radians, within 2e-5 (the full-precision one is a large share of
/// the cost of a pixel). `x` and `y` must not both be zero.
fn atan2(y: f32, x: f32) -> f32 {
    let (ax, ay) = (x.abs(), y.abs());
    let t = ax.min(ay) / ax.max(ay);
    let s = t * t;
    let mut r = t * (0.999_866 + s * (-0.330_299_5 + s * (0.180_141 + s * (-0.085_133 + s * 0.020_835_1))));
    if ay > ax {
        r = FRAC_PI_2 - r;
    }
    if x < 0.0 {
        r = PI - r;
    }
    r.copysign(y)
}

/// Settings of the eight ranges at one hue (degrees): [hue, saturation, luminance]. The two
/// ranges either side of the hue share it with a smoothstep weight, so the weights add up to
/// one everywhere, a range acts alone at its own centre, and the result has no kinks.
fn blend(hue: f32, m: &[[f32; 3]; 8]) -> [f32; 3] {
    let hue = if hue < CENTRES[0] { hue + 360.0 } else { hue };
    let k = CENTRES.iter().rposition(|&c| c <= hue).unwrap_or(0);
    let next = (k + 1) % 8;
    let end = if next == 0 { CENTRES[0] + 360.0 } else { CENTRES[next] };
    let t = smooth(0.0, 1.0, (hue - CENTRES[k]) / (end - CENTRES[k]));
    [0, 1, 2].map(|c| m[k][c] * (1.0 - t) + m[next][c] * t)
}

/// Colour mixer in OKLCh. Built once per image from the slider values (the work per pixel is a
/// table lookup), then applied to pixels from any number of threads.
///
/// * Hue turns the colour in the a-b plane by up to 30 degrees.
/// * Saturation scales chroma: towards grey when negative, and when positive more for faint
///   colours than for vivid ones.
/// * Luminance bends OKLab lightness with a curve that keeps black and white. Dimming is
///   weakened for faint colours and shadows, so a nebula is not pushed into the background.
///
/// Greys and the noise on the background have no colour to adjust: every effect fades in with
/// the colour's strength (hue and luminance later than saturation). Hue turns and saturation boosts also fade out towards white, so star
/// cores stay neutral. Results keep their hue when they leave the gamut (see `to_srgb`).
pub struct Mixer {
    /// Per hue (full turn, wrapped with one extra entry): cos and sin of the hue turn,
    /// saturation, luminance.
    table: Vec<[f32; 4]>,
    gamma: &'static Gamma,
}

impl Mixer {
    pub fn new(m: &[[f32; 3]; 8]) -> Self {
        let table = (0..=HUES)
            .map(|i| {
                let [turn, saturation, luminance] = blend(i as f32 * 360.0 / HUES as f32, m);
                let (sin, cos) = (turn * MAX_SHIFT).to_radians().sin_cos();
                [cos, sin, saturation, luminance]
            })
            .collect();
        Self { table, gamma: gamma() }
    }

    fn at(&self, hue: f32) -> [f32; 4] {
        let at = hue * (HUES as f32 / TAU);
        let i = (at as usize).min(HUES - 1);
        let (p, q, t) = (self.table[i], self.table[i + 1], at - i as f32);
        [0, 1, 2, 3].map(|k| p[k] + (q[k] - p[k]) * t)
    }

    /// One pixel (display values 0..1); `amount` 0..1 is the mask weight.
    pub fn apply(&self, v: [f32; 3], amount: f32) -> [f32; 3] {
        // Colour strength in display values: weak colour is noise or sky background.
        let spread = v[0].max(v[1]).max(v[2]) - v[0].min(v[1]).min(v[2]);
        let strength = smooth(0.003, 0.025, spread) * amount;
        if strength <= 0.0 {
            return v;
        }
        let [l, a, b] = to_oklab(self.gamma, v);
        let chroma = a.hypot(b);
        if chroma < 1e-6 {
            return v;
        }
        let hue = atan2(b, a);
        let [cos, sin, ds, dl] = self.at(if hue < 0.0 { hue + TAU } else { hue });
        if sin == 0.0 && ds == 0.0 && dl == 0.0 {
            return v;
        }
        let white = 1.0 - smooth(0.88, 0.99, l);
        let shadow = smooth(0.02, 0.10, l);
        // Hue: needs a colour whose hue is reliable.
        let reliable = smooth(0.008, 0.04, spread) * amount;
        let k = reliable * white * shadow;
        let (cos, sin) = (1.0 + (cos - 1.0) * k, sin * k);
        let norm = (cos * cos + sin * sin).sqrt().recip();
        let (mut a2, mut b2) = ((a * cos - b * sin) * norm, (a * sin + b * cos) * norm);
        // Saturation: vivid colours are boosted less, and not at all near white.
        let gain = if ds > 0.0 {
            1.0 + 1.6 * ds * strength * white * shadow * (1.0 - 0.75 * smooth(0.10, 0.30, chroma))
        } else {
            1.0 + ds * strength
        };
        (a2, b2) = (a2 * gain, b2 * gain);
        // Luminance.
        // Brightness follows the colour only where the colour is reliable: otherwise the colour
        // noise of the background would turn into brightness noise.
        let mut dl = dl * reliable * (1.0 - smooth(0.80, 0.985, l));
        if dl < 0.0 {
            dl *= smooth(0.03, 0.28, l) * (0.4 + 0.6 * smooth(0.01, 0.06, chroma));
        }
        let l2 = if dl != 0.0 { l.max(0.0).powf(1.0 - 0.5 * dl) } else { l };
        to_srgb(self.gamma, l2, a2, b2)
    }
}

/// What `develop` needs to know beyond the pixels it is given, which may be a proxy or a
/// crop of the image.
#[derive(Clone, Copy)]
pub struct Scene<'a> {
    /// Preview reduction: pixel radii are divided by this.
    pub factor: usize,
    /// The whole image (any size). Image-wide levels are measured on it, so that the
    /// preview, the star inspector and the saved file agree.
    pub sample: &'a Img,
    /// Noise of the linear image being processed (full or proxy), for Local Contrast.
    /// `None` = measure it on the pixels given.
    pub noise: Option<&'a local_contrast::Noise>,
}

/// `masks` limits each adjustment slot (see `mask::SLOT_NAMES`); `None` = whole image.
pub fn develop(img: &Img, st: Stretch, d: &Dev, masks: &[Option<View>; SLOTS], scene: Scene) -> Img {
    // Local Contrast at zero strength is the same as switched off.
    let contrast = d.local_contrast.filter(local_contrast::Params::is_active);
    // Nothing selected: keep linear data untouched.
    if st == Stretch::default() && contrast.is_none() && (Dev { local_contrast: None, ..*d }) == Dev::default() {
        return img.crop(0, 0, img.w, img.h);
    }
    // Per channel first, then the composite RGB adjustment.
    let lut: [Vec<f32>; 3] = [1, 2, 3].map(|c| {
        table(|v| d.tone.map(0, d.tone.map(c, v)))
    });
    // Masked levels / curves cannot be baked into one table: keep the stages apart.
    let stages: Option<[[Vec<f32>; 2]; 4]> = (masks[LEVELS].is_some() || masks[CURVES].is_some()).then(|| {
        [0, 1, 2, 3].map(|i| [table(|v| d.tone.level(i, v)), table(|v| d.tone.curves[i].eval(v))])
    });
    let gain = 2f32.powf(d.exposure);
    let mixer = d.mixer.iter().flatten().any(|v| *v != 0.0).then(|| Mixer::new(&d.mixer));
    let lum = |v: [f32; 3]| 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2];
    // One pixel through every per-pixel adjustment; `w` = how much each slot applies.
    let pixel = |p: &[f32; 3], w: [f32; SLOTS]| -> [f32; 3] {
        let gain = if masks[0].is_some() { 2f32.powf(d.exposure * w[0]) } else { gain };
        let (temp, tint) = (d.temp * w[6], d.tint * w[7]);
        let balance = [1.0 + 0.3 * temp, 1.0 - 0.3 * tint, 1.0 - 0.3 * temp];
        let mut v = [0.0; 3];
        for c in 0..3 {
            let base = st.apply(c, p[c]);
            let x = match &stages {
                None => lookup(&lut[c], base),
                // Channel levels and curve first, then the composite RGB ones.
                Some(t) => [(c + 1, 0, LEVELS), (c + 1, 1, CURVES), (0, 0, LEVELS), (0, 1, CURVES)]
                    .into_iter()
                    .fold(base, |x, (i, stage, slot)| x + (lookup(&t[i][stage], x) - x) * w[slot]),
            };
            let x = (x * gain * balance[c] - 0.5) * (1.0 + d.contrast * w[1]) + 0.5;
            v[c] = x.clamp(0.0, 1.0);
        }
        let l = lum(v);
        let k = 1.0 - l;
        let tone = 1.6 * (d.shadows * w[3] * k * k * k * l + d.highlights * w[2] * l * l * l * k)
            + 0.2 * (d.blacks * w[5] * k * k * k * k + d.whites * w[4] * l * l * l * l);
        let v = v.map(|x| x + tone);
        let l = lum(v);
        let chroma = v[0].max(v[1]).max(v[2]) - v[0].min(v[1]).min(v[2]);
        let s = 1.0 + d.saturation * w[9] + d.vibrance * w[8] * (1.0 - chroma.clamp(0.0, 1.0));
        let v = v.map(|x| (l + (x - l) * s.max(0.0)).clamp(0.0, 1.0));
        mixer.as_ref().map_or(v, |m| m.apply(v, w[MIXER]))
    };
    let mut px: Vec<[f32; 3]> = img.px.par_iter().enumerate().map(|(i, p)| {
        let (px, py) = (i % img.w, i / img.w);
        let w: [f32; SLOTS] = std::array::from_fn(|k| {
            masks[k].map_or(1.0, |m| m.data[(m.y0 + py) * m.stride + m.x0 + px] as f32 / 255.0)
        });
        pixel(p, w)
    }).collect();
    let amounts = [d.texture, d.clarity, d.dehaze];
    if amounts != [0.0; 3] {
        let veil = if d.dehaze > 0.0 {
            let step = (scene.sample.px.len() / 50_000).max(1);
            let sample: Vec<[f32; 3]> = scene.sample.px.iter().step_by(step).map(|p| pixel(p, [1.0; SLOTS])).collect();
            local::veil(&sample)
        } else {
            0.0
        };
        local::apply(&mut px, img.w, img.h, amounts, veil, scene.factor, masks);
    }
    if let Some(p) = contrast {
        let noise = scene.noise.copied().unwrap_or_else(|| local_contrast::Noise::measure(img));
        let model = local_contrast::Model::new(noise, scene.sample, |p| lum(pixel(p, [1.0; SLOTS])));
        local_contrast::apply(&mut px, img.w, img.h, &p, scene.factor, &model, &masks[LOCAL_CONTRAST]);
    }
    Img { w: img.w, h: img.h, px }
}

/// `m` = fraction removed from left, top, right, bottom.
pub fn crop_margins(img: &Img, m: [f32; 4]) -> Img {
    let x = (img.w as f32 * m[0]) as usize;
    let y = (img.h as f32 * m[1]) as usize;
    let w = img.w.saturating_sub(x + (img.w as f32 * m[2]) as usize).max(1);
    let h = img.h.saturating_sub(y + (img.h as f32 * m[3]) as usize).max(1);
    img.crop(x, y, w, h)
}

/// Trims empty (near-black) borders left by stacking or rotation.
pub fn autocrop(img: &Img) -> Img {
    let empty = |x: usize, y: usize| img.px[y * img.w + x].iter().all(|v| *v <= 1e-5);
    let (mut l, mut t, mut r, mut b) = (0, 0, img.w, img.h);
    while r - l > 16 && b - t > 16 {
        let col = |x: usize| (t..b).filter(|&y| empty(x, y)).count() as f32 / (b - t) as f32;
        let row = |y: usize| (l..r).filter(|&x| empty(x, y)).count() as f32 / (r - l) as f32;
        let bad = [col(l), row(t), col(r - 1), row(b - 1)];
        let i = (0..4).max_by(|&a, &c| bad[a].total_cmp(&bad[c])).unwrap_or(0);
        if bad[i] < 0.02 {
            break;
        }
        match i { 0 => l += 1, 1 => t += 1, 2 => r -= 1, _ => b -= 1 }
    }
    img.crop(l, t, r - l, b - t)
}

pub fn rotate90(img: &Img, clockwise: bool) -> Img {
    let (w, h) = (img.h, img.w);
    let px = (0..w * h).into_par_iter().map(|i| {
        let (x, y) = (i % w, i / w);
        let (sx, sy) = if clockwise { (y, img.h - 1 - x) } else { (img.w - 1 - y, x) };
        img.px[sy * img.w + sx]
    }).collect();
    Img { w, h, px }
}

/// Free rotation (degrees, clockwise), bilinear, canvas grows to fit.
pub fn rotate(img: &Img, degrees: f32) -> Img {
    let (s, c) = degrees.to_radians().sin_cos();
    let (iw, ih) = (img.w as f32, img.h as f32);
    let w = (iw * c.abs() + ih * s.abs()).round() as usize;
    let h = (iw * s.abs() + ih * c.abs()).round() as usize;
    let px = (0..w * h).into_par_iter().map(|i| {
        let (dx, dy) = ((i % w) as f32 + 0.5 - w as f32 / 2.0, (i / w) as f32 + 0.5 - h as f32 / 2.0);
        let (x, y) = (c * dx + s * dy + iw / 2.0 - 0.5, -s * dx + c * dy + ih / 2.0 - 0.5);
        if x < 0.0 || y < 0.0 || x > iw - 1.0 || y > ih - 1.0 {
            return [0.0; 3];
        }
        let (x0, y0) = (x as usize, y as usize);
        let (x1, y1) = ((x0 + 1).min(img.w - 1), (y0 + 1).min(img.h - 1));
        let (fx, fy) = (x - x0 as f32, y - y0 as f32);
        let at = |x: usize, y: usize, k: usize| img.px[y * img.w + x][k];
        [0, 1, 2].map(|k| {
            (at(x0, y0, k) * (1.0 - fx) + at(x1, y0, k) * fx) * (1.0 - fy)
                + (at(x0, y1, k) * (1.0 - fx) + at(x1, y1, k) * fx) * fy
        })
    }).collect();
    Img { w, h, px }
}

/// Runs a GraXpert AI command ("background-extraction" or "denoising") through its CLI.
pub fn graxpert(
    exe: &Path, img: &Img, meta: &io::Meta, cmd: &str, option: &str, value: f64, monitor: &progress::Monitor,
) -> Result<Img, String> {
    let dir = std::env::temp_dir().join(format!("dsopus-{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let (input, stem) = (dir.join("in.fits"), dir.join("out"));
    let output = dir.join("out.fits");
    let _ = std::fs::remove_file(&output);
    io::save(img.crop(0, 0, img.w, img.h), &meta.unit(), &input)?;
    let mut command = Command::new(exe);
    command
        .arg(&input)
        .args(["-cli", "-cmd", cmd, option, &format!("{value:.2}"), "-output"])
        .arg(&stem);
    let (status, log) = monitor
        .run(&mut command)
        .map_err(|e| tr("Cannot start GraXpert ({}). Use “Locate GraXpert” or the built-in extraction.").replace("{}", &e.to_string()))?;
    let result = if monitor.cancelled() {
        Err(tr("Cancelled").to_owned())
    } else if status.success() && output.exists() {
        io::load(&output).map(|(img, _)| img)
    } else {
        Err(if log.is_empty() { tr("GraXpert produced no output").to_owned() } else { log })
    };
    let _ = std::fs::remove_dir_all(&dir);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mixer(range: usize, channel: usize, amount: f32) -> Mixer {
        let mut m = [[0.0; 3]; 8];
        m[range][channel] = amount;
        Mixer::new(&m)
    }

    /// sRGB colour from OKLCh (hue in degrees), gamut-mapped.
    fn colour(l: f32, c: f32, hue: f32) -> [f32; 3] {
        let h = hue.to_radians();
        to_srgb(gamma(), l, c * h.cos(), c * h.sin())
    }

    /// [lightness, chroma, hue in degrees] of an sRGB colour.
    fn lch(v: [f32; 3]) -> [f32; 3] {
        let [l, a, b] = to_oklab(gamma(), v);
        [l, a.hypot(b), b.atan2(a).to_degrees().rem_euclid(360.0)]
    }

    fn hue_gap(a: f32, b: f32) -> f32 {
        (a - b + 540.0).rem_euclid(360.0) - 180.0
    }

    #[test]
    fn colour_space_round_trips() {
        let g = gamma();
        for r in 0..=20 {
            for gr in 0..=20 {
                for b in 0..=20 {
                    let v = [r, gr, b].map(|c| c as f32 / 20.0);
                    let [l, a, bb] = to_oklab(g, v);
                    let out = to_srgb(g, l, a, bb);
                    for c in 0..3 {
                        assert!((out[c] - v[c]).abs() < 3e-5, "{v:?} -> {out:?}");
                    }
                }
            }
        }
        // Neutral colours have no chroma.
        for i in 0..=100 {
            let [_, a, b] = to_oklab(g, [i as f32 / 100.0; 3]);
            assert!(a.hypot(b) < 1e-5);
        }
    }

    #[test]
    fn cube_root_is_accurate() {
        assert_eq!(cbrt(0.0), 0.0);
        for i in 0..=100_000 {
            let x = (i as f32 / 100_000.0).powi(3) * 1.5 + 1e-9;
            assert!((cbrt(x) / x.cbrt() - 1.0).abs() < 3e-7, "{x}");
        }
    }

    #[test]
    fn fast_atan2_is_accurate() {
        for i in 0..3600 {
            let t = (i as f32 + 0.5) / 3600.0 * TAU - PI;
            let (y, x) = t.sin_cos();
            assert!((atan2(y * 0.3, x * 0.3) - t).abs() < 3e-5, "{t}");
        }
    }

    #[test]
    fn range_weights_are_exact_at_centres_and_smooth_between() {
        let mut m = [[0.0; 3]; 8];
        m.iter_mut().enumerate().for_each(|(i, r)| r[0] = if i % 2 == 0 { 1.0 } else { -1.0 });
        for k in 0..8 {
            assert!((blend(CENTRES[k], &m)[0] - m[k][0]).abs() < 1e-6, "centre {k}");
            let next = if k == 7 { CENTRES[0] + 360.0 } else { CENTRES[k + 1] };
            let half = blend((CENTRES[k] + next) / 2.0, &m)[0];
            assert!(half.abs() < 1e-5, "{half}");
        }
        // No steps, including across 0 / 360 degrees.
        let mut last = blend(0.0, &m)[0];
        for i in 1..=36_000 {
            let now = blend(i as f32 * 0.01, &m)[0];
            assert!((now - last).abs() < 0.0012, "step at {} degrees", i as f32 * 0.01);
            last = now;
        }
    }

    #[test]
    fn mixer_changes_only_the_chosen_colour() {
        let (blue, red) = (colour(0.55, 0.16, CENTRES[5]), colour(0.6, 0.18, CENTRES[0]));
        // Blue saturation down: blue goes grey, red is exactly as it was.
        let grey = lch(mixer(5, 1, -1.0).apply(blue, 1.0));
        assert!(grey[1] < 0.01 && (grey[0] - 0.55).abs() < 0.01, "{grey:?}");
        assert_eq!(mixer(5, 1, -1.0).apply(red, 1.0), red);
        // Between the Aqua and Blue centres each range takes its share.
        let between = colour(0.6, 0.12, (CENTRES[4] + CENTRES[5]) / 2.0);
        let part = lch(mixer(5, 1, -1.0).apply(between, 1.0))[1];
        assert!(part > 0.03 && part < 0.09, "{part}");
        // Red hue +: red turns 30 degrees towards orange, at the same lightness and chroma.
        let red = colour(0.6, 0.12, CENTRES[0]);
        let (before, after) = (lch(red), lch(mixer(0, 0, 1.0).apply(red, 1.0)));
        assert!((hue_gap(after[2], before[2]) - 30.0).abs() < 1.5, "{before:?} {after:?}");
        assert!((after[0] - before[0]).abs() < 0.005 && (after[1] / before[1] - 1.0).abs() < 0.03);
        // Luminance: up brightens, down darkens.
        assert!(lch(mixer(5, 2, 1.0).apply(blue, 1.0))[0] > 0.6 && lch(mixer(5, 2, -1.0).apply(blue, 1.0))[0] < 0.45);
    }

    #[test]
    fn mixer_leaves_grey_and_the_background_neutral() {
        for amount in [1.0, -1.0] {
            let m = Mixer::new(&[[amount; 3]; 8]);
            for grey in [[0.0; 3], [0.02; 3], [0.4; 3], [1.0; 3]] {
                assert_eq!(m.apply(grey, 1.0), grey);
            }
            // Sky background with a slight cast and noise.
            for sky in [[0.12, 0.125, 0.118], [0.2, 0.195, 0.203], [0.06, 0.065, 0.058]] {
                let out = m.apply(sky, 1.0);
                for c in 0..3 {
                    assert!((out[c] - sky[c]).abs() < 2.5e-3, "{sky:?} -> {out:?}");
                }
            }
        }
    }

    #[test]
    fn stars_keep_their_neutral_cores() {
        let m = Mixer::new(&[[1.0; 3]; 8]);
        for star in [[0.97, 0.97, 1.0], [1.0, 0.99, 0.97], [0.93, 0.95, 1.0]] {
            let out = m.apply(star, 1.0);
            for c in 0..3 {
                assert!((out[c] - star[c]).abs() < 0.03, "{star:?} -> {out:?}");
            }
        }
    }

    #[test]
    fn faint_colours_and_shadows_are_protected_from_dimming() {
        let ratio = |l: f32, c: f32| {
            let p = colour(l, c, CENTRES[5]);
            lch(mixer(5, 2, -1.0).apply(p, 1.0))[0] / lch(p)[0]
        };
        let (faint, vivid) = (ratio(0.35, 0.02), ratio(0.35, 0.14));
        assert!(faint > 0.72 && faint > vivid + 0.1, "{faint} {vivid}");
        assert!(ratio(0.06, 0.02) > 0.97, "{}", ratio(0.06, 0.02));
    }

    #[test]
    fn faint_colour_survives_and_can_be_boosted() {
        // A nebula colour well below the old fade-in level is still adjusted.
        let faint = colour(0.3, 0.03, CENTRES[0]);
        let more = lch(mixer(0, 1, 1.0).apply(faint, 1.0))[1];
        let less = lch(mixer(0, 1, -0.5).apply(faint, 1.0))[1];
        assert!(more > 0.05 && less > 0.012 && less < 0.02, "{more} {less}");
    }

    #[test]
    fn leaving_the_gamut_keeps_the_hue() {
        for (l, c, hue) in [(0.6, 0.15, CENTRES[3]), (0.85, 0.15, CENTRES[2]), (0.45, 0.2, CENTRES[6]), (0.7, 0.12, CENTRES[4])] {
            let p = colour(l, c, hue);
            for (channel, amount) in [(1, 1.0), (2, 1.0), (2, -1.0)] {
                let out = mixer(match hue as u32 { 146 => 3, 97 => 2, 299 => 6, _ => 4 }, channel, amount).apply(p, 1.0);
                assert!(out.iter().all(|v| (0.0..=1.0).contains(v)));
                assert!(hue_gap(lch(out)[2], lch(p)[2]).abs() < 1.0, "{p:?} {out:?}");
            }
        }
    }

    #[test]
    fn mixer_is_continuous_across_hues_and_always_valid() {
        let mut m = [[0.0; 3]; 8];
        m.iter_mut().enumerate().for_each(|(i, r)| *r = [0.5 * (i as f32 - 3.5) / 3.5, 0.3 * ((i % 3) as f32 - 1.0), 0.5 * (1.0 - (i % 2) as f32 * 2.0)]);
        let mixer = Mixer::new(&m);
        for l in [0.3, 0.6, 0.85] {
            let mut last = mixer.apply(colour(l, 0.1, 0.0), 1.0);
            for step in 1..=3600 {
                let hue = step as f32 / 10.0;
                let now = mixer.apply(colour(l, 0.1, hue), 1.0);
                // The turned hue passes the blue primary (264 degrees) here, where the sRGB gamut is
                // not star-shaped, so keeping lightness and hue can step (see `to_srgb`): the
                // step is bounded, not absent.
                let limit = if (250.0..262.0).contains(&hue) { 0.1 } else { 0.01 };
                for c in 0..3 {
                    assert!((now[c] - last[c]).abs() < limit, "jump at {hue} degrees, L {l}");
                }
                last = now;
            }
        }
        // Extreme settings never give NaN or values outside 0..1.
        let extreme = Mixer::new(&[[1.0, 1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, -1.0, 1.0], [-1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [-1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, -1.0, 1.0]]);
        for r in 0..=16 {
            for g in 0..=16 {
                for b in 0..=16 {
                    let out = extreme.apply([r, g, b].map(|c| c as f32 / 16.0), 1.0);
                    assert!(out.iter().all(|v| (0.0..=1.0).contains(v)), "{out:?}");
                }
            }
        }
    }

    #[test]
    fn zero_settings_and_zero_mask_change_nothing() {
        let p = colour(0.5, 0.15, 100.0);
        assert_eq!(Mixer::new(&[[0.0; 3]; 8]).apply(p, 1.0), p);
        assert_eq!(Mixer::new(&[[1.0; 3]; 8]).apply(p, 0.0), p);
    }

    #[test]
    fn large_image_is_mixed_in_parallel() {
        let m = Mixer::new(&[[0.4; 3]; 8]);
        let px: Vec<[f32; 3]> = (0..2_000_000u32).map(|i| [(i % 251) as f32 / 250.0, (i % 241) as f32 / 240.0, (i % 239) as f32 / 238.0]).collect();
        let out: Vec<[f32; 3]> = px.par_iter().map(|&p| m.apply(p, 1.0)).collect();
        assert!(out.iter().flatten().all(|v| (0.0..=1.0).contains(v)));
    }

    #[test]
    fn mixer_follows_its_mask() {
        let img = Img { w: 2, h: 1, px: vec![[0.2, 0.3, 0.8]; 2] };
        let mut d = Dev::default();
        d.mixer[5] = [0.5, -1.0, 0.5];
        let scene = Scene { factor: 1, sample: &img, noise: None };
        let data = [255u8, 0];
        let mut masks: [Option<View>; SLOTS] = Default::default();
        masks[MIXER] = Some(View { data: &data, stride: 2, x0: 0, y0: 0 });
        let out = develop(&img, Stretch::default(), &d, &masks, scene);
        let unmasked = develop(&img, Stretch::default(), &d, &Default::default(), scene);
        assert_ne!(out.px[0], img.px[0]);
        for c in 0..3 {
            assert!((out.px[0][c] - unmasked.px[0][c]).abs() < 2e-3);
            assert!((out.px[1][c] - img.px[1][c]).abs() < 2e-3);
        }
    }

    #[test]
    fn masks_blend_between_neutral_and_full() {
        let img = Img { w: 2, h: 1, px: vec![[0.3, 0.5, 0.7]; 2] };
        let mut d = Dev { exposure: 0.5, contrast: 0.2, shadows: 0.3, temp: 0.4, saturation: 0.5, ..Default::default() };
        d.tone.levels[0] = [0.1, 1.3, 0.9];
        let st = Stretch::default();
        let scene = Scene { factor: 1, sample: &img, noise: None };
        let full = develop(&img, st, &d, &Default::default(), scene);
        let data = [255u8, 0];
        let masks = [Some(View { data: &data, stride: 2, x0: 0, y0: 0 }); SLOTS];
        let out = develop(&img, st, &d, &masks, scene);
        for c in 0..3 {
            assert!((out.px[0][c] - full.px[0][c]).abs() < 2e-3);
            assert!((out.px[1][c] - img.px[1][c]).abs() < 2e-3);
        }
    }
}
