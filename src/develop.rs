//! Geometry (crop, rotate), stretch/correction pipeline and the GraXpert bridge.
use crate::{io, local, mask::{View, CURVES, LEVELS, SLOTS}, processing::{Img, Stretch}};
use rayon::prelude::*;
use std::{path::Path, process::Command};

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
}

/// `masks` limits each adjustment slot (see `mask::SLOT_NAMES`); `None` = whole image.
pub fn develop(img: &Img, st: Stretch, d: &Dev, masks: &[Option<View>; SLOTS], scene: Scene) -> Img {
    // Nothing selected: keep linear data untouched.
    if st == Stretch::default() && *d == Dev::default() {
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
        v.map(|x| (l + (x - l) * s.max(0.0)).clamp(0.0, 1.0))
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
pub fn graxpert(exe: &Path, img: &Img, meta: &io::Meta, cmd: &str, option: &str, value: f64) -> Result<Img, String> {
    let dir = std::env::temp_dir().join(format!("dsopus-{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let (input, stem) = (dir.join("in.fits"), dir.join("out"));
    let output = dir.join("out.fits");
    let _ = std::fs::remove_file(&output);
    io::save(img.crop(0, 0, img.w, img.h), &meta.unit(), &input)?;
    let run = Command::new(exe)
        .arg(&input)
        .args(["-cli", "-cmd", cmd, option, &format!("{value:.2}"), "-output"])
        .arg(&stem)
        .output()
        .map_err(|e| format!("Cannot start GraXpert ({e}). Use “Locate GraXpert” or the built-in extraction."))?;
    let result = if run.status.success() && output.exists() {
        io::load(&output).map(|(img, _)| img)
    } else {
        let log = String::from_utf8_lossy(&run.stderr);
        Err(log.lines().last().unwrap_or("GraXpert produced no output").to_owned())
    };
    let _ = std::fs::remove_dir_all(&dir);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masks_blend_between_neutral_and_full() {
        let img = Img { w: 2, h: 1, px: vec![[0.3, 0.5, 0.7]; 2] };
        let mut d = Dev { exposure: 0.5, contrast: 0.2, shadows: 0.3, temp: 0.4, saturation: 0.5, ..Default::default() };
        d.tone.levels[0] = [0.1, 1.3, 0.9];
        let st = Stretch::default();
        let scene = Scene { factor: 1, sample: &img };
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
