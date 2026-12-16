//! Fringe removal. Magenta: negative -> SCNR -> negative. Blue and red: the same
//! "maximum neutral" clamp applied to those channels. All limited to star halos.
use rayon::prelude::*;

pub struct Img {
    pub w: usize,
    pub h: usize,
    pub px: Vec<[f32; 3]>,
}

impl Img {
    pub fn crop(&self, x0: usize, y0: usize, w: usize, h: usize) -> Img {
        let (w, h) = (w.min(self.w - x0), h.min(self.h - y0));
        let mut px = Vec::with_capacity(w * h);
        for y in y0..y0 + h {
            px.extend_from_slice(&self.px[y * self.w + x0..y * self.w + x0 + w]);
        }
        Img { w, h, px }
    }

    /// Box-average reduction by an integer factor.
    pub fn downscale(&self, f: usize) -> Img {
        let (w, h) = ((self.w / f).max(1), (self.h / f).max(1));
        let mut px = vec![[0.0; 3]; w * h];
        px.par_iter_mut().enumerate().for_each(|(i, out)| {
            let (x, y) = (i % w * f, i / w * f);
            let mut n = 0.0;
            for yy in y..(y + f).min(self.h) {
                for xx in x..(x + f).min(self.w) {
                    for c in 0..3 {
                        out[c] += self.px[yy * self.w + xx][c];
                    }
                    n += 1.0;
                }
            }
            *out = out.map(|v| v / n);
        });
        Img { w, h, px }
    }
}

#[derive(Clone, Copy, PartialEq)]
pub struct Params {
    pub magenta: f32,
    pub blue: f32,
    pub red: f32,
    pub stars_only: bool,
    pub threshold: f32,
    pub grow: f32,
    /// Star reduction strength, 0..1.
    pub reduce: f32,
    /// Erosion radius in full-resolution pixels.
    pub erode: f32,
    /// Star colour saturation, 1 = unchanged.
    pub saturation: f32,
}

impl Default for Params {
    fn default() -> Self {
        Self { magenta: 1.0, blue: 1.0, red: 0.6, stars_only: true, threshold: 0.08, grow: 8.0, reduce: 0.0, erode: 2.0, saturation: 1.0 }
    }
}

/// Midtones curve; the default is the identity.
#[derive(Clone, Copy, PartialEq)]
struct Curve {
    shadow: f32,
    mid: f32,
}

fn mtf(x: f32, m: f32) -> f32 {
    (m - 1.0) * x / ((2.0 * m - 1.0) * x - m)
}

impl Curve {
    fn auto(img: &Img, pick: impl Fn(&[f32; 3]) -> f32) -> Self {
        let step = (img.px.len() / 100_000).max(1);
        let mut s: Vec<f32> = img.px.iter().step_by(step).map(pick).collect();
        s.sort_by(f32::total_cmp);
        let med = s[s.len() / 2];
        let mut dev: Vec<f32> = s.iter().map(|v| (v - med).abs()).collect();
        dev.sort_by(f32::total_cmp);
        let shadow = (med - 2.8 * 1.4826 * dev[dev.len() / 2]).clamp(0.0, 0.99);
        let mid = mtf(((med - shadow) / (1.0 - shadow)).clamp(1e-5, 1.0), 0.25);
        Self { shadow, mid }
    }
}

/// One curve per channel: identical when linked, independent when unlinked.
#[derive(Clone, Copy, PartialEq)]
pub struct Stretch([Curve; 3]);

impl Default for Stretch {
    fn default() -> Self {
        Self([Curve { shadow: 0.0, mid: 0.5 }; 3])
    }
}

impl Stretch {
    pub fn apply(&self, c: usize, v: f32) -> f32 {
        let k = self.0[c];
        mtf(((v - k.shadow) / (1.0 - k.shadow)).clamp(0.0, 1.0), k.mid)
    }

    /// Undoes `apply` (for values that were not clipped).
    pub fn invert(&self, c: usize, v: f32) -> f32 {
        let k = self.0[c];
        mtf(v.clamp(0.0, 1.0), 1.0 - k.mid) * (1.0 - k.shadow) + k.shadow
    }

    /// The same midtones curve without the black point, for layers whose sky is already zero.
    pub fn black_at_zero(self) -> Self {
        Self(self.0.map(|k| Curve { shadow: 0.0, ..k }))
    }

    pub fn auto(img: &Img, linked: bool) -> Self {
        if linked {
            Self([Curve::auto(img, |p| (p[0] + p[1] + p[2]) / 3.0); 3])
        } else {
            Self([0, 1, 2].map(|c| Curve::auto(img, |p| p[c])))
        }
    }
}

/// Star reduction: circular minimum filter, blended in through the star mask.
fn erode(px: Vec<[f32; 3]>, w: usize, h: usize, mask: &[f32], amount: f32, r: isize) -> Vec<[f32; 3]> {
    let offsets: Vec<(isize, isize)> = (-r..=r)
        .flat_map(|dy| (-r..=r).map(move |dx| (dx, dy)))
        .filter(|(dx, dy)| dx * dx + dy * dy <= r * r)
        .collect();
    let mut out = px.clone();
    out.par_iter_mut().enumerate().for_each(|(i, v)| {
        let weight = amount * mask[i];
        if weight <= 0.0 {
            return;
        }
        let mut low = *v;
        for &(dx, dy) in &offsets {
            let x = ((i % w) as isize + dx).clamp(0, w as isize - 1) as usize;
            let y = ((i / w) as isize + dy).clamp(0, h as isize - 1) as usize;
            for c in 0..3 {
                low[c] = low[c].min(px[y * w + x][c]);
            }
        }
        for c in 0..3 {
            v[c] += (low[c] - v[c]) * weight;
        }
    });
    out
}

fn correct([r, g, b]: [f32; 3], p: &Params, w: f32) -> [f32; 3] {
    // Magenta: SCNR (m = max, G' = min) on the negative.
    let scnr = 1.0 - (1.0 - g).min((1.0 - r).max(1.0 - b));
    let g = g + (scnr - g) * p.magenta * w;
    // Blue / violet halos.
    let b = b - (b - r.max(g)).max(0.0) * p.blue * w;
    // Reddish halos.
    let r = r - (r - g.max(b)).max(0.0) * p.red * w;
    [r, g, b]
}

/// `factor` is the preview reduction, so radii keep their full-resolution meaning.
pub fn process(src: &Img, p: &Params, stretch: Stretch, factor: usize) -> Img {
    let mask = (p.stars_only || p.reduce > 0.0 || p.saturation != 1.0).then(|| star_mask(src, p, stretch, factor));
    let mut px: Vec<[f32; 3]> = src
        .px
        .par_iter()
        .enumerate()
        .map(|(i, &c)| correct(c, p, mask.as_ref().filter(|_| p.stars_only).map_or(1.0, |m| m[i])))
        .collect();
    if let (true, Some(m)) = (p.reduce > 0.0, &mask) {
        // On the reduced preview a sub-pixel radius is approximated by a weaker blend.
        let radius = p.erode.round() / factor as f32;
        px = erode(px, src.w, src.h, m, p.reduce * radius.min(1.0), radius.round().max(1.0) as isize);
    }
    if let (true, Some(m)) = (p.saturation != 1.0, &mask) {
        px.par_iter_mut().zip(m).filter(|(_, w)| **w > 0.0).for_each(|(c, &w)| {
            let l = (c[0] + c[1] + c[2]) / 3.0;
            let k = 1.0 + (p.saturation - 1.0) * w;
            *c = c.map(|v| (l + (v - l) * k).max(0.0));
        });
    }
    Img { w: src.w, h: src.h, px }
}

fn star_mask(img: &Img, p: &Params, stretch: Stretch, factor: usize) -> Vec<f32> {
    // Max channel, so that faint blue or red halos still register.
    let lum: Vec<f32> = img.px.par_iter().map(|c| stretch.apply(0, c[0]).max(stretch.apply(1, c[1])).max(stretch.apply(2, c[2]))).collect();
    let background = box_blur(&lum, img.w, img.h, (25 / factor).max(2));
    let core: Vec<f32> = lum
        .par_iter()
        .zip(&background)
        .map(|(l, bg)| if l - bg > p.threshold { 1.0 } else { 0.0 })
        .collect();
    let grow = (p.grow as usize / factor).max(1);
    let mut mask = box_blur(&core, img.w, img.h, grow);
    mask.par_iter_mut().for_each(|v| *v = (*v * 6.0).min(1.0));
    mask
}

fn box_blur(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let rows = blur_rows(src, w, r);
    let cols = blur_rows(&transpose(&rows, w, h), h, r);
    transpose(&cols, h, w)
}

fn blur_rows(src: &[f32], w: usize, r: usize) -> Vec<f32> {
    let mut out = vec![0.0; src.len()];
    out.par_chunks_mut(w).zip(src.par_chunks(w)).for_each(|(o, line)| {
        let mut sum: f64 = line.iter().take(r).map(|&v| v as f64).sum();
        for i in 0..w {
            if i + r < w {
                sum += line[i + r] as f64;
            }
            if i > r {
                sum -= line[i - r - 1] as f64;
            }
            let n = (i + r + 1).min(w) - i.saturating_sub(r);
            o[i] = (sum / n as f64) as f32;
        }
    });
    out
}

fn transpose(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0.0; src.len()];
    out.par_chunks_mut(h).enumerate().for_each(|(x, col)| {
        for (y, v) in col.iter_mut().enumerate() {
            *v = src[y * w + x];
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fringes_become_neutral() {
        let p = Params { red: 1.0, ..Default::default() };
        for c in [[0.6, 0.2, 0.8], [0.2, 0.2, 0.8], [0.8, 0.2, 0.3]] {
            let o = correct(c, &p, 1.0);
            assert!(o[2] <= o[0].max(o[1]) + 1e-6 && o[0] <= o[1].max(o[2]) + 1e-6);
        }
    }
}
