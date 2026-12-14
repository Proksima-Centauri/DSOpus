//! Built-in noise reduction: starlet (à trous B3-spline) wavelets on luminance and colour.
//! The non-negative garrote keeps strong detail (stars, edges) almost untouched.
use crate::processing::Img;
use rayon::prelude::*;

fn smooth(src: &[f32], w: usize, h: usize, step: usize) -> Vec<f32> {
    const K: [f32; 5] = [0.0625, 0.25, 0.375, 0.25, 0.0625];
    let at = |i: usize, k: usize, n: usize| (i + k * step).saturating_sub(2 * step).min(n - 1);
    let mut rows = vec![0.0; src.len()];
    rows.par_chunks_mut(w).zip(src.par_chunks(w)).for_each(|(o, l)| {
        for (x, o) in o.iter_mut().enumerate() {
            *o = (0..5).map(|k| K[k] * l[at(x, k, w)]).sum();
        }
    });
    let mut out = vec![0.0; src.len()];
    out.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
        for (x, o) in o.iter_mut().enumerate() {
            *o = (0..5).map(|k| K[k] * rows[at(y, k, h) * w + x]).sum();
        }
    });
    out
}

fn plane(mut cur: Vec<f32>, w: usize, h: usize, strength: f32) -> Vec<f32> {
    if strength <= 0.0 {
        return cur;
    }
    // Share of white noise that lands on each scale.
    const SCALE: [f32; 4] = [0.89, 0.20, 0.086, 0.041];
    let mut out = vec![0.0; cur.len()];
    let mut noise = 0.0;
    for (j, share) in SCALE.iter().enumerate() {
        let next = smooth(&cur, w, h, 1 << j);
        if j == 0 {
            let mut d: Vec<f32> = cur.iter().zip(&next).step_by((cur.len() / 200_000).max(1)).map(|(a, b)| (a - b).abs()).collect();
            let mid = d.len() / 2;
            noise = 1.4826 * *d.select_nth_unstable_by(mid, f32::total_cmp).1 / share;
        }
        let t = 4.0 * strength * noise * share;
        out.par_iter_mut().zip(cur.par_iter().zip(&next)).for_each(|(o, (a, b))| {
            let c = a - b;
            if c.abs() > t {
                *o += c - t * t / c;
            }
        });
        cur = next;
    }
    out.par_iter_mut().zip(&cur).for_each(|(o, r)| *o += r);
    out
}

/// `luma` and `chroma` are strengths, 0..1.
pub fn denoise(img: &Img, luma: f32, chroma: f32) -> Img {
    let (w, h) = (img.w, img.h);
    let y: Vec<f32> = img.px.par_iter().map(|p| (p[0] + p[1] + p[2]) / 3.0).collect();
    let chan: Vec<Vec<f32>> = (0..3).map(|c| plane(img.px.par_iter().zip(&y).map(|(p, y)| p[c] - y).collect(), w, h, chroma)).collect();
    let y = plane(y, w, h, luma);
    let px = (0..w * h).into_par_iter().map(|i| [0, 1, 2].map(|c| (y[i] + chan[c][i]).clamp(0.0, 1.0))).collect();
    Img { w, h, px }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowers_noise_and_keeps_stars() {
        let mut px: Vec<[f32; 3]> = (0..128u32 * 128).map(|i| [0.2 + (i.wrapping_mul(2654435761) >> 24) as f32 / 255.0 * 0.04; 3]).collect();
        px[64 * 128 + 64] = [0.9; 3];
        let out = denoise(&Img { w: 128, h: 128, px: px.clone() }, 0.8, 0.8);
        let spread = |p: &[[f32; 3]]| p[..2000].windows(2).map(|a| (a[0][0] - a[1][0]).abs()).sum::<f32>();
        assert!(spread(&out.px) < 0.4 * spread(&px));
        assert!(out.px[64 * 128 + 64][0] > 0.8);
    }
}
