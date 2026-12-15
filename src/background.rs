//! Built-in background extraction and colour calibration (no external tools).
//! Background: tile medians fitted by a 2-D polynomial, rejecting tiles that hold objects.
//! Colour: equal background level in all channels, then R and B scaled so that the
//! median unsaturated star is neutral. Meant for linear data; not photometric calibration.
use crate::{i18n::tr, processing::Img};
use rayon::prelude::*;

fn median(v: &mut [f32]) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    let mid = v.len() / 2;
    *v.select_nth_unstable_by(mid, f32::total_cmp).1
}

fn empty(p: &[f32; 3]) -> bool {
    p.iter().all(|v| *v <= 1e-5)
}

fn basis(x: f32, y: f32, degree: usize) -> Vec<f64> {
    (0..=degree).flat_map(|d| (0..=d).map(move |j| (x as f64).powi((d - j) as i32) * (y as f64).powi(j as i32))).collect()
}

/// Least squares through the normal equations (Gauss-Jordan with pivoting).
fn solve(rows: &[(Vec<f64>, f64)], n: usize) -> Option<Vec<f64>> {
    let mut m = vec![vec![0.0; n + 1]; n];
    for (b, v) in rows {
        for i in 0..n {
            for j in 0..n {
                m[i][j] += b[i] * b[j];
            }
            m[i][n] += b[i] * v;
        }
    }
    for col in 0..n {
        let p = (col..n).max_by(|&a, &b| m[a][col].abs().total_cmp(&m[b][col].abs()))?;
        m.swap(col, p);
        if m[col][col].abs() < 1e-12 {
            return None;
        }
        let pivot = m[col].clone();
        for (r, row) in m.iter_mut().enumerate() {
            if r != col {
                let f = row[col] / pivot[col];
                row.iter_mut().zip(&pivot).for_each(|(a, b)| *a -= f * b);
            }
        }
    }
    Some((0..n).map(|i| m[i][n] / m[i][i]).collect())
}

/// Polynomial through the samples, iteratively dropping outliers (bright ones sooner).
fn fit(samples: &[(f32, f32, f32)], degree: usize) -> Option<Vec<f64>> {
    let n = basis(0.0, 0.0, degree).len();
    let all: Vec<(Vec<f64>, f64)> = samples.iter().map(|&(x, y, v)| (basis(x, y, degree), v as f64)).collect();
    let mut used = all.clone();
    let mut coef = solve(&used, n)?;
    for _ in 0..8 {
        let res = |r: &(Vec<f64>, f64)| r.1 - r.0.iter().zip(&coef).map(|(a, b)| a * b).sum::<f64>();
        let mut abs: Vec<f32> = used.iter().map(|r| res(r).abs() as f32).collect();
        let sigma = (1.4826 * median(&mut abs) as f64).max(1e-6);
        let keep: Vec<_> = all.iter().filter(|r| (-3.0 * sigma..=2.0 * sigma).contains(&res(r))).cloned().collect();
        if keep.len() < 2 * n {
            break;
        }
        used = keep;
        coef = solve(&used, n)?;
    }
    Some(coef)
}

pub fn extract(img: &Img, degree: usize, calibrate: bool) -> Result<Img, String> {
    let (w, h) = (img.w, img.h);
    let tile = (w.max(h) / 20).max(8);
    let norm = |v: f32, n: usize| 2.0 * v / n as f32 - 1.0;
    let mut samples: [Vec<(f32, f32, f32)>; 3] = Default::default();
    let mut noise = Vec::new();
    for ty in (0..h).step_by(tile) {
        for tx in (0..w).step_by(tile) {
            let (x1, y1) = ((tx + tile).min(w), (ty + tile).min(h));
            let step = (tile / 24).max(1);
            let px: Vec<&[f32; 3]> = (ty..y1)
                .step_by(step)
                .flat_map(|y| (tx..x1).step_by(step).map(move |x| &img.px[y * w + x]))
                .filter(|p| !empty(p))
                .collect();
            if px.len() < 16 {
                continue;
            }
            let (x, y) = (norm((tx + x1) as f32 / 2.0, w), norm((ty + y1) as f32 / 2.0, h));
            for c in 0..3 {
                let mut v: Vec<f32> = px.iter().map(|p| p[c]).collect();
                let med = median(&mut v);
                samples[c].push((x, y, med));
                if c == 1 {
                    let mut dev: Vec<f32> = v.iter().map(|v| (v - med).abs()).collect();
                    noise.push(1.4826 * median(&mut dev));
                }
            }
        }
    }
    let failed = || tr("Background extraction: too little image area to fit a model").to_owned();
    let mut coef = Vec::new();
    for s in &samples {
        coef.push(fit(s, degree).ok_or_else(failed)?);
    }
    let sigma = median(&mut noise).max(1e-6);
    let model = |c: usize, x: usize, y: usize| -> f32 {
        basis(norm(x as f32 + 0.5, w), norm(y as f32 + 0.5, h), degree).iter().zip(&coef[c]).map(|(a, b)| a * b).sum::<f64>() as f32
    };
    // The level each channel had on average stays as a pedestal, so the noise is not clipped.
    let mut level = [0, 1, 2].map(|c| {
        let mut v: Vec<f32> = samples[c].iter().map(|s| s.2).collect();
        median(&mut v).max(3.0 * sigma)
    });
    let mut gain = [1.0f32; 3];
    if calibrate {
        level = [level[1]; 3];
        let flux = |x: usize, y: usize| [0, 1, 2].map(|c| img.px[y * w + x][c] - model(c, x, y));
        let lum = |x: usize, y: usize| img.px[y * w + x].iter().sum::<f32>();
        // Unsaturated local maxima well above the noise are taken as stars.
        let ratios: Vec<(f32, f32)> = (2..h.saturating_sub(2))
            .into_par_iter()
            .flat_map_iter(|y| {
                (2..w.saturating_sub(2)).filter_map(move |x| {
                    let l = lum(x, y);
                    let peak = (y - 1..=y + 1).all(|yy| (x - 1..=x + 1).all(|xx| lum(xx, yy) <= l));
                    if !peak || img.px[y * w + x].iter().any(|v| *v > 0.9) || flux(x, y)[1] < 8.0 * sigma {
                        return None;
                    }
                    let mut sum = [0.0f32; 3];
                    for yy in y - 1..=y + 1 {
                        for xx in x - 1..=x + 1 {
                            let f = flux(xx, yy);
                            (0..3).for_each(|c| sum[c] += f[c]);
                        }
                    }
                    (sum.iter().all(|v| *v > 0.0)).then(|| (sum[0] / sum[1], sum[2] / sum[1]))
                })
            })
            .collect();
        if ratios.len() >= 20 {
            let (mut r, mut b): (Vec<f32>, Vec<f32>) = ratios.into_iter().unzip();
            gain = [(1.0 / median(&mut r)).clamp(0.4, 2.5), 1.0, (1.0 / median(&mut b)).clamp(0.4, 2.5)];
        }
    }
    let mut out = img.px.clone();
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, p) in row.iter_mut().enumerate() {
            if !empty(p) {
                *p = [0, 1, 2].map(|c| ((p[c] - model(c, x, y)) * gain[c] + level[c]).clamp(0.0, 1.0));
            }
        }
    });
    Ok(Img { w, h, px: out })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn removes_gradient_and_neutralises_colour() {
        let (w, h) = (400, 300);
        let mut px: Vec<[f32; 3]> = (0..w * h)
            .map(|i| {
                let g = (i % w) as f32 / w as f32 * 0.1;
                [0.2 + g, 0.1 + g * 0.5, 0.15 + g * 0.2]
            })
            .collect();
        // Stars with a red cast.
        for y in (10..h - 10).step_by(30) {
            for x in (10..w - 10).step_by(30) {
                px[y * w + x][0] += 0.45;
                px[y * w + x][1] += 0.3;
                px[y * w + x][2] += 0.3;
            }
        }
        let out = extract(&Img { w, h, px }, 1, true).unwrap();
        let (a, b) = (out.px[5 * w + 5], out.px[5 * w + w - 5]);
        assert!((a[0] - b[0]).abs() < 0.005 && (a[0] - a[1]).abs() < 0.005 && (a[2] - a[1]).abs() < 0.005, "{a:?} {b:?}");
        let s = out.px[40 * w + 40];
        assert!((s[0] - s[1]).abs() < 0.01, "{s:?}");
    }
}
