//! Star-aware corrections: halo reduction, corner star shape, radial lens distortion.
use crate::processing::Img;
use rayon::prelude::*;

struct Star {
    x: f32,
    y: f32,
    radius: f32,
    peak: f32,
    /// Sigma along the long and short axes (px), and the long axis direction.
    long: f32,
    short: f32,
    axis: (f32, f32),
}

fn median(v: &mut [f32]) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    let mid = v.len() / 2;
    *v.select_nth_unstable_by(mid, f32::total_cmp).1
}

/// Connected bright blobs above the local (per tile) background.
fn stars(img: &Img) -> Vec<Star> {
    let (w, h) = (img.w, img.h);
    let lum: Vec<f32> = img.px.par_iter().map(|p| p[0].max(p[1]).max(p[2])).collect();
    const T: usize = 64;
    let tw = w.div_ceil(T);
    let tiles: Vec<(f32, f32)> = (0..tw * h.div_ceil(T))
        .into_par_iter()
        .map(|i| {
            let (tx, ty) = (i % tw * T, i / tw * T);
            let mut v: Vec<f32> = (ty..(ty + T).min(h))
                .step_by(3)
                .flat_map(|y| (tx..(tx + T).min(w)).step_by(3).map(move |x| y * w + x))
                .map(|k| lum[k])
                .collect();
            let med = median(&mut v);
            v.iter_mut().for_each(|x| *x = (*x - med).abs());
            (med, med + (12.0 * median(&mut v)).max(0.05))
        })
        .collect();
    let tile = |i: usize| tiles[i / w / T * tw + i % w / T];
    let limit = (w.max(h) / 25).pow(2).max(3000);
    let mut seen = vec![false; w * h];
    let mut found = Vec::new();
    for start in 0..w * h {
        if seen[start] || lum[start] <= tile(start).1 {
            continue;
        }
        let mut blob = vec![start];
        seen[start] = true;
        let mut n = 0;
        while n < blob.len() {
            let (x, y) = (blob[n] % w, blob[n] / w);
            n += 1;
            for (nx, ny) in [(x.wrapping_sub(1), y), (x + 1, y), (x, y.wrapping_sub(1)), (x, y + 1)] {
                if nx < w && ny < h && !seen[ny * w + nx] && lum[ny * w + nx] > tile(start).1 {
                    seen[ny * w + nx] = true;
                    blob.push(ny * w + nx);
                }
            }
        }
        if blob.len() < 4 || blob.len() > limit {
            continue;
        }
        let bg = tile(start).0;
        let peak = blob.iter().map(|&i| lum[i]).fold(0.0, f32::max);
        // Shape from the part above 20 % of the peak, so halos do not count.
        let core: Vec<(f32, f32)> = blob.iter().filter(|&&i| lum[i] - bg > 0.2 * (peak - bg)).map(|&i| ((i % w) as f32, (i / w) as f32)).collect();
        let k = core.len() as f32;
        let (x, y) = core.iter().fold((0.0, 0.0), |a, p| (a.0 + p.0 / k, a.1 + p.1 / k));
        let (xx, yy, xy) = core.iter().fold((0.0, 0.0, 0.0), |a, p| {
            let (dx, dy) = (p.0 - x, p.1 - y);
            (a.0 + dx * dx / k, a.1 + dy * dy / k, a.2 + dx * dy / k)
        });
        let (mean, diff) = ((xx + yy) / 2.0, ((xx - yy) / 2.0).hypot(xy));
        let (a, b) = ((mean + diff).sqrt(), (mean - diff).max(0.0).sqrt());
        let angle = 0.5 * (2.0 * xy).atan2(xx - yy);
        // Very thin blobs are trails or edges, not stars.
        if b * 4.0 < a {
            continue;
        }
        found.push(Star { x, y, radius: (k / std::f32::consts::PI).sqrt(), peak, long: a, short: b, axis: (angle.cos(), angle.sin()) });
    }
    found
}

/// Pixel indices and distances within `r` of a star.
fn disc(img: &Img, s: &Star, r: f32) -> impl Iterator<Item = (usize, f32)> {
    let (w, x, y) = (img.w, s.x, s.y);
    let range = |c: f32, n: usize| (c - r).max(0.0) as usize..((c + r) as usize + 1).min(n);
    let xs = range(x, w);
    range(y, img.h)
        .flat_map(move |py| xs.clone().map(move |px| (py * w + px, (px as f32 - x).hypot(py as f32 - y))))
        .filter(move |p| p.1 <= r)
}

/// Subtracts the azimuthal median glow around bright stars. `size` = halo radius in core radii.
pub fn reduce_halos(img: &Img, strength: f32, size: f32) -> Img {
    let mut px = img.px.clone();
    let mut list = stars(img);
    list.retain(|s| s.radius >= 2.0 && s.peak > 0.25);
    list.sort_by(|a, b| b.peak.total_cmp(&a.peak).then(b.radius.total_cmp(&a.radius)));
    for s in list.iter().take(3000) {
        let r0 = s.radius * 1.2;
        let end = r0 * size;
        let mut rings = vec![Vec::new(); (end - r0) as usize + 5];
        for (i, d) in disc(img, s, end + 3.0).filter(|p| p.1 >= r0) {
            rings[((d - r0) as usize).min((end - r0) as usize + 4)].push(i);
        }
        for c in 0..3 {
            let prof: Vec<f32> = rings.iter().map(|r| median(&mut r.iter().map(|&i| img.px[i][c]).collect::<Vec<_>>())).collect();
            let mut outer: Vec<f32> = prof[prof.len() - 4..].to_vec();
            let bg = median(&mut outer);
            for (n, ring) in rings.iter().enumerate() {
                let d = r0 + n as f32;
                let fade = ((d - r0 + 1.0) / 3.0).min((end - d) / (0.3 * (end - r0)).max(1.0)).clamp(0.0, 1.0);
                let sub = (prof[n] - bg).max(0.0) * strength * fade;
                for &i in ring {
                    // Never darker than the surrounding sky, and never subtracted twice.
                    px[i][c] = px[i][c].min((img.px[i][c] - sub).max(bg.min(img.px[i][c])));
                }
            }
        }
    }
    Img { w: img.w, h: img.h, px }
}

fn sample(img: &Img, x: f32, y: f32) -> [f32; 3] {
    let (x, y) = (x.clamp(0.0, (img.w - 1) as f32), y.clamp(0.0, (img.h - 1) as f32));
    let (x0, y0) = (x as usize, y as usize);
    let (x1, y1) = ((x0 + 1).min(img.w - 1), (y0 + 1).min(img.h - 1));
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let at = |x: usize, y: usize| img.px[y * img.w + x];
    [0, 1, 2].map(|c| {
        (at(x0, y0)[c] * (1.0 - fx) + at(x1, y0)[c] * fx) * (1.0 - fy) + (at(x0, y1)[c] * (1.0 - fx) + at(x1, y1)[c] * fx) * fy
    })
}

/// Rounds elongated stars away from the centre by squeezing each one along its long axis.
/// The squeeze eases back to nothing around the star, so the centre value is preserved.
fn round_corners(img: &Img, amount: f32) -> Img {
    let mut px = img.px.clone();
    let (cx, cy) = (img.w as f32 / 2.0, img.h as f32 / 2.0);
    for s in stars(img) {
        let weight = amount * (((s.x - cx).hypot(s.y - cy) / cx.hypot(cy) - 0.3) / 0.4).clamp(0.0, 1.0);
        let squeeze = (s.long / s.short.max(0.5) - 1.0).clamp(0.0, 1.5) * weight;
        if squeeze < 0.1 {
            continue;
        }
        let inner = 2.6 * s.long;
        let outer = inner * (1.5 + squeeze);
        let across = 2.0 * s.short + 1.0;
        for (i, _) in disc(img, &s, outer) {
            let (dx, dy) = ((i % img.w) as f32 - s.x, (i / img.w) as f32 - s.y);
            let u = dx * s.axis.0 + dy * s.axis.1;
            let v = dy * s.axis.0 - dx * s.axis.1;
            let k = squeeze * (2.0 - v.abs() / across).clamp(0.0, 1.0);
            let d = u.abs();
            if k <= 0.0 || d >= outer {
                continue;
            }
            let from = if d <= inner {
                d * (1.0 + k)
            } else {
                inner * (1.0 + k) + (d - inner) * (outer - inner * (1.0 + k)) / (outer - inner)
            };
            let shift = from.copysign(u) - u;
            px[i] = sample(img, s.x + dx + s.axis.0 * shift, s.y + dy + s.axis.1 * shift);
        }
    }
    Img { w: img.w, h: img.h, px }
}

/// `distortion` > 0 fixes pincushion, < 0 barrel (fraction at the corners); `corners` 0..1.
pub fn correct(img: &Img, distortion: f32, corners: f32) -> Img {
    let img = round_corners(img, corners);
    if distortion == 0.0 {
        return img;
    }
    let (w, h) = (img.w, img.h);
    let (cx, cy) = ((w - 1) as f32 / 2.0, (h - 1) as f32 / 2.0);
    let r2 = (cx * cx + cy * cy).max(1.0);
    let px = (0..w * h).into_par_iter().map(|i| {
        let (dx, dy) = ((i % w) as f32 - cx, (i / w) as f32 - cy);
        // Normalised so that no pixel is sampled from outside the frame.
        let k = (1.0 + distortion * (dx * dx + dy * dy) / r2) / (1.0 + distortion.max(0.0));
        sample(&img, cx + dx * k, cy + dy * k)
    }).collect();
    Img { w, h, px }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scene(f: impl Fn(f32, f32) -> f32) -> Img {
        Img { w: 200, h: 200, px: (0..40_000).map(|i| [f((i % 200) as f32, (i / 200) as f32).clamp(0.05, 1.0); 3]).collect() }
    }

    #[test]
    fn halo_is_reduced_core_kept() {
        let img = scene(|x, y| {
            let d = (x - 100.0).hypot(y - 100.0);
            if d < 5.0 { 0.9 } else if d < 14.0 { 0.2 } else { 0.05 }
        });
        let out = reduce_halos(&img, 1.0, 4.0);
        assert!(out.px[100 * 200 + 110][0] < 0.1 && out.px[100 * 200 + 100][0] > 0.89);
    }

    #[test]
    fn elongated_corner_star_gets_shorter() {
        let img = scene(|x, y| 0.9 * (-((x - 25.0) / 6.0).powi(2) - ((y - 25.0) / 2.5).powi(2)).exp());
        let out = correct(&img, 0.0, 1.0);
        let width = |i: &Img| (0..60).filter(|x| i.px[25 * 200 + x][0] > 0.3).count();
        assert!(width(&out) < width(&img), "{} {}", width(&out), width(&img));
        assert!(out.px[25 * 200 + 25][0] > 0.7);
    }
}
