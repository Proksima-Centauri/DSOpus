//! Refine catalog positions against compact peaks in the solved source image.
//! Unmatched and out-of-frame stars retain their WCS positions.
use crate::plate_solver::ProjectedGaiaStar;
use image::GrayImage;
use std::collections::HashSet;

fn median(values: &mut [f64]) -> f64 {
    let n = values.len();
    if n == 0 {
        return 0.0;
    }
    *values.select_nth_unstable_by(n / 2, f64::total_cmp).1
}

fn peak_centroid(image: &GrayImage, pixel: [f64; 2]) -> Option<([f64; 2], (u32, u32))> {
    let (w, h) = image.dimensions();
    let [x, y] = pixel;
    if !x.is_finite()
        || !y.is_finite()
        || x < 5.0
        || y < 5.0
        || x >= f64::from(w) - 5.0
        || y >= f64::from(h) - 5.0
    {
        return None;
    }
    let (cx, cy) = (x.round() as i32, y.round() as i32);
    let sample = |xx: i32, yy: i32| f64::from(image.get_pixel(xx as u32, yy as u32)[0]);
    let mut ring = Vec::new();
    for dy in -4..=4 {
        for dx in -4..=4 {
            if dx * dx + dy * dy >= 12 && dx * dx + dy * dy <= 20 {
                ring.push(sample(cx + dx, cy + dy));
            }
        }
    }
    let background = median(&mut ring);
    let mut deviations: Vec<_> = ring.iter().map(|v| (v - background).abs()).collect();
    let sigma = 1.4826 * median(&mut deviations);
    let threshold = background + (3.0 * sigma).max(3.0);
    let mut best = None;
    let mut best_score = 0.0;
    for py in cy - 3..=cy + 3 {
        for px in cx - 3..=cx + 3 {
            let distance2 = (f64::from(px) - x).powi(2) + (f64::from(py) - y).powi(2);
            if distance2 > 12.25 {
                continue;
            }
            let value = sample(px, py);
            if value <= threshold {
                continue;
            }
            let local_max = (-1..=1).all(|dy| (-1..=1).all(|dx| sample(px + dx, py + dy) <= value));
            if !local_max {
                continue;
            }
            let score = (value - background) / (1.0 + distance2);
            if score > best_score {
                best_score = score;
                best = Some((px, py));
            }
        }
    }
    let (px, py) = best?;
    let floor = background + (1.5 * sigma).max(1.0);
    let (mut sum, mut sx, mut sy) = (0.0, 0.0, 0.0);
    for dy in -2..=2 {
        for dx in -2..=2 {
            if dx * dx + dy * dy > 6 {
                continue;
            }
            let weight = (sample(px + dx, py + dy) - floor).max(0.0);
            sum += weight;
            sx += weight * f64::from(px + dx);
            sy += weight * f64::from(py + dy);
        }
    }
    if sum <= 0.0 {
        return None;
    }
    let refined = [sx / sum, sy / sum];
    if (refined[0] - x).hypot(refined[1] - y) > 4.0 {
        return None;
    }
    Some((refined, (px as u32, py as u32)))
}

pub fn refine(stars: &mut [ProjectedGaiaStar], image: &GrayImage) {
    let mut matches: Vec<_> = stars
        .iter()
        .enumerate()
        .filter(|(_, s)| s.inside_original_image)
        .filter_map(|(i, s)| {
            let (p, peak) = peak_centroid(image, s.pixel)?;
            let shift = (p[0] - s.pixel[0]).hypot(p[1] - s.pixel[1]);
            Some((shift, i, p, peak))
        })
        .collect();
    matches.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut used = HashSet::new();
    for (_, i, p, peak) in matches {
        if used.insert(peak) {
            stars[i].pixel = p;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn centroid_tracks_image_peak() {
        let mut image = GrayImage::from_pixel(32, 32, image::Luma([20]));
        image.put_pixel(15, 13, image::Luma([200]));
        image.put_pixel(16, 13, image::Luma([110]));
        let (p, _) = peak_centroid(&image, [14.5, 13.2]).unwrap();
        assert!(p[0] > 15.0 && p[0] < 15.5);
        assert!((p[1] - 13.0).abs() < 1e-8);
        assert!(peak_centroid(&image, [1.0, 1.0]).is_none());
    }
}
