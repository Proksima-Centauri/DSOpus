//! Hot pixel brush (step 3): repairs hot, cold and dead pixels and cosmic-ray / muon trails
//! where the user paints. The repair is independent of the GUI; the second half of the file is the brush tool.
use crate::{
    file_busy, i18n::tr, maskui::{self, Tool}, origin, panel, processing::Img, refresh, toast, ui, App, Doc,
};
use adw::prelude::*;
use gtk::cairo;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};

/// One brush stroke in image pixels.
#[derive(Clone)]
pub struct Stroke {
    pub pts: Vec<[f32; 2]>,
    /// Brush radius.
    pub radius: f32,
    /// Pixels averaged on each side of the point a repair samples from, 1..=3.
    pub window: usize,
}

/// Indices of the pixels whose centre lies within the brush along the stroke.
fn covered(w: usize, h: usize, s: &Stroke) -> Vec<usize> {
    let r = s.radius;
    let range = |a: f32, b: f32, n: usize| {
        ((a.min(b) - r).floor().max(0.0) as usize).min(n)..((a.max(b) + r).ceil().max(0.0) as usize).min(n)
    };
    let mut out = Vec::new();
    // A single click is a segment of length zero.
    let segments = match s.pts[..] {
        [p] => vec![(p, p)],
        _ => s.pts.windows(2).map(|p| (p[0], p[1])).collect(),
    };
    for (a, b) in segments {
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let len2 = dx * dx + dy * dy;
        for y in range(a[1], b[1], h) {
            for x in range(a[0], b[0], w) {
                let (px, py) = (x as f32 + 0.5 - a[0], y as f32 + 0.5 - a[1]);
                let t = if len2 > 0.0 { ((px * dx + py * dy) / len2).clamp(0.0, 1.0) } else { 0.0 };
                if (px - t * dx).hypot(py - t * dy) <= r {
                    out.push(y * w + x);
                }
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

// Repair: only pixels that stand out from their surroundings are rebuilt, so detail and
// grain under the brush survive. Each is interpolated between clean pixels on opposite
// sides, favouring the direction in which both sides agree (along gradients and filaments).
// Round, soft, star-like spots are left alone unless the stroke passes over their centre.

/// Flags of a pixel in the working grid.
const PAINTED: u8 = 1;
/// Part of a star next to the stroke: never changed, never used as a source.
const STAR: u8 = 2;
/// Stands out from the sky (a trail may continue beyond the brush): not used as a source.
const BRIGHT: u8 = 4;
/// Detected defect, to be rebuilt.
const BAD: u8 = 8;

/// Grid margin around the painted pixels: how far stars and trails are followed.
const MARGIN: usize = 48;
/// Longest search for a clean pixel in one direction, in steps.
const REACH: isize = 160;
/// Largest connected bright shape that is examined.
const BLOB: usize = 5000;

/// Opposite ray pairs, as exact integer steps so that linear gradients are reproduced.
const DIRECTIONS: [(isize, isize); 8] = [(1, 0), (2, 1), (1, 1), (1, 2), (0, 1), (-1, 2), (-1, 1), (-2, 1)];

/// The part of the image a stroke can read or write.
struct Grid {
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    flags: Vec<u8>,
}

impl Grid {
    fn new(img: &Img, painted: &[usize]) -> Self {
        let (mut x0, mut y0, mut x1, mut y1) = (img.w, img.h, 0, 0);
        for &i in painted {
            let (x, y) = (i % img.w, i / img.w);
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
        }
        let (x0, y0) = (x0.saturating_sub(MARGIN), y0.saturating_sub(MARGIN));
        let (w, h) = ((x1 + MARGIN + 1).min(img.w) - x0, (y1 + MARGIN + 1).min(img.h) - y0);
        let mut grid = Self { x0, y0, w, h, flags: vec![0; w * h] };
        for &i in painted {
            let k = grid.local(img, i);
            grid.flags[k] = PAINTED;
        }
        grid
    }

    fn local(&self, img: &Img, i: usize) -> usize {
        (i / img.w - self.y0) * self.w + i % img.w - self.x0
    }

    fn global(&self, img: &Img, k: usize) -> usize {
        (k / self.w + self.y0) * img.w + k % self.w + self.x0
    }

    /// Grid index of the pixel at `(dx, dy)` from grid pixel `k`, if inside.
    fn step(&self, k: usize, dx: isize, dy: isize) -> Option<usize> {
        let (x, y) = ((k % self.w) as isize + dx, (k / self.w) as isize + dy);
        (x >= 0 && y >= 0 && x < self.w as isize && y < self.h as isize).then(|| y as usize * self.w + x as usize)
    }

    fn neighbours(&self, k: usize) -> impl Iterator<Item = usize> + '_ {
        [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)].into_iter().filter_map(move |(dx, dy)| self.step(k, dx, dy))
    }
}

fn middle(v: &mut [f32]) -> f32 {
    let mid = (v.len().max(1) - 1) / 2;
    if v.is_empty() { 0.0 } else { *v.select_nth_unstable_by(mid, f32::total_cmp).1 }
}

/// Two sigmas per channel, sampled around the painted pixels: `grain` is the pixel-to-pixel
/// noise, `spread` how far pixels usually sit from their surroundings, which also counts
/// real fine structure. The medians ignore the artifacts and stars among the samples.
fn levels(img: &Img, painted: &[usize]) -> ([f32; 3], [f32; 3]) {
    let step = (painted.len() / 500).max(1);
    let mut diff: [Vec<f32>; 3] = Default::default();
    let mut off: [Vec<f32>; 3] = Default::default();
    for &i in painted.iter().step_by(step) {
        let (x, y) = (i % img.w, i / img.w);
        for yy in (y.saturating_sub(8)..(y + 9).min(img.h)).step_by(4) {
            for xx in (x.saturating_sub(8)..(x + 9).min(img.w.saturating_sub(1))).step_by(3) {
                let k = yy * img.w + xx;
                let (a, b, sky) = (img.px[k], img.px[k + 1], surroundings(img, k));
                for c in 0..3 {
                    diff[c].push((a[c] - b[c]).abs());
                    off[c].push((a[c] - sky[c]).abs());
                }
            }
        }
    }
    // Median |deviation| -> sigma; the floor covers noise-free data.
    let grain = diff.map(|mut d| (1.048 * middle(&mut d)).max(2e-5));
    let mut spread = off.map(|mut d| (1.4826 * middle(&mut d)).max(2e-5));
    (0..3).for_each(|c| spread[c] = spread[c].max(grain[c]));
    (grain, spread)
}

/// Median of two rings around pixel `i`: the local sky, unaffected by thin or small objects,
/// and equal to the pixel itself on a linear gradient.
fn surroundings(img: &Img, i: usize) -> [f32; 3] {
    const RING: [(isize, isize); 24] = [
        (8, 0), (-8, 0), (0, 8), (0, -8), (6, 6), (-6, -6), (6, -6), (-6, 6),
        (12, 5), (-12, -5), (5, 12), (-5, -12), (-5, 12), (5, -12), (-12, 5), (12, -5),
        (13, 0), (-13, 0), (0, 13), (0, -13), (9, 9), (-9, -9), (9, -9), (-9, 9),
    ];
    let (x, y) = ((i % img.w) as isize, (i / img.w) as isize);
    let inside = |x: isize, y: isize| x >= 0 && y >= 0 && x < img.w as isize && y < img.h as isize;
    let mut v = [[0.0; 24]; 3];
    let mut n = 0;
    for (dx, dy) in RING {
        // Past the border, look the other way instead.
        let (xx, yy) = if inside(x + dx, y + dy) { (x + dx, y + dy) } else { (x - dx, y - dy) };
        if inside(xx, yy) {
            let p = img.px[yy as usize * img.w + xx as usize];
            (0..3).for_each(|c| v[c][n] = p[c]);
            n += 1;
        }
    }
    [0, 1, 2].map(|c| middle(&mut v[c][..n]))
}

/// How far pixel `i` rises above its surroundings, in noise sigmas (strongest channel).
fn excess(img: &Img, i: usize, sigma: [f32; 3]) -> f32 {
    let sky = surroundings(img, i);
    (0..3).map(|c| (img.px[i][c] - sky[c]) / sigma[c]).fold(f32::MIN, f32::max)
}

/// Distance from `p` to the stroke's centre line.
fn off_line(p: [f32; 2], line: &[[f32; 2]]) -> f32 {
    let segment = |a: [f32; 2], b: [f32; 2]| {
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let len2 = dx * dx + dy * dy;
        let t = if len2 > 0.0 { (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0) } else { 0.0 };
        (p[0] - a[0] - t * dx).hypot(p[1] - a[1] - t * dy)
    };
    let first = line.first().map_or(f32::MAX, |&a| segment(a, a));
    line.windows(2).map(|s| segment(s[0], s[1])).fold(first, f32::min)
}

/// Finds bright shapes touching the stroke and marks them, telling stars from artifacts.
fn classify(img: &Img, grid: &mut Grid, painted: &[usize], sigma: [f32; 3], line: &[[f32; 2]]) {
    const THRESHOLD: f32 = 4.0;
    let seeds: Vec<usize> = painted.par_iter().copied().filter(|&i| excess(img, i, sigma) > THRESHOLD).collect();
    let mut seen = vec![false; grid.flags.len()];
    for i in seeds {
        let start = grid.local(img, i);
        if seen[start] {
            continue;
        }
        seen[start] = true;
        let mut blob = vec![(start, excess(img, i, sigma))];
        let mut n = 0;
        while n < blob.len() && blob.len() < BLOB {
            let near: Vec<usize> = grid.neighbours(blob[n].0).filter(|&k| !seen[k]).collect();
            n += 1;
            for k in near {
                let e = excess(img, grid.global(img, k), sigma);
                if e > THRESHOLD {
                    seen[k] = true;
                    blob.push((k, e));
                }
            }
        }
        blob.iter().for_each(|&(k, _)| grid.flags[k] |= BRIGHT);
        protect_stars(img, grid, &blob, sigma, line);
    }
}

/// Looks at each brightness peak of a shape separately, down to half its height, so that a
/// star whose halo merges with a trail is still recognised. `blob` = (grid index, excess).
fn protect_stars(img: &Img, grid: &mut Grid, blob: &[(usize, f32)], sigma: [f32; 3], line: &[[f32; 2]]) {
    let level: HashMap<usize, f32> = blob.iter().copied().collect();
    let mut done = HashSet::new();
    let mut peaks = blob.to_vec();
    peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (top, peak) in peaks {
        if done.contains(&top) || grid.neighbours(top).any(|n| level.get(&n).is_some_and(|&e| e > peak)) {
            continue;
        }
        let mut region = vec![top];
        let mut inside = HashSet::from([top]);
        let mut rim = HashSet::new();
        // False if it runs into something brighter: then this is only a shoulder.
        let mut own = true;
        let mut n = 0;
        while own && n < region.len() && region.len() < BLOB {
            let near: Vec<usize> = grid.neighbours(region[n]).filter(|k| !inside.contains(k)).collect();
            n += 1;
            for k in near {
                match level.get(&k) {
                    Some(&e) if e > 0.5 * peak => {
                        own &= e <= peak;
                        inside.insert(k);
                        region.push(k);
                    }
                    _ => {
                        rim.insert(k);
                    }
                }
            }
        }
        done.extend(region.iter().copied());
        if !own || region.len() < 4 || region.len() >= BLOB {
            continue;
        }
        let points: Vec<[f32; 2]> =
            region.iter().map(|&k| [(k % grid.w + grid.x0) as f32 + 0.5, (k / grid.w + grid.y0) as f32 + 0.5]).collect();
        let count = points.len() as f32;
        let centre = points.iter().fold([0.0; 2], |a, p| [a[0] + p[0] / count, a[1] + p[1] / count]);
        let (xx, yy, xy) = points.iter().fold((0.0, 0.0, 0.0), |a, p| {
            let (dx, dy) = (p[0] - centre[0], p[1] - centre[1]);
            (a.0 + dx * dx / count, a.1 + dy * dy / count, a.2 + dx * dy / count)
        });
        let (mean, spread) = ((xx + yy) / 2.0, ((xx - yy) / 2.0_f32).hypot(xy));
        // Equivalent radius of the half-height disc.
        let half = (count / std::f32::consts::PI).sqrt();
        // A star is round and falls off softly; hot pixels are sharp, trails long.
        let round = mean + spread < 2.5 * (mean - spread);
        let around = rim.iter().map(|&k| excess(img, grid.global(img, k), sigma)).sum::<f32>() / rim.len().max(1) as f32;
        let aimed = off_line(centre, line) <= (0.6 * half).max(1.0);
        if !round || around < 0.15 * peak || aimed {
            continue;
        }
        // Protect what fits a star's profile; anything brighter than that is something else.
        let width = half / 1.1774;
        let reach = (3.5 * width).ceil() as isize;
        let near: Vec<usize> = (-reach..=reach)
            .flat_map(|dy| (-reach..=reach).map(move |dx| (dx, dy)))
            .filter_map(|(dx, dy)| grid.step(top, dx, dy))
            .collect();
        for k in near {
            let i = grid.global(img, k);
            let d = ((i % img.w) as f32 + 0.5 - centre[0]).hypot((i / img.w) as f32 + 0.5 - centre[1]);
            let model = peak * (-d * d / (2.0 * width * width)).exp();
            if d <= 3.5 * width && excess(img, i, sigma) <= 1.3 * model + 4.0 {
                grid.flags[k] |= STAR;
            }
        }
    }
}

/// Value of pixel `k` interpolated from pixels without any of the `avoid` flags.
/// `r` = pixels averaged on each side of a ray end.
fn interpolate(img: &Img, grid: &Grid, k: usize, avoid: u8, sigma: [f32; 3], r: usize) -> Option<[f32; 3]> {
    let clean = |k: usize| grid.flags[k] & avoid == 0;
    // First clean pixel along a ray: (value, distance).
    let ray = |dx: isize, dy: isize| -> Option<([f32; 3], f32)> {
        for t in 1..=REACH {
            let end = grid.step(k, dx * t, dy * t)?;
            if !clean(end) {
                continue;
            }
            // Median across the ray: symmetric, so it does not shift a gradient.
            let r = r as isize;
            let mut at: Vec<usize> = vec![end];
            for o in 1..=r {
                // Pairs only, to stay centred.
                if let (Some(a), Some(b)) = (grid.step(end, -dy.signum() * o, dx.signum() * o), grid.step(end, dy.signum() * o, -dx.signum() * o)) {
                    if clean(a) && clean(b) {
                        at.extend([a, b]);
                    }
                }
            }
            let value = [0, 1, 2].map(|c| middle(&mut at.iter().map(|&k| img.px[grid.global(img, k)][c]).collect::<Vec<_>>()));
            return Some((value, t as f32 * (dx as f32).hypot(dy as f32)));
        }
        None
    };
    let (mut sum, mut total) = ([0.0f32; 3], 0.0f32);
    let (mut side, mut side_total) = ([0.0f32; 3], 0.0f32);
    for (dx, dy) in DIRECTIONS {
        match (ray(dx, dy), ray(-dx, -dy)) {
            (Some((a, da)), Some((b, db))) => {
                let step = (0..3).map(|c| ((a[c] - b[c]) / sigma[c]).powi(2)).sum::<f32>() / 3.0;
                let weight = 1.0 / ((1.0 + step) * (da + db).powi(2));
                (0..3).for_each(|c| sum[c] += weight * (a[c] * db + b[c] * da) / (da + db));
                total += weight;
            }
            // At the image border there may be only one side.
            (Some((a, d)), None) | (None, Some((a, d))) => {
                (0..3).for_each(|c| side[c] += a[c] / d);
                side_total += 1.0 / d;
            }
            (None, None) => {}
        }
    }
    if total > 0.0 {
        Some(sum.map(|v| v / total))
    } else {
        (side_total > 0.0).then(|| side.map(|v| v / side_total))
    }
}

/// Deterministic standard normal noise for pixel `i`, channel `c`.
fn grain(i: usize, c: usize) -> f32 {
    let hash = |n: u64| {
        let mut z = n.wrapping_add(0x9e3779b97f4a7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    };
    let n = (i * 3 + c) as u64 * 2;
    (-2.0 * (1.0 - hash(n)).ln()).sqrt() * (std::f32::consts::TAU * hash(n + 1)).cos()
}

/// Detects and rebuilds the defects under one stroke.
fn repair(img: &Img, s: &Stroke) -> Vec<(usize, [f32; 3])> {
    let painted = covered(img.w, img.h, s);
    if painted.is_empty() {
        return Vec::new();
    }
    let (noise, sigma) = levels(img, &painted);
    let mut grid = Grid::new(img, &painted);
    classify(img, &mut grid, &painted, sigma, &s.pts);
    let r = s.window.max(1);

    // How far each painted pixel is from what its clean surroundings predict, in sigmas.
    let open: Vec<usize> = painted.iter().map(|&i| grid.local(img, i)).filter(|&k| grid.flags[k] & STAR == 0).collect();
    let deviation: Vec<(usize, f32)> = open
        .par_iter()
        .filter_map(|&k| {
            let expected = interpolate(img, &grid, k, PAINTED | STAR | BRIGHT, sigma, r)
                .or_else(|| interpolate(img, &grid, k, PAINTED | STAR, sigma, r))?;
            let p = img.px[grid.global(img, k)];
            Some((k, (0..3).map(|c| (p[c] - expected[c]).abs() / sigma[c]).fold(0.0, f32::max)))
        })
        .collect();
    // Clear outliers, then their fainter surroundings (the wings of a trail).
    let mut faint = vec![false; grid.flags.len()];
    let mut queue = Vec::new();
    for &(k, d) in &deviation {
        faint[k] = d > 2.8;
        if d > 3.5 {
            grid.flags[k] |= BAD;
            queue.push(k);
        }
    }
    while let Some(k) = queue.pop() {
        let next: Vec<usize> = grid.neighbours(k).filter(|&n| faint[n] && grid.flags[n] & BAD == 0).collect();
        for n in next {
            grid.flags[n] |= BAD;
            queue.push(n);
        }
    }

    // Rebuild from everything clean, now including the untouched pixels under the brush.
    open.par_iter()
        .filter(|&&k| grid.flags[k] & BAD != 0)
        .filter_map(|&k| {
            let i = grid.global(img, k);
            let v = interpolate(img, &grid, k, BAD | STAR, sigma, r)?;
            // A little grain, so that the repair does not look smoother than the sky.
            Some((i, [0, 1, 2].map(|c| (v[c] + 0.7 * noise[c] * grain(i, c)).clamp(0.0, 1.0))))
        })
        .collect()
}

/// Applies the strokes in order. Pixels outside the brush are untouched.
pub fn remove(img: &Img, strokes: &[Stroke]) -> Img {
    let mut out = img.crop(0, 0, img.w, img.h);
    for s in strokes {
        // Everything is read before any pixel is written, so the order cannot matter.
        for (i, v) in repair(&out, s) {
            out.px[i] = v;
        }
    }
    out
}

// ---------------------------------------------------------------- brush tool

/// Image coordinates (pixels) under a point of the main view.
fn to_image(s: &App, d: &Doc, px: f64, py: f64) -> Option<([f32; 2], f64)> {
    let z = s.controls.borrow().as_ref().map(|c| c.zoom.value() / 100.0)?;
    let (x, y) = origin(s, d, z, s.main.width(), s.main.height());
    Some(([((px - x) / z) as f32, ((py - y) / z) as f32], z))
}

/// Applies the waiting strokes in the background; strokes painted meanwhile wait their turn.
fn flush(s: &App) {
    if s.hot_busy.get() || s.hot_queue.borrow().is_empty() {
        return;
    }
    let Some(d) = s.doc.borrow().clone() else { return };
    let strokes = std::mem::take(&mut *s.hot_queue.borrow_mut());
    s.hot_busy.set(true);
    file_busy(s, true);
    let s = s.clone();
    ui::background(
        move || crate::retouched(&d, remove(&d.full, &strokes)),
        move |new| {
            file_busy(&s, false);
            s.hot_busy.set(false);
            // Unlike other edits: same view, star, crop frame and stretch.
            *s.doc.borrow_mut() = Some(std::sync::Arc::new(new));
            crate::clear_masks(&s);
            s.sent.set(None);
            refresh(&s);
            flush(&s);
        },
    );
}

/// The controls in step 3.
pub fn build(s: &App, page: &gtk::Box) {
    let g = ui::group(page, "Hot pixel brush");
    g.set_description(Some(
        tr("Paint over hot, cold or dead pixels and cosmic-ray trails to rebuild them from their surroundings. \
         Stars beside the stroke are kept; paint over a spot’s centre to remove it. Changes the working image. \
         Esc leaves the tool."),
    ));
    g.add(&s.hot_toggle);
    let (size, _) = ui::slider(&g, "Brush size (px)", (3.0, 100.0, s.hot_size.get() as f64), 0, || {});
    let (window, _) = ui::slider(&g, "Sample radius (px)", (1.0, 3.0, s.hot_window.get() as f64), 0, || {});
    let st = s.clone();
    size.connect_value_changed(move |a| {
        st.hot_size.set(a.value() as f32);
        st.main.queue_draw();
    });
    let st = s.clone();
    window.connect_value_changed(move |a| st.hot_window.set(a.value().round() as usize));
    let st = s.clone();
    s.hot_toggle.connect_toggled(move |b| {
        if b.is_active() {
            maskui::set_tool(&st, Tool::HotPixel);
            panel::suggest(&st, panel::STAR);
        } else if st.mask_tool.get() == Tool::HotPixel {
            maskui::set_tool(&st, Tool::None);
        }
    });
}

/// Painting on the main image, and the brush outline that follows the pointer.
pub fn gesture(s: &App) {
    let drag = gtk::GestureDrag::new();
    let st = s.clone();
    drag.connect_drag_begin(move |_, px, py| {
        st.hot_path.borrow_mut().clear();
        if st.mask_tool.get() != Tool::HotPixel {
            return;
        }
        let Some(d) = st.doc.borrow().clone() else { return };
        // Another edit (GraXpert, crop, …) may change the image under the stroke.
        if st.editing.get() && !st.hot_busy.get() {
            return toast(&st, tr("Wait until processing has finished"));
        }
        let Some((p, _)) = to_image(&st, &d, px, py) else { return };
        if p[0] >= 0.0 && p[1] >= 0.0 && p[0] < d.full.w as f32 && p[1] < d.full.h as f32 {
            st.hot_path.borrow_mut().push(p);
            st.main.queue_draw();
        }
    });
    let st = s.clone();
    drag.connect_drag_update(move |g, dx, dy| {
        let Some(d) = st.doc.borrow().clone() else { return };
        let Some((x, y)) = g.start_point() else { return };
        st.cursor.set(Some((x + dx, y + dy)));
        if let Some((p, _)) = to_image(&st, &d, x + dx, y + dy).filter(|_| !st.hot_path.borrow().is_empty()) {
            st.hot_path.borrow_mut().push(p);
        }
        st.main.queue_draw();
    });
    let st = s.clone();
    drag.connect_drag_end(move |_, _, _| {
        let pts = std::mem::take(&mut *st.hot_path.borrow_mut());
        let Some(&last) = pts.last() else { return };
        let stroke = Stroke { pts, radius: st.hot_size.get() / 2.0, window: st.hot_window.get() };
        st.hot_queue.borrow_mut().push(stroke);
        // The Star Inspector shows the painted spot at full resolution.
        st.star.set((last[0] as f64, last[1] as f64));
        st.main.queue_draw();
        flush(&st);
    });
    s.main.add_controller(drag);

    let motion = gtk::EventControllerMotion::new();
    let st = s.clone();
    motion.connect_motion(move |_, x, y| {
        st.cursor.set(Some((x, y)));
        if st.mask_tool.get() == Tool::HotPixel {
            st.main.queue_draw();
        }
    });
    let st = s.clone();
    motion.connect_leave(move |_| {
        st.cursor.set(None);
        st.main.queue_draw();
    });
    s.main.add_controller(motion);
}

/// Stroke in progress and brush outline; `(x, y)` = image origin on screen, `z` = zoom.
pub fn draw(s: &App, cr: &cairo::Context, x: f64, y: f64, z: f64) {
    if s.mask_tool.get() != Tool::HotPixel {
        return;
    }
    let radius = s.hot_size.get() as f64 / 2.0 * z;
    let path = s.hot_path.borrow();
    if !path.is_empty() {
        cr.set_source_rgba(1.0, 0.3, 0.3, 0.45);
        cr.set_line_width(2.0 * radius);
        cr.set_line_cap(cairo::LineCap::Round);
        cr.set_line_join(cairo::LineJoin::Round);
        for p in path.iter().take(1).chain(path.iter()) {
            cr.line_to(x + p[0] as f64 * z, y + p[1] as f64 * z);
        }
        let _ = cr.stroke();
    }
    if let Some((cx, cy)) = s.cursor.get() {
        // Dark under light, so the outline shows on any background.
        for (width, shade) in [(3.0, 0.0), (1.0, 1.0)] {
            cr.set_source_rgb(shade, shade, shade);
            cr.set_line_width(width);
            cr.arc(cx, cy, radius.max(2.0), 0.0, std::f64::consts::TAU);
            let _ = cr.stroke();
        }
    }
}
