//! Regression tests for Texture, Clarity, Dehaze, stretching and the watermark. They go
//! through the same load / preview / export functions as the app.
use crate::{
    analyzer::{self, Options},
    bake_stretch, crop_margin, develop::{develop, Dev, Scene},
    export_image, hotpixel::{self, Stroke}, io, load_doc, local, local_contrast, make_doc, mask,
    processing::{Img, Params, Stretch},
    preview_frame, render, retouched, steps, watermark::{self, Watermark},
    Channel, Doc, Key, PROXY,
};
use std::sync::{atomic::{AtomicUsize, Ordering}, Mutex};

// ------------------------------------------------------------------------- helpers

fn img(w: usize, h: usize, f: impl Fn(usize, usize) -> f32) -> Img {
    Img { w, h, px: (0..w * h).map(|i| [f(i % w, i / w).clamp(0.0, 1.0); 3]).collect() }
}

fn copy(i: &Img) -> Img {
    i.crop(0, 0, i.w, i.h)
}

/// Deterministic noise in -0.5..0.5.
fn noise(i: usize) -> f32 {
    ((i as u32).wrapping_mul(2654435761) >> 16) as f32 / 65535.0 - 0.5
}

/// Sky with a smooth "nebula", fine structure and a few stars.
fn sky(w: usize, h: usize) -> Img {
    img(w, h, |x, y| {
        let blob = 0.3 * (-(((x as f32 - w as f32 * 0.6) / (w as f32 * 0.12)).powi(2)
            + ((y as f32 - h as f32 * 0.5) / (h as f32 * 0.18)).powi(2))).exp();
        let fine = 0.03 * ((x as f32 * 0.9).sin() * (y as f32 * 0.9).sin());
        let star = if (x % 97).abs_diff(48) < 3 && (y % 89).abs_diff(44) < 3 { 0.7 } else { 0.0 };
        0.2 + blob + fine + star
    })
}

/// Writes a 32-bit TIFF and opens it like the app does.
fn doc(source: &Img) -> Doc {
    static N: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!("dsopus-test-{}-{}.tif", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    let buf: Vec<f32> = source.px.iter().flatten().copied().collect();
    image::Rgb32FImage::from_raw(source.w as u32, source.h as u32, buf).unwrap().save(&path).unwrap();
    let d = load_doc(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    d
}

/// Every effect neutral, no stars processing.
fn key(dev: Dev) -> Key {
    let p = Params { magenta: 0.0, blue: 0.0, red: 0.0, stars_only: false, ..Default::default() };
    (p, Channel::Rgb, false, false, true, dev, 0, mask::Overlay::default(), false, 0)
}

fn export(d: &Doc, dev: Dev, wm: &Watermark) -> Img {
    export_image(d, &key(dev), Stretch::default(), &mask::Bank::default(), &Mutex::default(), wm)
}

fn develop_whole(i: &Img, dev: &Dev) -> Img {
    develop(i, Stretch::default(), dev, &Default::default(), Scene { factor: 1, sample: i, noise: None })
}

fn mean_diff(a: &Img, b: &Img) -> f32 {
    assert_eq!((a.w, a.h), (b.w, b.h));
    a.px.iter().zip(&b.px).map(|(a, b)| (a[1] - b[1]).abs()).sum::<f32>() / a.px.len() as f32
}

fn median(i: &Img, c: usize) -> f32 {
    let mut v: Vec<f32> = i.px.iter().map(|p| p[c]).collect();
    v.sort_by(f32::total_cmp);
    v[v.len() / 2]
}

/// Peak-to-peak of the green channel over a run of pixels on one row.
fn swing(i: &Img, y: usize, xs: std::ops::Range<usize>) -> f32 {
    let v: Vec<f32> = xs.map(|x| i.px[y * i.w + x][1]).collect();
    v.iter().copied().fold(0.0, f32::max) - v.iter().copied().fold(1.0, f32::min)
}

const EFFECTS: [(usize, fn(f32) -> Dev); 3] = [
    (mask::TEXTURE, |v| Dev { texture: v, ..Default::default() }),
    (mask::CLARITY, |v| Dev { clarity: v, ..Default::default() }),
    (mask::DEHAZE, |v| Dev { dehaze: v, ..Default::default() }),
];

// ------------------------------------------------------------------------- local effects

#[test]
fn sliders_follow_the_mask_slot_order() {
    let names: Vec<&str> = steps::SLIDERS.iter().map(|s| s.0).collect();
    assert_eq!(names, mask::SLOT_NAMES[..names.len()]);
    assert_eq!(names.len(), mask::LEVELS);
    assert_eq!([names[mask::TEXTURE], names[mask::CLARITY], names[mask::DEHAZE]], ["Texture", "Clarity", "Dehaze"]);
}

#[test]
fn each_effect_reaches_the_exported_file() {
    let d = doc(&sky(320, 240));
    let neutral = export(&d, Dev::default(), &Watermark::default());
    for (slot, dev) in EFFECTS {
        for amount in [-1.0, 1.0] {
            let out = export(&d, dev(amount), &Watermark::default());
            assert!(mean_diff(&neutral, &out) > 0.002, "{} {amount} did nothing", mask::SLOT_NAMES[slot]);
            assert!(out.px.iter().flatten().all(|v| (0.0..=1.0).contains(v)));
        }
        assert_eq!(mean_diff(&neutral, &export(&d, dev(0.0), &Watermark::default())), 0.0);
    }
}

#[test]
fn a_mask_limits_each_effect_to_its_area() {
    let source = sky(200, 120);
    let left: Vec<u8> = (0..200 * 120).map(|i| if i % 200 < 100 { 255 } else { 0 }).collect();
    for (slot, dev) in EFFECTS {
        let mut masks: [Option<mask::View>; mask::SLOTS] = Default::default();
        masks[slot] = Some(mask::View { data: &left, stride: 200, x0: 0, y0: 0 });
        let out = develop(&source, Stretch::default(), &dev(1.0), &masks, Scene { factor: 1, sample: &source, noise: None });
        let changed = |right: bool| (0..source.px.len()).filter(|i| (i % 200 >= 100) == right)
            .filter(|&i| (out.px[i][1] - source.px[i][1]).abs() > 1e-4).count();
        assert!(changed(false) > 100, "{}", mask::SLOT_NAMES[slot]);
        assert_eq!(changed(true), 0, "{}", mask::SLOT_NAMES[slot]);
    }
}

#[test]
fn texture_changes_fine_detail_but_not_flat_areas() {
    // Stripes with a period of 6 px: inside the texture band.
    let stripes = img(128, 64, |x, _| 0.4 + 0.05 * (x as f32 * std::f32::consts::TAU / 6.0).sin());
    let at = |a: f32| swing(&develop_whole(&stripes, &EFFECTS[0].1(a)), 32, 40..88);
    let base = swing(&stripes, 32, 40..88);
    assert!(at(1.0) > 1.3 * base && at(-1.0) < 0.7 * base, "{} {base} {}", at(-1.0), at(1.0));
    let flat = img(64, 64, |_, _| 0.4);
    assert!(mean_diff(&flat, &develop_whole(&flat, &EFFECTS[0].1(1.0))) < 1e-5);
}

#[test]
fn clarity_raises_midtone_contrast_without_star_halos() {
    let waves = img(400, 100, |x, _| 0.4 + 0.08 * (x as f32 * std::f32::consts::TAU / 100.0).sin());
    let out = develop_whole(&waves, &EFFECTS[1].1(1.0));
    assert!(swing(&out, 50, 100..300) > 1.15 * swing(&waves, 50, 100..300));
    // A large saturated star on a flat sky: the ring around it must not go dark.
    let star = img(256, 256, |x, y| if (x as f32 - 128.0).hypot(y as f32 - 128.0) < 15.0 { 1.0 } else { 0.25 });
    let out = develop_whole(&star, &EFFECTS[1].1(1.0));
    for x in 145..256 {
        assert!(out.px[128 * 256 + x][1] > 0.21, "dark halo at {x}: {}", out.px[128 * 256 + x][1]);
    }
}

#[test]
fn dehaze_removes_sky_glow_and_keeps_stars() {
    let source = sky(320, 240);
    let out = develop_whole(&source, &EFFECTS[2].1(0.8));
    assert!(median(&out, 1) < 0.6 * median(&source, 1), "{} {}", median(&out, 1), median(&source, 1));
    let star = 44 * 320 + 48;
    assert!(out.px[star][1] > 0.8);
    assert!(out.px[star][1] - median(&out, 1) > source.px[star][1] - median(&source, 1));
    assert!(median(&develop_whole(&source, &EFFECTS[2].1(-0.8)), 1) > median(&source, 1) + 0.1);
}

#[test]
fn sky_level_ignores_empty_stacking_borders() {
    let mut px = vec![[0.0f32; 3]; 100];
    px.extend(vec![[0.3f32, 0.4, 0.5]; 50]);
    assert_eq!(local::veil(&px), 0.3);
    assert_eq!(local::veil(&[[0.0; 3]; 4]), 0.0);
}

#[test]
fn star_inspector_matches_the_full_render() {
    // Same crop arithmetic as `update_crop`.
    let d = doc(&sky(700, 500));
    let dev = Dev { texture: 0.7, clarity: 0.8, dehaze: 0.6, ..Default::default() };
    let k = key(dev);
    let full = export(&d, dev, &Watermark::default());
    let (x0, y0, size) = (300, 200, 96);
    let m = crop_margin(&k);
    let area = d.full.crop(x0 - m, y0 - m, size + 2 * m, size + 2 * m);
    let part = render(&area, &k, Stretch::default(), 1, &Default::default(), &d).crop(m, m, size, size);
    let whole = full.crop(x0, y0, size, size);
    let worst = part.px.iter().zip(&whole.px).map(|(a, b)| (a[1] - b[1]).abs()).fold(0.0, f32::max);
    assert!(worst < 1e-3, "{worst}");
}

#[test]
fn preview_agrees_with_the_saved_file() {
    let d = doc(&sky(PROXY * 2, 600));
    assert_eq!(d.factor, 2);
    for (slot, dev) in EFFECTS {
        let dev = dev(0.8);
        let preview = render(&d.proxy, &key(dev), Stretch::default(), d.factor, &Default::default(), &d);
        let saved = export(&d, dev, &Watermark::default()).downscale(d.factor);
        let effect = mean_diff(&d.proxy, &preview);
        let error = mean_diff(&saved, &preview);
        assert!(error < 0.5 * effect, "{}: error {error}, effect {effect}", mask::SLOT_NAMES[slot]);
    }
}

// ------------------------------------------------------------------------- local contrast

fn contrast(p: local_contrast::Params) -> Dev {
    Dev { local_contrast: Some(p), ..Default::default() }
}

#[test]
fn local_contrast_reaches_the_file_and_zero_amount_does_not() {
    let d = doc(&sky(320, 240));
    let neutral = export(&d, Dev::default(), &Watermark::default());
    let off = local_contrast::Params { amount: 0.0, ..Default::default() };
    assert_eq!(export(&d, contrast(off), &Watermark::default()).px, neutral.px);
    let on = local_contrast::Params { amount: 1.0, ..Default::default() };
    let out = export(&d, contrast(on), &Watermark::default());
    assert!(mean_diff(&neutral, &out) > 0.001, "{}", mean_diff(&neutral, &out));
    assert!(out.px.iter().flatten().all(|v| (0.0..=1.0).contains(v)));
}

#[test]
fn local_contrast_follows_its_mask() {
    let source = sky(200, 120);
    let left: Vec<u8> = (0..200 * 120).map(|i| if i % 200 < 100 { 255 } else { 0 }).collect();
    let mut masks: [Option<mask::View>; mask::SLOTS] = Default::default();
    masks[mask::LOCAL_CONTRAST] = Some(mask::View { data: &left, stride: 200, x0: 0, y0: 0 });
    let dev = contrast(local_contrast::Params { amount: 1.0, ..Default::default() });
    let out = develop(&source, Stretch::default(), &dev, &masks, Scene { factor: 1, sample: &source, noise: None });
    let changed = |right: bool| (0..source.px.len()).filter(|i| (i % 200 >= 100) == right)
        .filter(|&i| (out.px[i][1] - source.px[i][1]).abs() > 1e-4).count();
    assert!(changed(false) > 100);
    assert_eq!(changed(true), 0);
}

#[test]
fn local_contrast_star_inspector_and_preview_match_the_export() {
    let dev = contrast(local_contrast::Params { amount: 1.0, large: 0.5, ..Default::default() });
    let d = doc(&sky(1000, 900));
    let k = key(dev);
    let full = export(&d, dev, &Watermark::default());
    let (x0, y0, size) = (450, 420, 96);
    let m = crop_margin(&k);
    let area = d.full.crop(x0 - m, y0 - m, size + 2 * m, size + 2 * m);
    let part = render(&area, &k, Stretch::default(), 1, &Default::default(), &d).crop(m, m, size, size);
    let whole = full.crop(x0, y0, size, size);
    let worst = part.px.iter().zip(&whole.px).map(|(a, b)| (a[1] - b[1]).abs()).fold(0.0, f32::max);
    assert!(worst < 1e-3, "{worst}");

    let d = doc(&sky(PROXY * 2, 600));
    let preview = render(&d.proxy, &k, Stretch::default(), d.factor, &Default::default(), &d);
    let saved = export(&d, dev, &Watermark::default()).downscale(d.factor);
    let (effect, error) = (mean_diff(&d.proxy, &preview), mean_diff(&saved, &preview));
    assert!(error < 0.5 * effect, "error {error}, effect {effect}");
}

// ------------------------------------------------------------------------- stretching

/// Linear data as a stacked sub leaves it: faint sky with the given noise.
fn linear(noise_level: f32) -> Img {
    let mut i = img(200, 200, |_, _| 0.0);
    for (n, p) in i.px.iter_mut().enumerate() {
        let v = 0.02 + noise(n) * 4.0 * noise_level;
        *p = [v, v * 0.8, v * 0.6];
    }
    i
}

#[test]
fn auto_stretch_button_is_exactly_the_toolbar_stretch() {
    // Colour cast, so that linked and unlinked differ.
    let mut source = sky(320, 240);
    source.px.iter_mut().for_each(|p| *p = [p[0] * 0.05, p[0] * 0.04, p[0] * 0.03]);
    let d = doc(&source);
    // Adjustments the user already has: they must act the same before and after.
    let mut adjusted = Dev { exposure: 0.3, clarity: 0.5, ..Default::default() };
    adjusted.tone.levels[0] = [0.05, 1.2, 0.95];
    for linked in [true, false] {
        let toolbar = d.stretch[linked as usize];
        let baked = make_doc(bake_stretch(&d, linked), d.meta.clone());
        for (i, (a, b)) in d.full.px.iter().zip(&baked.full.px).enumerate() {
            for c in 0..3 {
                assert!((toolbar.apply(c, a[c]) - b[c]).abs() < 1e-6, "linked {linked}, pixel {i}");
            }
        }
        for (dev, tolerance) in [(Dev::default(), 0.0), (adjusted, 1e-5)] {
            let shown = export_image(&d, &key(dev), toolbar, &mask::Bank::default(), &Mutex::default(), &Watermark::default());
            let kept = export(&baked, dev, &Watermark::default());
            let worst = shown.px.iter().flatten().zip(kept.px.iter().flatten()).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(worst <= tolerance, "linked {linked}: {worst}");
        }
    }
    let (a, b) = (bake_stretch(&d, true), bake_stretch(&d, false));
    assert!((median(&a, 0) - median(&b, 0)).abs() > 0.05, "the link setting must be honoured");
}

#[test]
fn strong_levels_do_not_band() {
    let source = linear(2e-5);
    let mut dev = Dev::default();
    dev.tone.levels[0] = [0.01595, 6.0, 1.0];
    let out = develop_whole(&source, &dev);
    let shades: std::collections::BTreeSet<u16> = out.px.iter().map(|p| (p[1] * 65535.0) as u16).collect();
    assert!(shades.len() > 50, "only {} shades", shades.len());
}

#[test]
fn neutral_tone_leaves_values_unchanged() {
    let ramp = img(1000, 1, |x, _| x as f32 / 999.0);
    // Exposure 0 and a tiny saturation change force the lookup-table path.
    let out = develop_whole(&ramp, &Dev { saturation: 1e-6, ..Default::default() });
    for (a, b) in ramp.px.iter().zip(&out.px) {
        assert!((a[0] - b[0]).abs() < 5e-5, "{} {}", a[0], b[0]);
    }
}

// ------------------------------------------------------------------------- watermark

fn mark() -> Watermark {
    Watermark { on: true, text: "DSOpus".into(), size: 6.0, opacity: 1.0, ..Default::default() }
}

/// Bounding box of changed pixels, as fractions of the image.
fn inked(before: &Img, after: &Img) -> Option<[f32; 4]> {
    let changed: Vec<(usize, usize)> = (0..before.px.len())
        .filter(|&i| before.px[i] != after.px[i])
        .map(|i| (i % before.w, i / before.w))
        .collect();
    let x0 = changed.iter().map(|p| p.0).min()?;
    let (x1, y0, y1) = (changed.iter().map(|p| p.0).max()?, changed.iter().map(|p| p.1).min()?, changed.iter().map(|p| p.1).max()?);
    let (w, h) = (before.w as f32, before.h as f32);
    Some([x0 as f32 / w, y0 as f32 / h, x1 as f32 / w, y1 as f32 / h])
}

#[test]
fn watermark_lands_in_each_of_the_nine_positions() {
    let base = img(600, 400, |_, _| 0.3);
    for pos in 0..9 {
        let mut out = copy(&base);
        watermark::apply(&mut out, &Watermark { pos, ..mark() });
        let [x0, y0, x1, y1] = inked(&base, &out).expect("nothing drawn");
        let (cx, cy) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0);
        match pos % 3 { 0 => assert!(x0 < 0.08), 1 => assert!((cx - 0.5).abs() < 0.03), _ => assert!(x1 > 0.92) }
        match pos / 3 { 0 => assert!(y0 < 0.1), 1 => assert!((cy - 0.5).abs() < 0.04), _ => assert!(y1 > 0.9) }
    }
}

#[test]
fn watermark_colour_opacity_and_off_states() {
    let base = img(400, 300, |_, _| 0.5);
    let draw = |wm: Watermark| {
        let mut out = copy(&base);
        watermark::apply(&mut out, &wm);
        out
    };
    let peak = |i: &Img| i.px.iter().map(|p| p[0]).fold(0.0, f32::max);
    let low = |i: &Img| i.px.iter().map(|p| p[0]).fold(1.0, f32::min);
    assert!(peak(&draw(mark())) > 0.95 && low(&draw(mark())) == 0.5);
    assert!(low(&draw(Watermark { white: false, ..mark() })) < 0.05);
    assert!((peak(&draw(Watermark { opacity: 0.5, ..mark() })) - 0.75).abs() < 0.02);
    for off in [Watermark { on: false, ..mark() }, Watermark { text: "   ".into(), ..mark() }, Watermark { opacity: 0.0, ..mark() }] {
        assert!(inked(&base, &draw(off)).is_none());
    }
    // Text wider than the image is clipped, not a crash.
    draw(Watermark { text: "W".repeat(300), size: 10.0, ..mark() });
}

#[test]
fn watermark_is_saved_and_previewed_in_the_same_place() {
    let d = doc(&img(PROXY * 2, 800, |_, _| 0.3));
    let (bank, cache) = (mask::Bank::default(), Mutex::default());
    let k = key(Dev::default());
    let plain = export(&d, Dev::default(), &Watermark::default());
    let saved = export(&d, Dev::default(), &mark());
    let big = inked(&plain, &saved).expect("watermark missing from export");

    let off = preview_frame(&d, &k, Stretch::default(), &bank, &cache, &Watermark::default());
    let on = preview_frame(&d, &k, Stretch::default(), &bank, &cache, &mark());
    let as_img = |w: usize, h: usize, data: &[u8]| Img { w, h, px: data.chunks_exact(4).map(|p| [p[2], p[1], p[0]].map(|v| v as f32 / 255.0)).collect() };
    let small = inked(&as_img(off.0, off.1, &off.2), &as_img(on.0, on.1, &on.2)).expect("watermark missing from preview");
    for (a, b) in big.iter().zip(&small) {
        assert!((a - b).abs() < 0.01, "{big:?} {small:?}");
    }
    assert!(off.3 == on.3, "the histogram must not count the watermark");

    // "Show original" previews without it, but saving still includes it.
    let mut original = k;
    original.2 = true;
    let shown = preview_frame(&d, &original, Stretch::default(), &bank, &cache, &mark());
    assert!(shown.2 == off.2);
    let kept = export_image(&d, &original, Stretch::default(), &bank, &cache, &mark());
    assert!(inked(&plain, &kept).is_some());
}

#[test]
fn watermark_survives_writing_and_reopening() {
    let d = doc(&img(500, 300, |_, _| 0.3));
    for ext in ["fits", "tif", "png", "jpg"] {
        let path = std::env::temp_dir().join(format!("dsopus-wm-{}.{ext}", std::process::id()));
        io::save(export(&d, Dev::default(), &Watermark { pos: 0, ..mark() }), &d.meta, &path).unwrap();
        let (back, _) = io::load(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let bright = |ys: std::ops::Range<usize>| ys.flat_map(|y| (0..250).map(move |x| y * 500 + x)).filter(|&i| back.px[i][1] > 0.8).count();
        assert!(bright(0..75) > 50 && bright(225..300) == 0, "{ext}: watermark missing or upside down");
    }
}

#[test]
fn small_stars_get_no_dark_rings() {
    // Gaussian stars of several widths on a dim, stretched sky.
    for sigma in [1.0f32, 2.0, 3.5] {
        let source = img(160, 160, |x, y| {
            let r2 = (x as f32 - 80.0).powi(2) + (y as f32 - 80.0).powi(2);
            0.2 + 0.8 * (-r2 / (2.0 * sigma * sigma)).exp()
        });
        for (slot, dev) in &EFFECTS[..2] {
            let out = develop_whole(&source, &dev(1.0));
            let dip = source.px.iter().zip(&out.px).map(|(a, b)| a[1] - b[1]).enumerate()
                .filter(|(i, _)| source.px[*i][1] < 0.21).map(|(_, d)| d).fold(0.0, f32::max);
            assert!(dip < 0.015, "{} sigma {sigma}: ring {dip}", mask::SLOT_NAMES[*slot]);
        }
    }
}

// ------------------------------------------------------------------------- hot pixel brush

fn dab(pts: Vec<[f32; 2]>, radius: f32) -> Stroke {
    Stroke { pts, radius, window: 2 }
}

/// Noisy sky with a single hot pixel, a 2 x 2 hot cluster and a dead pixel.
fn hot() -> Img {
    let mut i = img(100, 80, |_, _| 0.0);
    i.px.iter_mut().enumerate().for_each(|(n, p)| *p = [0.2 + 0.02 * noise(n); 3]);
    for (x, y) in [(20, 20), (50, 40), (51, 40), (50, 41), (51, 41), (0, 0)] {
        i.px[y * 100 + x] = [1.0, 0.9, 0.8];
    }
    i.px[60 * 100 + 70] = [0.0; 3];
    i
}

#[test]
fn brush_removes_hot_and_dead_pixels() {
    let source = hot();
    let strokes = [[20.5, 20.5], [51.0, 41.0], [0.5, 0.5], [70.5, 60.5]].map(|p| dab(vec![p], 2.0));
    let out = hotpixel::remove(&source, &strokes);
    for (x, y) in [(20, 20), (50, 40), (51, 40), (50, 41), (51, 41), (0, 0), (70, 60)] {
        let p = out.px[y * 100 + x];
        assert!(p.iter().all(|v| (v - 0.2).abs() < 0.02), "({x}, {y}): {p:?}");
    }
}

#[test]
fn brush_changes_only_what_is_painted() {
    let source = hot();
    let out = hotpixel::remove(&source, &[dab(vec![[10.0, 20.0], [30.0, 20.0]], 3.0)]);
    for (i, (a, b)) in source.px.iter().zip(&out.px).enumerate() {
        let (x, y) = ((i % 100) as f32 + 0.5, (i / 100) as f32 + 0.5);
        let distance = (x - x.clamp(10.0, 30.0)).hypot(y - 20.0);
        if distance > 3.0 {
            assert_eq!(a, b, "({x}, {y}) changed outside the brush");
        }
    }
    // The drag covers the pixels between its points, so the hot one on the way is gone.
    assert!(out.px[20 * 100 + 20][0] < 0.22);
    // Unpainted hot pixels stay.
    assert_eq!(out.px[40 * 100 + 50][0], 1.0);
}

#[test]
fn brush_at_or_beyond_the_border_is_safe() {
    let source = hot();
    let out = hotpixel::remove(&source, &[dab(vec![[-20.0, -20.0], [200.0, 150.0]], 4.0), dab(vec![[500.0, 500.0]], 5.0), dab(vec![], 5.0)]);
    assert_eq!((out.w, out.h), (100, 80));
    assert!(out.px[0][0] < 0.22);
}

#[test]
fn brush_stroke_keeps_the_stretch_and_reaches_the_saved_file() {
    let d = doc(&hot());
    let new = retouched(&d, hotpixel::remove(&d.full, &[dab(vec![[20.5, 20.5]], 2.0)]));
    assert!(new.stretch == d.stretch);
    assert_ne!(new.id, d.id, "cached masks must not be reused");
    let saved = export(&new, Dev::default(), &Watermark::default());
    assert!(saved.px[20 * 100 + 20][0] < 0.22);
    // Previews are built from the new pixels too.
    assert_eq!(new.proxy.px[20 * 100 + 20], new.full.px[20 * 100 + 20]);
}

/// Noisy sky with a gradient, so that flat fills would show.
fn gradient_sky() -> Img {
    img(160, 120, |x, y| 0.2 + 0.002 * x as f32 + 0.001 * y as f32 + 0.01 * noise(y * 160 + x))
}

fn expected(x: usize, y: usize) -> f32 {
    0.2 + 0.002 * x as f32 + 0.001 * y as f32
}

fn add_star(i: &mut Img, cx: f32, cy: f32, sigma: f32) {
    for (n, p) in i.px.iter_mut().enumerate() {
        let r2 = ((n % i.w) as f32 - cx).powi(2) + ((n / i.w) as f32 - cy).powi(2);
        let v = 0.6 * (-r2 / (2.0 * sigma * sigma)).exp();
        *p = p.map(|x| (x + v).min(1.0));
    }
}

/// A slanted trail `width` pixels thick from (20, 30) to (140, 90); returns its pixels.
fn add_trail(i: &mut Img, width: f32) -> Vec<usize> {
    let hit: Vec<usize> = (0..i.px.len())
        .filter(|n| {
            let (x, y) = ((n % i.w) as f32, (n / i.w) as f32);
            let t = (((x - 20.0) * 120.0 + (y - 30.0) * 60.0) / 18000.0).clamp(0.0, 1.0);
            (x - 20.0 - 120.0 * t).hypot(y - 30.0 - 60.0 * t) <= width / 2.0
        })
        .collect();
    hit.iter().for_each(|&n| i.px[n] = [0.95; 3]);
    hit
}

const ALONG: [[f32; 2]; 2] = [[20.5, 30.5], [140.5, 90.5]];

#[test]
fn brush_removes_long_trails_and_keeps_the_gradient() {
    for width in [1.0, 3.0, 6.0] {
        let mut source = gradient_sky();
        let trail = add_trail(&mut source, width);
        let out = hotpixel::remove(&source, &[dab(ALONG.to_vec(), width / 2.0 + 3.0)]);
        for n in trail {
            let (x, y) = (n % 160, n / 160);
            assert!((out.px[n][0] - expected(x, y)).abs() < 0.02, "width {width} ({x}, {y}): {}", out.px[n][0]);
        }
    }
}

#[test]
fn brush_keeps_a_star_beside_the_stroke() {
    let mut source = gradient_sky();
    add_star(&mut source, 80.0, 70.0, 2.0);
    let clean = copy(&source);
    let trail = add_trail(&mut source, 2.0);
    let out = hotpixel::remove(&source, &[dab(ALONG.to_vec(), 14.0)]);
    for y in 66..75 {
        for x in 76..85 {
            let n = y * 160 + x;
            if !trail.contains(&n) && (x as f32 - 80.0).hypot(y as f32 - 70.0) <= 3.0 {
                assert_eq!(out.px[n], clean.px[n], "star changed at ({x}, {y})");
            }
        }
    }
    assert!((out.px[60 * 160 + 80][0] - expected(80, 60)).abs() < 0.02, "trail left");
}

#[test]
fn brush_on_a_spot_centre_removes_it() {
    let mut source = gradient_sky();
    add_star(&mut source, 80.0, 60.0, 1.5);
    let out = hotpixel::remove(&source, &[dab(vec![[80.5, 60.5]], 6.0)]);
    assert!((out.px[60 * 160 + 80][0] - expected(80, 60)).abs() < 0.02);
}

#[test]
fn brush_changes_one_pixel_for_one_defect() {
    for value in [1.0, 0.0] {
        let mut source = gradient_sky();
        source.px[60 * 160 + 80] = [value; 3];
        let out = hotpixel::remove(&source, &[dab(vec![[80.5, 60.5]], 1.5)]);
        let changed = source.px.iter().zip(&out.px).filter(|(a, b)| a != b).count();
        assert_eq!(changed, 1, "value {value}");
        assert!((out.px[60 * 160 + 80][0] - expected(80, 60)).abs() < 0.02);
    }
}

#[test]
fn brush_leaves_most_clean_nebula_detail() {
    let source = sky(320, 240);
    // Across the faint structure of the "nebula", away from the square test stars.
    let out = hotpixel::remove(&source, &[dab(vec![[150.0, 90.0], [230.0, 90.0]], 8.0)]);
    let changed = source.px.iter().zip(&out.px).filter(|(a, b)| (a[0] - b[0]).abs() > 0.02).count();
    assert!(changed < 20, "{changed}");
}

#[test]
fn brush_keeps_a_wide_star_whose_halo_touches_a_trail() {
    let mut source = gradient_sky();
    add_star(&mut source, 80.0, 70.0, 2.5);
    let clean = copy(&source);
    add_trail(&mut source, 2.0);
    let out = hotpixel::remove(&source, &[dab(ALONG.to_vec(), 14.0)]);
    for (x, y) in [(80, 70), (83, 70), (80, 73), (77, 72)] {
        let n = y * 160 + x;
        assert!((out.px[n][0] - clean.px[n][0]).abs() < 0.02, "({x}, {y}): {} {}", out.px[n][0], clean.px[n][0]);
    }
    assert!((out.px[60 * 160 + 80][0] - expected(80, 60)).abs() < 0.02, "trail left");
}

// ------------------------------------------------------------------------- analyzer

#[test]
fn analyzer_reads_the_full_image_not_the_proxy() {
    // Three times the proxy width, so a lone hot pixel is averaged away in the preview.
    let (w, h) = (PROXY * 3, 120);
    let mut source = img(w, h, |x, y| 0.2 + 0.01 * noise(y * w + x));
    source.px[60 * w + 1234] = [1.0; 3];
    let d = doc(&source);
    assert_eq!(d.factor, 3);
    let full = analyzer::analyze_doc(&d, &Options::default()).unwrap();
    assert_eq!((full.width, full.height), (w, h));
    assert_eq!(full.pixels.valid, w * h);
    assert_eq!(full.luminance.max, 1.0);
    // The proxy is a smaller picture in which the pixel is gone.
    let seen = analyzer::analyze(&d.proxy, &Options::default()).unwrap();
    assert_eq!(seen.pixels.total, d.proxy.w * d.proxy.h);
    assert!(seen.luminance.max < 0.5, "{}", seen.luminance.max);
}
