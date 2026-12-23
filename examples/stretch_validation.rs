//! Stage 4.7.1: standalone real-FITS validation harness for the HDR AutoStretch engine.
//!
//! Run from the repository root:
//!
//! ```text
//! cargo run --release --example stretch_validation -- /path/to/image.fits [--out DIR] [--saturation VALUE]
//! ```
//!
//! It loads the file with `io::load`, runs `analyzer::analyze` and
//! `stretch_candidates::generate`, prints numerical diagnostics for every candidate and writes one
//! PNG per candidate (plus one PNG of the existing toolbar auto-stretch for comparison) and a text
//! copy of the report.
//!
//! DSOpus is a binary crate, so an example cannot import its modules. The engine files are
//! therefore compiled into this example unchanged with `#[path]`. Three tiny stand-ins
//! (`i18n`, `ui`, `Doc`) satisfy the only `crate::` items that the engine files take from the GUI
//! side of the program; none of them is used on the code paths of this tool.
#![allow(dead_code, unused_imports)]

#[path = "../src/processing.rs"]
mod processing;
#[path = "../src/debayer.rs"]
mod debayer;
#[path = "../src/io.rs"]
mod io;
#[path = "../src/analyzer.rs"]
mod analyzer;
#[path = "../src/stretch_curves.rs"]
mod stretch_curves;
#[path = "../src/mtf_estimator.rs"]
mod mtf_estimator;
#[path = "../src/asinh_estimator.rs"]
mod asinh_estimator;
#[path = "../src/stretch_candidates.rs"]
mod stretch_candidates;

// Stand-ins for what `io.rs`, `debayer.rs` and `analyzer.rs` import from the application.
mod i18n {
    pub fn tr(text: &str) -> &str {
        text
    }
}
mod ui {
    pub fn background<T: Send + 'static>(job: impl FnOnce() -> T + Send + 'static, done: impl FnOnce(T) + 'static) {
        done(job())
    }
}
pub struct Doc {
    pub full: processing::Img,
}

use analyzer::{Analysis, Options, PERCENTILES};
use processing::{Img, Stretch};
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::time::Instant;
use stretch_candidates::{Candidate, Name, DUPLICATE_BELOW};

const USAGE: &str = "usage: stretch_validation <image.fits> [--out DIR] [--saturation VALUE]\n\
  --out DIR          output directory (default: <input folder>/<name>_stretch_validation)\n\
  --saturation VALUE sensor saturation level in the image's normalised units (default: unknown)";

/// Prints a line and keeps it for the saved report.
macro_rules! say {
    ($r:expr, $($t:tt)*) => {{
        let line = format!($($t)*);
        println!("{line}");
        $r.push_str(&line);
        $r.push('\n');
    }};
}

struct Args {
    input: PathBuf,
    out: Option<PathBuf>,
    saturation: Option<f32>,
}

fn parse_args() -> Result<Args, String> {
    let mut it = std::env::args().skip(1);
    let (mut input, mut out, mut saturation) = (None, None, None);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--out" | "-o" => out = Some(PathBuf::from(it.next().ok_or("--out needs a directory")?)),
            "--saturation" => {
                let text = it.next().ok_or("--saturation needs a value")?;
                saturation = Some(text.parse::<f32>().map_err(|e| format!("--saturation {text}: {e}"))?);
            }
            "-h" | "--help" => return Err(USAGE.to_string()),
            other if input.is_none() => input = Some(PathBuf::from(other)),
            other => return Err(format!("unexpected argument '{other}'\n{USAGE}")),
        }
    }
    Ok(Args { input: input.ok_or(USAGE)?, out, saturation })
}

// ---------------------------------------------------------------- small helpers

fn opt(v: Option<f64>) -> String {
    v.map_or_else(|| "n/a".to_string(), |x| format!("{x:.5}"))
}

fn join4(v: &[f64; 4], digits: usize) -> String {
    v.iter().map(|x| format!("{x:.digits$}")).collect::<Vec<_>>().join(" / ")
}

fn to8(v: f32) -> u8 {
    (v * 255.0 + 0.5) as u8
}

/// A pixel the statistics are measured on: finite and not exactly black in all channels
/// (all-zero pixels are normally stacking canvas).
fn usable(p: &[f32; 3]) -> bool {
    p.iter().all(|v| v.is_finite()) && *p != [0.0; 3]
}

/// Percentile `p` (0..100) of sorted, non-empty data, by linear interpolation between ranks.
fn pct(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = p / 100.0 * (sorted.len() - 1) as f64;
    let i = rank.floor() as usize;
    let (a, b) = (sorted[i], sorted[(i + 1).min(sorted.len() - 1)]);
    a + (b - a) * (rank - i as f64)
}

/// Median luminance of every 64 x 64 tile (sampled every second pixel), sorted. Used to judge how
/// strongly a sky gradient is displayed.
fn tile_medians(img: &Img) -> Vec<f64> {
    const T: usize = 64;
    let mut medians = Vec::new();
    for ty in (0..img.h).step_by(T) {
        for tx in (0..img.w).step_by(T) {
            let mut v: Vec<f64> = Vec::new();
            for y in (ty..(ty + T).min(img.h)).step_by(2) {
                for x in (tx..(tx + T).min(img.w)).step_by(2) {
                    let p = img.px[y * img.w + x];
                    if !usable(&p) {
                        continue;
                    }
                    v.push(if p[0] == p[1] && p[1] == p[2] { p[0] as f64 } else { (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]) as f64 });
                }
            }
            if v.len() >= 64 {
                v.sort_by(f64::total_cmp);
                medians.push(v[v.len() / 2]);
            }
        }
    }
    medians.sort_by(f64::total_cmp);
    medians
}

// ---------------------------------------------------------------- rendering and measuring

/// What was measured on a rendered image. Pixels that are not `usable` are left out.
struct Measured {
    /// Rendered luminance (Rec. 709 of the output RGB): median, P95, P99, P99.9.
    pct: [f64; 4],
    /// Share (%) of pixels at 8-bit code 0 and at code 255, per channel R, G, B.
    black: [f64; 3],
    white: [f64; 3],
    counted: usize,
    /// P95 - P5 of the tile medians after the curve (input value: see `main`).
    spread: f64,
    /// The background level and the analyzer's sky level, after the curve.
    sky_out: Option<[f64; 2]>,
}

/// Applies `f(channel, value)` to every sample and returns 8-bit RGB plus measurements.
/// `f` must return values in 0..1.
fn render<F: Fn(usize, f32) -> f32 + Sync>(img: &Img, f: &F, tiles: &[f64], levels: Option<[f64; 2]>) -> (Vec<u8>, Measured) {
    let out: Vec<[f32; 3]> = img.px.par_iter().map(|p| [f(0, p[0]), f(1, p[1]), f(2, p[2])]).collect();
    let rgb: Vec<u8> = out.par_iter().flat_map_iter(|&[r, g, b]| [to8(r), to8(g), to8(b)]).collect();

    let mut lum: Vec<f64> = img
        .px
        .par_iter()
        .zip(out.par_iter())
        .filter(|(i, _)| usable(i))
        .map(|(_, o)| 0.2126 * o[0] as f64 + 0.7152 * o[1] as f64 + 0.0722 * o[2] as f64)
        .collect();
    lum.par_sort_unstable_by(f64::total_cmp);

    let (mut n, mut black, mut white) = (0usize, [0usize; 3], [0usize; 3]);
    for (i, o) in img.px.iter().zip(&out) {
        if !usable(i) {
            continue;
        }
        n += 1;
        for k in 0..3 {
            match to8(o[k]) {
                0 => black[k] += 1,
                255 => white[k] += 1,
                _ => {}
            }
        }
    }
    let share = |c: [usize; 3]| c.map(|v| 100.0 * v as f64 / n.max(1) as f64);

    let map = |x: f64| f(1, x as f32) as f64;
    let mut mapped: Vec<f64> = tiles.iter().map(|&x| map(x)).collect();
    mapped.sort_by(f64::total_cmp);
    let spread = if mapped.is_empty() { 0.0 } else { pct(&mapped, 95.0) - pct(&mapped, 5.0) };

    let measured = Measured {
        pct: [pct(&lum, 50.0), pct(&lum, 95.0), pct(&lum, 99.0), pct(&lum, 99.9)],
        black: share(black),
        white: share(white),
        counted: n,
        spread,
        sky_out: levels.map(|l| [map(l[0]), map(l[1])]),
    };
    (rgb, measured)
}

fn save_png(path: &Path, w: usize, h: usize, rgb: Vec<u8>) -> Result<(), String> {
    image::RgbImage::from_raw(w as u32, h as u32, rgb)
        .ok_or_else(|| "internal error: RGB buffer has the wrong size".to_string())?
        .save(path)
        .map_err(|e| format!("{}: {e}", path.display()))
}

// ---------------------------------------------------------------- report sections

fn print_analysis(r: &mut String, a: &Analysis) {
    let p = a.pixels;
    say!(r, "Size: {} x {} px, {}", a.width, a.height, if a.mono { "mono (R = G = B)" } else { "colour" });
    say!(r, "Pixels: total {}, valid {}, empty canvas {}, invalid {} (NaN samples {}, infinite samples {})", p.total, p.valid, p.empty, p.invalid, p.nan_samples, p.infinite_samples);
    let l = &a.luminance;
    say!(r, "Luminance as stored (linear): min {:.6}  max {:.6}  mean {:.6}  sd {:.6}  median {:.6}  MAD {:.6}", l.min, l.max, l.mean, l.std_dev, l.median, l.mad);
    let list: Vec<String> = PERCENTILES.iter().zip(l.percentiles).map(|(p, v)| format!("P{p}={v:.6}")).collect();
    say!(r, "Luminance percentiles: {}", list.join("  "));
    say!(r, "Luminance clipping: {:?}", l.clipping);
    for (name, c) in ["R", "G", "B"].iter().zip(&a.channels) {
        say!(
            r,
            "Channel {name}: min {:.6}  median {:.6}  P99 {:.6}  P99.9 {:.6}  max {:.6}  | {:?}",
            c.min, c.median, c.percentiles[7], c.percentiles[8], c.max, c.clipping
        );
    }
    say!(r, "Pixels with any / all channels saturated: {:?} / {:?} (needs --saturation)", a.clipped_any, a.clipped_all);
    match a.dynamic_range {
        Some(d) => say!(r, "Dynamic range: {:.1} : 1 ({:.2} stops, {:.1} dB), peak {:.1} : 1", d.ratio, d.stops, d.decibels, d.peak_ratio),
        None => say!(r, "Dynamic range: not available (no measurable noise, or no signal above the background)"),
    }
    match &a.background {
        None => say!(r, "Background: not available (no tile had enough valid pixels)"),
        Some(b) => {
            say!(r, "Background level R/G/B/L: {}", join4(&b.level, 6));
            say!(r, "Noise sigma     R/G/B/L: {}   (luminance = {:.1} of 65535)", join4(&b.noise, 6), b.noise[3] * 65535.0);
            say!(r, "Tile-median spread (P95 - P5): {:.6}; tiles used {} of {} (darkest quarter)", b.spread, b.tiles_used, b.tiles_total);
            let n = b.noise_reliability;
            say!(r, "Noise reliability: {:?}, zero estimate: {}, quantisation step R/G/B: {:.3e} / {:.3e} / {:.3e}, noise in steps: {:.2}", n.quality, n.zero, n.step[0], n.step[1], n.step[2], n.resolution);
            let s = b.sky;
            say!(r, "Sky confidence: {:?}", s.confidence);
            say!(r, "Sky issues: {:?}", s.issues);
            say!(r, "Sky coverage: tiles {}, sky {:.1} %, signal {:.1} %, below {:.2} % (object-dominated: {})", s.tiles, 100.0 * s.sky_fraction, 100.0 * s.signal_fraction, 100.0 * s.below_fraction, s.object_dominated());
            say!(r, "Sky surface: level {:.6}, gradient (peak-to-peak) {:.6}, tile tolerance {:.6}, estimate offset {:+.6}", s.level, s.gradient, s.tolerance, s.estimate_offset);
            print_noise_diagnostics(r, b);
        }
    }
}

/// Stage 4.8a: analytic against empirical noise. Diagnostic only; no decision uses these.
fn print_noise_diagnostics(r: &mut String, b: &analyzer::Background) {
    let sci = |v: Option<f64>| v.map_or_else(|| "n/a".to_string(), |x| format!("{x:.3e}"));
    say!(r, "--- Noise diagnostics (not used by any decision) ---");
    say!(r, "Plane      sigma lag1   sigma lag2   sigma lag4   sigma lag8    rho1    rho2  lag8/lag1");
    match b.correlation {
        None => say!(r, "Correlation: not available (no dark tile is wide enough)"),
        Some(c) => {
            for (i, name) in ["R", "G", "B", "L"].iter().enumerate() {
                let num = |v: Option<f64>| v.map_or_else(|| "n/a".to_string(), |x| format!("{x:.3}"));
                say!(
                    r,
                    "{name:<8} {:>12.3e} {:>12.3e} {:>12.3e} {:>12.3e} {:>7} {:>7} {:>10}",
                    b.noise[i], c.sigma_lag2[i], c.sigma_lag4[i], c.sigma_far[i],
                    num(c.rho_lag1[i]), num(c.rho_lag2[i]), num(c.ratio[i])
                );
            }
        }
    }
    let t = b.tile_noise;
    say!(r, "Tile median, analytic SE: {:.3e} from lag-1 sigma, {} from lag-8 sigma", t.analytic_se, sci(t.analytic_se_far));
    say!(r, "Tile median, adjacent-difference scatter / sqrt(2): {} ({} pairs)", sci(t.adjacent_sigma), t.adjacent_pairs);
    say!(r, "Tile median, empirical floor (2nd differences): {} ({} x analytic lag-1 SE)",
        sci(t.floor), t.floor.filter(|_| t.analytic_se > 0.0).map_or_else(|| "n/a".to_string(), |f| format!("{:.1}", f / t.analytic_se)));
    say!(r, "Tolerance: in use {:.3e}, diagnostic {:.3e}", b.sky.tolerance, t.tolerance);
}

fn print_measured(r: &mut String, m: &Measured, spread_in: f64) {
    say!(r, "  measured clipping (8-bit codes, {} pixels): code 0  R {:.4} %  G {:.4} %  B {:.4} %   | code 255  R {:.4} %  G {:.4} %  B {:.4} %", m.counted, m.black[0], m.black[1], m.black[2], m.white[0], m.white[1], m.white[2]);
    let ratio = if spread_in > 0.0 { format!("x{:.2}", m.spread / spread_in) } else { "n/a".to_string() };
    say!(r, "  tile-median spread (P95 - P5): input {:.5} -> output {:.5} ({}, {:.1} 8-bit codes)", spread_in, m.spread, ratio, m.spread * 255.0);
    if let Some(s) = m.sky_out {
        say!(r, "  background level -> output {:.5}   | analyzer sky level -> output {:.5}", s[0], s[1]);
    }
}

fn print_candidate(r: &mut String, index: usize, a: &Analysis, c: &Candidate, m: &Measured, spread_in: f64) {
    say!(r, "");
    say!(r, "=== [{index}/4] {} ({:?}) ===", c.name.label(), c.family);
    say!(r, "  identity: whole transform {}, curve {} | duplicate of: {}", c.identity, c.curve_identity, c.duplicate_of.map_or("none", |n| n.label()));
    say!(r, "  parameter ({}): {:.6}", if matches!(c.family, stretch_candidates::Family::Mtf) { "MTF midtone" } else { "asinh strength" }, c.parameter);
    say!(r, "  black point {:.6}   white point {:.6}   requested target median {}", c.black_point, c.white, opt(c.requested_target));
    let l = &a.luminance;
    let input = [l.median, l.percentiles[6], l.percentiles[7], l.percentiles[8]];
    let reported = [c.output_median, c.output_p95, c.output_p99, c.output_p999];
    for (k, label) in ["median", "P95", "P99", "P99.9"].iter().enumerate() {
        say!(r, "  {label:<7} input {:.6}   output reported {}   output measured on render {:.6}", input[k], opt(reported[k]), m.pct[k]);
    }
    say!(
        r,
        "  display noise (sky sigma after curve): {} ({} 8-bit codes)",
        opt(c.display_noise),
        c.display_noise.map_or("n/a".to_string(), |x| format!("{:.2}", x * 255.0))
    );
    say!(r, "  highlight contrast (mean slope above P99, 1 = linear): {}", opt(c.highlight_contrast));
    say!(r, "  clipped at most (black point, share of pixels): {:.4} %", 100.0 * c.clipped_at_most);
    print_measured(r, m, spread_in);
    let worst_black = m.black.iter().cloned().fold(0.0, f64::max);
    let worst_white = m.white.iter().cloned().fold(0.0, f64::max);
    if worst_black > 0.1 {
        say!(r, "  note: {worst_black:.3} % of pixels reach code 0 in at least one channel (the design budget is 0.1 %)");
    }
    if worst_white > 0.1 {
        say!(r, "  note: {worst_white:.3} % of pixels reach code 255 in at least one channel");
    }
    say!(r, "  notes: {:?}", c.notes);
}

fn file_label(name: Name) -> String {
    name.label().to_lowercase().replace(' ', "_")
}

// ---------------------------------------------------------------- main

fn run() -> Result<(), String> {
    let args = parse_args()?;
    let stem = args.input.file_stem().map_or_else(|| "image".to_string(), |s| s.to_string_lossy().into_owned());
    let dir = args.out.clone().unwrap_or_else(|| {
        args.input.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new(".")).join(format!("{stem}_stretch_validation"))
    });
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;

    let mut report = String::new();
    let r = &mut report;
    say!(r, "DSOpus stretch validation (Stage 4.7.1)");
    say!(r, "Input: {}", args.input.display());

    let t = Instant::now();
    let (img, meta) = io::load(&args.input)?;
    say!(r, "Loaded in {:.2?}: {} x {} px, FITS: {}", t.elapsed(), img.w, img.h, meta.fits);
    for card in meta.cards() {
        let key = card.get(..8).unwrap_or("").trim_end();
        if ["OBJECT", "INSTRUME", "BAYERPAT", "EXPTIME", "NCOMBINE", "SATURATE", "ROWORDER", "FILTER", "GAIN", "OFFSET", "CCD-TEMP"].contains(&key) {
            say!(r, "  header: {}", card.trim_end());
        }
    }

    let t = Instant::now();
    let a = analyzer::analyze(&img, &Options { saturation: args.saturation }).ok_or("analyzer: the image has no valid pixels")?;
    say!(r, "Analysed in {:.2?}", t.elapsed());
    say!(r, "");
    say!(r, "--- Analysis (full resolution) ---");
    print_analysis(r, &a);

    let t = Instant::now();
    let set = stretch_candidates::generate(&a);
    say!(r, "");
    say!(r, "Candidates generated in {:.2?}; distinct: {} of 4; all identity: {}", t.elapsed(), set.distinct(), set.all_identity());

    let tiles = tile_medians(&img);
    let spread_in = if tiles.is_empty() { 0.0 } else { pct(&tiles, 95.0) - pct(&tiles, 5.0) };
    let levels = a.background.map(|b| [b.level[3], b.sky.level]);
    let mut files: Vec<PathBuf> = Vec::new();
    let mut table: Vec<(String, Measured)> = Vec::new();

    // Comparison: the toolbar auto-stretch of the application (`processing::Stretch::auto`, linked).
    say!(r, "");
    say!(r, "=== [0/4] Baseline: existing toolbar auto-stretch (linked) ===");
    {
        let st = Stretch::auto(&img, true);
        let f = move |k: usize, v: f32| {
            let y = st.apply(k, v);
            if y.is_finite() { y.clamp(0.0, 1.0) } else { 0.0 }
        };
        let (rgb, m) = render(&img, &f, &tiles, levels);
        say!(r, "  rendered luminance: median {:.6}  P95 {:.6}  P99 {:.6}  P99.9 {:.6}", m.pct[0], m.pct[1], m.pct[2], m.pct[3]);
        print_measured(r, &m, spread_in);
        let path = dir.join(format!("{stem}_0_baseline_autostretch.png"));
        save_png(&path, img.w, img.h, rgb)?;
        files.push(path);
        table.push(("baseline".to_string(), m));
    }

    for (k, c) in set.items.iter().enumerate() {
        let f = |_: usize, v: f32| {
            let y = c.apply(v as f64);
            if y.is_finite() { y.clamp(0.0, 1.0) as f32 } else { 0.0 }
        };
        let (rgb, m) = render(&img, &f, &tiles, levels);
        print_candidate(r, k + 1, &a, c, &m, spread_in);
        let path = dir.join(format!("{stem}_{}_{}.png", k + 1, file_label(c.name)));
        save_png(&path, img.w, img.h, rgb)?;
        files.push(path);
        table.push((c.name.label().to_string(), m));
    }

    say!(r, "");
    say!(r, "--- Pairwise candidate distances (RMS output difference over the image statistics, in 8-bit codes; duplicate below {:.3}) ---", DUPLICATE_BELOW * 255.0);
    say!(r, "{:>14} {}", "", Name::ALL.iter().map(|n| format!("{:>14}", n.label())).collect::<Vec<_>>().join(" "));
    for (i, row) in set.distances.iter().enumerate() {
        say!(r, "{:>14} {}", Name::ALL[i].label(), row.iter().map(|d| format!("{:>14.3}", d * 255.0)).collect::<Vec<_>>().join(" "));
    }

    say!(r, "");
    say!(r, "--- Summary ---");
    say!(r, "{:<14} {:>9} {:>10} {:>10} {:>10} {:>9} {:>9} {:>9} {:>9} {:>10}  {}", "candidate", "param", "black", "white", "out med", "out P99.9", "noise", "hl contr", "clip0 %", "clip255 %", "duplicate of");
    for (c, (_, m)) in set.items.iter().zip(table.iter().skip(1)) {
        let worst_black = m.black.iter().cloned().fold(0.0, f64::max);
        let worst_white = m.white.iter().cloned().fold(0.0, f64::max);
        let noise = c.display_noise.map_or("n/a".to_string(), |x| format!("{x:.4}"));
        let contrast = c.highlight_contrast.map_or("n/a".to_string(), |x| format!("{x:.3}"));
        let flags = format!("{}{}", if c.identity { "(identity) " } else { "" }, c.duplicate_of.map_or("-", |n| n.label()));
        say!(
            r,
            "{:<14} {:>9.4} {:>10.5} {:>10.5} {:>10.5} {:>9.5} {:>9} {:>9} {:>9.3} {:>10.3}  {}",
            c.name.label(), c.parameter, c.black_point, c.white, m.pct[0], m.pct[3],
            noise, contrast, worst_black, worst_white, flags
        );
    }

    let report_path = dir.join(format!("{stem}_report.txt"));
    files.push(report_path.clone());
    say!(r, "");
    say!(r, "Output files:");
    for f in &files {
        say!(r, "  {}", f.display());
    }
    say!(r, "Colour handling: the candidate curve is applied to each of R, G and B separately (one linked curve, as in a linked STF); nothing is converted to grey.");
    std::fs::write(&report_path, &report).map_err(|e| format!("{}: {e}", report_path.display()))?;
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
