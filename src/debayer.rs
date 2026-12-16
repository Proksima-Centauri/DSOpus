//! Debayering of colour-camera raw frames (Malvar-He-Cutler linear interpolation).
use crate::{i18n::tr, processing::Img};
use rayon::prelude::*;

/// Colours of the top-left 2 x 2 cell, row by row.
pub const PATTERNS: [&str; 4] = ["RGGB", "BGGR", "GRBG", "GBRG"];

/// Channel (0 = R, 1 = G, 2 = B) of each cell position, with the pattern shifted by `(dx, dy)`.
pub fn cell(pattern: &str, dx: usize, dy: usize) -> Option<[usize; 4]> {
    let name = pattern.trim().to_ascii_uppercase();
    let p = PATTERNS.iter().find(|p| **p == name)?.as_bytes();
    Some(std::array::from_fn(|i| {
        let (x, y) = ((i % 2 + dx) % 2, (i / 2 + dy) % 2);
        match p[y * 2 + x] {
            b'R' => 0,
            b'G' => 1,
            _ => 2,
        }
    }))
}

/// One mosaic plane (at least 4 x 4) to RGB.
pub fn debayer(m: &[f32], w: usize, h: usize, cell: [usize; 4]) -> Vec<[f32; 3]> {
    // Mirrored at the borders, which keeps the colour of the sampled position.
    let mirror = |i: isize, n: usize| {
        let i = i.unsigned_abs();
        if i < n { i } else { 2 * (n - 1) - i }
    };
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let at = |dx: isize, dy: isize| m[mirror(y as isize + dy, h) * w + mirror(x as isize + dx, w)];
            let c = m[i];
            let (near_h, near_v) = (at(-1, 0) + at(1, 0), at(0, -1) + at(0, 1));
            let (far_h, far_v) = (at(-2, 0) + at(2, 0), at(0, -2) + at(0, 2));
            let diag = at(-1, -1) + at(1, -1) + at(-1, 1) + at(1, 1);
            let own = cell[(y % 2) * 2 + x % 2];
            let mut out = [0.0; 3];
            out[own] = c;
            if own == 1 {
                let row = cell[(y % 2) * 2 + (x + 1) % 2];
                out[row] = (5.0 * c + 4.0 * near_h - far_h - diag + 0.5 * far_v) / 8.0;
                out[2 - row] = (5.0 * c + 4.0 * near_v - far_v - diag + 0.5 * far_h) / 8.0;
            } else {
                out[1] = (4.0 * c + 2.0 * (near_h + near_v) - far_h - far_v) / 8.0;
                out[2 - own] = (6.0 * c + 2.0 * diag - 1.5 * (far_h + far_v)) / 8.0;
            }
            out.map(|v: f32| v.clamp(0.0, 1.0))
        })
        .collect()
}

/// Manual debayer of a loaded mono image. `bottom_up`: the file stores its rows bottom first,
/// and the pattern refers to the file order.
pub fn image(img: &Img, pattern: &str, bottom_up: bool) -> Result<Img, String> {
    let (w, h) = (img.w, img.h);
    if w < 4 || h < 4 || img.px.iter().any(|p| p[0] != p[1] || p[1] != p[2]) {
        return Err(tr("Debayer needs a mono (raw) image").into());
    }
    // For an even or odd height alike, flipping the rows is a shift of the pattern.
    let dy = if bottom_up { (h - 1) % 2 } else { 0 };
    let mut c = cell(pattern, 0, 0).ok_or_else(|| tr("Unknown Bayer pattern").to_owned())?;
    if dy == 1 {
        c = [c[2], c[3], c[0], c[1]];
    }
    let mosaic: Vec<f32> = img.px.iter().map(|p| p[0]).collect();
    Ok(Img { w, h, px: debayer(&mosaic, w, h, c) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_colour_is_restored_for_every_pattern() {
        let colour = [0.7, 0.4, 0.2];
        for p in PATTERNS {
            let c = cell(p, 0, 0).unwrap();
            let m: Vec<f32> = (0..7 * 6).map(|i| colour[c[(i / 7 % 2) * 2 + i % 7 % 2]]).collect();
            for out in debayer(&m, 7, 6, c) {
                assert!(out.iter().zip(colour).all(|(a, b)| (a - b).abs() < 1e-6), "{p}: {out:?}");
            }
        }
    }

    #[test]
    fn bottom_up_rows_shift_the_pattern() {
        // RGGB in file order, 4 rows stored bottom first: the screen shows GBRG.
        let px = (0..16).map(|i| [[0.2, 0.4, 0.4, 0.7][((3 - i / 4) % 2) * 2 + i % 2]; 3]).collect();
        let out = image(&Img { w: 4, h: 4, px }, "RGGB", true).unwrap();
        assert!(out.px[5].iter().zip([0.2, 0.4, 0.7]).all(|(a, b)| (a - b).abs() < 1e-6), "{:?}", out.px[5]);
    }
}
