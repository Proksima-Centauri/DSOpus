//! Display-only black point and sky statistics for the starless texture.
#[derive(Clone, Copy, Debug)]
pub struct Sky {
    /// sRGB display values and standard deviation in the same units.
    pub rgba: [f32; 4],
    /// Small, correlated RGB residuals sampled from the measured sky.
    pub noise: [[f32; 4]; 64],
    pub black: f32,
}

impl Default for Sky {
    fn default() -> Self {
        Self {
            rgba: [0.008, 0.014, 0.035, 0.0],
            noise: [[0.0; 4]; 64],
            black: 0.0,
        }
    }
}

fn median(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let n = values.len();
    let (_, mid, _) = values.select_nth_unstable_by(n / 2, f32::total_cmp);
    *mid
}

fn luminance(p: &[u8]) -> f32 {
    (0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32) / 255.0
}

/// Recover a front-view star overlay from the original and the processed
/// starless image. Alpha compositing is performed in linear light by the GPU.
pub fn star_overlay(original: &[u8], starless: &[u8], black: f32) -> Option<Vec<u8>> {
    if original.len() != starless.len() || original.len() % 4 != 0 {
        return None;
    }
    let mut linear = [0.0; 256];
    let mut adjusted = [0u8; 256];
    for i in 0..256 {
        let v = i as f32 / 255.0;
        adjusted[i] = (((v - black) / (1.0 - black)).clamp(0.0, 1.0) * 255.0).round() as u8;
        linear[i] = if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        };
    }
    let encode = |v: f32| {
        let v = v.clamp(0.0, 1.0);
        let s = if v <= 0.0031308 {
            12.92 * v
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        };
        (s * 255.0).round() as u8
    };
    let mut out = vec![0; original.len()];
    for ((o, base), dst) in original
        .chunks_exact(4)
        .zip(starless.chunks_exact(4))
        .zip(out.chunks_exact_mut(4))
    {
        let b = [0, 1, 2].map(|c| linear[base[c] as usize]);
        let t = [0, 1, 2].map(|c| linear[adjusted[o[c] as usize] as usize]);
        let alpha = (0..3)
            .map(|c| ((t[c] - b[c]) / (1.0 - b[c]).max(1e-6)).max(0.0))
            .fold(0.0_f32, f32::max)
            .clamp(0.0, 1.0);
        if alpha < 1.0 / 255.0 {
            continue;
        }
        for c in 0..3 {
            dst[c] = encode(b[c] + (t[c] - b[c]).max(0.0) / alpha);
        }
        dst[3] = (alpha * 255.0).round() as u8;
    }
    Some(out)
}

/// Estimate sky from border tiles without changing the displayed image.
pub fn prepare(width: u32, height: u32, pixels: &[u8]) -> (Vec<u8>, Sky) {
    if width == 0 || height == 0 || pixels.len() != width as usize * height as usize * 4 {
        return (pixels.to_vec(), Sky::default());
    }
    let mut tiles = Vec::new();
    const N: usize = 8;
    for ty in 0..N {
        for tx in 0..N {
            if tx != 0 && ty != 0 && tx != N - 1 && ty != N - 1 {
                continue;
            }
            let mut samples = Vec::new();
            for sy in 0..8 {
                for sx in 0..8 {
                    let x = (((tx * 8 + sx) * 2 + 1) * width as usize / (N * 16))
                        .min(width as usize - 1);
                    let y = (((ty * 8 + sy) * 2 + 1) * height as usize / (N * 16))
                        .min(height as usize - 1);
                    let i = (y * width as usize + x) * 4;
                    samples.push([pixels[i], pixels[i + 1], pixels[i + 2]]);
                }
            }
            let mut levels: Vec<_> = samples.iter().map(|p| luminance(p)).collect();
            tiles.push((median(&mut levels), samples));
        }
    }
    tiles.sort_by(|a, b| a.0.total_cmp(&b.0));
    // Use several typical dark sky tiles, avoiding both bright nebulosity and
    // unusually dark outliers that would create a visible black border.
    let target = tiles[tiles.len() / 4].0;
    tiles.sort_by(|a, b| (a.0 - target).abs().total_cmp(&(b.0 - target).abs()));
    let samples: Vec<_> = tiles.into_iter().take(12).flat_map(|(_, p)| p).collect();
    let mut levels: Vec<_> = samples.iter().map(|p| luminance(p)).collect();
    let sky_level = median(&mut levels);
    let mut deviations: Vec<_> = samples
        .iter()
        .map(|p| (luminance(p) - sky_level).abs())
        .collect();
    let sigma = 1.4826 * median(&mut deviations);
    let black = 0.0;
    let map = |v: u8| v;
    let out = pixels.to_vec();
    let mut rgb = [0.0; 4];
    for c in 0..3 {
        let mut channel: Vec<_> = samples.iter().map(|p| map(p[c]) as f32 / 255.0).collect();
        rgb[c] = median(&mut channel);
    }
    rgb[3] = sigma.clamp(0.0, 0.035);
    let mut noise = [[0.0; 4]; 64];
    let limit = (3.0 * rgb[3]).max(1.0 / 255.0);
    for (i, residual) in noise.iter_mut().enumerate() {
        let sample = samples[(i * 137 + 19) % samples.len()];
        for c in 0..3 {
            residual[c] = (map(sample[c]) as f32 / 255.0 - rgb[c]).clamp(-limit, limit);
        }
    }
    (
        out,
        Sky {
            rgba: rgb,
            noise,
            black,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn overlay_contains_only_positive_image_signal() {
        let base = [40, 50, 60, 255, 40, 50, 60, 255];
        let original = [40, 50, 60, 255, 200, 190, 180, 255];
        let overlay = star_overlay(&original, &base, 0.0).unwrap();
        assert_eq!(overlay[3], 0);
        assert!(overlay[7] > 0);
        assert!(star_overlay(&original[..4], &base, 0.0).is_none());
    }
    #[test]
    fn preserves_display_pixels_and_estimates_sky() {
        let mut image = vec![40, 40, 40, 255].repeat(64 * 64);
        image[(32 * 64 + 32) * 4..][..4].copy_from_slice(&[200, 150, 100, 255]);
        let (out, sky) = prepare(64, 64, &image);
        assert_eq!(sky.black, 0.0);
        assert!((sky.rgba[0] - 40.0 / 255.0).abs() < 0.001);
        assert_eq!(out, image);
        assert!(out.chunks_exact(4).all(|p| p[3] == 255));
    }
}
