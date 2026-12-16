//! Loading and saving: FITS (built in), 32-bit TIFF, PNG, JPEG.
use crate::{debayer, i18n::tr, processing::Img};
use image::DynamicImage;
use rayon::prelude::*;
use std::{io::Write, path::Path, sync::{Arc, RwLock}};

#[derive(Clone)]
pub struct Meta {
    pub fits: bool,
    scale: f32,
    /// Extra header cards (80 characters each), shared by every working copy of the image
    /// so that edits made in the assistant reach the saved file.
    header: Arc<RwLock<Vec<String>>>,
    flip: bool,
}

fn is_fits(path: &Path) -> bool {
    let e = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
    ["fit", "fits", "fts"].contains(&e.as_str())
}

fn flip_rows(px: &mut [[f32; 3]], w: usize) {
    let h = px.len() / w;
    for y in 0..h / 2 {
        for x in 0..w {
            px.swap(y * w + x, (h - 1 - y) * w + x);
        }
    }
}

pub fn load(path: &Path) -> Result<(Img, Meta), String> {
    if is_fits(path) {
        return load_fits(path);
    }
    let mut reader = image::ImageReader::open(path).map_err(|e| e.to_string())?;
    reader.no_limits(); // 8K 32-bit exceeds the default memory limit
    let rgb = reader.decode().map_err(|e| e.to_string())?.into_rgb32f();
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    let px = rgb.pixels().map(|p| p.0).collect();
    Ok((Img { w, h, px }, Meta { fits: false, scale: 1.0, header: Default::default(), flip: true }))
}

fn load_fits(path: &Path) -> Result<(Img, Meta), String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let mut cards = Vec::new();
    let mut ended = false;
    for c in bytes.chunks_exact(80) {
        let card = String::from_utf8_lossy(c).into_owned();
        if card.starts_with("END     ") {
            ended = true;
            break;
        }
        cards.push(card);
    }
    if !ended {
        return Err(tr("Not a valid FITS file").into());
    }
    let get = |key: &str| {
        let prefix = format!("{key:<8}=");
        let card = cards.iter().find(|c| c.starts_with(&prefix))?;
        let v = card.get(10..)?.split('/').next()?;
        Some(v.trim().trim_matches('\'').trim().to_owned())
    };
    let num = |key: &str, d: f64| get(key).and_then(|v| v.parse().ok()).unwrap_or(d);

    let bitpix = num("BITPIX", 0.0) as i32;
    let (naxis, w, h) = (num("NAXIS", 0.0), num("NAXIS1", 0.0) as usize, num("NAXIS2", 0.0) as usize);
    let planes = if naxis == 3.0 { num("NAXIS3", 1.0) as usize } else { 1 };
    if ![8, 16, 32, -32, -64].contains(&bitpix) || w == 0 || h == 0 || ![1, 3].contains(&planes) {
        return Err(tr("Unsupported FITS layout").into());
    }
    // Colour-camera raw frame: debayered on load.
    let bayer = get("BAYERPAT").filter(|_| planes == 1);
    let cell = match &bayer {
        Some(p) => {
            let offset = |key| num(key, 0.0).rem_euclid(2.0) as usize;
            let cell = debayer::cell(p, offset("XBAYROFF"), offset("YBAYROFF"));
            Some(cell.filter(|_| w >= 4 && h >= 4).ok_or_else(|| tr("Unknown Bayer pattern").to_owned())?)
        }
        None => None,
    };
    let size = (bitpix.unsigned_abs() / 8) as usize;
    let start = ((cards.len() + 1) * 80).div_ceil(2880) * 2880;
    let data = bytes.get(start..start + w * h * planes * size).ok_or_else(|| tr("Truncated FITS file").to_owned())?;
    let (bzero, bscale) = (num("BZERO", 0.0), num("BSCALE", 1.0));
    let v: Vec<f32> = data
        .par_chunks_exact(size)
        .map(|b| {
            let raw = match bitpix {
                8 => b[0] as f64,
                16 => i16::from_be_bytes([b[0], b[1]]) as f64,
                32 => i32::from_be_bytes([b[0], b[1], b[2], b[3]]) as f64,
                -32 => f32::from_be_bytes([b[0], b[1], b[2], b[3]]) as f64,
                _ => f64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
            };
            let x = (raw * bscale + bzero) as f32;
            if x.is_finite() { x } else { 0.0 }
        })
        .collect();
    let scale = match bitpix {
        8 => 255.0,
        16 => 65535.0,
        32 => u32::MAX as f32,
        _ => {
            let max = v.par_iter().copied().reduce(|| 0.0, f32::max);
            if max > 1.0001 { max } else { 1.0 }
        }
    };
    let n = w * h;
    let last = planes - 1;
    let mut px: Vec<[f32; 3]> = (0..n)
        .into_par_iter()
        .map(|i| [v[i] / scale, v[last.min(1) * n + i] / scale, v[last * n + i] / scale])
        .collect();
    // Before the row flip: the pattern refers to the order stored in the file.
    if let Some(cell) = cell {
        let mosaic: Vec<f32> = px.iter().map(|p| p[0]).collect();
        px = debayer::debayer(&mosaic, w, h, cell);
    }
    let flip = get("ROWORDER").map_or(true, |r| r != "TOP-DOWN");
    if flip {
        flip_rows(&mut px, w);
    }
    let skip = ["SIMPLE", "BITPIX", "NAXIS", "BZERO", "BSCALE", "EXTEND", "BLANK"];
    let mut header: Vec<String> = cards.iter().filter(|c| !skip.iter().any(|k| c.starts_with(k))).cloned().collect();
    // The saved file is RGB, so it must not be taken for a raw frame again.
    if let Some(p) = bayer {
        header.retain(|c| !["BAYERPAT", "XBAYROFF", "YBAYROFF", "COLORTYP"].iter().any(|k| c.starts_with(k)));
        header.push(format!("{:<80.80}", format!("HISTORY DSOpus: debayered ({p})")));
    }
    Ok((Img { w, h, px }, Meta { fits: true, scale, header: Arc::new(RwLock::new(header)), flip }))
}

pub fn save(mut img: Img, meta: &Meta, path: &Path) -> Result<(), String> {
    if is_fits(path) {
        return save_fits(&mut img, meta, path).map_err(|e| e.to_string());
    }
    let e = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
    let buf: Vec<f32> = img.px.into_iter().flatten().collect();
    let rgb = image::Rgb32FImage::from_raw(img.w as u32, img.h as u32, buf).ok_or_else(|| tr("Bad size").to_owned())?;
    let out = DynamicImage::ImageRgb32F(rgb);
    match e.as_str() {
        "tif" | "tiff" => out.save(path),
        "jpg" | "jpeg" => out.to_rgb8().save(path),
        _ => out.to_rgb16().save(path),
    }
    .map_err(|e| e.to_string())
}

fn save_fits(img: &mut Img, meta: &Meta, path: &Path) -> std::io::Result<()> {
    if meta.flip {
        flip_rows(&mut img.px, img.w);
    }
    let card = |k: &str, v: String| format!("{:<80}", format!("{k:<8}= {v:>20}"));
    let mut head = card("SIMPLE", "T".into());
    for (k, v) in [("BITPIX", -32), ("NAXIS", 3), ("NAXIS1", img.w as i64), ("NAXIS2", img.h as i64), ("NAXIS3", 3)] {
        head += &card(k, v.to_string());
    }
    for c in meta.cards() {
        head += &format!("{:<80.80}", c);
    }
    head += &format!("{:<80}", "END");
    while head.len() % 2880 != 0 {
        head.push(' ');
    }
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(head.as_bytes())?;
    for c in 0..3 {
        for p in &img.px {
            f.write_all(&(p[c] * meta.scale).to_be_bytes())?;
        }
    }
    let rest = (2880 - img.px.len() * 12 % 2880) % 2880;
    f.write_all(&vec![0; rest])?;
    f.flush()
}

impl Meta {
    pub fn cards(&self) -> Vec<String> {
        self.header.read().map(|h| h.clone()).unwrap_or_default()
    }

    pub fn set_cards(&self, cards: Vec<String>) {
        if let Ok(mut h) = self.header.write() {
            *h = cards;
        }
    }

    /// The file stores its rows bottom first.
    pub fn bottom_up(&self) -> bool {
        self.fits && self.flip
    }

    /// Same header, but samples written as 0..1 (for exchange with GraXpert).
    pub fn unit(&self) -> Meta {
        Meta { scale: 1.0, ..self.clone() }
    }
}
