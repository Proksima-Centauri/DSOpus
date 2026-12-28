//! Wang et al. (2025), Gaia + LAMOST. The published v3 table contains
//! one parametric reddening profile per RING HEALPix pixel (Nside=1024).
//! The density is the derivative of the fitted cumulative E(B-V) profile.
use crate::{
    dust_map::{header, sample_grid, DustVolume},
    plate_solver::AstrometricSolution,
};
use std::{
    collections::HashMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

const NSIDE: i64 = 1024;
const PIXELS: u64 = 12 * 1024 * 1024;

/// HEALPix RING ang2pix, Galactic longitude and latitude in radians.
fn ring_pixel(lon: f64, lat: f64, n: i64) -> u64 {
    let z = lat.sin().clamp(-1.0, 1.0);
    let za = z.abs();
    let tt = lon.rem_euclid(std::f64::consts::TAU) / std::f64::consts::FRAC_PI_2;
    let cap = 2 * n * (n - 1);
    let pix = if za <= 2.0 / 3.0 {
        let jp = (n as f64 * (0.5 + tt - 0.75 * z)).floor() as i64;
        let jm = (n as f64 * (0.5 + tt + 0.75 * z)).floor() as i64;
        let ir = n + 1 + jp - jm;
        let shift = 1 - (ir & 1);
        let ip = (jp + jm - n + shift + 1).div_euclid(2) + 1;
        cap + (ir - 1) * 4 * n + ((ip - 1).rem_euclid(4 * n))
    } else {
        let tp = tt - tt.floor();
        let tmp = n as f64 * (3.0 * (1.0 - za)).sqrt();
        let jp = (tp * tmp).floor() as i64;
        let jm = ((1.0 - tp) * tmp).floor() as i64;
        let ir = jp + jm + 1;
        let ip = (tt * ir as f64).floor() as i64 + 1;
        if z >= 0.0 {
            2 * ir * (ir - 1) + ip - 1
        } else {
            12 * n * n - 2 * ir * (ir + 1) + ip - 1
        }
    };
    pix.clamp(0, 12 * n * n - 1) as u64
}

fn logistic(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Parameters and distance use kpc, density uses E(B-V) per kpc.
fn density(p: &[f64; 21], pc: f64) -> Option<f32> {
    let x = pc / 1000.0;
    let max = p[20];
    if !x.is_finite() || x <= 0.0 || !max.is_finite() || x > max {
        return None;
    }
    let mut value = 0.0;
    let sin_b = p[0].to_radians().abs().sin();
    if p[1].is_finite() && x >= p[1] && p[2].is_finite() && p[2] > 0.0 && p[3].is_finite() {
        value += p[3] * (-x * sin_b / p[2]).exp();
    }
    for i in 0..4 {
        let amplitude = p[4 + i];
        let span = p[8 + i];
        let distance = p[12 + i];
        if !amplitude.is_finite()
            || amplitude <= 0.0
            || !span.is_finite()
            || span <= 0.0
            || !distance.is_finite()
            || !p[1].is_finite()
        {
            continue;
        }
        let center = distance + 2.0 * span + p[1];
        let slope = 5.0 / span;
        let scale = amplitude * (1.0 + (-slope * center).exp());
        let s = logistic(slope * (x - center));
        value += slope * scale * s * (1.0 - s);
    }
    (value.is_finite() && value >= 0.0).then_some(value as f32)
}

pub fn sample(
    path: &Path,
    solution: &AstrometricSolution,
    distance: f64,
    height: f64,
) -> Result<DustVolume, String> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let primary = header(&mut file)?;
    let table = header(&mut file)?;
    let field_names = [
        "b_lim",
        "bubble",
        "h",
        "diffuse_dust_rho",
        "Cum_EBV_1",
        "Cum_EBV_2",
        "Cum_EBV_3",
        "Cum_EBV_4",
        "span_1",
        "span_2",
        "span_3",
        "span_4",
        "distance_1",
        "distance_2",
        "distance_3",
        "distance_4",
        "sigma",
        "sigma_0_2",
        "sigma_1_4",
        "sigma_2_max",
        "max_distance",
    ];
    if primary.get("NAXIS").map(String::as_str) != Some("0")
        || table.get("XTENSION").map(String::as_str) != Some("BINTABLE")
        || table.get("NAXIS1").map(String::as_str) != Some("84")
        || table.get("NAXIS2").and_then(|v| v.parse::<u64>().ok()) != Some(PIXELS)
        || table.get("TFIELDS").map(String::as_str) != Some("21")
    {
        return Err("Nieobsługiwany format mapy Wang v3.".into());
    }
    let mut offsets = [0usize; 21];
    for (i, name) in field_names.iter().enumerate() {
        let col = (1..=21)
            .find(|j| {
                table
                    .get(&format!("TTYPE{j}"))
                    .is_some_and(|s| s.eq_ignore_ascii_case(name))
            })
            .ok_or_else(|| format!("Brak kolumny mapy Wang {name}."))?;
        if table.get(&format!("TFORM{col}")).map(String::as_str) != Some("E") {
            return Err("Nieobsługiwany typ kolumny Wang.".into());
        }
        offsets[i] = (col - 1) * 4;
    }
    let start = file.stream_position().map_err(|e| e.to_string())?;
    let mut cache = HashMap::<u64, [f64; 21]>::new();
    sample_grid(
        solution,
        distance,
        height,
        (0.0, 100_000.0),
        |l, b, d, _| {
            let pix = ring_pixel(l, b, NSIDE);
            let p = if let Some(p) = cache.get(&pix) {
                *p
            } else {
                file.seek(SeekFrom::Start(start + pix * 84))
                    .map_err(|e| e.to_string())?;
                let mut row = [0u8; 84];
                file.read_exact(&mut row).map_err(|e| e.to_string())?;
                let p =
                    offsets.map(|i| f32::from_be_bytes(row[i..i + 4].try_into().unwrap()) as f64);
                cache.insert(pix, p);
                p
            };
            Ok(density(&p, d))
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires DSOPUS_TEST_WANG pointing to the unpacked Wang v3 FITS"]
    fn reads_real_wang_map() {
        let path = std::env::var_os("DSOPUS_TEST_WANG").expect("set DSOPUS_TEST_WANG");
        let solution =
            crate::plate_solver::parse_solution(include_str!("../tests/fixtures/ngc281w_wcs.json"))
                .unwrap();
        let volume = sample(Path::new(&path), &solution, 2800.0, 40.0).unwrap();
        assert!(volume.dust_percentiles_pc[0] < volume.dust_percentiles_pc[1]);
        assert!(volume.sample(0.5, 0.5, 0.5).is_finite());
        eprintln!("Wang NGC 281: {:?}", volume.dust_percentiles_pc);
        for (name, ra, dec, distance) in [
            ("Carina", 161.265, -59.684, 2300.0),
            ("Orion", 83.82, -5.39, 400.0),
        ] {
            let mut json: serde_json::Value =
                serde_json::from_str(include_str!("../tests/fixtures/ngc281w_wcs.json")).unwrap();
            json["solution"]["wcs"]["ra"] = ra.into();
            json["solution"]["wcs"]["dec"] = dec.into();
            let solution = crate::plate_solver::parse_solution(&json.to_string()).unwrap();
            let volume = sample(Path::new(&path), &solution, distance, 40.0).unwrap();
            assert!(volume.dust_percentiles_pc[0] < volume.dust_percentiles_pc[1]);
            eprintln!("Wang {name}: {:?}", volume.dust_percentiles_pc);
        }
    }
    #[test]
    fn ring_coordinates_are_in_bounds() {
        assert_eq!(ring_pixel(0.0, 0.0, 1), 4);
        for b in -90..=90 {
            for l in 0..360 {
                assert!(
                    ring_pixel((l as f64).to_radians(), (b as f64).to_radians(), NSIDE) < PIXELS
                );
            }
        }
    }
    #[test]
    fn profile_respects_reliable_distance_and_cloud_peak() {
        let mut p = [0.0; 21];
        p[0] = 10.0;
        p[1] = 0.1;
        p[2] = 0.15;
        p[3] = 0.01;
        p[4] = 1.0;
        p[8] = 0.1;
        p[12] = 2.0;
        p[20] = 5.0;
        assert!(density(&p, 2300.0).unwrap() > density(&p, 1000.0).unwrap());
        assert!(density(&p, 6000.0).is_none());
    }
}
