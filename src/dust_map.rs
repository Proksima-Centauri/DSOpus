//! Edenhofer et al. (2023), mean 3D dust density, Zenodo 8187943 (CC BY 4.0).
//! The published FITS image is indexed by nested Galactic HEALPix and radial bin.
use crate::{plate_solver::AstrometricSolution, progress::Monitor};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    time::Duration,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Edenhofer,
    Edenhofer2,
    Leike,
    Bayestar,
    Decaps,
    Wang,
}

impl Source {
    pub const ALL: [Self; 6] = [
        Self::Edenhofer,
        Self::Edenhofer2,
        Self::Leike,
        Self::Bayestar,
        Self::Decaps,
        Self::Wang,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Self::Edenhofer => "Edenhofer · 1,25 kpc",
            Self::Edenhofer2 => "Edenhofer · 2 kpc",
            Self::Leike => "Leike · 2020",
            Self::Bayestar => "Bayestar · 2019",
            Self::Decaps => "DECaPS · 3D",
            Self::Wang => "Wang · Gaia + LAMOST",
        }
    }
    pub fn size_label(self) -> &'static str {
        match self {
            Self::Edenhofer => "3,25 GB · do 1,25 kpc",
            Self::Edenhofer2 => "4,12 GB · do 2 kpc, mniej danych",
            Self::Leike => "2,37 GB · lokalny obszar Galaktyki",
            Self::Bayestar => "około 0,7 GB · północne niebo",
            Self::Decaps => "około 8 GB · południowa płaszczyzna Galaktyki",
            Self::Wang => "0,42 GB pobierania · 1,06 GB po rozpakowaniu · całe niebo",
        }
    }
    pub fn path(self) -> PathBuf {
        let file = match self {
            Self::Edenhofer => "edenhofer2023-mean-and-std-healpix.fits",
            Self::Edenhofer2 => "edenhofer2023-2kpc-healpix.fits",
            Self::Leike => "leike2020-mean-std.h5",
            Self::Bayestar => "bayestar2019.h5",
            Self::Decaps => "decaps-mean.h5",
            Self::Wang => "wang2025.fits",
        };
        gtk::glib::user_data_dir().join("dsopus/dust").join(file)
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
struct DownloadSpec {
    url: String,
    size: u64,
    md5: String,
}

fn spec(source: Source) -> Result<DownloadSpec, String> {
    let fixed = |url: &str, size, md5: &str| {
        Ok(DownloadSpec {
            url: url.into(),
            size,
            md5: md5.into(),
        })
    };
    match source {
        Source::Edenhofer => fixed("https://zenodo.org/records/8187943/files/mean_and_std_healpix.fits?download=1",
            3_252_715_200, "10c823a5fcf81b47b6e15530bcdf54dc"),
        Source::Edenhofer2 => fixed("https://zenodo.org/records/10658339/files/validation_with_less_data_but_2kpc_mean_and_std_healpix.fits?download=1",
            4_120_937_280, "0826b2f4cdfccad69bdc5e2d85bb4c54"),
        Source::Leike => fixed("https://zenodo.org/records/3993082/files/mean_std.h5?download=1",
            2_365_636_096, "1ea998fdaef58f53da639356362223ba"),
        // Academic mirror of the published Bayestar file. The pinned digest is
        // for this exact mirror copy.
        Source::Bayestar => fixed("https://users.flatironinstitute.org/~apricewhelan/data/surveys/dustmaps/bayestar/bayestar2019.h5",
            727_902_836, "ab815d2fd3068d1b81a1bd61fb18a722"),
        Source::Decaps => dataverse_spec("10.7910/DVN/J9JCKO", "decaps_mean.h5"),
        Source::Wang => fixed("https://github.com/Grapeknight/dustmaps3d/releases/download/v3/data_v3.fits.gz",
            420_972_773, "sha256:2baa6d2529b880c84800ef64718abbcc44bdbe4fd8a8261beeb2e9b129a14f01"),
    }
}

fn dataverse_spec(doi: &str, filename: &str) -> Result<DownloadSpec, String> {
    let metadata: serde_json::Value =
        ureq::get("https://dataverse.harvard.edu/api/datasets/:persistentId")
            .query("persistentId", &format!("doi:{doi}"))
            .timeout(Duration::from_secs(30))
            .call()
            .map_err(|e| format!("Nie można odczytać metadanych Harvard Dataverse: {e}"))?
            .into_json()
            .map_err(|e| e.to_string())?;
    let files = metadata["data"]["latestVersion"]["files"]
        .as_array()
        .ok_or("Brak listy plików Dataverse")?;
    let file = files
        .iter()
        .map(|f| &f["dataFile"])
        .find(|f| f["filename"].as_str() == Some(filename))
        .ok_or("Nie znaleziono pliku mapy w Dataverse")?;
    let id = file["id"].as_u64().ok_or("Brak identyfikatora pliku")?;
    let size = file["filesize"]
        .as_u64()
        .filter(|n| *n > 0)
        .ok_or("Brak rozmiaru pliku")?;
    let checksum = &file["checksum"];
    if !checksum["type"]
        .as_str()
        .is_some_and(|s| s.eq_ignore_ascii_case("MD5"))
    {
        return Err("Dataverse nie podał sumy MD5 pliku.".into());
    }
    let md5 = checksum["value"]
        .as_str()
        .filter(|s| s.len() == 32 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        .ok_or("Nieprawidłowa suma MD5")?
        .to_owned();
    Ok(DownloadSpec {
        url: format!("https://dataverse.harvard.edu/api/access/datafile/{id}"),
        size,
        md5,
    })
}

pub fn path() -> PathBuf {
    Source::Edenhofer.path()
}

/// Download only on explicit request. Preserve partial downloads for resuming.
pub fn download(source: Source, monitor: &Monitor) -> Result<PathBuf, String> {
    let dest = download_file(source, monitor)?;
    if source == Source::Wang {
        return unpack_wang(&dest, &source.path(), monitor);
    }
    Ok(dest)
}

fn download_file(source: Source, monitor: &Monitor) -> Result<PathBuf, String> {
    let dest = if source == Source::Wang {
        source.path().with_extension("fits.gz")
    } else {
        source.path()
    };
    let dir = dest.parent().ok_or("Brak folderu danych")?;
    fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let lock_path = if source == Source::Edenhofer {
        dir.join("edenhofer.lock")
    } else {
        dest.with_extension("lock")
    };
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(lock_path)
        .map_err(|e| e.to_string())?;
    fs2::FileExt::try_lock_exclusive(&lock).map_err(|_| "Mapa jest już pobierana")?;
    let metadata_path = dest.with_extension("metadata.json");
    if source == Source::Decaps && dest.exists() {
        if let Ok(bytes) = fs::read(&metadata_path) {
            if let Ok(cached) = serde_json::from_slice::<DownloadSpec>(&bytes) {
                if verify(&dest, &cached, monitor)? {
                    return Ok(dest);
                }
            }
        }
    }
    let spec = spec(source)?;
    if dest.exists() && verify(&dest, &spec, monitor)? {
        return Ok(dest);
    }
    let partial = dest.with_file_name(format!(
        "{}.part",
        dest.file_name().unwrap().to_string_lossy()
    ));
    let existing = fs::metadata(&partial).map(|m| m.len()).unwrap_or(0);
    if existing > spec.size {
        return Err("Nieprawidłowy rozmiar częściowego pliku mapy.".into());
    }
    if fs2::available_space(dir).map_err(|e| e.to_string())? < spec.size - existing {
        return Err("Za mało miejsca na pobranie mapy.".into());
    }
    if existing < spec.size {
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(30))
            .timeout_read(Duration::from_secs(60))
            .build();
        let request = |url: &str| {
            let mut req = agent.get(url);
            if existing > 0 {
                req = req.set("Range", &format!("bytes={existing}-"));
            }
            req.call()
        };
        let response = match request(&spec.url) {
            Ok(response) => response,
            Err(_) if source == Source::Wang => {
                request("https://nadc.china-vo.org/res/file_upload/download?id=51939")
                    .map_err(|e| format!("Nie można pobrać mapy Wang z obu źródeł: {e}"))?
            }
            Err(e) => return Err(e.to_string()),
        };
        let resume = response.status() == 206;
        if resume
            && !response
                .header("Content-Range")
                .is_some_and(|s| s.starts_with(&format!("bytes {existing}-")))
        {
            return Err("Serwer zwrócił nieprawidłowy zakres danych.".into());
        }
        let mut count = if resume { existing } else { 0 };
        let mut out = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(!resume)
            .append(resume)
            .open(&partial)
            .map_err(|e| e.to_string())?;
        let mut reader = response.into_reader();
        let mut buf = vec![0; 256 * 1024];
        loop {
            if monitor.cancelled() {
                return Err("Anulowano pobieranie.".into());
            }
            let n = reader.read(&mut buf).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            count += n as u64;
            if count > spec.size {
                return Err("Plik przekracza oczekiwany rozmiar.".into());
            }
            out.write_all(&buf[..n]).map_err(|e| e.to_string())?;
            monitor.set_fraction(count as f64 / spec.size as f64);
        }
        out.sync_all().map_err(|e| e.to_string())?;
    }
    if !verify(&partial, &spec, monitor)? {
        let _ = fs::remove_file(&partial);
        return Err("Suma kontrolna mapy jest nieprawidłowa. Pobierz ją ponownie.".into());
    }
    fs::rename(&partial, &dest).map_err(|e| e.to_string())?;
    if source == Source::Decaps {
        if let Ok(bytes) = serde_json::to_vec(&spec) {
            let _ = fs::write(metadata_path, bytes);
        }
    }
    Ok(dest)
}

fn verify(path: &Path, spec: &DownloadSpec, monitor: &Monitor) -> Result<bool, String> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    if file.metadata().map_err(|e| e.to_string())?.len() != spec.size {
        return Ok(false);
    }
    use sha2::{Digest, Sha256};
    let mut ctx = md5::Context::new();
    let mut sha = Sha256::new();
    let mut buf = vec![0; 1024 * 1024];
    loop {
        if monitor.cancelled() {
            return Err("Anulowano sprawdzanie mapy.".into());
        }
        let n = file.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        if spec.md5.starts_with("sha256:") {
            sha.update(&buf[..n]);
        } else {
            ctx.consume(&buf[..n]);
        }
    }
    let actual = if spec.md5.starts_with("sha256:") {
        format!("sha256:{:x}", sha.finalize())
    } else {
        format!("{:x}", ctx.compute())
    };
    Ok(actual.eq_ignore_ascii_case(&spec.md5))
}

fn unpack_wang(archive: &Path, dest: &Path, monitor: &Monitor) -> Result<PathBuf, String> {
    const SIZE: u64 = 1_056_974_400;
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(dest.with_extension("unpack.lock"))
        .map_err(|e| e.to_string())?;
    fs2::FileExt::try_lock_exclusive(&lock).map_err(|_| "Mapa jest już rozpakowywana.")?;
    if fs::metadata(dest).is_ok_and(|m| m.len() == SIZE) {
        return Ok(dest.to_owned());
    }
    let partial = dest.with_extension("fits.unpacking");
    let existing = fs::metadata(&partial).map(|m| m.len()).unwrap_or(0);
    let dir = dest.parent().ok_or("Brak folderu mapy.")?;
    if fs2::available_space(dir)
        .map_err(|e| e.to_string())?
        .saturating_add(existing)
        < SIZE
    {
        return Err("Za mało miejsca na rozpakowanie mapy Wang (1,06 GB).".into());
    }
    let mut input = flate2::read::GzDecoder::new(File::open(archive).map_err(|e| e.to_string())?);
    let mut out = File::create(&partial).map_err(|e| e.to_string())?;
    let mut buffer = vec![0; 256 * 1024];
    let mut count = 0u64;
    loop {
        if monitor.cancelled() {
            return Err("Anulowano rozpakowywanie.".into());
        }
        let n = input.read(&mut buffer).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        count += n as u64;
        if count > SIZE {
            return Err("Nieprawidłowy rozmiar mapy Wang.".into());
        }
        out.write_all(&buffer[..n]).map_err(|e| e.to_string())?;
        monitor.set_fraction(count as f64 / SIZE as f64);
    }
    if count != SIZE {
        return Err("Niepełna mapa Wang.".into());
    }
    out.sync_all().map_err(|e| e.to_string())?;
    drop(out);
    fs::rename(&partial, dest).map_err(|e| e.to_string())?;
    Ok(dest.to_owned())
}

#[derive(Clone, Debug)]
pub struct DustVolume {
    pub near_pc: f64,
    pub far_pc: f64,
    pub side: usize,
    pub layers: usize,
    /// Distances enclosing 10–90% of the integrated dust density in the sampled window.
    pub dust_percentiles_pc: [f64; 2],
    /// Relative density, x fastest, then y, then distance.
    values: Vec<f32>,
}

fn density_percentiles(profile: &[f64], near: f64, far: f64) -> [f64; 2] {
    let areas: Vec<_> = profile.windows(2).map(|p| (p[0] + p[1]) * 0.5).collect();
    let total: f64 = areas.iter().sum();
    let quantile = |fraction: f64| {
        let mut cumulative = 0.0;
        for (i, area) in areas.iter().enumerate() {
            if cumulative + area >= total * fraction && *area > 0.0 {
                let part = ((total * fraction - cumulative) / area).clamp(0.0, 1.0);
                return near + (far - near) * (i as f64 + part) / areas.len() as f64;
            }
            cumulative += area;
        }
        far
    };
    [quantile(0.1), quantile(0.9)]
}
impl DustVolume {
    #[cfg(test)]
    pub(crate) fn test_uniform() -> Self {
        Self { near_pc: 100.0, far_pc: 200.0, side: 2, layers: 2,
            dust_percentiles_pc: [110.0, 190.0], values: vec![1.0; 8] }
    }

    pub fn sample(&self, u: f32, v: f32, t: f32) -> f32 {
        let coord = |x: f32, n: usize| {
            let f = x.clamp(0.0, 1.0) * (n - 1) as f32;
            let a = f.floor() as usize;
            (a, (a + 1).min(n - 1), f - a as f32)
        };
        let (x0, x1, fx) = coord(u, self.side);
        let (y0, y1, fy) = coord(v, self.side);
        let (z0, z1, fz) = coord(t, self.layers);
        let at = |x, y, z| self.values[(z * self.side + y) * self.side + x];
        let mix = |a: f32, b: f32, f: f32| a + (b - a) * f;
        let plane = |z| {
            mix(
                mix(at(x0, y0, z), at(x1, y0, z), fx),
                mix(at(x0, y1, z), at(x1, y1, z), fx),
                fy,
            )
        };
        mix(plane(z0), plane(z1), fz)
    }
}

struct Map {
    file: File,
    offset: u64,
    nside: u32,
    radii: Vec<f64>,
}

// Read a FITS header in 2880-byte blocks without loading the image into memory.
pub(crate) fn header(file: &mut File) -> Result<std::collections::HashMap<String, String>, String> {
    let mut fields = std::collections::HashMap::new();
    for _ in 0..100 {
        let mut block = [0u8; 2880];
        file.read_exact(&mut block).map_err(|e| e.to_string())?;
        for card in block.chunks_exact(80) {
            let s = String::from_utf8_lossy(card);
            let key = s[..8].trim();
            if key == "END" {
                return Ok(fields);
            }
            if &s[8..10] == "= " {
                let value = s[10..].trim_start();
                let value = if let Some(rest) = value.strip_prefix('\'') {
                    rest.split('\'').next().unwrap_or("").trim().to_owned()
                } else {
                    value.split('/').next().unwrap_or("").trim().to_owned()
                };
                fields.insert(key.to_owned(), value);
            }
        }
    }
    Err("Zbyt długi nagłówek FITS.".into())
}
fn number(h: &std::collections::HashMap<String, String>, key: &str) -> Result<u64, String> {
    h.get(key)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("Brak pola FITS {key}"))
}
fn skip(file: &mut File, bytes: u64) -> Result<(), String> {
    let padded = bytes.div_ceil(2880) * 2880;
    file.seek(SeekFrom::Current(padded as i64))
        .map_err(|e| e.to_string())?;
    Ok(())
}
impl Map {
    fn open(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path).map_err(|e| e.to_string())?;
        let primary = header(&mut file)?;
        if primary.get("SIMPLE").map(String::as_str) != Some("T") || number(&primary, "NAXIS")? != 0
        {
            return Err("Nieobsługiwany plik mapy FITS.".into());
        }
        let mean = header(&mut file)?;
        let nside = number(&mean, "NSIDE")?;
        let pixels = number(&mean, "NAXIS1")?;
        let bins = number(&mean, "NAXIS2")?;
        if mean.get("EXTNAME").map(String::as_str) != Some("MEAN")
            || mean.get("ORDERING").map(String::as_str) != Some("NEST")
            || mean.get("BITPIX").map(String::as_str) != Some("-32")
            || nside != 256
            || pixels != 12 * nside * nside
            || !matches!(bins, 516 | 654)
        {
            return Err("Nieobsługiwana geometria mapy Edenhofer.".into());
        }
        let offset = file.stream_position().map_err(|e| e.to_string())?;
        let image_bytes = pixels * bins * 4;
        skip(&mut file, image_bytes)?;
        let std = header(&mut file)?;
        if std.get("EXTNAME").map(String::as_str) != Some("STD.") {
            return Err("Brak warstwy STD mapy.".into());
        }
        skip(&mut file, image_bytes)?;
        let radial = header(&mut file)?;
        if radial.get("EXTNAME").map(String::as_str) != Some("RADIAL PIXEL CENTERS")
            || number(&radial, "NAXIS1")? != 4
            || number(&radial, "NAXIS2")? != bins
            || radial.get("TFORM1").map(String::as_str) != Some("E")
        {
            return Err("Nieprawidłowa siatka odległości.".into());
        }
        let mut radii = Vec::new();
        for _ in 0..bins {
            let mut b = [0; 4];
            file.read_exact(&mut b).map_err(|e| e.to_string())?;
            radii.push(f32::from_be_bytes(b) as f64);
        }
        if radii.iter().any(|r| !r.is_finite() || *r <= 0.0)
            || radii.windows(2).any(|p| p[0] >= p[1])
        {
            return Err("Nieprawidłowe odległości w mapie.".into());
        }
        Ok(Self {
            file,
            offset,
            nside: nside as u32,
            radii,
        })
    }
    fn value(&mut self, lon: f64, lat: f64, distance: f64) -> Result<Option<f32>, String> {
        if distance < self.radii[0] || distance > *self.radii.last().unwrap() {
            return Ok(None);
        }
        let pixel = healpix_nested(self.nside, lon, lat);
        let hi = self
            .radii
            .partition_point(|r| *r < distance)
            .min(self.radii.len() - 1);
        let lo = hi.saturating_sub(1);
        let mut read = |r: usize| -> Result<f32, String> {
            let pos =
                self.offset + ((r as u64 * 12 * self.nside as u64 * self.nside as u64) + pixel) * 4;
            self.file
                .seek(SeekFrom::Start(pos))
                .map_err(|e| e.to_string())?;
            let mut b = [0; 4];
            self.file.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(f32::from_be_bytes(b))
        };
        let a = read(lo)?;
        let b = read(hi)?;
        if !a.is_finite() || !b.is_finite() || a < 0.0 || b < 0.0 {
            return Ok(None);
        }
        let f = if lo == hi {
            0.0
        } else {
            (distance - self.radii[lo]) / (self.radii[hi] - self.radii[lo])
        };
        Ok(Some(a + (b - a) * f as f32))
    }
}

/// ICRS to Galactic rotation (IAU/J2000).
pub(crate) fn galactic(ra: f64, dec: f64) -> (f64, f64) {
    let (a, d) = (ra.to_radians(), dec.to_radians());
    let p = [d.cos() * a.cos(), d.cos() * a.sin(), d.sin()];
    let m = [
        [-0.0548755604, -0.8734370902, -0.4838350155],
        [0.4941094279, -0.4448296300, 0.7469822445],
        [-0.8676661490, -0.1980763734, 0.4559837762],
    ];
    let q = m.map(|row| row.iter().zip(p).map(|(x, y)| x * y).sum::<f64>());
    (
        q[1].atan2(q[0]).rem_euclid(std::f64::consts::TAU),
        q[2].clamp(-1.0, 1.0).asin(),
    )
}

/// HEALPix NESTED ang2pix, longitude and latitude in radians.
pub(crate) fn healpix_nested(nside: u32, lon: f64, lat: f64) -> u64 {
    let n = nside as i64;
    let z = lat.sin();
    let za = z.abs();
    let tt = lon.rem_euclid(std::f64::consts::TAU) / (std::f64::consts::FRAC_PI_2);
    let (face, ix, iy) = if za <= 2.0 / 3.0 {
        let jp = (n as f64 * (0.5 + tt - 0.75 * z)).floor() as i64;
        let jm = (n as f64 * (0.5 + tt + 0.75 * z)).floor() as i64;
        let ifp = jp / n;
        let ifm = jm / n;
        let face = if ifp == ifm {
            (ifp & 3) + 4
        } else if ifp < ifm {
            ifp & 3
        } else {
            (ifm & 3) + 8
        };
        (face, jm.rem_euclid(n), n - jp.rem_euclid(n) - 1)
    } else {
        let ntt = (tt.floor() as i64).min(3);
        let tp = tt - ntt as f64;
        let tmp = n as f64 * (3.0 * (1.0 - za)).sqrt();
        let jp = ((tp * tmp).floor() as i64).min(n - 1);
        let jm = (((1.0 - tp) * tmp).floor() as i64).min(n - 1);
        if z >= 0.0 {
            (ntt, n - jm - 1, n - jp - 1)
        } else {
            (ntt + 8, jp, jm)
        }
    };
    let mut code = 0u64;
    for bit in 0..nside.trailing_zeros() {
        code |= (((ix as u64) >> bit) & 1) << (2 * bit);
        code |= (((iy as u64) >> bit) & 1) << (2 * bit + 1);
    }
    face as u64 * nside as u64 * nside as u64 + code
}

/// Sample the map around the catalog distance. Dust is a proxy for structure,
/// and does not establish the depth of the emitting nebula.
pub fn sample_field(
    solution: &AstrometricSolution,
    distance: f64,
    height_pc: f64,
) -> Result<DustVolume, String> {
    sample_source(Source::Edenhofer, solution, distance, height_pc)
}

pub fn sample_source(
    source: Source,
    solution: &AstrometricSolution,
    distance: f64,
    height_pc: f64,
) -> Result<DustVolume, String> {
    if matches!(source, Source::Leike | Source::Bayestar | Source::Decaps) {
        return crate::dust_hdf5::sample(source, solution, distance, height_pc);
    }
    if source == Source::Wang {
        return crate::dust_wang::sample(&source.path(), solution, distance, height_pc);
    }
    let mut map = Map::open(&source.path())?;
    let bounds = (map.radii[0], *map.radii.last().unwrap());
    sample_grid(solution, distance, height_pc, bounds, |l, b, d, _| {
        map.value(l, b, d)
    })
}

pub(crate) fn sample_grid(
    solution: &AstrometricSolution,
    distance: f64,
    height_pc: f64,
    bounds: (f64, f64),
    mut value_at: impl FnMut(f64, f64, f64, f64) -> Result<Option<f32>, String>,
) -> Result<DustVolume, String> {
    let half = (height_pc * 0.325).clamp(10.0, 150.0);
    let half = half.min(distance - bounds.0).min(bounds.1 - distance);
    let near = distance - half;
    let far = distance + half;
    if !distance.is_finite() || distance < bounds.0 || distance > bounds.1 || far <= near {
        return Err("Odległość mgławicy jest poza zakresem mapy.".into());
    }
    const SIDE: usize = 24;
    const LAYERS: usize = 19;
    let mut values = Vec::with_capacity(SIDE * SIDE * LAYERS);
    let mut directions = Vec::new();
    for y in 0..SIDE {
        for x in 0..SIDE {
            let px = (x as f64 / (SIDE - 1) as f64) * (solution.width as f64 - 1.0);
            let py = (y as f64 / (SIDE - 1) as f64) * (solution.height as f64 - 1.0);
            let sky = solution.pixel_to_sky(px, py).map_err(|e| e.to_string())?;
            directions.push(galactic(sky.ra_deg, sky.dec_deg));
        }
    }
    let mut valid = 0;
    for z in 0..LAYERS {
        let d = near + (far - near) * z as f64 / (LAYERS - 1) as f64;
        for &(l, b) in &directions {
            let value = value_at(l, b, d, (far - near) / (LAYERS - 1) as f64)?;
            if value.is_some() {
                valid += 1;
            }
            values.push(value.unwrap_or(0.0));
        }
    }
    if valid < values.len() / 2 {
        return Err("Brak wystarczających danych pyłu w tym polu.".into());
    }
    let mut positive: Vec<_> = values.iter().copied().filter(|v| *v > 0.0).collect();
    if positive.is_empty() {
        return Err("Brak dodatniej gęstości pyłu w tym polu.".into());
    }
    let profile: Vec<f64> = values
        .chunks_exact(SIDE * SIDE)
        .map(|layer| layer.iter().map(|v| f64::from(*v)).sum())
        .collect();
    let dust_percentiles_pc = density_percentiles(&profile, near, far);
    let idx = (positive.len() - 1) * 95 / 100;
    let high = *positive.select_nth_unstable_by(idx, f32::total_cmp).1;
    for v in &mut values {
        *v = (*v / high).clamp(0.0, 1.0);
    }
    Ok(DustVolume {
        near_pc: near,
        far_pc: far,
        side: SIDE,
        layers: LAYERS,
        dust_percentiles_pc,
        values,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reads_radial_density_from_fits() {
        fn write_header(file: &mut File, fields: &[(&str, &str)]) {
            let mut bytes = Vec::new();
            for (key, value) in fields {
                bytes.extend_from_slice(format!("{key:<8}= {value:<70}").as_bytes());
            }
            bytes.extend_from_slice(format!("{:<80}", "END").as_bytes());
            bytes.resize(bytes.len().div_ceil(2880) * 2880, b' ');
            file.write_all(&bytes).unwrap();
        }
        let path =
            std::env::temp_dir().join(format!("dsopus-dust-test-{}.fits", std::process::id()));
        let mut f = OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        write_header(&mut f, &[("SIMPLE", "T"), ("NAXIS", "0")]);
        let image = [
            ("EXTNAME", "'MEAN'"),
            ("NSIDE", "256"),
            ("NAXIS1", "786432"),
            ("NAXIS2", "516"),
            ("BITPIX", "-32"),
            ("ORDERING", "'NEST'"),
        ];
        write_header(&mut f, &image);
        let image_bytes = 786432u64 * 516 * 4;
        // Sparse files avoid allocating the full map during the test.
        skip(&mut f, image_bytes).unwrap();
        write_header(&mut f, &[("EXTNAME", "'STD.'")]);
        skip(&mut f, image_bytes).unwrap();
        write_header(
            &mut f,
            &[
                ("EXTNAME", "'RADIAL PIXEL CENTERS'"),
                ("NAXIS1", "4"),
                ("NAXIS2", "516"),
                ("TFORM1", "'E'"),
            ],
        );
        for i in 0..516 {
            f.write_all(&(70.0f32 + i as f32).to_be_bytes()).unwrap();
        }
        let pixel = healpix_nested(256, 0.0, 0.0);
        f.seek(SeekFrom::Start(5760 + pixel * 4)).unwrap();
        f.write_all(&2.0f32.to_be_bytes()).unwrap();
        f.seek(SeekFrom::Start(5760 + (786432 + pixel) * 4))
            .unwrap();
        f.write_all(&4.0f32.to_be_bytes()).unwrap();
        drop(f);
        let mut map = Map::open(&path).unwrap();
        assert_eq!(map.value(0.0, 0.0, 70.5).unwrap(), Some(3.0));
        assert_eq!(map.value(0.0, 0.0, 10.0).unwrap(), None);
        drop(map);
        std::fs::remove_file(path).unwrap();
    }
    #[test]
    fn galactic_center_and_healpix_bounds() {
        let (l, b) = galactic(266.4051, -28.936175);
        assert!(l.min(std::f64::consts::TAU - l) < 0.0001 && b.abs() < 0.0001);
        for lat in [-90.0f64, -45.0, 0.0, 45.0, 90.0] {
            for lon in 0..360 {
                assert!(
                    healpix_nested(256, (lon as f64).to_radians(), lat.to_radians())
                        < 12 * 256 * 256
                );
            }
        }
        assert_eq!(healpix_nested(1, 0.0, 0.0), 4);
    }
    #[test]
    fn interpolation_preserves_depth() {
        let v = DustVolume {
            near_pc: 1.0,
            far_pc: 2.0,
            side: 2,
            layers: 2,
            dust_percentiles_pc: [1.1, 1.9],
            values: vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        };
        assert!((v.sample(0.2, 0.8, 0.25) - 0.25).abs() < 1e-6);
    }
    #[test]
    fn uniform_density_has_expected_percentiles() {
        assert_eq!(
            density_percentiles(&[1.0, 1.0, 1.0], 10.0, 20.0),
            [11.0, 19.0]
        );
    }
}
