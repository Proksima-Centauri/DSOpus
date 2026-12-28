//! Gaia DR4 TAP access, cautious distance inference, field geometry, and local cache.
use crate::astronomy::{
    CelestialCoordinates as Coordinates, DistanceEstimate, DistanceSource, Reliability, Star,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

// ESA moved the public TAP+ service under `tap-server`; `archive-server/tap`
// is not a valid query endpoint and returns HTTP 404.
const TAP_ASYNC_URL: &str = "https://gea.esac.esa.int/tap-server/tap/async";
// Keep each CSV comfortably below ureq's into_string size limit.
const MAX_ROWS: usize = 5_000;
const QUERY_COLUMNS: &[&str] = &[
    "source_id",
    "ra",
    "dec",
    "ref_epoch",
    "parallax",
    "parallax_error",
    "pmra",
    "pmdec",
    "phot_g_mean_mag",
    "phot_bp_mean_mag",
    "phot_rp_mean_mag",
    "astrometric_params",
    "ruwe",
    "visibility_periods_used",
    "unreliable_astrometry",
];

#[derive(Clone, Debug, PartialEq)]
pub struct GaiaSource {
    pub source_id: String,
    /// Reference epoch in Julian years (TCB).
    pub ref_epoch: Option<f64>,
    pub ra_deg: f64,
    pub dec_deg: f64,
    pub parallax_mas: Option<f64>,
    pub parallax_error_mas: Option<f64>,
    /// Gaia `pmra` is μα* = μα cos(dec), in mas/year.
    pub pmra_mas_per_year: Option<f64>,
    pub pmdec_mas_per_year: Option<f64>,
    pub phot_g_mean_mag: Option<f64>,
    pub phot_bp_mean_mag: Option<f64>,
    pub phot_rp_mean_mag: Option<f64>,
    pub astrometric_params: Option<i32>,
    pub ruwe: Option<f64>,
    pub visibility_periods_used: Option<i32>,
    pub unreliable_astrometry: Option<bool>,
}

impl GaiaSource {
    pub fn to_star(&self) -> Result<Star, String> {
        let coordinates = Coordinates::new(self.ra_deg, self.dec_deg).map_err(str::to_owned)?;
        let estimate = estimate_distance(
            self.parallax_mas,
            self.parallax_error_mas,
            self.quality_reliability(),
        );
        let mut star = Star::new(self.source_id.clone(), coordinates, estimate);
        star.catalog_ids
            .push(("Gaia DR4".into(), self.source_id.clone()));
        Ok(star)
    }

    pub(crate) fn quality_reliability(&self) -> Reliability {
        if self.ruwe.is_some_and(|v| v > 1.4)
            || self.visibility_periods_used.is_some_and(|v| v < 8)
            || self.unreliable_astrometry == Some(true)
        {
            return Reliability::Low;
        }
        if self.ruwe.is_some()
            && self.visibility_periods_used.is_some()
            && self.unreliable_astrometry == Some(false)
        {
            Reliability::High
        } else {
            Reliability::Medium
        }
    }
}

/// Bayesian posterior using an exponentially decreasing space-density prior
/// (L=1350 pc). Positive, high-S/N parallaxes use direct inversion with linear
/// error propagation. Lower-S/N and negative parallaxes retain a broad Bayesian
/// estimate, explicitly labeled algorithmic; absent/invalid errors yield no distance.
pub fn estimate_distance(
    parallax_mas: Option<f64>,
    error_mas: Option<f64>,
    quality: Reliability,
) -> DistanceEstimate {
    let source_measurement = DistanceSource::MeasuredCatalog {
        catalog: "Gaia DR4 parallax",
    };
    let unavailable = || DistanceEstimate {
        value_pc: None,
        uncertainty_pc: None,
        source: source_measurement,
        reliability: Reliability::Unknown,
    };
    let (Some(p), Some(sigma)) = (parallax_mas, error_mas) else {
        return unavailable();
    };
    if !p.is_finite() || !sigma.is_finite() || sigma <= 0.0 {
        return unavailable();
    }
    if p > 0.0 && p / sigma >= 5.0 {
        let d = 1000.0 / p;
        let err = 1000.0 * sigma / (p * p);
        return DistanceEstimate {
            value_pc: Some(d),
            uncertainty_pc: Some(err),
            source: source_measurement,
            reliability: if quality == Reliability::High {
                Reliability::High
            } else {
                Reliability::Medium
            },
        };
    }
    let (value, uncertainty) = bayesian_distance(p, sigma);
    DistanceEstimate {
        value_pc: Some(value),
        uncertainty_pc: Some(uncertainty),
        source: DistanceSource::AlgorithmicEstimate {
            method: "EDSD Bayesian parallax posterior (L=1350 pc)",
        },
        reliability: Reliability::Low,
    }
}

fn bayesian_distance(p: f64, sigma: f64) -> (f64, f64) {
    const N: usize = 8192;
    const R_MIN: f64 = 0.1;
    const R_MAX: f64 = 100_000.0;
    const L: f64 = 1350.0;
    let log_min = R_MIN.ln();
    let step = (R_MAX.ln() - log_min) / (N - 1) as f64;
    let mut values = Vec::with_capacity(N);
    let mut max_log = f64::NEG_INFINITY;
    for i in 0..N {
        let r = (log_min + i as f64 * step).exp();
        let residual = (p - 1000.0 / r) / sigma;
        let lp = 3.0 * r.ln() - r / L - 0.5 * residual * residual;
        max_log = max_log.max(lp);
        values.push((r, lp));
    }
    // The grid is uniform in log(r); include dr/dlog(r)=r in quadrature weights.
    let weights: Vec<f64> = values
        .iter()
        .map(|(r, lp)| (lp - max_log).exp() * r)
        .collect();
    let total: f64 = weights.iter().sum();
    let mean: f64 = values
        .iter()
        .zip(&weights)
        .map(|((r, _), w)| r * w)
        .sum::<f64>()
        / total;
    let variance = values
        .iter()
        .zip(&weights)
        .map(|((r, _), w)| (r - mean).powi(2) * w)
        .sum::<f64>()
        / total;
    (mean, variance.sqrt())
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ExpansionFactor {
    X1,
    X1_5,
    X2,
    X3,
    X5,
}
impl ExpansionFactor {
    pub fn value(self) -> f64 {
        match self {
            Self::X1 => 1.0,
            Self::X1_5 => 1.5,
            Self::X2 => 2.0,
            Self::X3 => 3.0,
            Self::X5 => 5.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkyField {
    pub center: Coordinates,
    pub width_deg: f64,
    pub height_deg: f64,
}
impl SkyField {
    pub fn new(center: Coordinates, width_deg: f64, height_deg: f64) -> Result<Self, &'static str> {
        if !width_deg.is_finite()
            || !height_deg.is_finite()
            || width_deg <= 0.0
            || height_deg <= 0.0
            || width_deg >= 180.0
            || height_deg >= 180.0
        {
            return Err("field dimensions must be finite and in (0, 180) degrees");
        }
        Ok(Self {
            center,
            width_deg,
            height_deg,
        })
    }
    pub fn expanded(self, factor: ExpansionFactor) -> Self {
        let f = factor.value();
        Self {
            width_deg: self.width_deg * f,
            height_deg: self.height_deg * f,
            ..self
        }
    }
    pub fn contains(self, c: Coordinates) -> bool {
        let dra = ((c.ra_deg - self.center.ra_deg + 180.0).rem_euclid(360.0) - 180.0)
            * self.center.dec_deg.to_radians().cos();
        let ddec = c.dec_deg - self.center.dec_deg;
        dra.abs() <= self.width_deg / 2.0 && ddec.abs() <= self.height_deg / 2.0
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SelectedStar {
    pub star: Star,
    pub inside_original_field: bool,
}

pub fn select_stars(
    sources: &[GaiaSource],
    original: SkyField,
    expanded: SkyField,
) -> Result<Vec<SelectedStar>, String> {
    let mut seen = HashSet::new();
    let mut selected = Vec::new();
    for source in sources {
        let coords = Coordinates::new(source.ra_deg, source.dec_deg).map_err(str::to_owned)?;
        if !expanded.contains(coords) || !seen.insert(source.source_id.clone()) {
            continue;
        }
        selected.push(SelectedStar {
            star: source.to_star()?,
            inside_original_field: original.contains(coords),
        });
    }
    Ok(selected)
}

#[derive(Serialize, Deserialize)]
struct CacheEntry {
    center_ra: f64,
    center_dec: f64,
    radius_deg: f64,
    limit_mag: f64,
    csv: String,
}

/// A rectangle in unwrapped right ascension and declination, in degrees.
#[derive(Clone, Copy)]
struct QueryTile {
    ra_lo: f64,
    ra_hi: f64,
    dec_lo: f64,
    dec_hi: f64,
}

impl QueryTile {
    fn enclosing(center: Coordinates, radius: f64) -> Self {
        let dec = center.dec_deg.to_radians();
        let radius_rad = radius.to_radians();
        let ra_half = if center.dec_deg.abs() + radius >= 90.0 {
            180.0
        } else {
            (radius_rad.sin() / dec.cos())
                .clamp(-1.0, 1.0)
                .asin()
                .to_degrees()
        };
        Self {
            ra_lo: center.ra_deg - ra_half,
            ra_hi: center.ra_deg + ra_half,
            dec_lo: (center.dec_deg - radius).max(-90.0),
            dec_hi: (center.dec_deg + radius).min(90.0),
        }
    }

    fn split(self) -> (Self, Self) {
        let dec_mid = (self.dec_lo + self.dec_hi) / 2.0;
        if (self.ra_hi - self.ra_lo) * dec_mid.to_radians().cos() > self.dec_hi - self.dec_lo {
            let mid = (self.ra_lo + self.ra_hi) / 2.0;
            (Self { ra_hi: mid, ..self }, Self { ra_lo: mid, ..self })
        } else {
            (
                Self {
                    dec_hi: dec_mid,
                    ..self
                },
                Self {
                    dec_lo: dec_mid,
                    ..self
                },
            )
        }
    }

    fn query(self, max_rows: usize, mag: f64) -> String {
        let ra_mid = ((self.ra_lo + self.ra_hi) / 2.0).rem_euclid(360.0);
        let dec_mid = (self.dec_lo + self.dec_hi) / 2.0;
        // A path along a meridian and parallel bounds the angular separation.
        let radius = (self.ra_hi - self.ra_lo + self.dec_hi - self.dec_lo) / 2.0 + 1e-8;
        let circle = if radius < 180.0 {
            format!(
                " AND 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra_mid},{dec_mid},{radius}))"
            )
        } else {
            String::new()
        };
        let lo = self.ra_lo.rem_euclid(360.0);
        let hi = self.ra_hi.rem_euclid(360.0);
        let ra = if self.ra_hi - self.ra_lo >= 360.0 {
            "1=1".to_owned()
        } else if lo <= hi {
            format!("ra >= {lo} AND ra <= {hi}")
        } else {
            format!("(ra >= {lo} OR ra <= {hi})")
        };
        format!("SELECT TOP {max_rows} {} FROM gaiadr4.gaia_source WHERE ({ra}) AND dec >= {} AND dec <= {} AND phot_g_mean_mag <= {mag}{circle}", QUERY_COLUMNS.join(","), self.dec_lo, self.dec_hi)
    }
}

pub trait TapTransport: Send + Sync {
    fn query(&self, adql: &str, timeout: Duration) -> Result<String, String>;
}
struct UreqTransport {
    async_url: String,
}

/// Accept job IDs from this TAP endpoint only. ESA uses UUIDs with a suffix.
fn tap_job_id<'a>(location: &'a str, async_url: &str) -> Option<&'a str> {
    let id = location
        .strip_prefix(async_url.trim_end_matches('/'))?
        .strip_prefix('/')?
        .trim_end_matches('/');
    (!id.is_empty()
        && id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_'))
    .then_some(id)
}

impl TapTransport for UreqTransport {
    fn query(&self, adql: &str, timeout: Duration) -> Result<String, String> {
        let started = Instant::now();
        let request_timeout = || {
            timeout
                .checked_sub(started.elapsed())
                .filter(|t| !t.is_zero())
                .map(|t| t.min(Duration::from_secs(30)))
                .ok_or_else(|| "Gaia DR4 asynchronous job exceeded its time budget".to_owned())
        };
        // Capture the job Location before following the 303 redirect.
        let submit = ureq::AgentBuilder::new()
            .redirects(0)
            .build()
            .post(&self.async_url)
            .timeout(request_timeout()?)
            .send_form(&[
                ("REQUEST", "doQuery"),
                ("LANG", "ADQL"),
                ("FORMAT", "csv"),
                ("MAXREC", "100000"),
                ("PHASE", "RUN"),
                ("QUERY", adql),
            ])
            .map_err(|e| format!("Gaia DR4 async submission failed: {e}"))?;
        eprintln!("[gaia] TAP submission HTTP {}", submit.status());
        let location = submit
            .header("Location")
            .ok_or("Gaia TAP job has no Location")?;
        let id = tap_job_id(location, &self.async_url).ok_or("invalid Gaia TAP job identifier")?;
        let job = format!("{}/{}", self.async_url, id);
        let result = (|| {
            loop {
                let phase = ureq::get(&format!("{job}/phase"))
                    .timeout(request_timeout()?)
                    .call()
                    .map_err(|e| format!("Gaia TAP phase request failed: {e}"))?
                    .into_string()
                    .map_err(|e| format!("read Gaia TAP phase: {e}"))?;
                let phase = phase.trim();
                eprintln!("[gaia] TAP job {id} phase={phase}");
                match phase {
                    "COMPLETED" => break,
                    "ERROR" | "ABORTED" => {
                        let detail = ureq::get(&format!("{job}/error"))
                            .timeout(request_timeout()?)
                            .call()
                            .ok()
                            .and_then(|r| r.into_string().ok())
                            .unwrap_or_default();
                        return Err(format!("Gaia DR4 TAP job {phase}: {detail}"));
                    }
                    "PENDING" | "QUEUED" | "EXECUTING" | "HELD" => {
                        std::thread::sleep(request_timeout()?.min(Duration::from_secs(2)));
                    }
                    _ => return Err(format!("unexpected Gaia TAP job phase: {phase}")),
                }
            }
            let response = ureq::get(&format!("{job}/results/result"))
                .timeout(request_timeout()?)
                .call()
                .map_err(|e| format!("Gaia TAP result request failed: {e}"))?;
            eprintln!("[gaia] TAP result HTTP {}", response.status());
            response
                .into_string()
                .map_err(|e| format!("read Gaia DR4 response: {e}"))
        })();
        // Release only the job created by this request, including on failure.
        if let Err(e) = ureq::delete(&job).timeout(Duration::from_secs(5)).call() {
            eprintln!("[gaia] could not delete TAP job {id}: {e}");
        }
        result
    }
}

#[derive(Clone)]
pub struct GaiaClient {
    cache_dir: PathBuf,
    max_rows: usize,
    timeout: Duration,
    transport: Arc<dyn TapTransport>,
}
impl GaiaClient {
    pub fn new(cache_dir: impl Into<PathBuf>) -> Self {
        Self {
            cache_dir: cache_dir.into(),
            max_rows: MAX_ROWS,
            timeout: Duration::from_secs(30),
            transport: Arc::new(UreqTransport {
                async_url: TAP_ASYNC_URL.into(),
            }),
        }
    }
    pub fn with_transport(cache_dir: impl Into<PathBuf>, transport: Arc<dyn TapTransport>) -> Self {
        Self {
            transport,
            ..Self::new(cache_dir)
        }
    }
    pub fn with_limits(mut self, max_rows: usize, timeout: Duration) -> Self {
        self.max_rows = max_rows.clamp(1, MAX_ROWS);
        self.timeout = timeout;
        self
    }

    pub fn query_field(&self, field: SkyField, limit_mag: f64) -> Result<Vec<GaiaSource>, String> {
        self.query_cone(
            field.center,
            (field.width_deg.hypot(field.height_deg) / 2.0).min(180.0),
            limit_mag,
        )
    }

    /// Fetch a complete cone, paging by the exact integer source identifier.
    pub fn query_cone(
        &self,
        center: Coordinates,
        radius: f64,
        limit_mag: f64,
    ) -> Result<Vec<GaiaSource>, String> {
        if !limit_mag.is_finite() {
            return Err("magnitude limit must be finite".into());
        }
        if !radius.is_finite() || radius <= 0.0 || radius >= 180.0 {
            return Err("query radius must be finite and in (0, 180) degrees".into());
        }
        fs::create_dir_all(&self.cache_dir).map_err(|e| format!("create Gaia cache: {e}"))?;
        eprintln!(
            "[gaia] query cone ICRS degrees ra={} dec={} radius={} G<={}",
            center.ra_deg, center.dec_deg, radius, limit_mag
        );
        // Earlier caches may contain a TOP-limited, incomplete result.
        let path = self.cache_dir.join("gaia-dr4-complete-cones-v1.json");
        let mut entries = read_cache(&path)?;
        if let Some(entry) = entries
            .iter()
            .find(|e| covers(e, center, radius, limit_mag))
        {
            let sources = parse_gaia_csv(&entry.csv)?;
            let count = sources.len();
            let sources: Vec<_> = sources
                .into_iter()
                .filter(|s| {
                    Coordinates::new(s.ra_deg, s.dec_deg).is_ok_and(|c| {
                        angular_distance_deg(center, c) <= radius
                            && s.phot_g_mean_mag.is_some_and(|g| g <= limit_mag)
                    })
                })
                .collect();
            eprintln!(
                "[gaia] cache sources={count} within cone and magnitude={}",
                sources.len()
            );
            return Ok(sources);
        }
        let mut sources = Vec::new();
        let mut csv = String::new();
        let mut last_id: Option<u64> = None;
        loop {
            let query = self.query_text(center, radius, limit_mag, last_id);
            eprintln!("[gaia] ADQL {query}");
            let page = match self.transport.query(&query, self.timeout) {
                Ok(page) => page,
                Err(e)
                    if e.contains("TAP job ABORTED") || e.contains("exceeded its time budget") =>
                {
                    // The archive can abort jobs at its own execution limit, even
                    // when the client's time budget is longer. Retry smaller
                    // spatial queries without a server-side sort.
                    eprintln!("[gaia] query timed out, retrying in spatial tiles");
                    (sources, csv) = self.query_tiles(center, radius, limit_mag)?;
                    break;
                }
                Err(e) => return Err(e),
            };
            let header = parse_csv_line(page.lines().next().ok_or("empty Gaia TAP response")?);
            for name in QUERY_COLUMNS {
                if !header
                    .iter()
                    .any(|column| column.eq_ignore_ascii_case(name))
                {
                    return Err(format!("Gaia TAP response missing requested column {name}"));
                }
            }
            let rows = parse_gaia_csv(&page)?;
            if rows.windows(2).any(|pair| {
                match (
                    pair[0].source_id.parse::<u64>(),
                    pair[1].source_id.parse::<u64>(),
                ) {
                    (Ok(a), Ok(b)) => a >= b,
                    _ => true,
                }
            }) || rows.first().is_some_and(|r| {
                last_id
                    .is_some_and(|id| r.source_id.parse::<u64>().map_or(true, |first| first <= id))
            }) {
                return Err("Gaia response is not strictly ordered by source_id".into());
            }
            eprintln!("[gaia] TAP page sources={}", rows.len());
            let page_len = rows.len();
            if csv.is_empty() {
                csv.push_str(&page);
            } else {
                if !csv.ends_with('\n') {
                    csv.push('\n');
                }
                for line in page.lines().skip(1) {
                    csv.push_str(line);
                    csv.push('\n');
                }
            }
            if page_len >= self.max_rows {
                let id = rows
                    .last()
                    .and_then(|r| r.source_id.parse::<u64>().ok())
                    .ok_or("invalid Gaia source_id for pagination")?;
                if last_id.is_some_and(|previous| id <= previous) {
                    return Err("Gaia pagination did not advance".into());
                }
                last_id = Some(id);
            }
            sources.extend(rows);
            if page_len < self.max_rows {
                break;
            }
        }
        eprintln!("[gaia] total returned sources={}", sources.len());
        entries.push(CacheEntry {
            center_ra: center.ra_deg,
            center_dec: center.dec_deg,
            radius_deg: radius,
            limit_mag,
            csv,
        });
        if entries.len() > 32 {
            entries.remove(0);
        }
        write_cache(&path, &entries)?;
        Ok(sources)
    }

    fn query_text(
        &self,
        center: Coordinates,
        radius: f64,
        limit_mag: f64,
        after: Option<u64>,
    ) -> String {
        let cursor = after
            .map(|id| format!(" AND source_id > {id}"))
            .unwrap_or_default();
        format!("SELECT TOP {} {} FROM gaiadr4.gaia_source WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{},{},{})) AND phot_g_mean_mag <= {}{} ORDER BY source_id",self.max_rows,QUERY_COLUMNS.join(","),center.ra_deg,center.dec_deg,radius,limit_mag,cursor)
    }

    fn query_tiles(
        &self,
        center: Coordinates,
        radius: f64,
        mag: f64,
    ) -> Result<(Vec<GaiaSource>, String), String> {
        let (a, b) = QueryTile::enclosing(center, radius).split();
        let mut pending = vec![(a, 1_u8), (b, 1_u8)];
        let mut rows = BTreeMap::new();
        let mut header = None;
        while let Some((tile, depth)) = pending.pop() {
            let query = tile.query(self.max_rows + 1, mag);
            eprintln!("[gaia] tile depth={depth} ADQL {query}");
            let page = match self.transport.query(&query, self.timeout) {
                Ok(page) => Some(page),
                Err(e)
                    if e.contains("TAP job ABORTED") || e.contains("exceeded its time budget") =>
                {
                    None
                }
                Err(e) => return Err(e),
            };
            if let Some(page) = page {
                let first = page.lines().next().ok_or("empty Gaia TAP response")?;
                let columns = parse_csv_line(first);
                for name in QUERY_COLUMNS {
                    if !columns.iter().any(|c| c.eq_ignore_ascii_case(name)) {
                        return Err(format!("Gaia TAP response missing requested column {name}"));
                    }
                }
                let parsed = parse_gaia_csv(&page)?;
                if parsed.len() <= self.max_rows {
                    if let Some(previous) = &header {
                        if previous != first {
                            return Err("Gaia TAP tile headers differ".into());
                        }
                    } else {
                        header = Some(first.to_owned());
                    }
                    for (source, line) in parsed
                        .into_iter()
                        .zip(page.lines().skip(1).filter(|l| !l.trim().is_empty()))
                    {
                        let coords = Coordinates::new(source.ra_deg, source.dec_deg)
                            .map_err(str::to_owned)?;
                        if angular_distance_deg(center, coords) <= radius {
                            let id = source
                                .source_id
                                .parse::<u64>()
                                .map_err(|_| "invalid Gaia source_id")?;
                            rows.entry(id).or_insert((source, line.to_owned()));
                        }
                    }
                    continue;
                }
            }
            if depth >= 12 {
                return Err(
                    "Gaia TAP tile still exceeds the service limits after subdivision".into(),
                );
            }
            let (a, b) = tile.split();
            pending.push((a, depth + 1));
            pending.push((b, depth + 1));
        }
        let mut csv = header.ok_or("no Gaia TAP tiles returned")?;
        csv.push('\n');
        let mut sources = Vec::with_capacity(rows.len());
        for (_, (source, line)) in rows {
            sources.push(source);
            csv.push_str(&line);
            csv.push('\n');
        }
        Ok((sources, csv))
    }
}
/// Great-circle separation, with RA wrapping and stable behavior near the poles.
pub fn angular_distance_deg(a: Coordinates, b: Coordinates) -> f64 {
    let ddec = (b.dec_deg - a.dec_deg).to_radians();
    let dra = (b.ra_deg - a.ra_deg).to_radians();
    let h = (ddec / 2.0).sin().powi(2)
        + a.dec_deg.to_radians().cos() * b.dec_deg.to_radians().cos() * (dra / 2.0).sin().powi(2);
    2.0 * h.clamp(0.0, 1.0).sqrt().asin().to_degrees()
}
fn covers(e: &CacheEntry, c: Coordinates, r: f64, mag: f64) -> bool {
    Coordinates::new(e.center_ra, e.center_dec).is_ok_and(|center| {
        angular_distance_deg(center, c) + r <= e.radius_deg && mag <= e.limit_mag
    })
}
fn read_cache(path: &Path) -> Result<Vec<CacheEntry>, String> {
    match fs::read_to_string(path) {
        Ok(s) => serde_json::from_str(&s).map_err(|e| format!("parse Gaia cache: {e}")),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(format!("read Gaia cache: {e}")),
    }
}
fn write_cache(path: &Path, entries: &[CacheEntry]) -> Result<(), String> {
    let data = serde_json::to_vec(entries).map_err(|e| e.to_string())?;
    fs::write(path, data).map_err(|e| format!("write Gaia cache: {e}"))
}

/// Parses the Gaia TAP CSV response, accepting empty/NULL cells as missing.
pub fn parse_gaia_csv(csv: &str) -> Result<Vec<GaiaSource>, String> {
    let mut lines = csv.lines();
    let header = lines.next().ok_or("empty Gaia CSV response")?;
    let cols = parse_csv_line(header);
    let index = |name: &str| {
        cols.iter()
            .position(|c| c.eq_ignore_ascii_case(name))
            .ok_or_else(|| format!("Gaia response missing column {name}"))
    };
    let required = ["source_id", "ra", "dec"];
    let ids: Vec<usize> = required
        .iter()
        .map(|n| index(n))
        .collect::<Result<_, _>>()?;
    let optional_names = [
        "parallax",
        "parallax_error",
        "pmra",
        "pmdec",
        "phot_g_mean_mag",
        "phot_bp_mean_mag",
        "phot_rp_mean_mag",
        "astrometric_params",
        "ruwe",
        "visibility_periods_used",
        "unreliable_astrometry",
        "ref_epoch",
    ];
    let optional: Vec<Option<usize>> = optional_names
        .iter()
        .map(|n| cols.iter().position(|c| c.eq_ignore_ascii_case(n)))
        .collect();
    let mut out = Vec::new();
    for (line_no, line) in lines.enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let row = parse_csv_line(line);
        let get = |idx: usize| row.get(idx).map(String::as_str).unwrap_or("");
        let parse_f = |slot: usize| {
            optional[slot]
                .and_then(|i| get(i).parse::<f64>().ok())
                .filter(|v| v.is_finite())
        };
        let parse_i = |slot: usize| optional[slot].and_then(|i| get(i).parse::<i32>().ok());
        let source_id = get(ids[0]).to_owned();
        let ra = get(ids[1])
            .parse::<f64>()
            .map_err(|_| format!("invalid RA at row {}", line_no + 2))?;
        let dec = get(ids[2])
            .parse::<f64>()
            .map_err(|_| format!("invalid DEC at row {}", line_no + 2))?;
        Coordinates::new(ra, dec).map_err(str::to_owned)?;
        let unreliable = optional[10].and_then(|i| match get(i).to_ascii_lowercase().as_str() {
            "true" | "t" | "1" => Some(true),
            "false" | "f" | "0" => Some(false),
            _ => None,
        });
        out.push(GaiaSource {
            source_id,
            ref_epoch: parse_f(11),
            ra_deg: ra,
            dec_deg: dec,
            parallax_mas: parse_f(0),
            parallax_error_mas: parse_f(1),
            pmra_mas_per_year: parse_f(2),
            pmdec_mas_per_year: parse_f(3),
            phot_g_mean_mag: parse_f(4),
            phot_bp_mean_mag: parse_f(5),
            phot_rp_mean_mag: parse_f(6),
            astrometric_params: parse_i(7),
            ruwe: parse_f(8),
            visibility_periods_used: parse_i(9),
            unreliable_astrometry: unreliable,
        });
    }
    Ok(out)
}
pub(crate) fn parse_csv_line(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cell = String::new();
    let mut quoted = false;
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' if quoted && chars.peek() == Some(&'"') => {
                cell.push('"');
                chars.next();
            }
            '"' => quoted = !quoted,
            ',' if !quoted => out.push(std::mem::take(&mut cell)),
            _ => cell.push(c),
        }
    }
    out.push(cell);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validates_tap_job_locations() {
        let base = "https://gea.esac.esa.int/tap-server/tap/async";
        let id = "9abcf410-ff79-11f1-97d3-bc97e148b76b-O";
        assert_eq!(tap_job_id(&format!("{base}/{id}"), base), Some(id));
        assert_eq!(tap_job_id(&format!("{base}/123/"), base), Some("123"));
        for location in [
            "https://example.com/tap-server/tap/async/123",
            "https://gea.esac.esa.int/tap-server/tap/async/../123",
            "https://gea.esac.esa.int/tap-server/tap/async/123?x=1",
            "https://gea.esac.esa.int/tap-server/tap/async/",
        ] {
            assert_eq!(tap_job_id(location, base), None);
        }
    }
    #[test]
    fn async_tap_polls_and_cleans_up_its_job() {
        use std::io::{BufRead, BufReader, Read, Write};
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}/async", listener.local_addr().unwrap());
        let id = "9abcf410-ff79-11f1-97d3-bc97e148b76b-O";
        let location = format!("{base}/{id}");
        let server = std::thread::spawn(move || {
            let expected = [
                "POST /async ".to_owned(),
                format!("GET /async/{id}/phase "),
                format!("GET /async/{id}/results/result "),
                format!("DELETE /async/{id} "),
            ];
            for (i, request) in expected.iter().enumerate() {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                assert!(line.starts_with(request), "{line}");
                let mut length = 0;
                loop {
                    line.clear();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" || line.is_empty() {
                        break;
                    }
                    if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        length = value.trim().parse::<usize>().unwrap();
                    }
                }
                let mut body = vec![0; length];
                reader.read_exact(&mut body).unwrap();
                if i == 0 {
                    let form = String::from_utf8(body).unwrap();
                    assert!(form.contains("PHASE=RUN") && form.contains("QUERY="));
                }
                let (status, extra, response) = match i {
                    0 => ("303 See Other", format!("Location: {location}\r\n"), ""),
                    1 => ("200 OK", String::new(), "COMPLETED"),
                    2 => ("200 OK", String::new(), "source_id,ra,dec\n1,10,20\n"),
                    _ => ("200 OK", String::new(), ""),
                };
                write!(stream, "HTTP/1.1 {status}\r\n{extra}Content-Length: {}\r\nConnection: close\r\n\r\n{response}", response.len()).unwrap();
            }
        });
        let csv = UreqTransport { async_url: base }
            .query("SELECT test", Duration::from_secs(10))
            .unwrap();
        assert!(csv.contains("1,10,20"));
        server.join().unwrap();
    }
    const CSV:&str="source_id,ra,dec,parallax,parallax_error,pmra,pmdec,phot_g_mean_mag,phot_bp_mean_mag,phot_rp_mean_mag,astrometric_params,ruwe,visibility_periods_used,unreliable_astrometry,ref_epoch\n123,10,20,10,0.2,1.5,-2,12,12.5,11.5,31,1.0,10,false,2017.5\n124,11,20,,,,,15,,,3,,5,,2017.5";
    #[test]
    fn parses_gaia_and_missing_values() {
        let r = parse_gaia_csv(CSV).unwrap();
        assert_eq!(r.len(), 2);
        assert_eq!(r[0].source_id, "123");
        assert_eq!(r[0].ref_epoch, Some(2017.5));
        assert_eq!(r[0].pmra_mas_per_year, Some(1.5));
        assert_eq!(r[1].parallax_mas, None);
        assert!(r[1].to_star().unwrap().position.is_none());
    }
    #[test]
    fn distance_methods_handle_snr_and_negative_parallax() {
        let good = estimate_distance(Some(10.0), Some(0.2), Reliability::High);
        assert_eq!(good.value_pc, Some(100.0));
        assert_eq!(good.uncertainty_pc, Some(2.0));
        assert!(matches!(
            good.source,
            DistanceSource::MeasuredCatalog { .. }
        ));
        let low = estimate_distance(Some(0.5), Some(1.0), Reliability::Low);
        assert!(low.value_pc.unwrap() > 0.0);
        assert!(low.uncertainty_pc.unwrap() > 0.0);
        assert!(matches!(
            low.source,
            DistanceSource::AlgorithmicEstimate { .. }
        ));
        let neg = estimate_distance(Some(-1.0), Some(2.0), Reliability::Low);
        assert!(neg.value_pc.unwrap() > 0.0);
        assert_eq!(
            estimate_distance(Some(1.0), None, Reliability::High).value_pc,
            None
        );
    }
    #[test]
    fn expansion_preserves_aspect_and_includes_outer_stars() {
        let c = Coordinates::new(359.9, 0.0).unwrap();
        let orig = SkyField::new(c, 2.0, 1.0).unwrap();
        let exp = orig.expanded(ExpansionFactor::X2);
        assert_eq!(exp.width_deg / exp.height_deg, 2.0);
        let make = |id: &str, ra: f64| GaiaSource {
            source_id: id.into(),
            ref_epoch: Some(2017.5),
            ra_deg: ra,
            dec_deg: 0.0,
            parallax_mas: None,
            parallax_error_mas: None,
            pmra_mas_per_year: None,
            pmdec_mas_per_year: None,
            phot_g_mean_mag: None,
            phot_bp_mean_mag: None,
            phot_rp_mean_mag: None,
            astrometric_params: None,
            ruwe: None,
            visibility_periods_used: None,
            unreliable_astrometry: None,
        };
        let s = select_stars(
            &[make("a", 359.9), make("b", 358.5), make("b", 358.5)],
            orig,
            exp,
        )
        .unwrap();
        assert_eq!(s.len(), 2);
        assert!(s[0].inside_original_field);
        assert!(!s[1].inside_original_field);
    }
    #[test]
    fn cache_coverage_reuses_superset_and_errors_are_clear() {
        let dir = std::env::temp_dir().join(format!("dsopus-gaia-cache-{}", std::process::id()));
        let path = dir.join("gaia-dr4-region-cache.json");
        fs::create_dir_all(&dir).unwrap();
        let entry = CacheEntry {
            center_ra: 10.0,
            center_dec: 0.0,
            radius_deg: 3.0,
            limit_mag: 18.0,
            csv: CSV.into(),
        };
        write_cache(&path, &[entry]).unwrap();
        let entries = read_cache(&path).unwrap();
        assert!(covers(
            &entries[0],
            Coordinates::new(10.0, 0.0).unwrap(),
            1.0,
            17.0
        ));
        assert!(!covers(
            &entries[0],
            Coordinates::new(10.0, 0.0).unwrap(),
            4.0,
            17.0
        ));
        fs::remove_dir_all(dir).unwrap();
    }
    struct MockTransport {
        result: Result<String, String>,
    }
    struct PagedTransport {
        queries: std::sync::Mutex<Vec<String>>,
    }
    struct AbortedTransport {
        queries: std::sync::Mutex<Vec<String>>,
    }
    impl TapTransport for AbortedTransport {
        fn query(&self, query: &str, _: Duration) -> Result<String, String> {
            let mut queries = self.queries.lock().unwrap();
            queries.push(query.into());
            if queries.len() <= 2 {
                return Err(
                    "Gaia DR4 TAP job ABORTED: Maximum execution time (60 s) reached".into(),
                );
            }
            // Return the same boundary source for every tile to exercise
            // deduplication and filtering against the original cone.
            Ok(format!("{}\n1,359.9,0,2017.5,10,0.2,1,2,12,12,12,31,1,10,false\n2,180,0,2017.5,10,0.2,1,2,12,12,12,31,1,10,false\n", QUERY_COLUMNS.join(",")))
        }
    }
    #[test]
    fn aborted_queries_subdivide_and_cache_complete_cone() {
        let dir = std::env::temp_dir().join(format!("dsopus-gaia-tiles-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let transport = Arc::new(AbortedTransport {
            queries: Default::default(),
        });
        let client = GaiaClient::with_transport(&dir, transport.clone());
        let center = Coordinates::new(0.0, 0.0).unwrap();
        let stars = client.query_cone(center, 1.0, 15.0).unwrap();
        assert_eq!(stars.len(), 1);
        assert_eq!(stars[0].source_id, "1");
        let count = transport.queries.lock().unwrap().len();
        assert!(count >= 4);
        assert!(!transport.queries.lock().unwrap()[2].contains("ORDER BY"));
        assert_eq!(client.query_cone(center, 1.0, 15.0).unwrap().len(), 1);
        assert_eq!(transport.queries.lock().unwrap().len(), count);
        let _ = fs::remove_dir_all(dir);
    }
    impl TapTransport for PagedTransport {
        fn query(&self, query: &str, _: Duration) -> Result<String, String> {
            let mut queries = self.queries.lock().unwrap();
            queries.push(query.into());
            let header = QUERY_COLUMNS.join(",");
            Ok(if queries.len() == 1 {
                format!("{header}\n1,10,20,2017.5,10,0.2,1,2,12,12,12,31,1,10,false\n2,10,20,2017.5,10,0.2,1,2,13,13,13,31,1,10,false\n")
            } else {
                format!("{header}\n3,10,20,2017.5,10,0.2,1,2,14,14,14,31,1,10,false\n")
            })
        }
    }
    #[test]
    fn cone_paginates_and_reuses_only_matching_cached_sources() {
        let dir = std::env::temp_dir().join(format!("dsopus-gaia-pages-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let transport = Arc::new(PagedTransport {
            queries: Default::default(),
        });
        let client = GaiaClient::with_transport(&dir, transport.clone())
            .with_limits(2, Duration::from_secs(5));
        let center = Coordinates::new(10.0, 20.0).unwrap();
        assert_eq!(client.query_cone(center, 1.0, 15.0).unwrap().len(), 3);
        assert_eq!(client.query_cone(center, 0.5, 12.5).unwrap().len(), 1);
        let queries = transport.queries.lock().unwrap();
        assert_eq!(queries.len(), 2);
        assert!(queries[0].contains("FROM gaiadr4.gaia_source"));
        assert!(queries[1].contains("source_id > 2 ORDER BY source_id"));
        let _ = fs::remove_dir_all(dir);
    }
    #[test]
    fn angular_distance_handles_ra_wrap_and_high_declination() {
        let a = Coordinates::new(359.9, 60.0).unwrap();
        let b = Coordinates::new(0.1, 60.0).unwrap();
        assert!((angular_distance_deg(a, b) - 0.1).abs() < 1e-6);
    }
    impl TapTransport for MockTransport {
        fn query(&self, _: &str, _: Duration) -> Result<String, String> {
            self.result.clone()
        }
    }
    #[test]
    fn mock_transport_handles_response_and_network_failure() {
        let dir = std::env::temp_dir().join(format!("dsopus-gaia-mock-{}", std::process::id()));
        let field = SkyField::new(Coordinates::new(10.0, 20.0).unwrap(), 0.1, 0.1).unwrap();
        let ok = GaiaClient::with_transport(
            &dir,
            Arc::new(MockTransport {
                result: Ok(CSV.into()),
            }),
        );
        assert_eq!(ok.query_field(field, 18.0).unwrap().len(), 2);
        let _ = fs::remove_dir_all(&dir);
        let bad = GaiaClient::with_transport(
            &dir,
            Arc::new(MockTransport {
                result: Err("offline".into()),
            }),
        );
        assert!(bad
            .query_field(field, 18.0)
            .unwrap_err()
            .contains("offline"));
        let _ = fs::remove_dir_all(&dir);
    }
}
