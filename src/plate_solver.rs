//! DSOpus adapter for the pinned SkyShot Solver library.
//! Index bundles are installed separately; this module never downloads or redistributes them.
use crate::{
    astronomy::CelestialCoordinates,
    gaia::{angular_distance_deg, ExpansionFactor, GaiaClient, GaiaSource},
};
use serde::Deserialize;
use skyshot::{solve::SolveConfig, types::Wcs, Engine};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlateSolveError {
    IndexUnavailable(String),
    InvalidInput(String),
    Solver(String),
    NoSolution { status: String, reason: String },
    Timeout,
    InvalidWcs(String),
}
impl std::fmt::Display for PlateSolveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::IndexUnavailable(s) => {
                write!(f, "SkyShot index unavailable or incompatible: {s}")
            }
            Self::InvalidInput(s) => write!(f, "invalid plate-solving input: {s}"),
            Self::Solver(s) => write!(f, "SkyShot failed: {s}"),
            Self::NoSolution { status, reason } => {
                write!(f, "SkyShot did not solve ({status}): {reason}")
            }
            Self::Timeout => write!(f, "SkyShot solving timed out"),
            Self::InvalidWcs(s) => write!(f, "SkyShot returned invalid WCS: {s}"),
        }
    }
}
impl std::error::Error for PlateSolveError {}

/// Canonical parsed solve response retains the complete upstream WCS, including
/// projection, SIP coefficients and local-grid registration when present.
#[derive(Clone, Debug)]
pub struct AstrometricSolution {
    pub width: u32,
    pub height: u32,
    pub center: CelestialCoordinates,
    pub coordinate_frame: CoordinateFrame,
    pub pixel_scale_arcsec: f64,
    pub rotation_deg: f64,
    pub wcs: Wcs,
    pub diagnostics: SolutionDiagnostics,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoordinateFrame {
    Icrs,
}
#[derive(Clone, Debug, PartialEq)]
pub struct SolutionDiagnostics {
    pub status: String,
    pub rms_px: f64,
    pub matched_stars: usize,
    pub catalog_stars: usize,
    pub log_odds: f64,
    pub warnings: Vec<String>,
}
impl AstrometricSolution {
    pub fn pixel_to_sky(&self, x: f64, y: f64) -> Result<CelestialCoordinates, PlateSolveError> {
        let [ra, dec] = self.wcs.pixel_to_sky(x, y);
        CelestialCoordinates::new(ra, dec).map_err(|e| PlateSolveError::InvalidWcs(e.into()))
    }
    pub fn sky_to_pixel(&self, sky: CelestialCoordinates) -> Result<[f64; 2], PlateSolveError> {
        self.wcs
            .sky_to_pixel(sky.ra_deg, sky.dec_deg)
            .filter(|p| p[0].is_finite() && p[1].is_finite())
            .ok_or_else(|| PlateSolveError::InvalidWcs("sky coordinate cannot be projected".into()))
    }
}

/// Abstract seam for offline tests; production uses the official SkyShot `Engine`.
pub trait SolverBackend: Send + Sync {
    fn solve_json(&self, image: &Path) -> Result<String, String>;
}
struct SkyShotBackend {
    engine: Engine,
    config: SolveConfig,
}
impl SolverBackend for SkyShotBackend {
    fn solve_json(&self, image: &Path) -> Result<String, String> {
        let output = self
            .engine
            .solve_path(image, &self.config)
            .map_err(|e| e.to_string())?;
        serde_json::to_string(&output).map_err(|e| format!("serialize SkyShot result: {e}"))
    }
}

pub struct PlateSolver {
    backend: Arc<dyn SolverBackend>,
    index_path: PathBuf,
}
impl PlateSolver {
    /// Opens and memory maps an already installed SkyShot index. `deadline` is the
    /// solver's internal time budget; index opening and image decoding are not bounded by it.
    pub fn open(
        index_path: impl Into<PathBuf>,
        deadline: Duration,
    ) -> Result<Self, PlateSolveError> {
        let index_path = index_path.into();
        let engine = Engine::open(&index_path)
            .map_err(|e| PlateSolveError::IndexUnavailable(e.to_string()))?;
        let config = SolveConfig {
            deadline_ms: deadline.as_secs_f64() * 1000.0,
            ..SolveConfig::default()
        };
        if !config.deadline_ms.is_finite() || config.deadline_ms <= 0.0 {
            return Err(PlateSolveError::InvalidInput(
                "solver deadline must be positive".into(),
            ));
        }
        Ok(Self {
            backend: Arc::new(SkyShotBackend { engine, config }),
            index_path,
        })
    }
    pub fn with_backend(index_path: impl Into<PathBuf>, backend: Arc<dyn SolverBackend>) -> Self {
        Self {
            backend,
            index_path: index_path.into(),
        }
    }
    pub fn index_path(&self) -> &Path {
        &self.index_path
    }

    pub fn solve(&self, image: impl AsRef<Path>) -> Result<AstrometricSolution, PlateSolveError> {
        let image = image.as_ref();
        if !image.is_file() {
            return Err(PlateSolveError::InvalidInput(format!(
                "image file not found: {}",
                image.display()
            )));
        }
        let json = self
            .backend
            .solve_json(image)
            .map_err(PlateSolveError::Solver)?;
        parse_solution(&json)
    }
}

#[derive(Deserialize)]
struct SolveEnvelope {
    solution: SolvePayload,
}
#[derive(Deserialize)]
struct SolvePayload {
    status: String,
    width: u32,
    height: u32,
    #[serde(default)]
    reason: String,
    wcs: Option<Wcs>,
    #[serde(default = "nan")]
    rms_px: f64,
    #[serde(default)]
    n_matches: usize,
    #[serde(default)]
    n_catalog: usize,
    #[serde(default = "nan")]
    log_odds: f64,
    #[serde(default)]
    warnings: Vec<String>,
}
fn nan() -> f64 {
    f64::NAN
}
pub fn parse_solution(json: &str) -> Result<AstrometricSolution, PlateSolveError> {
    let payload: SolveEnvelope = serde_json::from_str(json)
        .map_err(|e| PlateSolveError::InvalidWcs(format!("cannot parse SkyShot JSON: {e}")))?;
    let s = payload.solution;
    if s.status == "timeout" {
        return Err(PlateSolveError::Timeout);
    }
    if s.status != "solved" {
        return Err(PlateSolveError::NoSolution {
            status: s.status,
            reason: s.reason,
        });
    }
    if s.width == 0 || s.height == 0 {
        return Err(PlateSolveError::InvalidWcs("zero image dimensions".into()));
    }
    let wcs = s
        .wcs
        .ok_or_else(|| PlateSolveError::InvalidWcs("solved status has no WCS".into()))?;
    if !wcs.ra.is_finite()
        || !wcs.dec.is_finite()
        || wcs.cd.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(PlateSolveError::InvalidWcs(
            "non-finite reference coordinates or CD matrix".into(),
        ));
    }
    let [ra, dec] = wcs.pixel_to_sky((s.width as f64 - 1.0) / 2.0, (s.height as f64 - 1.0) / 2.0);
    let center =
        CelestialCoordinates::new(ra, dec).map_err(|e| PlateSolveError::InvalidWcs(e.into()))?;
    let scale = wcs.scale_arcsec();
    let rotation = wcs.rotation_deg();
    if !scale.is_finite() || scale <= 0.0 || !rotation.is_finite() {
        return Err(PlateSolveError::InvalidWcs(
            "invalid scale or rotation".into(),
        ));
    }
    Ok(AstrometricSolution {
        width: s.width,
        height: s.height,
        center,
        coordinate_frame: CoordinateFrame::Icrs,
        pixel_scale_arcsec: scale,
        rotation_deg: rotation,
        wcs,
        diagnostics: SolutionDiagnostics {
            status: s.status,
            rms_px: s.rms_px,
            matched_stars: s.n_matches,
            catalog_stars: s.n_catalog,
            log_odds: s.log_odds,
            warnings: s.warnings,
        },
    })
}

#[derive(Clone, Debug)]
pub struct ProjectedGaiaStar {
    pub source: GaiaSource,
    pub pixel: [f64; 2],
    pub inside_original_image: bool,
}

#[derive(Debug)]
struct QueryFootprint {
    center: CelestialCoordinates,
    radius_deg: f64,
    width_deg: f64,
    height_deg: f64,
    bounds: [f64; 4],
}

fn query_footprint(
    solution: &AstrometricSolution,
    expansion: ExpansionFactor,
) -> Result<QueryFootprint, String> {
    let factor = expansion.value();
    let cx = (solution.width as f64 - 1.0) / 2.0;
    let cy = (solution.height as f64 - 1.0) / 2.0;
    let half_w = solution.width as f64 * factor / 2.0;
    let half_h = solution.height as f64 * factor / 2.0;
    let x0 = cx - half_w;
    let x1 = cx + half_w;
    let y0 = cy - half_h;
    let y1 = cy + half_h;
    let sky_at = |x, y| solution.pixel_to_sky(x, y).map_err(|e| e.to_string());
    let center = sky_at(cx, cy)?;
    let width_deg = angular_distance_deg(sky_at(x0, cy)?, sky_at(x1, cy)?);
    let height_deg = angular_distance_deg(sky_at(cx, y0)?, sky_at(cx, y1)?);
    let mut radius_deg: f64 = 0.0;
    const STEPS: usize = 128;
    for i in 0..=STEPS {
        let t = i as f64 / STEPS as f64;
        let x = x0 + t * (x1 - x0);
        let y = y0 + t * (y1 - y0);
        for p in [[x, y0], [x, y1], [x0, y], [x1, y]] {
            radius_deg = radius_deg.max(angular_distance_deg(center, sky_at(p[0], p[1])?));
        }
    }
    if radius_deg <= 0.0 || radius_deg >= 180.0 {
        return Err("invalid WCS query radius".into());
    }
    Ok(QueryFootprint {
        center,
        radius_deg: radius_deg + 1e-8,
        width_deg,
        height_deg,
        bounds: [x0, x1, y0, y1],
    })
}

/// Query an enclosing spherical cone and test membership with the full WCS.
pub fn gaia_stars_for_expansion(
    solution: &AstrometricSolution,
    client: &GaiaClient,
    expansion: ExpansionFactor,
    limiting_g: f64,
) -> Result<Vec<ProjectedGaiaStar>, String> {
    let footprint = query_footprint(solution, expansion)?;
    let original = query_footprint(solution, ExpansionFactor::X1)?;
    eprintln!("[stage3] solved ICRS ra={} dec={} rotation={} deg image={}x{} angular={}x{} deg expanded={}x{} deg cone_radius={} deg",
        solution.center.ra_deg, solution.center.dec_deg, solution.rotation_deg, solution.width, solution.height,
        original.width_deg, original.height_deg, footprint.width_deg, footprint.height_deg, footprint.radius_deg);
    let [x0, x1, y0, y1] = footprint.bounds;
    let candidates = client.query_cone(footprint.center, footprint.radius_deg, limiting_g)?;
    let returned = candidates.len();
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for source in candidates {
        if !seen.insert(source.source_id.clone()) {
            continue;
        }
        let Some(pixel) = solution.wcs.sky_to_pixel(source.ra_deg, source.dec_deg) else {
            continue;
        };
        if !pixel.iter().all(|v| v.is_finite())
            || pixel[0] < x0
            || pixel[0] > x1
            || pixel[1] < y0
            || pixel[1] > y1
        {
            continue;
        }
        let inside = pixel[0] >= -0.5
            && pixel[0] <= solution.width as f64 - 0.5
            && pixel[1] >= -0.5
            && pixel[1] <= solution.height as f64 - 0.5;
        out.push(ProjectedGaiaStar {
            source,
            pixel,
            inside_original_image: inside,
        });
    }
    eprintln!(
        "[stage3] returned={returned} after WCS footprint and deduplication={}",
        out.len()
    );
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    const SOLVED: &str = r#"{"solution":{"status":"solved","reason":"verified","width":100,"height":80,"n_matches":24,"n_catalog":200,"rms_px":0.2,"log_odds":35.0,"wcs":{"ra":120.0,"dec":30.0,"crpix":[49.5,39.5],"cd":[[-0.0002777777778,0.0],[0.0,0.0002777777778]],"sip":null}}}"#;
    #[test]
    fn ngc281w_fits_wcs_encloses_expanded_footprint() {
        // TAN-SIP and CD from the NGC 281W Stacked11 FITS header.
        // FITS CRPIX is one-based; SkyShot coordinates are zero-based.
        let solution = parse_solution(include_str!("../tests/fixtures/ngc281w_wcs.json")).unwrap();
        let original = query_footprint(&solution, ExpansionFactor::X1).unwrap();
        let expanded = query_footprint(&solution, ExpansionFactor::X2).unwrap();
        assert_eq!((solution.width, solution.height), (3840, 2160));
        assert!((1.3..1.6).contains(&original.width_deg));
        assert!((0.7..0.9).contains(&original.height_deg));
        assert!((1.5..1.8).contains(&expanded.radius_deg));
        let [x0, x1, y0, y1] = expanded.bounds;
        for i in 0..=200 {
            let t = i as f64 / 200.0;
            let x = x0 + t * (x1 - x0);
            let y = y0 + t * (y1 - y0);
            for [px, py] in [[x, y0], [x, y1], [x0, y], [x1, y]] {
                let sky = solution.pixel_to_sky(px, py).unwrap();
                assert!(angular_distance_deg(expanded.center, sky) <= expanded.radius_deg);
                let back = solution.sky_to_pixel(sky).unwrap();
                assert!((back[0] - px).abs() < 1e-4 && (back[1] - py).abs() < 1e-4);
            }
        }
    }
    struct Mock(String);
    impl SolverBackend for Mock {
        fn solve_json(&self, _: &Path) -> Result<String, String> {
            Ok(self.0.clone())
        }
    }
    #[test]
    fn parses_wcs_and_round_trips_coordinates() {
        let s = parse_solution(SOLVED).unwrap();
        assert_eq!(s.coordinate_frame, CoordinateFrame::Icrs);
        assert_eq!((s.width, s.height), (100, 80));
        let sky = s.pixel_to_sky(23.25, 61.75).unwrap();
        let px = s.sky_to_pixel(sky).unwrap();
        assert!((px[0] - 23.25).abs() < 1e-6);
        assert!((px[1] - 61.75).abs() < 1e-6);
        assert_eq!(s.diagnostics.matched_stars, 24);
    }
    #[test]
    fn failed_and_corrupt_solutions_are_errors() {
        assert!(matches!(
            parse_solution(
                r#"{"solution":{"status":"unsolved","reason":"no consensus","width":100,"height":100,"wcs":null}}"#
            ),
            Err(PlateSolveError::NoSolution { .. })
        ));
        assert!(matches!(
            parse_solution("not json"),
            Err(PlateSolveError::InvalidWcs(_))
        ));
        assert!(matches!(
            parse_solution(r#"{"solution":{"status":"solved","width":0,"height":1,"wcs":null}}"#),
            Err(PlateSolveError::InvalidWcs(_))
        ));
    }
    #[test]
    fn mocked_solver_invocation_uses_adapter() {
        let image = std::env::temp_dir().join(format!("dsopus-stage3-{}.fits", std::process::id()));
        std::fs::write(&image, b"mock").unwrap();
        let solver = PlateSolver::with_backend("index", Arc::new(Mock(SOLVED.into())));
        assert_eq!(solver.solve(&image).unwrap().width, 100);
        let _ = std::fs::remove_file(image);
    }
    #[test]
    fn missing_image_fails_before_backend() {
        let s = PlateSolver::with_backend("index", Arc::new(Mock(SOLVED.into())));
        assert!(matches!(
            s.solve("/no/such/image.fits"),
            Err(PlateSolveError::InvalidInput(_))
        ));
    }
    #[test]
    fn gaia_catalog_stars_project_to_original_and_expanded_image() {
        use crate::gaia::TapTransport;
        use std::time::Duration;
        struct Csv(String);
        impl TapTransport for Csv {
            fn query(&self, _: &str, _: Duration) -> Result<String, String> {
                Ok(self.0.clone())
            }
        }
        let solution = parse_solution(SOLVED).unwrap();
        let inside = solution.wcs.pixel_to_sky(50.0, 40.0);
        let outside = solution.wcs.pixel_to_sky(110.0, 40.0);
        let csv=format!("source_id,ra,dec,parallax,parallax_error,pmra,pmdec,phot_g_mean_mag,phot_bp_mean_mag,phot_rp_mean_mag,astrometric_params,ruwe,visibility_periods_used,unreliable_astrometry,ref_epoch\n1,{},{},,,,,,,,,,,false\n2,{},{},,,,,,,,,,,false\n",inside[0],inside[1],outside[0],outside[1]);
        let dir = std::env::temp_dir().join(format!("dsopus-stage3-gaia-{}", std::process::id()));
        let client = GaiaClient::with_transport(&dir, Arc::new(Csv(csv)));
        let stars =
            gaia_stars_for_expansion(&solution, &client, ExpansionFactor::X2, 20.0).unwrap();
        assert_eq!(stars.len(), 2);
        assert!(stars
            .iter()
            .any(|s| s.source.source_id == "1" && s.inside_original_image));
        assert!(stars
            .iter()
            .any(|s| s.source.source_id == "2" && !s.inside_original_image));
        assert!(stars
            .iter()
            .all(|s| s.pixel[0].is_finite() && s.pixel[1].is_finite()));
        let _ = std::fs::remove_dir_all(dir);
    }
}
