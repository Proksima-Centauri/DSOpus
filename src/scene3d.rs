//! Renderer-independent 3D astronomical scene geometry.
//!
//! The global frame is the right-handed ICRS-oriented Cartesian frame from Stage 1,
//! with the observer at (0,0,0) pc. Nebula image planes use a gnomonic tangent plane
//! at the nebula centre. SkyShot's full WCS is evaluated for every pixel/sky mapping;
//! no linear WCS approximation is substituted. Gaia catalogue coordinates are retained
//! at the Gaia reference epoch; proper motion is stored but not propagated.
use crate::{
    astronomy::{CubeNormalization, DistanceEstimate, Galaxy, Reliability, SpatialPosition},
    gaia::GaiaSource,
    plate_solver::{AstrometricSolution, CoordinateFrame, PlateSolveError, ProjectedGaiaStar},
};
use skyshot::types::Wcs;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EpochMetadata {
    /// Julian year; `None` means the source epoch was not supplied.
    pub julian_year: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObserverOrigin {
    pub position_pc: SpatialPosition,
    pub frame: CoordinateFrame,
}
impl ObserverOrigin {
    pub const SOLAR_SYSTEM_BARYCENTRE: Self = Self {
        position_pc: SpatialPosition {
            x_pc: 0.0,
            y_pc: 0.0,
            z_pc: 0.0,
        },
        frame: CoordinateFrame::Icrs,
    };
}

#[derive(Clone, Debug, PartialEq)]
pub struct SceneMetadata {
    pub id: String,
    pub label: Option<String>,
    pub coordinate_frame: CoordinateFrame,
    pub origin: ObserverOrigin,
    /// Epoch at which the image was observed; deliberately absent if unknown.
    pub observation_epoch: EpochMetadata,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalSkyBasis {
    pub east: SpatialPosition,
    pub north: SpatialPosition,
    pub line_of_sight: SpatialPosition,
}
impl LocalSkyBasis {
    pub fn at(ra_deg: f64, dec_deg: f64) -> Result<Self, SceneError> {
        crate::astronomy::CelestialCoordinates::new(ra_deg, dec_deg)
            .map_err(|e| SceneError::InvalidInput(e.into()))?;
        let ra = ra_deg.to_radians();
        let dec = dec_deg.to_radians();
        let (sr, cr, sd, cd) = (ra.sin(), ra.cos(), dec.sin(), dec.cos());
        Ok(Self {
            east: SpatialPosition {
                x_pc: -sr,
                y_pc: cr,
                z_pc: 0.0,
            },
            north: SpatialPosition {
                x_pc: -sd * cr,
                y_pc: -sd * sr,
                z_pc: cd,
            },
            line_of_sight: SpatialPosition {
                x_pc: cd * cr,
                y_pc: cd * sr,
                z_pc: sd,
            },
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AngularFieldOfView {
    pub width_deg: f64,
    pub height_deg: f64,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalPlaneBounds {
    pub east_min_pc: f64,
    pub east_max_pc: f64,
    pub north_min_pc: f64,
    pub north_max_pc: f64,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanePoint {
    /// Keep a large global centre separate from the small local tangent-plane offset.
    /// This avoids losing image-scale precision when distance is very large.
    pub plane_center_pc: SpatialPosition,
    pub east_offset_pc: f64,
    pub north_offset_pc: f64,
    pub basis: LocalSkyBasis,
}
impl PlanePoint {
    pub fn relative_to(self, origin: SpatialPosition) -> SpatialPosition {
        let e = self.basis.east;
        let n = self.basis.north;
        let c = self.plane_center_pc;
        SpatialPosition {
            x_pc: (c.x_pc - origin.x_pc)
                + e.x_pc * self.east_offset_pc
                + n.x_pc * self.north_offset_pc,
            y_pc: (c.y_pc - origin.y_pc)
                + e.y_pc * self.east_offset_pc
                + n.y_pc * self.north_offset_pc,
            z_pc: (c.z_pc - origin.z_pc)
                + e.z_pc * self.east_offset_pc
                + n.z_pc * self.north_offset_pc,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NebulaPlacementStatus {
    Placed,
    UnresolvedDistance,
}
#[derive(Clone, Debug)]
pub struct WcsReference {
    pub width_px: u32,
    pub height_px: u32,
    pub frame: CoordinateFrame,
    pub epoch: EpochMetadata,
    /// Complete SkyShot WCS, including projection, SIP and local-grid fields.
    pub wcs: Wcs,
}
#[derive(Clone, Debug)]
pub struct NebulaDepth {
    /// Measured line-of-sight thickness, distinct from distance and sky diameter.
    pub thickness_pc: f64,
    pub source: String,
}
#[derive(Clone, Debug)]
pub struct DustCatalogVolume {
    pub source: crate::dust_map::Source,
    pub volume: crate::dust_map::DustVolume,
}
#[derive(Clone, Debug)]
pub struct NebulaPlane {
    pub id: String,
    pub center_ra_dec: crate::astronomy::CelestialCoordinates,
    pub distance: DistanceEstimate,
    pub depth: Option<NebulaDepth>,
    /// Dust-density proxy volumes retained so the viewer can switch catalogs.
    pub dust_catalogs: Vec<DustCatalogVolume>,
    /// Optional illustrative galaxy geometry for the image texture.
    pub galaxy_model: Option<crate::galaxy_model::DiskGeometry>,
    pub placement: NebulaPlacementStatus,
    pub center_position_pc: Option<SpatialPosition>,
    pub basis: LocalSkyBasis,
    pub width_pc: Option<f64>,
    pub height_pc: Option<f64>,
    pub image_aspect_ratio: f64,
    pub angular_fov: AngularFieldOfView,
    pub local_bounds_pc: Option<LocalPlaneBounds>,
    pub wcs_reference: WcsReference,
}
impl NebulaPlane {
    pub fn from_solution(
        id: impl Into<String>,
        distance: DistanceEstimate,
        solution: &AstrometricSolution,
    ) -> Result<Self, SceneError> {
        if solution.coordinate_frame != CoordinateFrame::Icrs
            || solution.width == 0
            || solution.height == 0
        {
            return Err(SceneError::InvalidInput(
                "nebula WCS must have positive dimensions and ICRS coordinates".into(),
            ));
        }
        if distance.value_pc.is_some_and(|d| !d.is_finite() || d < 0.0)
            || distance
                .uncertainty_pc
                .is_some_and(|d| !d.is_finite() || d < 0.0)
        {
            return Err(SceneError::InvalidInput(
                "nebula distance and uncertainty must be finite and non-negative".into(),
            ));
        }
        let center = solution.center;
        let basis = LocalSkyBasis::at(center.ra_deg, center.dec_deg)?;
        let usable = distance.value_pc.filter(|d| {
            d.is_finite()
                && *d > 0.0
                && matches!(
                    distance.reliability,
                    Reliability::High | Reliability::Medium
                )
        });
        let image_aspect_ratio = solution.width as f64 / solution.height as f64;
        let reference = WcsReference {
            width_px: solution.width,
            height_px: solution.height,
            frame: solution.coordinate_frame,
            epoch: EpochMetadata { julian_year: None },
            wcs: solution.wcs.clone(),
        };
        let Some(d) = usable else {
            return Ok(Self {
                id: id.into(),
                center_ra_dec: center,
                distance,
                depth: None,
                dust_catalogs: Vec::new(),
                galaxy_model: None,
                placement: NebulaPlacementStatus::UnresolvedDistance,
                center_position_pc: None,
                basis,
                width_pc: None,
                height_pc: None,
                image_aspect_ratio,
                angular_fov: measure_angular_fov(solution)?,
                local_bounds_pc: None,
                wcs_reference: reference,
            });
        };
        let center_position_pc = center
            .to_position(d)
            .map_err(|e| SceneError::InvalidInput(e.into()))?;
        let bounds = measure_plane_bounds(solution, d, basis)?;
        let width_pc = bounds.east_max_pc - bounds.east_min_pc;
        let height_pc = bounds.north_max_pc - bounds.north_min_pc;
        if !width_pc.is_finite() || !height_pc.is_finite() || width_pc <= 0.0 || height_pc <= 0.0 {
            return Err(SceneError::InvalidInput(
                "WCS produced invalid plane dimensions".into(),
            ));
        }
        let angular_fov = AngularFieldOfView {
            width_deg: ((bounds.east_max_pc / d).atan() - (bounds.east_min_pc / d).atan())
                .abs()
                .to_degrees(),
            height_deg: ((bounds.north_max_pc / d).atan() - (bounds.north_min_pc / d).atan())
                .abs()
                .to_degrees(),
        };
        Ok(Self {
            id: id.into(),
            center_ra_dec: center,
            distance,
            depth: None,
            dust_catalogs: Vec::new(),
            galaxy_model: None,
            placement: NebulaPlacementStatus::Placed,
            center_position_pc: Some(center_position_pc),
            basis,
            width_pc: Some(width_pc),
            height_pc: Some(height_pc),
            image_aspect_ratio,
            angular_fov,
            local_bounds_pc: Some(bounds),
            wcs_reference: reference,
        })
    }
    /// Supply a later distance without replacing the retained WCS or angular geometry.
    pub fn with_distance(&self, distance: DistanceEstimate) -> Result<Self, SceneError> {
        let solution = AstrometricSolution {
            width: self.wcs_reference.width_px,
            height: self.wcs_reference.height_px,
            center: self.center_ra_dec,
            coordinate_frame: self.wcs_reference.frame,
            pixel_scale_arcsec: self.wcs_reference.wcs.scale_arcsec(),
            rotation_deg: self.wcs_reference.wcs.rotation_deg(),
            wcs: self.wcs_reference.wcs.clone(),
            diagnostics: crate::plate_solver::SolutionDiagnostics {
                status: "solved".into(),
                rms_px: f64::NAN,
                matched_stars: 0,
                catalog_stars: 0,
                log_odds: f64::NAN,
                warnings: Vec::new(),
            },
        };
        let mut plane = Self::from_solution(self.id.clone(), distance, &solution)?;
        plane.depth = self.depth.clone();
        plane.dust_catalogs = self.dust_catalogs.clone();
        plane.galaxy_model = self.galaxy_model;
        Ok(plane)
    }
    /// Attach a measured thickness when a catalogue provides one.
    pub fn with_depth(mut self, depth: NebulaDepth) -> Result<Self, SceneError> {
        if !depth.thickness_pc.is_finite() || depth.thickness_pc <= 0.0 || depth.source.trim().is_empty() {
            return Err(SceneError::InvalidInput("nebula depth requires a positive thickness and source".into()));
        }
        self.depth = Some(depth);
        Ok(self)
    }
    pub fn image_pixel_to_plane(&self, x: f64, y: f64) -> Result<PlanePoint, SceneError> {
        let d = self.distance.value_pc.filter(|_| self.placement == NebulaPlacementStatus::Placed)
            .ok_or(SceneError::UnresolvedNebulaDistance)?;
        self.image_pixel_at_display_distance(x, y, d)
    }

    /// Project the image onto a tangent plane at a display-only distance.
    /// This does not resolve or modify the catalog distance.
    pub fn image_pixel_at_display_distance(
        &self, x: f64, y: f64, d: f64,
    ) -> Result<PlanePoint, SceneError> {
        if !d.is_finite() || d <= 0.0 {
            return Err(SceneError::InvalidInput("display distance must be positive".into()));
        }
        let center = self.center_ra_dec.to_position(d)
            .map_err(|e| SceneError::InvalidInput(e.into()))?;
        let [ra, dec] = self.wcs_reference.wcs.pixel_to_sky(x, y);
        if !ra.is_finite() || !dec.is_finite() {
            return Err(SceneError::InvalidInput(
                "WCS returned invalid sky coordinate".into(),
            ));
        }
        let ra = ra.to_radians();
        let dec = dec.to_radians();
        let dir = SpatialPosition {
            x_pc: dec.cos() * ra.cos(),
            y_pc: dec.cos() * ra.sin(),
            z_pc: dec.sin(),
        };
        let dot = |a: SpatialPosition, b: SpatialPosition| {
            a.x_pc * b.x_pc + a.y_pc * b.y_pc + a.z_pc * b.z_pc
        };
        let denom = dot(dir, self.basis.line_of_sight);
        if !denom.is_finite() || denom <= 0.0 {
            return Err(SceneError::InvalidInput(
                "WCS direction is outside the tangent-plane hemisphere".into(),
            ));
        }
        Ok(PlanePoint {
            plane_center_pc: center,
            east_offset_pc: d * dot(dir, self.basis.east) / denom,
            north_offset_pc: d * dot(dir, self.basis.north) / denom,
            basis: self.basis,
        })
    }
    pub fn corners(&self) -> Result<Vec<PlanePoint>, SceneError> {
        let w = self.wcs_reference.width_px as f64;
        let h = self.wcs_reference.height_px as f64;
        [
            [-0.5, -0.5],
            [w - 0.5, -0.5],
            [w - 0.5, h - 0.5],
            [-0.5, h - 0.5],
        ]
        .into_iter()
        .map(|p| self.image_pixel_to_plane(p[0], p[1]))
        .collect()
    }
    pub fn sampled_boundary(&self, steps: usize) -> Result<Vec<PlanePoint>, SceneError> {
        perimeter(
            self.wcs_reference.width_px,
            self.wcs_reference.height_px,
            steps.max(1),
        )
        .into_iter()
        .map(|p| self.image_pixel_to_plane(p[0], p[1]))
        .collect()
    }
}
fn measure_angular_fov(solution: &AstrometricSolution) -> Result<AngularFieldOfView, SceneError> {
    let c = solution.center;
    let mut ra_min = f64::INFINITY;
    let mut ra_max = f64::NEG_INFINITY;
    let mut dec_min = f64::INFINITY;
    let mut dec_max = f64::NEG_INFINITY;
    for p in perimeter(solution.width, solution.height, 32) {
        let sky = solution
            .pixel_to_sky(p[0], p[1])
            .map_err(|e| SceneError::InvalidInput(e.to_string()))?;
        let dra = (sky.ra_deg - c.ra_deg + 180.0).rem_euclid(360.0) - 180.0;
        ra_min = ra_min.min(dra);
        ra_max = ra_max.max(dra);
        dec_min = dec_min.min(sky.dec_deg);
        dec_max = dec_max.max(sky.dec_deg);
    }
    let width = (ra_max - ra_min).to_radians() * c.dec_deg.to_radians().cos().abs();
    let height = (dec_max - dec_min).to_radians();
    if !width.is_finite() || !height.is_finite() {
        return Err(SceneError::InvalidInput(
            "cannot measure angular field from WCS".into(),
        ));
    }
    Ok(AngularFieldOfView {
        width_deg: width.to_degrees(),
        height_deg: height.to_degrees(),
    })
}
fn measure_plane_bounds(
    solution: &AstrometricSolution,
    d: f64,
    basis: LocalSkyBasis,
) -> Result<LocalPlaneBounds, SceneError> {
    let mut b = LocalPlaneBounds {
        east_min_pc: f64::INFINITY,
        east_max_pc: f64::NEG_INFINITY,
        north_min_pc: f64::INFINITY,
        north_max_pc: f64::NEG_INFINITY,
    };
    for p in perimeter(solution.width, solution.height, 32) {
        let sky = solution
            .pixel_to_sky(p[0], p[1])
            .map_err(|e| SceneError::InvalidInput(e.to_string()))?;
        let ra = sky.ra_deg.to_radians();
        let dec = sky.dec_deg.to_radians();
        let dir = SpatialPosition {
            x_pc: dec.cos() * ra.cos(),
            y_pc: dec.cos() * ra.sin(),
            z_pc: dec.sin(),
        };
        let dot = |a: SpatialPosition, b: SpatialPosition| {
            a.x_pc * b.x_pc + a.y_pc * b.y_pc + a.z_pc * b.z_pc
        };
        let den = dot(dir, basis.line_of_sight);
        if den <= 0.0 {
            return Err(SceneError::InvalidInput(
                "WCS field exceeds tangent-plane hemisphere".into(),
            ));
        }
        let e = d * dot(dir, basis.east) / den;
        let n = d * dot(dir, basis.north) / den;
        b.east_min_pc = b.east_min_pc.min(e);
        b.east_max_pc = b.east_max_pc.max(e);
        b.north_min_pc = b.north_min_pc.min(n);
        b.north_max_pc = b.north_max_pc.max(n);
    }
    Ok(b)
}
fn perimeter(width: u32, height: u32, steps: usize) -> Vec<[f64; 2]> {
    let x0 = -0.5;
    let x1 = width as f64 - 0.5;
    let y0 = -0.5;
    let y1 = height as f64 - 0.5;
    let mut p = Vec::with_capacity((steps + 1) * 4);
    for i in 0..=steps {
        let t = i as f64 / steps as f64;
        p.extend([
            [x0 + t * (x1 - x0), y0],
            [x0 + t * (x1 - x0), y1],
            [x0, y0 + t * (y1 - y0)],
            [x1, y0 + t * (y1 - y0)],
        ]);
    }
    p
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldMembership {
    OriginalImage,
    ExpandedOnly,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StarGeometryStatus {
    Placed,
    UnresolvedDistance,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneCubeNormalization {
    pub origin_pc: SpatialPosition,
    pub relative_transform: CubeNormalization,
}
impl SceneCubeNormalization {
    pub fn transform_position(&self, p: SpatialPosition) -> crate::astronomy::NormalizedPosition {
        self.relative_transform.transform(SpatialPosition {
            x_pc: p.x_pc - self.origin_pc.x_pc,
            y_pc: p.y_pc - self.origin_pc.y_pc,
            z_pc: p.z_pc - self.origin_pc.z_pc,
        })
    }
    pub fn transform_plane_point(&self, p: PlanePoint) -> crate::astronomy::NormalizedPosition {
        self.relative_transform
            .transform(p.relative_to(self.origin_pc))
    }
    pub fn recover_position(&self, p: crate::astronomy::NormalizedPosition) -> SpatialPosition {
        SpatialPosition {
            x_pc: self.origin_pc.x_pc
                + self.relative_transform.center_pc.x_pc
                + p.x / self.relative_transform.scale_x,
            y_pc: self.origin_pc.y_pc
                + self.relative_transform.center_pc.y_pc
                + p.y / self.relative_transform.scale_y,
            z_pc: self.origin_pc.z_pc
                + self.relative_transform.center_pc.z_pc
                + p.z / self.relative_transform.scale_z,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaiaPhotometry {
    pub g: Option<f64>,
    pub bp: Option<f64>,
    pub rp: Option<f64>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaiaProperMotion {
    pub pmra_star_mas_per_year: Option<f64>,
    pub pmdec_mas_per_year: Option<f64>,
}
#[derive(Clone, Debug)]
pub struct StarGeometry {
    pub source_id: String,
    pub coordinates: crate::astronomy::CelestialCoordinates,
    /// Position in the solved source image, in pixel-center coordinates.
    pub image_pixel: Option<[f64; 2]>,
    pub coordinate_epoch: EpochMetadata,
    pub distance: DistanceEstimate,
    pub position_pc: Option<SpatialPosition>,
    pub status: StarGeometryStatus,
    pub photometry: GaiaPhotometry,
    pub proper_motion: GaiaProperMotion,
    pub membership: FieldMembership,
    pub ruwe: Option<f64>,
    pub astrometric_params: Option<i32>,
    pub unreliable_astrometry: Option<bool>,
}
impl TryFrom<&ProjectedGaiaStar> for StarGeometry {
    type Error = SceneError;
    fn try_from(s: &ProjectedGaiaStar) -> Result<Self, Self::Error> {
        let mut star = Self::from_source(
            &s.source,
            if s.inside_original_image {
                FieldMembership::OriginalImage
            } else {
                FieldMembership::ExpandedOnly
            },
        )?;
        star.image_pixel = Some(s.pixel);
        Ok(star)
    }
}
impl StarGeometry {
    pub fn from_source(s: &GaiaSource, membership: FieldMembership) -> Result<Self, SceneError> {
        let coordinates = crate::astronomy::CelestialCoordinates::new(s.ra_deg, s.dec_deg)
            .map_err(|e| SceneError::InvalidInput(e.into()))?;
        let reliability = s.quality_reliability();
        let distance =
            crate::gaia::estimate_distance(s.parallax_mas, s.parallax_error_mas, reliability);
        let position_pc = distance
            .value_pc
            .filter(|d| {
                *d > 0.0
                    && matches!(
                        distance.reliability,
                        Reliability::High | Reliability::Medium
                    )
            })
            .and_then(|d| coordinates.to_position(d).ok());
        Ok(Self {
            source_id: s.source_id.clone(),
            coordinates,
            image_pixel: None,
            coordinate_epoch: EpochMetadata {
                julian_year: s.ref_epoch,
            },
            distance,
            status: if position_pc.is_some() {
                StarGeometryStatus::Placed
            } else {
                StarGeometryStatus::UnresolvedDistance
            },
            position_pc,
            photometry: GaiaPhotometry {
                g: s.phot_g_mean_mag,
                bp: s.phot_bp_mean_mag,
                rp: s.phot_rp_mean_mag,
            },
            proper_motion: GaiaProperMotion {
                pmra_star_mas_per_year: s.pmra_mas_per_year,
                pmdec_mas_per_year: s.pmdec_mas_per_year,
            },
            membership,
            ruwe: s.ruwe,
            astrometric_params: s.astrometric_params,
            unreliable_astrometry: s.unreliable_astrometry,
        })
    }
}

#[derive(Clone, Debug)]
pub enum SceneObject {
    Nebula(Box<NebulaPlane>),
    Star(StarGeometry),
    Galaxy(Galaxy),
}
#[derive(Clone, Copy, Debug)]
pub enum SceneDisplayTransform {
    TrueScale,
    NormalizeToCube(SceneCubeNormalization),
}
#[derive(Clone, Debug)]
pub struct Scene3d {
    pub metadata: SceneMetadata,
    pub objects: Vec<SceneObject>,
    pub display_transform: SceneDisplayTransform,
}
impl Scene3d {
    pub fn new(id: impl Into<String>, observation_epoch: Option<f64>) -> Self {
        Self {
            metadata: SceneMetadata {
                id: id.into(),
                label: None,
                coordinate_frame: CoordinateFrame::Icrs,
                origin: ObserverOrigin::SOLAR_SYSTEM_BARYCENTRE,
                observation_epoch: EpochMetadata {
                    julian_year: observation_epoch,
                },
            },
            objects: Vec::new(),
            display_transform: SceneDisplayTransform::TrueScale,
        }
    }
    pub fn add_nebula(&mut self, plane: NebulaPlane) {
        self.objects.push(SceneObject::Nebula(Box::new(plane)));
    }
    pub fn add_star(&mut self, star: StarGeometry) {
        self.objects.push(SceneObject::Star(star));
    }
    pub fn add_projected_gaia_stars(
        &mut self,
        projected: &[ProjectedGaiaStar],
    ) -> Result<usize, SceneError> {
        let mut seen: std::collections::HashSet<String> =
            self.stars().map(|s| s.source_id.clone()).collect();
        let mut pending = Vec::new();
        for item in projected {
            if seen.insert(item.source.source_id.clone()) {
                pending.push(StarGeometry::try_from(item)?);
            }
        }
        let added = pending.len();
        self.objects
            .extend(pending.into_iter().map(SceneObject::Star));
        Ok(added)
    }
    pub fn add_galaxy(&mut self, galaxy: Galaxy) {
        self.objects.push(SceneObject::Galaxy(galaxy));
    }
    pub fn stars(&self) -> impl Iterator<Item = &StarGeometry> {
        self.objects.iter().filter_map(|o| {
            if let SceneObject::Star(s) = o {
                Some(s)
            } else {
                None
            }
        })
    }
    pub fn nebulae(&self) -> impl Iterator<Item = &NebulaPlane> {
        self.objects.iter().filter_map(|o| {
            if let SceneObject::Nebula(n) = o {
                Some(n.as_ref())
            } else {
                None
            }
        })
    }
    pub fn normalize_to_cube(&mut self) -> Result<(), SceneError> {
        let origin = self
            .objects
            .iter()
            .find_map(|o| match o {
                SceneObject::Star(s) => s.position_pc,
                SceneObject::Nebula(n) => n.center_position_pc,
                SceneObject::Galaxy(g) => g.position,
            })
            .ok_or(SceneError::NoPlacedGeometry)?;
        let mut points = Vec::new();
        for o in &self.objects {
            match o {
                SceneObject::Star(s) => {
                    if let Some(p) = s.position_pc {
                        points.push(SpatialPosition {
                            x_pc: p.x_pc - origin.x_pc,
                            y_pc: p.y_pc - origin.y_pc,
                            z_pc: p.z_pc - origin.z_pc,
                        })
                    }
                }
                SceneObject::Nebula(n) => {
                    if n.center_position_pc.is_some() {
                        for p in n.sampled_boundary(32)? {
                            points.push(p.relative_to(origin));
                        }
                    }
                }
                SceneObject::Galaxy(g) => {
                    if let Some(p) = g.position {
                        points.push(SpatialPosition {
                            x_pc: p.x_pc - origin.x_pc,
                            y_pc: p.y_pc - origin.y_pc,
                            z_pc: p.z_pc - origin.z_pc,
                        })
                    }
                }
            }
        }
        if points.is_empty() {
            return Err(SceneError::NoPlacedGeometry);
        }
        let mut min = points[0];
        let mut max = points[0];
        for p in points.iter().skip(1) {
            min.x_pc = min.x_pc.min(p.x_pc);
            min.y_pc = min.y_pc.min(p.y_pc);
            min.z_pc = min.z_pc.min(p.z_pc);
            max.x_pc = max.x_pc.max(p.x_pc);
            max.y_pc = max.y_pc.max(p.y_pc);
            max.z_pc = max.z_pc.max(p.z_pc);
        }
        self.display_transform = SceneDisplayTransform::NormalizeToCube(SceneCubeNormalization {
            origin_pc: origin,
            relative_transform: CubeNormalization::from_bounds(min, max)
                .map_err(|e| SceneError::InvalidInput(e.into()))?,
        });
        Ok(())
    }
    pub fn display_position(&self, p: SpatialPosition) -> DisplayPosition {
        match self.display_transform {
            SceneDisplayTransform::TrueScale => DisplayPosition::Physical(p),
            SceneDisplayTransform::NormalizeToCube(n) => {
                DisplayPosition::Normalized(n.transform_position(p))
            }
        }
    }
    pub fn display_nebula_pixel(
        &self,
        nebula: &NebulaPlane,
        x: f64,
        y: f64,
    ) -> Result<DisplayPosition, SceneError> {
        let p = nebula.image_pixel_to_plane(x, y)?;
        Ok(self.display_plane_point(p))
    }
    pub fn display_plane_point(&self, p: PlanePoint) -> DisplayPosition {
        match self.display_transform {
            SceneDisplayTransform::TrueScale => DisplayPosition::Plane(p),
            SceneDisplayTransform::NormalizeToCube(n) => {
                DisplayPosition::Normalized(n.transform_plane_point(p))
            }
        }
    }
    pub fn recover_physical_position(&self, p: DisplayPosition) -> Option<SpatialPosition> {
        match (self.display_transform, p) {
            (SceneDisplayTransform::TrueScale, DisplayPosition::Physical(x)) => Some(x),
            (SceneDisplayTransform::NormalizeToCube(n), DisplayPosition::Normalized(q)) => {
                Some(n.recover_position(q))
            }
            _ => None,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DisplayPosition {
    Physical(SpatialPosition),
    Plane(PlanePoint),
    Normalized(crate::astronomy::NormalizedPosition),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SceneError {
    InvalidInput(String),
    UnresolvedNebulaDistance,
    NoPlacedGeometry,
}
impl std::fmt::Display for SceneError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self{Self::InvalidInput(s)=>write!(f,"invalid scene geometry: {s}"),Self::UnresolvedNebulaDistance=>write!(f,"nebula physical placement is unresolved because distance is unavailable or unreliable"),Self::NoPlacedGeometry=>write!(f,"scene has no placed geometry to normalize")}
    }
}
impl std::error::Error for SceneError {}
impl From<PlateSolveError> for SceneError {
    fn from(e: PlateSolveError) -> Self {
        Self::InvalidInput(e.to_string())
    }
}

/// Signed line-of-sight depth relative to the nebula's central plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DepthRelation {
    InFront,
    OnPlane,
    Behind,
}
pub fn depth_relation(
    nebula: &NebulaPlane,
    star: SpatialPosition,
    tolerance_pc: f64,
) -> Option<DepthRelation> {
    if !tolerance_pc.is_finite()
        || tolerance_pc < 0.0
        || !star.x_pc.is_finite()
        || !star.y_pc.is_finite()
        || !star.z_pc.is_finite()
    {
        return None;
    }
    let center = nebula.center_position_pc?;
    let d = nebula.basis.line_of_sight;
    let delta = (star.x_pc - center.x_pc) * d.x_pc
        + (star.y_pc - center.y_pc) * d.y_pc
        + (star.z_pc - center.z_pc) * d.z_pc;
    if delta.abs() <= tolerance_pc {
        Some(DepthRelation::OnPlane)
    } else if delta < 0.0 {
        Some(DepthRelation::InFront)
    } else {
        Some(DepthRelation::Behind)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        astronomy::{CelestialCoordinates, DistanceSource},
        plate_solver::SolutionDiagnostics,
    };
    fn dist(pc: Option<f64>, unc: Option<f64>, rel: Reliability) -> DistanceEstimate {
        DistanceEstimate::new(
            pc,
            unc,
            DistanceSource::MeasuredCatalog { catalog: "test" },
            rel,
        )
        .unwrap()
    }
    fn solution() -> AstrometricSolution {
        let wcs:Wcs=serde_json::from_str(r#"{"ra":0.0,"dec":0.0,"crpix":[49.5,39.5],"cd":[[-0.0002777777778,0.0],[0.0,0.0002777777778]],"sip":null}"#).unwrap();
        AstrometricSolution {
            width: 100,
            height: 80,
            center: CelestialCoordinates::new(0.0, 0.0).unwrap(),
            coordinate_frame: CoordinateFrame::Icrs,
            pixel_scale_arcsec: wcs.scale_arcsec(),
            rotation_deg: wcs.rotation_deg(),
            wcs,
            diagnostics: SolutionDiagnostics {
                status: "solved".into(),
                rms_px: 0.1,
                matched_stars: 20,
                catalog_stars: 30,
                log_odds: 30.0,
                warnings: vec![],
            },
        }
    }
    fn source(id: &str, ra: f64, parallax: Option<f64>, error: Option<f64>) -> GaiaSource {
        GaiaSource {
            source_id: id.into(),
            ref_epoch: Some(2017.5),
            ra_deg: ra,
            dec_deg: 0.0,
            parallax_mas: parallax,
            parallax_error_mas: error,
            pmra_mas_per_year: Some(1.0),
            pmdec_mas_per_year: Some(-2.0),
            phot_g_mean_mag: Some(12.0),
            phot_bp_mean_mag: Some(12.5),
            phot_rp_mean_mag: Some(11.5),
            astrometric_params: Some(31),
            ruwe: Some(1.0),
            visibility_periods_used: Some(10),
            unreliable_astrometry: Some(false),
        }
    }
    #[test]
    fn spherical_basis_is_orthonormal_and_points_east_north() {
        let b = LocalSkyBasis::at(0.0, 0.0).unwrap();
        assert_eq!(
            b.east,
            SpatialPosition {
                x_pc: 0.0,
                y_pc: 1.0,
                z_pc: 0.0
            }
        );
        assert_eq!(
            b.north,
            SpatialPosition {
                x_pc: 0.0,
                y_pc: 0.0,
                z_pc: 1.0
            }
        );
        assert_eq!(
            b.line_of_sight,
            SpatialPosition {
                x_pc: 1.0,
                y_pc: 0.0,
                z_pc: 0.0
            }
        );
        for (a, c) in [
            (b.east, b.north),
            (b.east, b.line_of_sight),
            (b.north, b.line_of_sight),
        ] {
            assert!((a.x_pc * c.x_pc + a.y_pc * c.y_pc + a.z_pc * c.z_pc).abs() < 1e-14);
        }
    }
    #[test]
    fn nebula_plane_uses_wcs_tangent_mapping_and_physical_dimensions() {
        let n = NebulaPlane::from_solution(
            "M42",
            dist(Some(500.0), Some(5.0), Reliability::High),
            &solution(),
        )
        .unwrap();
        assert_eq!(n.placement, NebulaPlacementStatus::Placed);
        assert_eq!(n.center_position_pc.unwrap().x_pc, 500.0);
        assert_eq!(n.distance.uncertainty_pc, Some(5.0));
        assert!(matches!(
            n.distance.source,
            crate::astronomy::DistanceSource::MeasuredCatalog { .. }
        ));
        assert!((n.width_pc.unwrap() / n.height_pc.unwrap() - 1.25).abs() < 1e-8);
        let center = n.image_pixel_to_plane(49.5, 39.5).unwrap();
        assert!(center.east_offset_pc.abs() < 1e-9 && center.north_offset_pc.abs() < 1e-9);
        let right = n.image_pixel_to_plane(99.5, 39.5).unwrap();
        assert!(right.east_offset_pc.abs() > 0.0);
        assert!(n.angular_fov.width_deg > 0.0);
        assert_eq!(n.wcs_reference.width_px, 100);
    }
    #[test]
    fn image_mapping_preserves_and_evaluates_sip_distortion() {
        let mut sol = solution();
        sol.wcs.sip = Some(skyshot::types::Sip {
            order: 2,
            a: vec![1e-4, 0.0, 0.0],
            b: vec![0.0, 0.0, 0.0],
        });
        let plane = NebulaPlane::from_solution(
            "sip",
            dist(Some(500.0), Some(5.0), Reliability::High),
            &sol,
        )
        .unwrap();
        assert!(plane.wcs_reference.wcs.sip.is_some());
        let mapped = plane.image_pixel_to_plane(99.5, 39.5).unwrap();
        assert!(mapped.east_offset_pc.is_finite() && mapped.north_offset_pc.is_finite());
    }
    #[test]
    fn measured_depth_is_validated_and_survives_distance_updates() {
        let plane = NebulaPlane::from_solution(
            "N", dist(None, None, Reliability::Unknown), &solution(),
        ).unwrap();
        assert!(plane.clone().with_depth(NebulaDepth {
            thickness_pc: f64::NAN, source: "catalogue".into(),
        }).is_err());
        assert!(plane.clone().with_depth(NebulaDepth {
            thickness_pc: 2.0, source: String::new(),
        }).is_err());
        let plane = plane.with_depth(NebulaDepth {
            thickness_pc: 2.0, source: "catalogue".into(),
        }).unwrap().with_distance(dist(Some(500.0), None, Reliability::High)).unwrap();
        assert_eq!(plane.depth.unwrap().thickness_pc, 2.0);
    }
    #[test]
    fn missing_or_low_reliability_nebula_distance_stays_unresolved_and_can_be_supplied_later() {
        let n =
            NebulaPlane::from_solution("N", dist(None, None, Reliability::Unknown), &solution())
                .unwrap();
        assert_eq!(n.placement, NebulaPlacementStatus::UnresolvedDistance);
        assert!(n.width_pc.is_none());
        assert!(n.image_pixel_to_plane(0.0, 0.0).is_err());
        let later = n
            .with_distance(dist(Some(500.0), Some(20.0), Reliability::Medium))
            .unwrap();
        assert_eq!(later.placement, NebulaPlacementStatus::Placed);
        assert_eq!(later.wcs_reference.width_px, 100);
        let low = NebulaPlane::from_solution(
            "L",
            dist(Some(500.0), Some(400.0), Reliability::Low),
            &solution(),
        )
        .unwrap();
        assert_eq!(low.placement, NebulaPlacementStatus::UnresolvedDistance);
    }
    #[test]
    fn stars_keep_gaia_metadata_and_only_reliable_distances_make_positions() {
        let a = StarGeometry::from_source(
            &source("a", 0.0, Some(1000.0), Some(10.0)),
            FieldMembership::OriginalImage,
        )
        .unwrap();
        assert_eq!(a.source_id, "a");
        assert_eq!(a.coordinate_epoch.julian_year, Some(2017.5));
        assert_eq!(a.photometry.g, Some(12.0));
        assert_eq!(a.proper_motion.pmra_star_mas_per_year, Some(1.0));
        assert!(a.position_pc.is_some());
        assert_eq!(a.distance.uncertainty_pc, Some(0.01));
        assert!(matches!(
            a.distance.source,
            crate::astronomy::DistanceSource::MeasuredCatalog { .. }
        ));
        let unresolved = StarGeometry::from_source(
            &source("b", 20.0, None, None),
            FieldMembership::ExpandedOnly,
        )
        .unwrap();
        assert_eq!(unresolved.status, StarGeometryStatus::UnresolvedDistance);
        assert!(unresolved.position_pc.is_none());
        assert_eq!(unresolved.membership, FieldMembership::ExpandedOnly);
    }
    #[test]
    fn projected_gaia_inputs_keep_membership_and_do_not_duplicate_ids() {
        let source = source("123", 0.0, Some(10.0), Some(0.1));
        let projected = vec![
            ProjectedGaiaStar {
                source: source.clone(),
                pixel: [10.0, 20.0],
                inside_original_image: true,
            },
            ProjectedGaiaStar {
                source,
                pixel: [110.0, 20.0],
                inside_original_image: false,
            },
        ];
        let mut scene = Scene3d::new("catalog", Some(2025.0));
        assert_eq!(scene.add_projected_gaia_stars(&projected).unwrap(), 1);
        let star = scene.stars().next().unwrap();
        assert_eq!(star.membership, FieldMembership::OriginalImage);
        assert_eq!(scene.stars().count(), 1);
    }
    #[test]
    fn stars_are_in_front_and_behind_a_500_pc_nebula() {
        let n = NebulaPlane::from_solution(
            "N",
            dist(Some(500.0), Some(5.0), Reliability::High),
            &solution(),
        )
        .unwrap();
        for (d, want) in [
            (120.0, DepthRelation::InFront),
            (350.0, DepthRelation::InFront),
            (720.0, DepthRelation::Behind),
            (1200.0, DepthRelation::Behind),
        ] {
            let p = CelestialCoordinates::new(0.0, 0.0)
                .unwrap()
                .to_position(d)
                .unwrap();
            assert_eq!(depth_relation(&n, p, 0.0), Some(want));
        }
    }
    #[test]
    fn normalization_is_separate_reversible_and_keeps_physical_positions() {
        let mut scene = Scene3d::new("scene", None);
        let s = StarGeometry::from_source(
            &source("far", 0.0, Some(0.5), Some(0.01)),
            FieldMembership::OriginalImage,
        )
        .unwrap();
        let physical = s.position_pc.unwrap();
        scene.add_star(s);
        scene.normalize_to_cube().unwrap();
        let display = scene.display_position(physical);
        assert!(matches!(display, DisplayPosition::Normalized(_)));
        let back = scene.recover_physical_position(display).unwrap();
        assert!((back.x_pc - physical.x_pc).abs() < 1e-8);
        assert_eq!(scene.stars().next().unwrap().position_pc, Some(physical));
    }
    #[test]
    fn cube_transform_includes_nebula_plane_without_destroying_its_local_geometry() {
        let mut scene = Scene3d::new("plane-scene", None);
        let plane = NebulaPlane::from_solution(
            "N",
            dist(Some(1e12), Some(1e8), Reliability::High),
            &solution(),
        )
        .unwrap();
        let original_width = plane.width_pc.unwrap();
        scene.add_nebula(plane);
        scene.normalize_to_cube().unwrap();
        let n = scene.nebulae().next().unwrap();
        let left = scene.display_nebula_pixel(n, -0.5, 39.5).unwrap();
        let right = scene.display_nebula_pixel(n, 99.5, 39.5).unwrap();
        let (DisplayPosition::Normalized(a), DisplayPosition::Normalized(b)) = (left, right) else {
            panic!("expected normalized plane points")
        };
        assert!(a.y.is_finite() && b.y.is_finite() && (a.y - b.y).abs() > 1.9);
        assert_eq!(n.width_pc, Some(original_width));
    }
    #[test]
    fn large_distance_plane_mapping_keeps_small_local_offsets() {
        let mut sol = solution();
        sol.wcs.cd = [[-1e-9, 0.0], [0.0, 1e-9]];
        let n = NebulaPlane::from_solution(
            "distant",
            dist(Some(1e9), Some(1e6), Reliability::High),
            &sol,
        )
        .unwrap();
        let p = n.image_pixel_to_plane(99.5, 39.5).unwrap();
        assert!(p.east_offset_pc.abs() > 0.1);
        assert_eq!(p.plane_center_pc.x_pc, 1e9);
        assert!(p.relative_to(SpatialPosition::default()).y_pc.abs() > 0.0);
    }
    #[test]
    fn invalid_inputs_are_reported() {
        assert!(LocalSkyBasis::at(0.0, 91.0).is_err());
        assert!(NebulaPlane::from_solution(
            "N",
            dist(Some(0.0), Some(0.0), Reliability::High),
            &solution()
        )
        .is_ok_and(|n| n.placement == NebulaPlacementStatus::UnresolvedDistance));
        let mut scene = Scene3d::new("empty", None);
        assert_eq!(
            scene.normalize_to_cube().unwrap_err(),
            SceneError::NoPlacedGeometry
        );
        assert!(StarGeometry::from_source(
            &source("bad", 400.0, None, None),
            FieldMembership::OriginalImage
        )
        .is_err());
    }
}
