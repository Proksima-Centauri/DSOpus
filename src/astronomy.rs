//! GTK-independent astronomical data and spatial mathematics.
//!
//! Positions use a right-handed Cartesian ICRS-oriented frame centered on the
//! observer/Solar System barycentric origin: +X is RA 0h, DEC 0°, +Y is RA 6h,
//! DEC 0°, and +Z is the north celestial pole. Distances are always stored in pc.

use std::f64::consts::PI;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CelestialCoordinates {
    /// Right ascension in degrees, in [0, 360).
    pub ra_deg: f64,
    /// Declination in degrees, in [-90, 90].
    pub dec_deg: f64,
}

impl CelestialCoordinates {
    pub fn new(ra_deg: f64, dec_deg: f64) -> Result<Self, &'static str> {
        if !ra_deg.is_finite() || !(0.0..360.0).contains(&ra_deg) {
            return Err("right ascension must be finite and in [0, 360) degrees");
        }
        if !dec_deg.is_finite() || !(-90.0..=90.0).contains(&dec_deg) {
            return Err("declination must be finite and in [-90, 90] degrees");
        }
        Ok(Self { ra_deg, dec_deg })
    }

    pub fn to_position(self, distance_pc: f64) -> Result<SpatialPosition, &'static str> {
        if !distance_pc.is_finite() || distance_pc < 0.0 {
            return Err("distance must be finite and non-negative");
        }
        let ra = self.ra_deg * PI / 180.0;
        let dec = self.dec_deg * PI / 180.0;
        Ok(SpatialPosition {
            x_pc: distance_pc * dec.cos() * ra.cos(),
            y_pc: distance_pc * dec.cos() * ra.sin(),
            z_pc: distance_pc * dec.sin(),
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpatialPosition {
    pub x_pc: f64,
    pub y_pc: f64,
    pub z_pc: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DistanceSource {
    /// A named measurement/catalog product, such as Gaia DR4 parallax inference.
    MeasuredCatalog { catalog: &'static str },
    /// An astronomical catalog value not otherwise characterized as a direct measurement.
    Catalog { catalog: &'static str },
    AlgorithmicEstimate { method: &'static str },
    UserProvided { description: &'static str },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Reliability { High, Medium, Low, Unknown }

/// `value_pc == None` explicitly means the distance is unavailable. Estimates
/// remain labeled by source and reliability and must not be treated as verified.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DistanceEstimate {
    pub value_pc: Option<f64>,
    pub uncertainty_pc: Option<f64>,
    pub source: DistanceSource,
    pub reliability: Reliability,
}

impl DistanceEstimate {
    pub fn new(value_pc: Option<f64>, uncertainty_pc: Option<f64>, source: DistanceSource,
               reliability: Reliability) -> Result<Self, &'static str> {
        if value_pc.is_some_and(|v| !v.is_finite() || v < 0.0) {
            return Err("distance must be finite and non-negative");
        }
        if uncertainty_pc.is_some_and(|v| !v.is_finite() || v < 0.0) {
            return Err("uncertainty must be finite and non-negative");
        }
        Ok(Self { value_pc, uncertainty_pc, source, reliability })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Star {
    pub id: String,
    pub name: Option<String>,
    pub catalog_ids: Vec<(String, String)>,
    pub coordinates: CelestialCoordinates,
    pub distance: DistanceEstimate,
    /// Snapshot derived from coordinates and the available distance at construction.
    pub position: Option<SpatialPosition>,
}

impl Star {
    pub fn new(id: impl Into<String>, coordinates: CelestialCoordinates, distance: DistanceEstimate) -> Self {
        let position = distance.value_pc.and_then(|d| coordinates.to_position(d).ok());
        Self { id: id.into(), name: None, catalog_ids: Vec::new(), coordinates, distance, position }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaneOrientation {
    /// Unit normal of the image plane in the ICRS-oriented Cartesian frame.
    pub normal: SpatialPosition,
    /// Unit up direction within the plane, defining image roll.
    pub up: SpatialPosition,
}

impl PlaneOrientation {
    pub const EQUATORIAL: Self = Self {
        normal: SpatialPosition { x_pc: 1.0, y_pc: 0.0, z_pc: 0.0 },
        up: SpatialPosition { x_pc: 0.0, y_pc: 0.0, z_pc: 1.0 },
    };
}

#[derive(Clone, Debug, PartialEq)]
pub struct Nebula {
    pub id: String,
    pub name: Option<String>,
    pub catalog_ids: Vec<(String, String)>,
    pub center: CelestialCoordinates,
    pub distance: DistanceEstimate,
    pub position: Option<SpatialPosition>,
    /// Flat image-plane dimensions, in pc.
    pub width_pc: f64,
    pub height_pc: f64,
    pub orientation: PlaneOrientation,
    /// Original image width / height, retained independently of plane dimensions.
    pub image_aspect_ratio: f64,
}

impl Nebula {
    pub fn new(id: impl Into<String>, center: CelestialCoordinates, distance: DistanceEstimate,
               width_pc: f64, height_pc: f64, orientation: PlaneOrientation,
               image_aspect_ratio: f64) -> Result<Self, &'static str> {
        if !width_pc.is_finite() || width_pc < 0.0 || !height_pc.is_finite() || height_pc < 0.0 {
            return Err("plane dimensions must be finite and non-negative");
        }
        if !image_aspect_ratio.is_finite() || image_aspect_ratio <= 0.0 {
            return Err("image aspect ratio must be finite and positive");
        }
        let position = distance.value_pc.and_then(|d| center.to_position(d).ok());
        Ok(Self { id: id.into(), name: None, catalog_ids: Vec::new(), center, distance, position,
            width_pc, height_pc, orientation, image_aspect_ratio })
    }
}

/// Galaxy keeps its position and distance; geometry is intentionally absent at this stage.
#[derive(Clone, Debug, PartialEq)]
pub struct Galaxy {
    pub id: String,
    pub name: Option<String>,
    pub catalog_ids: Vec<(String, String)>,
    pub coordinates: CelestialCoordinates,
    pub distance: DistanceEstimate,
    pub position: Option<SpatialPosition>,
}

impl Galaxy {
    pub fn new(id: impl Into<String>, coordinates: CelestialCoordinates, distance: DistanceEstimate) -> Self {
        let position = distance.value_pc.and_then(|d| coordinates.to_position(d).ok());
        Self { id: id.into(), name: None, catalog_ids: Vec::new(), coordinates, distance, position }
    }
}

/// Per-axis display transform. This creates rendering coordinates without changing
/// the source objects' positions or distances. Independent scales allow a scene to
/// fit a cube despite very different extents along each Cartesian axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CubeNormalization {
    pub center_pc: SpatialPosition,
    pub scale_x: f64,
    pub scale_y: f64,
    pub scale_z: f64,
}

/// Dimensionless rendering coordinates produced by cube normalization.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NormalizedPosition {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl CubeNormalization {
    pub fn from_bounds(min: SpatialPosition, max: SpatialPosition) -> Result<Self, &'static str> {
        let vals = [min.x_pc, min.y_pc, min.z_pc, max.x_pc, max.y_pc, max.z_pc];
        if vals.iter().any(|v| !v.is_finite()) || min.x_pc > max.x_pc || min.y_pc > max.y_pc || min.z_pc > max.z_pc {
            return Err("bounds must be finite and ordered");
        }
        let center_pc = SpatialPosition { x_pc: (min.x_pc + max.x_pc)/2.0, y_pc: (min.y_pc + max.y_pc)/2.0, z_pc: (min.z_pc + max.z_pc)/2.0 };
        let scale = |lo: f64, hi: f64| if hi == lo { 1.0 } else { 2.0 / (hi - lo) };
        Ok(Self { center_pc, scale_x: scale(min.x_pc,max.x_pc), scale_y: scale(min.y_pc,max.y_pc), scale_z: scale(min.z_pc,max.z_pc) })
    }

    /// Maps the supplied bounds to [-1, 1] on each non-degenerate axis.
    pub fn transform(&self, p: SpatialPosition) -> NormalizedPosition {
        NormalizedPosition { x: (p.x_pc-self.center_pc.x_pc)*self.scale_x,
            y: (p.y_pc-self.center_pc.y_pc)*self.scale_y, z: (p.z_pc-self.center_pc.z_pc)*self.scale_z }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn distance(pc: f64, source: DistanceSource, reliability: Reliability) -> DistanceEstimate {
        DistanceEstimate::new(Some(pc), Some(pc * 0.01), source, reliability).unwrap()
    }

    #[test]
    fn ra_dec_to_xyz_uses_documented_axes_and_radians() {
        let p = CelestialCoordinates::new(90.0, 0.0).unwrap().to_position(10.0).unwrap();
        assert!(p.x_pc.abs() < 1e-12);
        assert!((p.y_pc - 10.0).abs() < 1e-12);
        assert!(p.z_pc.abs() < 1e-12);
        let north = CelestialCoordinates::new(0.0, 90.0).unwrap().to_position(4.0).unwrap();
        assert!(north.x_pc.abs() < 1e-12 && north.y_pc.abs() < 1e-12);
        assert!((north.z_pc - 4.0).abs() < 1e-12);
    }

    #[test]
    fn coordinate_and_distance_edges_are_checked() {
        assert!(CelestialCoordinates::new(360.0, 0.0).is_err());
        assert!(CelestialCoordinates::new(0.0, 90.1).is_err());
        assert!(CelestialCoordinates::new(f64::NAN, 0.0).is_err());
        assert!(CelestialCoordinates::new(0.0, 0.0).unwrap().to_position(-1.0).is_err());
    }

    #[test]
    fn distances_stay_in_parsecs_and_preserve_ordering() {
        let coords = CelestialCoordinates::new(0.0, 0.0).unwrap();
        let ds = [120.0, 350.0, 500.0, 720.0, 1200.0];
        let xs: Vec<_> = ds.iter().map(|d| coords.to_position(*d).unwrap().x_pc).collect();
        assert_eq!(xs, ds);
        assert!(xs.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn stars_are_in_front_of_or_behind_nebula_center_plane() {
        let c = CelestialCoordinates::new(0.0, 0.0).unwrap();
        let n = Nebula::new("N", c, distance(500.0, DistanceSource::Catalog { catalog: "test" }, Reliability::Medium), 20.0, 10.0, PlaneOrientation::EQUATORIAL, 2.0).unwrap();
        let a = Star::new("A", c, distance(120.0, DistanceSource::MeasuredCatalog { catalog: "Gaia DR4" }, Reliability::High));
        let b = Star::new("B", c, distance(720.0, DistanceSource::AlgorithmicEstimate { method: "example" }, Reliability::Low));
        assert!(a.position.unwrap().x_pc < n.position.unwrap().x_pc);
        assert!(b.position.unwrap().x_pc > n.position.unwrap().x_pc);
    }

    #[test]
    fn nebula_retains_flat_plane_size_aspect_and_orientation() {
        let orientation = PlaneOrientation { normal: SpatialPosition { x_pc: 0.0, y_pc: 1.0, z_pc: 0.0 }, up: SpatialPosition { x_pc: 0.0, y_pc: 0.0, z_pc: 1.0 } };
        let n = Nebula::new("N", CelestialCoordinates::new(0.0,0.0).unwrap(), distance(500.0, DistanceSource::Catalog { catalog: "cat" }, Reliability::Medium), 12.0, 6.0, orientation, 1.8).unwrap();
        assert_eq!((n.width_pc,n.height_pc,n.image_aspect_ratio),(12.0,6.0,1.8));
        assert_eq!(n.orientation, orientation);
    }

    #[test]
    fn provenance_uncertainty_and_missing_distance_are_explicit() {
        let e = distance(100.0, DistanceSource::AlgorithmicEstimate { method: "photometric" }, Reliability::Low);
        assert_eq!(e.uncertainty_pc, Some(1.0));
        assert!(matches!(e.source, DistanceSource::AlgorithmicEstimate { .. }));
        assert!(DistanceEstimate::new(None, None, DistanceSource::Catalog { catalog: "unknown" }, Reliability::Unknown).unwrap().value_pc.is_none());
        assert!(DistanceEstimate::new(Some(1.0), Some(-1.0), DistanceSource::Catalog { catalog: "x" }, Reliability::Low).is_err());
    }

    #[test]
    fn cube_normalization_does_not_change_source_data() {
        let p = CelestialCoordinates::new(0.0,0.0).unwrap().to_position(1200.0).unwrap();
        let original_distance = 1200.0;
        let norm = CubeNormalization::from_bounds(SpatialPosition { x_pc: 0.0, y_pc: -10.0, z_pc: -2.0 }, SpatialPosition { x_pc: 1200.0, y_pc: 10.0, z_pc: 2.0 }).unwrap();
        let render = norm.transform(p);
        assert!((render.x-1.0).abs() < 1e-12);
        assert!(render.y.abs() < 1e-12);
        assert!(render.z.abs() < 1e-12);
        assert_eq!(p.x_pc, original_distance);
    }
}
