//! An illustrative, axisymmetric disk and bulge inferred from a projected image.
//! The image supplies the colour and spiral structure. Inclination and thickness
//! are assumptions supplied by the user.
use crate::plate_solver::AstrometricSolution;

#[derive(Clone, Copy, Debug)]
pub struct GalaxyModel {
    pub auto_fit: bool,
    pub flip_near_side: bool,
    pub inclination_deg: f64,
    pub position_angle_deg: f64,
    pub thickness: f64,
    pub bulge: f64,
    pub radius_fraction: f64,
}

impl Default for GalaxyModel {
    fn default() -> Self {
        Self {
            auto_fit: true,
            flip_near_side: false,
            inclination_deg: 45.0,
            position_angle_deg: 0.0,
            thickness: 0.08,
            bulge: 0.20,
            radius_fraction: 0.90,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DiskGeometry {
    pub center: [f64; 2],
    /// Major axis in image coordinates, where +x is right and +y is up.
    pub major: [f64; 2],
    pub inclination: f64,
    pub radius: f64,
    pub thickness: f64,
    pub bulge: f64,
}

impl GalaxyModel {
    /// Estimate projected ellipse moments from the starless image. This is a
    /// starting estimate and assumes an intrinsically circular disk.
    pub fn fit(
        self,
        solution: &AstrometricSolution,
        rgba: &[u8],
        width: u32,
        height: u32,
    ) -> Option<(Self, [f64; 2])> {
        let (w, h) = (width as usize, height as usize);
        if w < 8 || h < 8 || rgba.len() != w.checked_mul(h)?.checked_mul(4)? {
            return None;
        }
        let stride = (w.max(h) / 160).max(1);
        let mut samples = Vec::new();
        let mut border = Vec::new();
        for y in (0..h).step_by(stride) {
            for x in (0..w).step_by(stride) {
                let i = (y * w + x) * 4;
                let light = (0.2126 * rgba[i] as f64
                    + 0.7152 * rgba[i + 1] as f64
                    + 0.0722 * rgba[i + 2] as f64)
                    / 255.0;
                let edge = x < w / 10 || x >= w - w / 10 || y < h / 10 || y >= h - h / 10;
                if edge {
                    border.push(light);
                }
                samples.push((x as f64, y as f64, light));
            }
        }
        if border.is_empty() || samples.len() < 32 {
            return None;
        }
        border.sort_by(f64::total_cmp);
        let sky = border[border.len() / 2];
        let mut levels: Vec<_> = samples.iter().map(|s| s.2).collect();
        levels.sort_by(f64::total_cmp);
        let contrast = levels[levels.len() * 95 / 100] - sky;
        if contrast < 0.01 {
            return None;
        }
        let weight = |l: f64| (l - sky - contrast * 0.10).clamp(0.0, contrast * 0.85);
        let sum: f64 = samples.iter().map(|s| weight(s.2)).sum();
        if sum <= 0.0 {
            return None;
        }
        let cx = samples.iter().map(|s| s.0 * weight(s.2)).sum::<f64>() / sum;
        let cy = samples.iter().map(|s| s.1 * weight(s.2)).sum::<f64>() / sum;
        let mut xx = 0.0;
        let mut yy = 0.0;
        let mut xy = 0.0;
        for &(x, y, l) in &samples {
            let a = x - cx;
            let b = cy - y;
            let t = weight(l);
            xx += t * a * a / sum;
            yy += t * b * b / sum;
            xy += t * a * b / sum;
        }
        let disc = ((xx - yy).powi(2) + 4.0 * xy * xy).sqrt();
        let large = (xx + yy + disc) * 0.5;
        let small = (xx + yy - disc) * 0.5;
        if large <= 1.0 || small < 0.0 {
            return None;
        }
        let q2 = (small / large).clamp(0.0, 1.0);
        let inclination = ((q2 - 0.04) / 0.96)
            .clamp(0.0, 1.0)
            .sqrt()
            .acos()
            .to_degrees();
        let theta = 0.5 * (2.0 * xy).atan2(xx - yy);
        let a = solution.pixel_to_sky(cx, cy).ok()?;
        let b = solution
            .pixel_to_sky(cx + 10.0 * theta.cos(), cy - 10.0 * theta.sin())
            .ok()?;
        let east = ((b.ra_deg - a.ra_deg + 180.0).rem_euclid(360.0) - 180.0)
            * a.dec_deg.to_radians().cos();
        let north = b.dec_deg - a.dec_deg;
        let pa = east.atan2(north).to_degrees().rem_euclid(180.0);
        let center = [
            (2.0 * (cx + 0.5) / w as f64 - 1.0) * w as f64 / h as f64,
            1.0 - 2.0 * (cy + 0.5) / h as f64,
        ];
        Some((
            Self {
                inclination_deg: inclination,
                position_angle_deg: pa,
                ..self
            },
            center,
        ))
    }

    pub fn geometry(self, solution: &AstrometricSolution, aspect: f64) -> DiskGeometry {
        self.geometry_at(solution, aspect, [0.0, 0.0])
    }

    pub fn geometry_at(
        self,
        solution: &AstrometricSolution,
        aspect: f64,
        center: [f64; 2],
    ) -> DiskGeometry {
        let px = (center[0] / aspect + 1.0) * 0.5 * solution.width as f64 - 0.5;
        let py = (1.0 - center[1]) * 0.5 * solution.height as f64 - 0.5;
        let sky = solution.pixel_to_sky(px, py).unwrap_or(solution.center);
        let pa = self.position_angle_deg.to_radians();
        let ra = sky.ra_deg.to_radians();
        let dec = sky.dec_deg.to_radians();
        let north = [-dec.sin() * ra.cos(), -dec.sin() * ra.sin(), dec.cos()];
        let east = [-ra.sin(), ra.cos(), 0.0];
        let direction = [dec.cos() * ra.cos(), dec.cos() * ra.sin(), dec.sin()];
        let q = std::array::from_fn::<_, 3, _>(|i| {
            direction[i] + 1e-4 * (north[i] * pa.cos() + east[i] * pa.sin())
        });
        let target_ra = q[1].atan2(q[0]).to_degrees().rem_euclid(360.0);
        let target_dec = q[2].atan2(q[0].hypot(q[1])).to_degrees();
        let w = &solution.wcs;
        let delta = w
            .sky_to_pixel(sky.ra_deg, sky.dec_deg)
            .zip(w.sky_to_pixel(target_ra, target_dec))
            .map(|(a, b)| [b[0] - a[0], a[1] - b[1]])
            .unwrap_or([0.0, 1.0]);
        let length = delta[0].hypot(delta[1]);
        let major = if length.is_finite() && length > 0.0 {
            [delta[0] / length, delta[1] / length]
        } else {
            [0.0, 1.0]
        };
        let inclination = self.inclination_deg.clamp(0.0, 90.0).to_radians()
            * if self.flip_near_side { -1.0 } else { 1.0 };
        let minor = [-major[1], major[0]];
        let projected_minor = inclination.cos().hypot(self.thickness * inclination.sin());
        let ex = major[0].hypot(minor[0] * projected_minor).max(1e-6);
        let ey = major[1].hypot(minor[1] * projected_minor).max(1e-6);
        let radius = ((aspect - center[0].abs()).max(0.01) / ex)
            .min((1.0 - center[1].abs()).max(0.01) / ey)
            * self.radius_fraction.clamp(0.1, 1.0);
        DiskGeometry {
            center,
            major,
            inclination,
            radius,
            thickness: self.thickness.clamp(0.01, 0.5),
            bulge: self.bulge.clamp(0.0, 1.0),
        }
    }
}

impl DiskGeometry {
    /// Project the disk midplane back onto the original photograph for colour.
    /// Near edge-on, retain the photograph's vertical structure as well.
    pub fn texture_xy(self, p: [f64; 3]) -> [f64; 2] {
        let x = p[0] - self.center[0];
        let y = p[1] - self.center[1];
        let m = x * self.major[0] + y * self.major[1];
        let n = -x * self.major[1] + y * self.major[0];
        let (si, ci) = self.inclination.sin_cos();
        let projected_n = (n * ci + p[2] * si) * ci;
        let blend = ((ci - 0.12) / 0.25).clamp(0.0, 1.0) * (1.0 - self.bulge);
        let n = n + (projected_n - n) * blend;
        [
            self.center[0] + m * self.major[0] - n * self.major[1],
            self.center[1] + m * self.major[1] + n * self.major[0],
        ]
    }

    /// Relative emissivity at a point in image units. The disk is exponential
    /// radially and vertically, and the central bulge is approximately spherical.
    pub fn density(self, p: [f64; 3]) -> f64 {
        let x = p[0] - self.center[0];
        let y = p[1] - self.center[1];
        let m = x * self.major[0] + y * self.major[1];
        let n = -x * self.major[1] + y * self.major[0];
        let (si, ci) = self.inclination.sin_cos();
        let in_plane = n * ci + p[2] * si;
        let vertical = -n * si + p[2] * ci;
        let r = m.hypot(in_plane) / self.radius;
        let taper = ((1.05 - r) / 0.15).clamp(0.0, 1.0);
        let h = self.thickness * self.radius;
        let disk = (-r / 0.36 - vertical.abs() / h).exp() * taper / (2.0 * h);
        let br = self.radius * 0.20;
        let bulge =
            (-(m * m + n * n + p[2] * p[2]) / (br * br)).exp() / (br * std::f64::consts::PI.sqrt());
        (1.0 - self.bulge) * disk + self.bulge * bulge
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fits_a_rotated_projected_ellipse() {
        let mut json: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/ngc281w_wcs.json")).unwrap();
        json["solution"]["width"] = 200.into();
        json["solution"]["height"] = 160.into();
        json["solution"]["wcs"]["crpix"] = serde_json::json!([100.0, 80.0]);
        let solution = crate::plate_solver::parse_solution(&json.to_string()).unwrap();
        let mut rgba = Vec::new();
        let theta = 30.0_f64.to_radians();
        for y in 0..160 {
            for x in 0..200 {
                let dx = x as f64 - 100.0;
                let dy = 80.0 - y as f64;
                let a = dx * theta.cos() + dy * theta.sin();
                let b = -dx * theta.sin() + dy * theta.cos();
                let light =
                    (12.0 + 200.0 * (-0.5 * ((a / 25.0).powi(2) + (b / 12.5).powi(2))).exp()) as u8;
                rgba.extend([light, light, light, 255]);
            }
        }
        let (fit, center) = GalaxyModel::default()
            .fit(&solution, &rgba, 200, 160)
            .unwrap();
        assert!((fit.inclination_deg - 60.0).abs() < 5.0);
        assert!(center[0].abs() < 0.02 && center[1].abs() < 0.02);
        let g = fit.geometry_at(&solution, 1.25, center);
        assert!((g.major[0] * theta.cos() + g.major[1] * theta.sin()).abs() > 0.99);
    }
    #[test]
    fn inclination_rotates_disk_and_bulge_stays_central() {
        let mut g = DiskGeometry {
            center: [0.0, 0.0],
            major: [1.0, 0.0],
            inclination: 0.0,
            radius: 1.0,
            thickness: 0.08,
            bulge: 0.0,
        };
        assert!(g.density([0.5, 0.0, 0.0]) > g.density([0.0, 0.0, 0.5]));
        g.inclination = std::f64::consts::FRAC_PI_2;
        assert!(g.density([0.0, 0.0, 0.5]) > g.density([0.0, 0.5, 0.0]));
        g.bulge = 1.0;
        assert!((g.density([0.2, 0.0, 0.0]) - g.density([0.0, 0.0, 0.2])).abs() < 1e-10);
    }
}
