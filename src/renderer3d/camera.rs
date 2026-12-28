//! Renderer-independent orbit camera math. Camera coordinates are f64 world coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}
impl Vec3 {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    pub fn add(self, b: Self) -> Self {
        Self {
            x: self.x + b.x,
            y: self.y + b.y,
            z: self.z + b.z,
        }
    }
    pub fn sub(self, b: Self) -> Self {
        Self {
            x: self.x - b.x,
            y: self.y - b.y,
            z: self.z - b.z,
        }
    }
    pub fn scale(self, s: f64) -> Self {
        Self {
            x: self.x * s,
            y: self.y * s,
            z: self.z * s,
        }
    }
    pub fn dot(self, b: Self) -> f64 {
        self.x * b.x + self.y * b.y + self.z * b.z
    }
    pub fn cross(self, b: Self) -> Self {
        Self {
            x: self.y * b.z - self.z * b.y,
            y: self.z * b.x - self.x * b.z,
            z: self.x * b.y - self.y * b.x,
        }
    }
    pub fn norm(self) -> f64 {
        self.dot(self).sqrt()
    }
    pub fn normalized(self) -> Self {
        let n = self.norm();
        if n > 0.0 {
            self.scale(1.0 / n)
        } else {
            Self::ZERO
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    Front,
    Back,
    Left,
    Right,
    Top,
    Bottom,
    Observer,
    Reset,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub target: Vec3,
    pub yaw: f64,
    pub pitch: f64,
    pub distance: f64,
    pub min_distance: f64,
    pub max_distance: f64,
    pub fov_y: f64,
    pub front: bool,
    pub flight: bool,
    pub front_zoom: f64,
    pub front_pan: [f64; 2],
}
impl Camera {
    pub fn new(target: Vec3, distance: f64, min: f64, max: f64) -> Self {
        let min = min.max(1e-12);
        let max = max.max(min);
        Self {
            target,
            yaw: 0.0,
            pitch: 0.0,
            distance: distance.clamp(min, max),
            min_distance: min,
            max_distance: max,
            fov_y: 1.0,
            front: false,
            flight: false,
            front_zoom: 1.0,
            front_pan: [0.0; 2],
        }
    }
    pub fn orbit(&mut self, dx: f64, dy: f64, sensitivity: f64) {
        if self.flight {
            self.yaw = (self.yaw - dx * sensitivity).rem_euclid(std::f64::consts::TAU);
            self.pitch = (self.pitch - dy * sensitivity).clamp(-1.55334, 1.55334);
            return;
        }
        if self.front {
            self.distance = (self.distance / self.front_zoom).clamp(self.min_distance, self.max_distance);
            self.target.x -= self.front_pan[0] / (0.9 * self.front_zoom);
            self.target.y -= self.front_pan[1] / (0.9 * self.front_zoom);
            self.front_zoom = 1.0;
            self.front_pan = [0.0; 2];
        }
        self.front = false;
        self.yaw = (self.yaw + dx * sensitivity).rem_euclid(std::f64::consts::TAU);
        self.pitch = (self.pitch + dy * sensitivity).clamp(-1.5533430342749532, 1.5533430342749532);
    }
    pub fn zoom(&mut self, scroll: f64) {
        if self.flight {
            self.fly(0.0, 0.0, scroll * 0.12);
            return;
        }
        if self.front {
            self.front_zoom = (self.front_zoom * (scroll * 0.12).exp()).clamp(0.05, 100.0);
            return;
        }
        self.distance =
            (self.distance * (-scroll * 0.12).exp()).clamp(self.min_distance, self.max_distance);
    }
    pub fn position(&self) -> Vec3 {
        if self.flight { return self.target; }
        let cp = self.pitch.cos();
        self.target.add(Vec3 {
            x: self.distance * cp * self.yaw.sin(),
            y: self.distance * self.pitch.sin(),
            z: self.distance * cp * self.yaw.cos(),
        })
    }
    pub fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let forward = if self.flight {
            Vec3 { x: -self.pitch.cos() * self.yaw.sin(), y: -self.pitch.sin(),
                z: -self.pitch.cos() * self.yaw.cos() }
        } else { self.target.sub(self.position()).normalized() };
        let right = forward
            .cross(Vec3 {
                x: 0.0,
                y: 1.0,
                z: 0.0,
            })
            .normalized();
        let up = right.cross(forward).normalized();
        (right, up, forward)
    }
    /// Enter free flight facing the image from just outside its front surface.
    pub fn enter_flight(&mut self) {
        if self.flight { return; }
        self.flight = true;
        self.front = false;
        self.target = Vec3 { x: 0.0, y: 0.0, z: 2.5 };
        self.yaw = 0.0;
        self.pitch = 0.0;
        self.fov_y = std::f64::consts::FRAC_PI_3;
    }
    /// Move in camera-local right, up and forward coordinates.
    pub fn fly(&mut self, x: f64, y: f64, z: f64) {
        if !self.flight { return; }
        let (right, up, forward) = self.basis();
        self.target = self.target.add(right.scale(x)).add(up.scale(y)).add(forward.scale(z));
    }
    pub fn pan(&mut self, dx: f64, dy: f64, viewport_height: f64, fov_y: f64) {
        if self.front {
            self.front_pan[0] += 2.0 * dx / viewport_height.max(1.0);
            self.front_pan[1] -= 2.0 * dy / viewport_height.max(1.0);
            return;
        }
        let (right, up, _) = self.basis();
        let scale = 2.0 * self.distance * (fov_y / 2.0).tan() / viewport_height.max(1.0);
        self.target = self
            .target
            .add(right.scale(-dx * scale))
            .add(up.scale(dy * scale));
    }
    pub fn focus(&mut self, target: Vec3) {
        self.target = target;
    }
    /// View the scene along the line from the observer to its center while
    /// retaining the current orbit distance.
    pub fn align_to_observation(&mut self, observer: Vec3, center: Vec3) {
        let offset = observer.sub(center).normalized();
        if offset.norm() == 0.0 {
            return;
        }
        self.target = center;
        self.yaw = offset.x.atan2(offset.z);
        self.pitch = offset.y.clamp(-1.0, 1.0).asin()
            .clamp(-1.5533430342749532, 1.5533430342749532);
    }
    pub fn look_from(&mut self, observer:Vec3, scene_center:Vec3){
        self.flight = false;
        self.front = false;
        let offset=observer.sub(scene_center);let distance=offset.norm().clamp(self.min_distance,self.max_distance);
        self.target=scene_center;self.distance=distance;self.yaw=offset.x.atan2(offset.z);self.pitch=(offset.y/distance).clamp(-1.0,1.0).asin().clamp(-1.5533430342749532,1.5533430342749532);
    }
    pub fn preset(&mut self, preset: Preset, scene_center: Vec3, scene_radius: f64) {
        self.flight = false;
        self.front = false;
        self.focus(match preset {
            Preset::Observer => Vec3::ZERO,
            _ => scene_center,
        });
        let fit =
            (scene_radius.max(self.min_distance) * 2.5).clamp(self.min_distance, self.max_distance);
        self.distance = fit;
        match preset {
            Preset::Front | Preset::Reset => {
                self.yaw = 0.0;
                self.pitch = 0.0
            }
            Preset::Back => {
                self.yaw = std::f64::consts::PI;
                self.pitch = 0.0
            }
            Preset::Left => {
                self.yaw = -std::f64::consts::FRAC_PI_2;
                self.pitch = 0.0
            }
            Preset::Right => {
                self.yaw = std::f64::consts::FRAC_PI_2;
                self.pitch = 0.0
            }
            Preset::Top => {
                self.yaw = 0.0;
                self.pitch = 1.5533430342749532
            }
            Preset::Bottom => {
                self.yaw = 0.0;
                self.pitch = -1.5533430342749532
            }
            Preset::Observer => {
                self.yaw = 0.0;
                self.pitch = 0.0;
                self.distance = self
                    .min_distance
                    .max(scene_radius * 0.02)
                    .min(self.max_distance)
            }
        }
    }
    /// Orthographic image coordinates, with identical X/Y for stars at
    /// every depth. One world unit is half the source image height.
    pub fn front_projection(&self, viewport_aspect: f64, image_aspect: f64) -> [[f32; 4]; 4] {
        let aspect = viewport_aspect.max(1e-9);
        let sy = 0.9 * (aspect / image_aspect).min(1.0) * self.front_zoom;
        let sx = sy / aspect;
        [
            [sx as f32, 0.0, 0.0, 0.0],
            [0.0, sy as f32, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [(self.front_pan[0] / aspect) as f32, self.front_pan[1] as f32, 0.0, 1.0],
        ]
    }
    /// Orthographic orbit in image coordinates, matching the front projection at zero rotation.
    pub fn image_orbit_projection(&self, aspect: f64, image_aspect: f64) -> [[f32; 4]; 4] {
        let (right, up, forward) = self.basis();
        let scale = 0.9 * (aspect / image_aspect).min(1.0) * 4.0 / self.distance;
        let r = right.scale(scale / aspect);
        let u = up.scale(scale);
        let d = forward.scale(0.001);
        [
            [r.x as f32, u.x as f32, d.x as f32, 0.0],
            [r.y as f32, u.y as f32, d.y as f32, 0.0],
            [r.z as f32, u.z as f32, d.z as f32, 0.0],
            [-r.dot(self.target) as f32, -u.dot(self.target) as f32,
                (0.5 - d.dot(self.target)) as f32, 1.0],
        ]
    }
    pub fn view_projection(&self, aspect: f64, fov_y: f64, near: f64, far: f64) -> [[f32; 4]; 4] {
        let (right, up, forward) = self.basis();
        let pos = self.position();
        let f = 1.0 / (fov_y / 2.0).tan();
        let a = aspect.max(1e-9);
        let nf = 1.0 / (near - far);
        let view = [
            right.x,
            right.y,
            right.z,
            -right.dot(pos),
            up.x,
            up.y,
            up.z,
            -up.dot(pos),
            -forward.x,
            -forward.y,
            -forward.z,
            forward.dot(pos),
            0.0,
            0.0,
            0.0,
            1.0,
        ];
        let proj = [
            f / a,
            0.0,
            0.0,
            0.0,
            0.0,
            f,
            0.0,
            0.0,
            0.0,
            0.0,
            far * nf,
            near * far * nf,
            0.0,
            0.0,
            -1.0,
            0.0,
        ];
        let mut out = [[0.0f32; 4]; 4];
        for row in 0..4 {
            for col in 0..4 {
                out[col][row] = (0..4)
                    .map(|k| proj[row * 4 + k] * view[k * 4 + col])
                    .sum::<f64>() as f32;
            }
        }
        out
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn flight_can_enter_and_cross_the_nebula() {
        let mut camera = Camera::new(Vec3::ZERO, 4.0, 0.04, 400.0);
        camera.enter_flight();
        camera.fly(0.0, 0.0, 2.5);
        assert!(camera.position().norm() < 1e-9);
        camera.fly(0.0, 0.0, 1.0);
        assert!(camera.position().z < 0.0);
        let before = camera.basis().2;
        camera.orbit(20.0, 0.0, 0.01);
        assert_ne!(before, camera.basis().2);
        assert!(camera.flight);
    }
    #[test]
    fn image_orbit_starts_at_the_same_xy_as_front() {
        let camera = Camera::new(Vec3::ZERO, 4.0, 0.04, 400.0);
        for aspect in [1.0, 1.8] {
            let front = camera.front_projection(aspect, 1.5);
            let orbit = camera.image_orbit_projection(aspect, 1.5);
            for column in 0..4 {
                for row in 0..2 {
                    assert!((front[column][row] - orbit[column][row]).abs() < 1e-6);
                }
            }
        }
    }
    #[test]
    fn orbit_zoom_and_pitch_limits() {
        let mut c = Camera::new(Vec3::ZERO, 10.0, 1.0, 100.0);
        c.orbit(2.0, 100.0, 0.1);
        assert!(c.pitch < 1.56);
        c.zoom(100.0);
        assert_eq!(c.distance, 1.0);
        c.zoom(-100.0);
        assert_eq!(c.distance, 100.0);
    }
    #[test]
    fn pan_moves_target_in_camera_plane() {
        let mut c = Camera::new(Vec3::ZERO, 10.0, 1.0, 100.0);
        c.pan(100.0, 0.0, 500.0, 1.0);
        assert!(c.target.norm() > 0.0);
        assert!(c.target.dot(c.basis().2).abs() < 1e-10);
    }
    #[test]
    fn presets_point_in_expected_directions() {
        let mut c = Camera::new(Vec3::ZERO, 10.0, 1.0, 1000.0);
        c.preset(Preset::Front, Vec3::ZERO, 10.0);
        assert!(c.position().z > 0.0);
        c.preset(Preset::Back, Vec3::ZERO, 10.0);
        assert!(c.position().z < 0.0);
        c.preset(
            Preset::Observer,
            Vec3 {
                x: 10.0,
                y: 0.0,
                z: 0.0,
            },
            10.0,
        );
        assert_eq!(c.target, Vec3::ZERO);
    }
    #[test]
    fn view_projection_is_finite() {
        let c = Camera::new(Vec3::ZERO, 10.0, 1.0, 100.0);
        assert!(c
            .view_projection(1.5, 1.0, 0.1, 1000.0)
            .iter()
            .flatten()
            .all(|v| v.is_finite()));
    }

    #[test]
    fn projection_maps_visible_points_to_webgpu_clip_space() {
        let camera = Camera::new(Vec3::ZERO, 10.0, 0.1, 100.0);
        let matrix = camera.view_projection(1.5, 1.0, 0.1, 100.0);
        let project = |p: Vec3| {
            let v = [p.x as f32, p.y as f32, p.z as f32, 1.0];
            let mut clip = [0.0; 4];
            for row in 0..4 {
                clip[row] = (0..4).map(|col| matrix[col][row] * v[col]).sum();
            }
            clip
        };
        let center = project(Vec3::ZERO);
        assert!(center[0].abs() < 1e-6 && center[1].abs() < 1e-6);
        assert!(center[3] > 0.0);
        assert!(center[2] > 0.0 && center[2] < center[3]);
        let near = project(Vec3 { x: 0.0, y: 0.0, z: 9.9 });
        let far = project(Vec3 { x: 0.0, y: 0.0, z: -90.0 });
        assert!(near[2].abs() < 1e-5);
        assert!((far[2] - far[3]).abs() < 1e-4);
    }
}
