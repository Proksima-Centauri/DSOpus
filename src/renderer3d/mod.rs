pub mod camera;
mod background;
mod export;
mod registration;
mod renderer;
pub use renderer::{GpuRenderer, RenderSettings};

use crate::scene3d::{DisplayPosition, NebulaPlacementStatus, Scene3d, SceneObject};
use camera::Vec3;
use gtk::{gio, glib};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    time::Duration,
};

#[derive(Clone, Debug)]
pub struct PreparedScene {
    pub stars: Vec<[f64; 3]>,
    pub magnitudes: Vec<Option<f64>>,
    pub colors: Vec<Option<f64>>,
    pub nebula_mesh: Vec<([f64; 3], [f32; 2])>,
    pub cube_bounds: [[f64; 3]; 2],
    pub camera_radius: f64,
    pub observer_position: Vec3,
    pub front: Option<FrontGeometry>,
}

#[derive(Clone, Debug)]
pub struct FrontGeometry {
    pub stars: Vec<[f64; 3]>,
    pub mesh: Vec<([f64; 3], [f32; 2])>,
    pub aspect: f64,
}

fn image_front_position(pixel: [f64; 2], width: f64, height: f64, depth: f64) -> [f64; 3] {
    [
        (2.0 * (pixel[0] + 0.5) / width - 1.0) * (width / height),
        1.0 - 2.0 * (pixel[1] + 0.5) / height,
        depth,
    ]
}

fn observation_camera(data: &PreparedScene) -> camera::Camera {
    if data.front.is_some() {
        let mut cam = camera::Camera::new(Vec3::ZERO, 4.0, 0.04, 400.0);
        cam.yaw = 0.0;
        cam.pitch = 0.0;
        cam.front = true;
        return cam;
    }
    let radius = data.camera_radius;
    let mut cam = camera::Camera::new(Vec3::ZERO, radius * 2.7, radius * 0.02, radius * 10000.0);
    cam.align_to_observation(data.observer_position, Vec3::ZERO);
    let (right, up, forward) = cam.basis();
    let position = cam.position();
    let mut extent: f64 = 0.0;
    for p in data.stars.iter().copied().chain(data.nebula_mesh.iter().map(|(p, _)| *p)) {
        let relative = Vec3 { x: p[0], y: p[1], z: p[2] }.sub(position);
        let depth = relative.dot(forward);
        if depth > 0.0 {
            extent = extent.max((relative.dot(up) / depth).abs())
                .max((relative.dot(right) / depth / 1.4).abs());
        }
    }
    cam.fov_y = (2.0 * (extent * 1.25).atan()).clamp(0.002, 1.0);
    cam.front = data.front.is_some();
    cam
}

#[cfg(test)]
mod observation_tests {
    use super::*;

    #[test]
    fn manual_distance_requires_positive_finite_parsecs() {
        assert_eq!(parse_manual_distance("  "), Ok(None));
        assert_eq!(parse_manual_distance(" 2800,5 "), Ok(Some(2800.5)));
        for value in ["0", "-3", "NaN", "inf", "abc"] {
            assert!(parse_manual_distance(value).is_err());
        }
    }

    #[test]
    fn front_view_preserves_image_xy_at_every_depth() {
        let camera = camera::Camera::new(Vec3::ZERO, 10.0, 0.1, 100.0);
        let m = camera.front_projection(1.5, 2.0);
        for pixel in [[0.0, 0.0], [999.0, 499.0], [321.25, 123.75]] {
            let project = |depth| {
                let [x, y, z] = image_front_position(pixel, 1000.0, 500.0, depth);
                [m[0][0] as f64 * x + m[3][0] as f64,
                 m[1][1] as f64 * y + m[3][1] as f64, z]
            };
            let near = project(0.1);
            let far = project(0.9);
            assert_eq!(near[..2], far[..2]);
            let expected_x = (2.0 * (pixel[0] + 0.5) / 1000.0 - 1.0) * 2.0 * m[0][0] as f64;
            let expected_y = (1.0 - 2.0 * (pixel[1] + 0.5) / 500.0) * m[1][1] as f64;
            assert!((near[0] - expected_x).abs() < 1e-6);
            assert!((near[1] - expected_y).abs() < 1e-6);
        }
    }

    #[test]
    fn unresolved_nebula_has_display_mesh_without_a_physical_distance() {
        use crate::astronomy::{DistanceEstimate, DistanceSource, Galaxy, Reliability};
        let solution = crate::plate_solver::parse_solution(include_str!(
            "../../tests/fixtures/ngc281w_wcs.json"
        )).unwrap();
        let missing = DistanceEstimate::new(None, None,
            DistanceSource::Catalog { catalog: "test" }, Reliability::Unknown).unwrap();
        let mut scene = Scene3d::new("preview", None);
        scene.add_galaxy(Galaxy::new("anchor", solution.center,
            DistanceEstimate::new(Some(1000.0), None,
                DistanceSource::Catalog { catalog: "test" }, Reliability::Medium).unwrap()));
        scene.add_nebula(crate::scene3d::NebulaPlane::from_solution("N", missing, &solution).unwrap());
        for normalized in [false, true] {
            let prepared = prepare_scene(&scene, normalized).unwrap();
            assert!(!prepared.nebula_mesh.is_empty());
            let camera = observation_camera(&prepared);
            let (right, up, forward) = camera.basis();
            let project = |p: [f64; 3]| {
                let relative = Vec3 { x: p[0], y: p[1], z: p[2] }.sub(camera.position());
                let depth = relative.dot(forward);
                assert!(depth > 0.0);
                (relative.dot(right) / depth, relative.dot(up) / depth)
            };
            let a = project(prepared.nebula_mesh[0].0);
            let b = project(prepared.nebula_mesh[1].0);
            let c = project(prepared.nebula_mesh[2].0);
            let area = ((b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)).abs();
            assert!(area > 0.001, "nebula panel collapsed in view, normalized={normalized}");
        }
        let nebula = scene.nebulae().next().unwrap();
        assert!(nebula.distance.value_pc.is_none());
        assert!(nebula.center_position_pc.is_none());
    }

    #[test]
    fn observation_view_frames_a_narrow_stellar_cone() {
        let data = PreparedScene {
            stars: vec![[-100.0, 0.0, 0.0], [0.0, 5.0, 0.0], [100.0, 0.0, 5.0]],
            magnitudes: vec![],
            colors: vec![],
            nebula_mesh: vec![],
            cube_bounds: [[-100.0; 3], [100.0; 3]],
            camera_radius: 100.0,
            observer_position: Vec3 { x: -1000.0, y: 0.0, z: 0.0 },
            front: None,
        };
        let cam = observation_camera(&data);
        assert!(cam.basis().2.x > 0.999);
        assert!(cam.fov_y < 0.2 && cam.fov_y > 0.01);
    }
}
#[derive(Debug)]
pub enum PrepareError {
    NoPlacedObjects,
    InvalidWcs(String),
}
impl std::fmt::Display for PrepareError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoPlacedObjects => write!(f, "The scene has no objects with usable distances."),
            Self::InvalidWcs(s) => write!(f, "Could not map the nebula image plane: {s}"),
        }
    }
}
impl std::error::Error for PrepareError {}

/// Convert Stage 4 geometry to camera-relative f64 render coordinates. f32 conversion
/// happens only when GpuRenderer writes its instance/vertex buffers.
pub fn prepare_scene(source: &Scene3d, normalized: bool) -> Result<PreparedScene, PrepareError> {
    let mut scene = source.clone();
    if normalized {
        scene
            .normalize_to_cube()
            .map_err(|_| PrepareError::NoPlacedObjects)?;
    }
    let origin = if normalized {
        Vec3::ZERO
    } else {
        scene
            .objects
            .iter()
            .find_map(|o| match o {
                SceneObject::Star(s) => s.position_pc.map(|p| Vec3 {
                    x: p.x_pc,
                    y: p.y_pc,
                    z: p.z_pc,
                }),
                SceneObject::Nebula(n) => n.center_position_pc.map(|p| Vec3 {
                    x: p.x_pc,
                    y: p.y_pc,
                    z: p.z_pc,
                }),
                SceneObject::Galaxy(g) => g.position.map(|p| Vec3 {
                    x: p.x_pc,
                    y: p.y_pc,
                    z: p.z_pc,
                }),
            })
            .ok_or(PrepareError::NoPlacedObjects)?
    };
    let mut star_points = Vec::new();
    let mut magnitudes = Vec::new();
    let mut colors = Vec::new();
    let coord = |p: crate::astronomy::SpatialPosition| -> Vec3 {
        match scene.display_position(p) {
            DisplayPosition::Physical(q) => Vec3 {
                x: q.x_pc - origin.x,
                y: q.y_pc - origin.y,
                z: q.z_pc - origin.z,
            },
            DisplayPosition::Normalized(q) => Vec3 {
                x: q.x,
                y: q.y,
                z: q.z,
            },
            DisplayPosition::Plane(_) => unreachable!(),
        }
    };
    for s in scene.stars() {
        if let Some(p) = s.position_pc {
            let q = coord(p);
            star_points.push(q);
            magnitudes.push(s.photometry.g);
            colors.push(s.photometry.bp.zip(s.photometry.rp).map(|(bp, rp)| bp - rp));
        }
    }
    let nebula = scene.nebulae().next();
    // An unresolved image can still be shown as an angular preview. Its
    // display distance is never written to the astronomical scene.
    let preview_distance = {
        let mut distances: Vec<_> = scene.stars()
            .filter_map(|s| s.distance.value_pc.filter(|_| s.position_pc.is_some()))
            .filter(|d| d.is_finite() && *d > 0.0)
            .collect();
        distances.sort_by(f64::total_cmp);
        distances.get(distances.len() / 2).copied().unwrap_or(1000.0)
    };
    let front = nebula.map(|n| {
        let w = n.wcs_reference.width_px as f64;
        let h = n.wcs_reference.height_px as f64;
        let aspect = w / h;
        let reference = n.distance.value_pc.filter(|d| *d > 0.0).unwrap_or(preview_distance);
        let stars = scene.stars().filter(|s| s.position_pc.is_some()).map(|s| {
            let pixel = s.image_pixel.or_else(|| n.wcs_reference.wcs.sky_to_pixel(s.coordinates.ra_deg, s.coordinates.dec_deg));
            let distance = s.distance.value_pc.unwrap_or(reference);
            // Orthographic image coordinates preserve the solved pixel position
            // at every distance. Depth remains monotonic for occlusion.
            let depth = (distance / (distance + reference)).clamp(0.001, 0.999);
            match pixel {
                Some([x, y]) if x.is_finite() && y.is_finite() =>
                    image_front_position([x, y], w, h, depth),
                _ => [1e9, 1e9, depth],
            }
        }).collect();
        let a = ([-aspect, 1.0, 0.9999], [0.0, 0.0]);
        let b = ([aspect, 1.0, 0.9999], [1.0, 0.0]);
        let c = ([aspect, -1.0, 0.9999], [1.0, 1.0]);
        let d = ([-aspect, -1.0, 0.9999], [0.0, 1.0]);
        FrontGeometry { stars, mesh: vec![a, b, c, a, c, d], aspect }
    });
    let mut mesh = Vec::new();
    const GRID: usize = 32;
    // Axis-wise cube normalization can collapse a narrow sky plane. In that
    // mode, and for unknown distances, use a display-only image panel below.
    let panel_nebula = nebula.filter(|n| normalized || n.placement != NebulaPlacementStatus::Placed);
    if let Some(n) = nebula.filter(|_| panel_nebula.is_none()) {
        for y in 0..GRID {
            for x in 0..GRID {
                let uv_at = |xx: usize, yy: usize| {
                    let u = xx as f64 / GRID as f64;
                    let v = yy as f64 / GRID as f64;
                    let px = -0.5 + u * n.wcs_reference.width_px as f64;
                    let py = -0.5 + v * n.wcs_reference.height_px as f64;
                    let point = if n.placement == NebulaPlacementStatus::Placed {
                        n.image_pixel_to_plane(px, py)
                    } else {
                        n.image_pixel_at_display_distance(px, py, preview_distance)
                    }.map_err(|e| PrepareError::InvalidWcs(e.to_string()))?;
                    let pos = match scene.display_plane_point(point) {
                        DisplayPosition::Normalized(q) => Vec3 {
                            x: q.x,
                            y: q.y,
                            z: q.z,
                        },
                        DisplayPosition::Plane(p) => {
                            let r = p.relative_to(origin.into_spatial());
                            Vec3 {
                                x: r.x_pc,
                                y: r.y_pc,
                                z: r.z_pc,
                            }
                        }
                        DisplayPosition::Physical(_) => {
                            let r = point.relative_to(origin.into_spatial());
                            Vec3 {
                                x: r.x_pc,
                                y: r.y_pc,
                                z: r.z_pc,
                            }
                        }
                    };
                    Ok((pos, [u as f32, v as f32]))
                };
                let a = uv_at(x, y)?;
                let b = uv_at(x + 1, y)?;
                let c = uv_at(x + 1, y + 1)?;
                let d = uv_at(x, y + 1)?;
                mesh.extend([a, b, c, a, c, d].map(|(p, uv)| ([p.x, p.y, p.z], uv)));
            }
        }
    }
    let mut pts = star_points.clone();
    pts.extend(mesh.iter().map(|(p, _)| Vec3 {
        x: p[0],
        y: p[1],
        z: p[2],
    }));
    if pts.is_empty() && panel_nebula.is_none() {
        return Err(PrepareError::NoPlacedObjects);
    }
    let mut lo = pts.first().copied().unwrap_or(Vec3::ZERO);
    let mut hi = lo;
    for p in pts.iter().skip(1) {
        lo.x = lo.x.min(p.x);
        lo.y = lo.y.min(p.y);
        lo.z = lo.z.min(p.z);
        hi.x = hi.x.max(p.x);
        hi.y = hi.y.max(p.y);
        hi.z = hi.z.max(p.z);
    }
    let center = Vec3 {
        x: (lo.x + hi.x) * 0.5,
        y: (lo.y + hi.y) * 0.5,
        z: (lo.z + hi.z) * 0.5,
    };
    let observer_position = (if normalized {
        match scene.display_position(crate::astronomy::SpatialPosition::default()) {
            DisplayPosition::Normalized(p) => Vec3 { x: p.x, y: p.y, z: p.z },
            _ => Vec3::ZERO,
        }
    } else {
        Vec3 { x: -origin.x, y: -origin.y, z: -origin.z }
    }).sub(center);
    for p in &mut star_points {
        *p = p.sub(center);
    }
    for (p, _) in &mut mesh {
        *p = [p[0] - center.x, p[1] - center.y, p[2] - center.z];
    }
    let span = (hi.x - lo.x).max((hi.y - lo.y).max(hi.z - lo.z));
    let edge = if normalized {
        2.2
    } else {
        (span * 1.12).max(1.0)
    };
    let half = edge / 2.0;
    if let Some(n) = panel_nebula {
        let panel_center = if normalized {
            n.center_position_pc.and_then(|p| match scene.display_position(p) {
                DisplayPosition::Normalized(q) => Some(Vec3 { x: q.x, y: q.y, z: q.z }.sub(center)),
                _ => None,
            }).unwrap_or(Vec3::ZERO)
        } else {
            Vec3::ZERO
        };
        // Keep the entire image visible in the observation view. This panel
        // is display geometry only and never changes the catalog position.
        let mut view = camera::Camera::new(Vec3::ZERO, 1.0, 0.01, 100.0);
        view.align_to_observation(observer_position, Vec3::ZERO);
        let (right, up, _) = view.basis();
        let width = if normalized { 0.9 } else { edge * 0.3 };
        let height = width / n.image_aspect_ratio;
        let vertex = |u: f64, v: f64| {
            let p = panel_center.add(right.scale((u - 0.5) * width))
                .add(up.scale((0.5 - v) * height));
            ([p.x, p.y, p.z], [u as f32, v as f32])
        };
        mesh.extend([
            vertex(0.0, 0.0), vertex(1.0, 0.0), vertex(1.0, 1.0),
            vertex(0.0, 0.0), vertex(1.0, 1.0), vertex(0.0, 1.0),
        ]);
    }
    let cube_bounds = [[-half, -half, -half], [half, half, half]];
    Ok(PreparedScene {
        stars: star_points.iter().map(|p| [p.x, p.y, p.z]).collect(),
        magnitudes,
        colors,
        nebula_mesh: mesh,
        cube_bounds,
        camera_radius: half.max(0.5),
        observer_position,
        front,
    })
}
trait OriginSpatial {
    fn into_spatial(self) -> crate::astronomy::SpatialPosition;
}
impl OriginSpatial for Vec3 {
    fn into_spatial(self) -> crate::astronomy::SpatialPosition {
        crate::astronomy::SpatialPosition {
            x_pc: self.x,
            y_pc: self.y,
            z_pc: self.z,
        }
    }
}

pub fn wizard_section(page: &gtk::Box, app: &crate::App) {
    use adw::prelude::*;
    let group = crate::ui::group(page, "Przestrzeń 3D");
    group.set_description(Some("Przeglądaj przestrzenne rozmieszczenie gwiazd i obiektów astronomicznych na podstawie danych katalogowych oraz rozwiązania astrometrycznego zdjęcia."));
    let warning = adw::ActionRow::builder()
        .title("Uwaga dotycząca jasności")
        .subtitle("Podgląd 3D oczekuje zdjęć już rozciągniętych. Zachowuje ich jasność bez automatycznego rozciągania.")
        .build();
    group.add(&warning);
    let explanation = adw::ExpanderRow::builder()
        .title("Jak działa rekonstrukcja?")
        .subtitle("Dopasowanie Gaia i dane mgławicy")
        .build();
    for (title, description) in [
        ("Gwiazdy Gaia", "WCS rzutuje pozycje katalogowe na zdjęcie. W pobliżu każdej pozycji program szuka jasnego maksimum i wyznacza centroid. Bez dopasowania pozostaje pozycja WCS. Odległość pochodzi z paralaksy Gaia."),
        ("Przestrzeń mgławicy", "SIMBAD dostarcza odległość z literatury. Mapy Edenhofer, Leike, Bayestar i DECaPS opisują pył wzdłuż linii widzenia. To przybliżenie struktury, bez pomiaru głębokości gazu emitującego światło."),
    ] {
        let detail = adw::ActionRow::builder().title(title).subtitle(description).subtitle_lines(0).build();
        explanation.add_row(&detail);
    }
    group.add(&explanation);
    let dust_group = crate::ui::group(page, "Mapy pyłu 3D");
    dust_group.set_description(Some("Pobierz wybrane mapy. Źródła HDF5 wymagają biblioteki uruchomieniowej HDF5. Dane opisują pył, a nie bezpośrednio gaz mgławicy."));
    let choices: Vec<&str> = std::iter::once("Automatycznie według pokrycia")
        .chain(crate::dust_map::Source::ALL.iter().map(|s| s.name())).collect();
    let dust_choice = gtk::DropDown::from_strings(&choices);
    let choice_row = adw::ActionRow::builder().title("Źródło rekonstrukcji").build();
    choice_row.add_suffix(&dust_choice);
    dust_group.add(&choice_row);
    for source in crate::dust_map::Source::ALL {
        let row = adw::ActionRow::builder().title(source.name()).subtitle(source.size_label()).build();
        let button = gtk::Button::with_label(if source.path().is_file() { "Sprawdź" } else { "Pobierz" });
        row.add_suffix(&button);
        dust_group.add(&row);
        let parent = app.window.clone();
        button.connect_clicked(move |button| {
            let monitor = crate::progress::open(&parent, source.name());
            let worker = monitor.clone();
            let button = button.clone();
            let row = row.clone();
            button.set_sensitive(false);
            crate::ui::background(move || {
                let _finish = worker.finish_on_drop();
                crate::dust_map::download(source, &worker)
            }, move |result| {
                button.set_sensitive(true);
                match result {
                    Ok(_) => { button.set_label("Sprawdź"); row.set_subtitle("Mapa jest dostępna lokalnie."); }
                    Err(e) => row.set_subtitle(&e),
                }
            });
        });
    }
    let target_name = gtk::Entry::builder()
        .placeholder_text("Opcjonalnie, np. NGC 281")
        .tooltip_text("Nazwa obiektu w SIMBAD. Puste pole włącza wyszukiwanie przy środku zdjęcia.")
        .build();
    let target_row = adw::ActionRow::builder()
        .title("Obiekt w SIMBAD")
        .build();
    target_row.add_suffix(&target_name);
    group.add(&target_row);
    let object_kind = gtk::DropDown::from_strings(&["Mgławica", "Galaktyka"]);
    let kind_row = adw::ActionRow::builder().title("Rodzaj obiektu").build();
    kind_row.add_suffix(&object_kind);
    group.add(&kind_row);
    let galaxy_group = adw::ExpanderRow::builder().title("Model galaktyki")
        .subtitle("Orientacja i proporcje modelowanego dysku").build();
    let auto_fit = gtk::Switch::builder().active(true).build();
    let fit_row = adw::ActionRow::builder().title("Oszacuj orientację ze zdjęcia")
        .subtitle("Dopasowanie elipsy jasności na warstwie starless.").build();
    fit_row.add_suffix(&auto_fit);
    galaxy_group.add_row(&fit_row);
    let flip_side = gtk::Switch::new();
    let flip_row = adw::ActionRow::builder().title("Odwróć stronę bliższą")
        .subtitle("Zdjęcie samo nie określa strony nachylonej ku obserwatorowi.").build();
    flip_row.add_suffix(&flip_side);
    galaxy_group.add_row(&flip_row);
    let spin = |title: &str, min: f64, max: f64, step: f64, value: f64| {
        let control = gtk::SpinButton::with_range(min, max, step);
        control.set_value(value);
        let row = adw::ActionRow::builder().title(title).build();
        row.add_suffix(&control);
        galaxy_group.add_row(&row);
        control
    };
    let inclination = spin("Nachylenie [°]", 0.0, 90.0, 1.0, 45.0);
    let position_angle = spin("Kąt pozycyjny od północy ku wschodowi [°]", 0.0, 360.0, 1.0, 0.0);
    let thickness = spin("Grubość dysku / promień [%]", 1.0, 50.0, 1.0, 8.0);
    let bulge = spin("Udział zgrubienia [%]", 0.0, 100.0, 1.0, 20.0);
    let galaxy_radius = spin("Promień względem pola [%]", 10.0, 100.0, 1.0, 90.0);
    group.add(&galaxy_group);
    galaxy_group.set_visible(false);
    let show_galaxy = galaxy_group.clone();
    object_kind.connect_selected_notify(move |kind| show_galaxy.set_visible(kind.selected() == 1));
    let manual_distance = gtk::Entry::builder()
        .placeholder_text("Opcjonalnie, np. 2800")
        .tooltip_text("Odległość w parsekach. Puste pole pobiera odległość z SIMBAD.")
        .build();
    let distance_row = adw::ActionRow::builder()
        .title("Odległość ręczna [pc]")
        .subtitle("Wpisana wartość ma pierwszeństwo przed SIMBAD.")
        .build();
    distance_row.add_suffix(&manual_distance);
    group.add(&distance_row);
    let starless_file: Rc<RefCell<Option<(std::path::PathBuf, std::path::PathBuf)>>> =
        Rc::new(RefCell::new(None));
    let starless_row = adw::ActionRow::builder()
        .title("Tekstura mgławicy")
        .subtitle("Automatycznie z warstwy StarNet++ lub wybierz plik starless.")
        .build();
    let choose_starless = gtk::Button::with_label("Wybierz starless…");
    starless_row.add_suffix(&choose_starless);
    group.add(&starless_row);
    let selected_starless = starless_file.clone();
    let select_app = app.clone();
    let select_row = starless_row.clone();
    choose_starless.connect_clicked(move |_| {
        let dialog = gtk::FileDialog::builder().title("Wybierz obraz starless").build();
        let selected = selected_starless.clone();
        let row = select_row.clone();
        let app = select_app.clone();
        dialog.open(Some(&select_app.window), gio::Cancellable::NONE, move |result| {
            if let Some(path) = result.ok().and_then(|f| f.path()) {
                let source = crate::starnet::scene_layers(&app)
                    .map(|(_, _, p)| p).unwrap_or_else(|| app.path.borrow().clone());
                if source.as_os_str().is_empty() {
                    row.set_subtitle("Najpierw otwórz oryginalne zdjęcie.");
                    return;
                }
                row.set_subtitle(&path.display().to_string());
                *selected.borrow_mut() = Some((source, path));
            }
        });
    });
    let status = adw::ActionRow::builder()
        .title("Scena nie została wygenerowana")
        .subtitle("Rozwiąż zdjęcie i pobierz gwiazdy Gaia DR4.")
        .subtitle_lines(0)
        .build();
    group.add(&status);
    let open = gtk::Button::builder()
        .label("Otwórz przestrzeń 3D")
        .css_classes(["pill", "suggested-action"])
        .sensitive(false)
        .build();
    let choose = gtk::Button::with_label("Wybierz indeks SkyShot…");
    let regenerate = gtk::Button::with_label("Generuj scenę");
    let actions = adw::ActionRow::builder()
        .title("Widok astronomiczny")
        .build();
    actions.add_suffix(&open);
    actions.add_suffix(&regenerate);
    actions.add_suffix(&choose);
    group.add(&actions);
    let busy_app = app.clone();
    let status_for_gen = status.clone();
    let open_for_gen = open.clone();
    let parent = app.window.clone();
    let app_for_gen = app.clone();
    let target_for_gen = target_name.clone();
    let distance_for_gen = manual_distance.clone();
    let kind_for_gen = object_kind.clone();
    let starless_for_gen = starless_file.clone();
    let dust_choice_for_gen = dust_choice.clone();
    let generate = Rc::new(move || {
        if busy_app.scene_3d_busy.replace(true) {
            return;
        }
        let manual_distance = match parse_manual_distance(&distance_for_gen.text()) {
            Ok(value) => value,
            Err(error) => {
                busy_app.scene_3d_busy.set(false);
                status_for_gen.set_title("Nieprawidłowa odległość");
                status_for_gen.set_subtitle(error);
                return;
            }
        };
        let galaxy_model = (kind_for_gen.selected() == 1).then(|| crate::galaxy_model::GalaxyModel {
            auto_fit: auto_fit.is_active(),
            flip_near_side: flip_side.is_active(),
            inclination_deg: inclination.value(), position_angle_deg: position_angle.value(),
            thickness: thickness.value() / 100.0, bulge: bulge.value() / 100.0,
            radius_fraction: galaxy_radius.value() / 100.0,
        });
        let layers = crate::starnet::scene_layers(&app_for_gen);
        let source_path = layers.as_ref().map(|(_, _, p)| p.clone())
            .unwrap_or_else(|| app_for_gen.path.borrow().clone());
        let doc = layers.as_ref().map(|(original, _, _)| original.clone())
            .or_else(|| app_for_gen.doc.borrow().clone());
        let Some(doc) = doc else {
            busy_app.scene_3d_busy.set(false);
            status_for_gen.set_title("Brak otwartego obrazu");
            status_for_gen.set_subtitle("Najpierw otwórz zdjęcie astronomiczne.");
            return;
        };
        if source_path.as_os_str().is_empty() {
            busy_app.scene_3d_busy.set(false);
            status_for_gen.set_title("Brak pliku źródłowego");
            status_for_gen
                .set_subtitle("Zapisz lub otwórz obraz przed rozwiązaniem astrometrycznym.");
            return;
        }
        let external = starless_for_gen.borrow().as_ref()
            .filter(|(source, _)| *source == source_path).map(|(_, path)| path.clone());
        let starless_doc = layers.map(|(_, starless, _)| starless);
        if external.is_none() && starless_doc.is_none() {
            busy_app.scene_3d_busy.set(false);
            status_for_gen.set_title("Brak obrazu starless");
            status_for_gen.set_subtitle("Uruchom StarNet++ lub wybierz plik starless dla tego zdjęcia.");
            return;
        }
        let index = skyshot_index_path();
        let Some(index) = index else {
            busy_app.scene_3d_busy.set(false);
            status_for_gen.set_title("Brak indeksu SkyShot");
            status_for_gen.set_subtitle(
                "Wybierz wcześniej zainstalowany indeks SkyShot; DSOpus go nie pobiera.",
            );
            return;
        };
        const STAGES: &[&str] = &[
            "Przygotowanie tekstury starless",
            "Rozwiązanie astrometryczne zdjęcia (WCS)",
            "Pobieranie i rzutowanie gwiazd Gaia",
            "Dopasowanie gwiazd do zdjęcia",
            "Ustalanie odległości obiektu",
            "Odczyt map pyłu lub dopasowanie modelu galaktyki",
            "Budowanie sceny 3D",
        ];
        let stages = crate::progress::open_stages(&parent, "Rekonstrukcja 3D", STAGES);
        status_for_gen.set_title("Generowanie sceny…");
        status_for_gen.set_subtitle("Rozwiązywanie WCS i pobieranie gwiazd Gaia DR4.");
        app_for_gen.scene_3d.borrow_mut().take();
        app_for_gen.scene_3d_texture.borrow_mut().take();
        open_for_gen.set_sensitive(false);
        // Use the display curve actually selected in the editor for both layers.
        // A stored automatic curve must never be applied just because it exists.
        let display_stretch = crate::current(&app_for_gen).map(|(_, st, _)| st).unwrap_or_default();
        let solve_rgba = rgba_view(&doc.full, display_stretch);
        let (w, h) = (doc.full.w as u32, doc.full.h as u32);
        let cache = glib::user_cache_dir().join("dsopus-gaia");
        let target = target_for_gen.text().to_string();
        let dust_source = dust_choice_for_gen.selected().checked_sub(1)
            .and_then(|i| crate::dust_map::Source::ALL.get(i as usize).copied());
        let image_path = temp_solve_image(w, h, solve_rgba.clone());
        let status_done = status_for_gen.clone();
        let open_done = open_for_gen.clone();
        let parent_done = parent.clone();
        let app_done = app_for_gen.clone();
        let busy_done = app_for_gen.clone();
        let stages_work = stages.clone();
        crate::ui::background(
            move || {
                let texture = (|| {
                    if let Some(path) = external {
                        let (image, _) = crate::io::load(&path)?;
                        if image.w != w as usize || image.h != h as usize {
                            return Err("Plik starless musi mieć takie same wymiary jak oryginał.".to_owned());
                        }
                        Ok(rgba_view(&image, display_stretch))
                    } else {
                        let starless = starless_doc.ok_or("Brak warstwy starless")?;
                        if starless.full.w != w as usize || starless.full.h != h as usize {
                            return Err("Warstwa starless ma inne wymiary niż oryginał.".to_owned());
                        }
                        Ok(rgba_view(&starless.full, display_stretch))
                    }
                })();
                match texture {
                    Ok(rgba) => generate_scene(&image_path, &index, &cache, rgba, w, h, &target, manual_distance, galaxy_model, dust_source, &stages_work),
                    Err(e) => {
                        let _ = std::fs::remove_file(&image_path);
                        Err(e)
                    }
                }
            },
            move |result| {
                stages.finish();
                busy_done.scene_3d_busy.set(false);
                let current_source = crate::starnet::scene_layers(&app_done)
                    .map(|(_, _, p)| p).unwrap_or_else(|| app_done.path.borrow().clone());
                if current_source != source_path {
                    return;
                }
                match result {
                    Ok((scene, rgba, w, h, nebula_ready, nebula_status)) => {
                        let count = scene.stars().filter(|s| s.position_pc.is_some()).count();
                        if count == 0 && !scene.nebulae().any(|n| n.galaxy_model.is_some()) {
                            status_done.set_title("Insufficient astronomical data");
                            status_done.set_subtitle("Gaia returned no stars with usable distances; no 3D positions were invented.");
                            open_done.set_sensitive(false);
                            return;
                        }
                        *app_done.scene_3d.borrow_mut() = Some(scene.clone());
                        *app_done.scene_3d_texture.borrow_mut() = Some((w, h, rgba.clone(), solve_rgba.clone()));
                        if nebula_ready {
                            status_done.set_title("Scene available");
                            status_done.set_subtitle(&format!("{count} gwiazd. {nebula_status}"));
                        } else {
                            status_done.set_title("Podgląd mgławicy bez odległości");
                            status_done.set_subtitle(&format!("{count} gwiazd. {nebula_status}"));
                        }
                        open_done.set_sensitive(true);
                        if let Err(e) = open_window(&parent_done, &scene, &rgba, &solve_rgba, w, h) {
                            status_done.set_title("Scene generation failed");
                            status_done.set_subtitle(&e.to_string());
                        }
                    }
                    Err(e) => {
                        status_done.set_title("Scene generation failed");
                        status_done.set_subtitle(&e);
                        // Keep this action available after network/DNS errors so
                        // the user can retry when connectivity returns.
                        open_done.set_sensitive(true);
                    }
                }
            },
        );
    });
    let gen = generate.clone();
    regenerate.connect_clicked(move |_| gen());
    let gen = generate.clone();
    target_name.connect_activate(move |_| gen());
    let gen = generate.clone();
    let app_open = app.clone();
    open.connect_clicked(move |_| {
        if let (Some(scene), Some((w, h, rgba, original))) = (
            app_open.scene_3d.borrow().clone(),
            app_open.scene_3d_texture.borrow().clone(),
        ) {
            if let Err(e) = open_window(&app_open.window, &scene, &rgba, &original, w, h) {
                status.set_title("Scene generation failed");
                status.set_subtitle(&e.to_string());
            }
        } else {
            gen();
        }
    });
    let gen = generate.clone();
    let parent = app.window.clone();
    choose.connect_clicked(move |_| {
        let dialog = gtk::FileDialog::builder()
            .title("Wybierz folder indeksu SkyShot")
            .build();
        let gen = gen.clone();
        dialog.select_folder(Some(&parent), gio::Cancellable::NONE, move |res| {
            if let Some(path) = res.ok().and_then(|f| f.path()) {
                let _ = std::fs::write(index_config_path(), path.to_string_lossy().as_bytes());
                gen();
            }
        });
    });
}

fn index_config_path() -> std::path::PathBuf {
    glib::user_config_dir().join("dsopus-skyshot-index")
}
fn skyshot_index_path() -> Option<std::path::PathBuf> {
    std::env::var_os("DSOPUS_SKYSHOT_INDEX")
        .map(std::path::PathBuf::from)
        .filter(|p| p.is_dir())
        .or_else(|| {
            std::fs::read_to_string(index_config_path())
                .ok()
                .map(|s| std::path::PathBuf::from(s.trim()))
                .filter(|p| p.is_dir())
        })
}
fn rgba_view(image: &crate::processing::Img, stretch: crate::processing::Stretch) -> Vec<u8> {
    let mut pixels = crate::to_view(image, stretch, crate::Channel::Rgb);
    for pixel in pixels.chunks_exact_mut(4) {
        pixel.swap(0, 2);
    }
    pixels
}
fn temp_solve_image(w: u32, h: u32, rgba: Vec<u8>) -> std::path::PathBuf {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let p = std::env::temp_dir().join(format!(
        "dsopus-plate-{}-{}.png",
        std::process::id(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    if let Some(image) = image::RgbaImage::from_raw(w, h, rgba) {
        let _ = image.save(&p);
    }
    p
}
fn parse_manual_distance(text: &str) -> Result<Option<f64>, &'static str> {
    let text = text.trim();
    if text.is_empty() {
        return Ok(None);
    }
    text.replace(',', ".").parse::<f64>().ok()
        .filter(|value| value.is_finite() && *value > 0.0)
        .map(Some)
        .ok_or("Wpisz dodatnią, skończoną odległość w parsekach.")
}

fn generate_scene(
    image: &std::path::Path,
    index: &std::path::Path,
    cache: &std::path::Path,
    rgba: Vec<u8>,
    width: u32,
    height: u32,
    target_name: &str,
    manual_distance: Option<f64>,
    galaxy_model: Option<crate::galaxy_model::GalaxyModel>,
    dust_source: Option<crate::dust_map::Source>,
    stages: &crate::progress::Stages,
) -> Result<(Scene3d, Vec<u8>, u32, u32, bool, String), String> {
    use crate::{
        astronomy::{DistanceEstimate, DistanceSource, Reliability},
        gaia::ExpansionFactor,
        plate_solver::{gaia_stars_for_expansion, PlateSolver},
        scene3d::NebulaPlane,
    };
    use std::time::Duration;
    let result = (|| {
        stages.start(1);
        let solver =
            PlateSolver::open(index, Duration::from_secs(30)).map_err(|e| e.to_string())?;
        let solution = solver.solve(image).map_err(|e| e.to_string())?;
        stages.start(2);
        // A 2x field at G=18 can yield tens of thousands of rows and has been
        // observed to exceed the public sync TAP request timeout. Limit the
        // interactive scene query to a bright, useful subset and allow the
        // archive longer to answer on a busy day.
        let client = crate::gaia::GaiaClient::new(cache)
            .with_limits(5_000, Duration::from_secs(120));
        let mut projected = match gaia_stars_for_expansion(&solution, &client, ExpansionFactor::X2, 15.0) {
            Ok(stars) => stars,
            Err(error) if galaxy_model.is_some() => { eprintln!("Gaia: {error}"); Vec::new() }
            Err(error) => return Err(error),
        };
        stages.start(3);
        if let Ok(source) = image::open(image) {
            registration::refine(&mut projected, &source.to_luma8());
        }
        stages.start(4);
        let mut scene = crate::scene3d::Scene3d::new("current-image", None);
        let (distance, mut nebula_status) = if let Some(pc) = manual_distance {
            let distance = DistanceEstimate::new(Some(pc), None,
                DistanceSource::UserProvided { description: "Odległość wpisana w kreatorze" },
                Reliability::Medium).map_err(str::to_owned)?;
            (distance, format!("Odległość ręczna · {pc:.1} pc"))
        } else {
            let resolved = if galaxy_model.is_some() {
                crate::nebula_catalog::resolve_galaxy(&solution, Some(target_name))
            } else { crate::nebula_catalog::resolve(&solution, Some(target_name)) };
            match resolved {
                Ok(found) => {
                    let status = format!("{} · {:.0} pc · SIMBAD {}", found.name, found.distance.value_pc.unwrap(), found.bibcode);
                    eprintln!("[stage3] {status}");
                    (found.distance, status)
                }
                Err(reason) => {
                    eprintln!("[stage3] SIMBAD: {reason}");
                    let missing = DistanceEstimate::new(
                        None, None,
                        DistanceSource::Catalog { catalog: "SIMBAD (CDS)" },
                        Reliability::Unknown,
                    ).map_err(str::to_owned)?;
                    (missing, reason)
                }
            }
        };
        stages.start(5);
        let mut plane = NebulaPlane::from_solution("current-nebula", distance, &solution)
            .map_err(|e| e.to_string())?;
        plane.galaxy_model = galaxy_model.map(|model| {
            let aspect = width as f64 / height as f64;
            let fit = model.auto_fit.then(|| model.fit(&solution, &rgba, width, height)).flatten();
            if let Some((fitted, center)) = fit {
                nebula_status.push_str(&format!(" · nachylenie {:.0}° · PA {:.0}°", fitted.inclination_deg, fitted.position_angle_deg));
                fitted.geometry_at(&solution, aspect, center)
            } else {
                if model.auto_fit { nebula_status.push_str(" · orientacja ręczna (brak dopasowania)"); }
                model.geometry(&solution, aspect)
            }
        });
        if galaxy_model.is_some() && plane.placement != NebulaPlacementStatus::Placed {
            return Err(format!("Nie ustalono odległości galaktyki. Podaj ją w parsekach. {nebula_status}"));
        }
        if let Some((distance, height)) = plane.distance.value_pc.zip(plane.height_pc)
            .filter(|_| plane.placement == NebulaPlacementStatus::Placed && galaxy_model.is_none())
        {
            use crate::dust_map::Source;
            // Prefer a local Cartesian map, then the better constrained nearby maps.
            // Maps use different extinction laws, so choose a source rather than averaging units.
            let order = [Source::Leike, Source::Edenhofer, Source::Edenhofer2, Source::Decaps, Source::Bayestar, Source::Wang];
            let mut errors = Vec::new();
            let mut comparisons = Vec::new();
            for source in order.into_iter().filter(|s| dust_source.is_none_or(|chosen| chosen == *s)) {
                if !source.path().is_file() {
                    if dust_source.is_some() { errors.push(format!("{} nie jest pobrana", source.name())); }
                    continue;
                }
                match crate::dust_map::sample_source(source, &solution, distance, height) {
                    Ok(volume) => {
                        let [lo, hi] = volume.dust_percentiles_pc;
                        if plane.dust_catalogs.is_empty() {
                            nebula_status.push_str(&format!(" · {} · 80% pyłu {:.1}–{:.1} pc (głębokość {:.1} pc)", source.name(), lo, hi, hi-lo));
                        } else {
                            comparisons.push(format!("{} {:.1}–{:.1} pc", source.name(), lo, hi));
                        }
                        plane.dust_catalogs.push(crate::scene3d::DustCatalogVolume { source, volume });
                    }
                    Err(e) => errors.push(format!("{}: {e}", source.name())),
                }
            }
            if plane.dust_catalogs.is_empty() && !errors.is_empty() {
                nebula_status.push_str(&format!(" · {}", errors.join("; ")));
            }
            if !comparisons.is_empty() {
                nebula_status.push_str(&format!(" · porównanie: {}", comparisons.join("; ")));
            }
        }
        let nebula_ready = plane.placement == NebulaPlacementStatus::Placed;
        stages.start(6);
        if galaxy_model.is_some() {
            let center = plane.galaxy_model.map(|g| {
                let aspect = width as f64 / height as f64;
                let x = (g.center[0] / aspect + 1.0) * 0.5 * width as f64 - 0.5;
                let y = (1.0 - g.center[1]) * 0.5 * height as f64 - 0.5;
                solution.pixel_to_sky(x, y).unwrap_or(solution.center)
            }).unwrap_or(solution.center);
            let mut galaxy = crate::astronomy::Galaxy::new("current-galaxy", center, distance);
            if !target_name.trim().is_empty() { galaxy.name = Some(target_name.trim().to_owned()); }
            scene.add_galaxy(galaxy);
        }
        scene.add_nebula(plane);
        scene
            .add_projected_gaia_stars(&projected)
            .map_err(|e| e.to_string())?;
        eprintln!(
            "[stage3] projected={} placed_with_usable_distance={}",
            projected.len(),
            scene.stars().filter(|s| s.position_pc.is_some()).count()
        );
        Ok((scene, rgba, width, height, nebula_ready, nebula_status))
    })();
    let _ = std::fs::remove_file(image);
    result
}

fn gpu_for(
    scene: &Scene3d,
    rgba: &[u8],
    original: &[u8],
    w: u32,
    h: u32,
    normalized: bool,
    dust_source: Option<crate::dust_map::Source>,
) -> Result<(GpuRenderer, PreparedScene), String> {
    let data = prepare_scene(scene, normalized).map_err(|e| e.to_string())?;
    let (processed, _) = background::prepare(w, h, rgba);
    let (_, sky) = background::prepare(w, h, original);
    let orbit_stars: Vec<_> = data.front.as_ref().map(|f| f.stars.iter()
        .map(|p| [p[0], p[1], (0.5 - p[2]) * 1.5]).collect()).unwrap_or_else(|| data.stars.clone());
    let orbit_mesh: Vec<_> = data.front.as_ref().map(|f| f.mesh.iter()
        .map(|(p, uv)| ([p[0], p[1], 0.0], *uv)).collect()).unwrap_or_else(|| data.nebula_mesh.clone());
    let bounds = data.front.as_ref().map(|f| [[-f.aspect, -1.0, -1.0], [f.aspect, 1.0, 1.0]])
        .unwrap_or(data.cube_bounds);
    let mesh = if orbit_mesh.is_empty() { None } else { Some((w, h, processed.as_slice(), orbit_mesh.as_slice())) };
    let mut gpu = GpuRenderer::new(
        900,
        600,
        &orbit_stars,
        &data.magnitudes,
        &data.colors,
        mesh,
        bounds,
    )
    .map_err(|e| e.to_string())?;
    let thickness_ratio = scene.nebulae().next().and_then(|n| {
        n.depth.as_ref().zip(n.height_pc).map(|(depth, height)| depth.thickness_pc / height)
    });
    let nebula = scene.nebulae().next();
    let dust = nebula.and_then(|n| n.dust_catalogs.iter()
        .find(|catalog| Some(catalog.source) == dust_source))
        .map(|catalog| &catalog.volume);
    let dust_ratio = nebula.and_then(|n| n.height_pc.zip(dust))
        .map(|(h, d)| (d.far_pc - d.near_pc) / h);
    if let Some(geometry) = nebula.and_then(|n| n.galaxy_model) {
        gpu.configure_galaxy(w as f64 / h as f64, geometry);
    } else {
        gpu.configure_volume_with_dust(&orbit_mesh, dust_ratio.or(thickness_ratio), dust);
    }
    let overlay = background::star_overlay(original, &processed, sky.black);
    gpu.configure_display(data.front.as_ref(), &data.magnitudes, &data.colors, sky, overlay.is_some());
    if let Some(front) = &data.front {
        gpu.configure_measured_stars(front, &orbit_stars, &data.magnitudes, w, h, original, overlay.is_some());
    }
    if let Some(overlay) = overlay {
        gpu.configure_star_overlay(w, h, &overlay).map_err(|e| e.to_string())?;
    }
    Ok((gpu, data))
}
pub fn open_window<P: gtk::prelude::IsA<gtk::Window>>(
    parent: &P,
    scene: &Scene3d,
    rgba: &[u8],
    original: &[u8],
    w: u32,
    h: u32,
) -> Result<(), String> {
    use adw::prelude::*;
    if w == 0 || h == 0 || rgba.len() != w as usize * h as usize * 4 {
        return Err("The source image texture is invalid.".into());
    }
    let default_dust_source = scene.nebulae().next()
        .and_then(|n| n.dust_catalogs.first().map(|catalog| catalog.source));
    let (gpu, data) = gpu_for(scene, rgba, original, w, h, false, default_dust_source)?;
    let window = gtk::Window::builder()
        .title("DSOpus · Przestrzeń 3D")
        .transient_for(parent)
        .default_width(1120)
        .default_height(760)
        .build();
    let root = gtk::Box::new(gtk::Orientation::Vertical, 0);
    root.add_css_class("scene3d-window");
    let controls = gtk::Box::builder()
        .orientation(gtk::Orientation::Horizontal)
        .spacing(8)
        .margin_start(12)
        .margin_end(12)
        .margin_top(10)
        .margin_bottom(8)
        .build();
    let mode = gtk::DropDown::from_strings(&["TRUE SCALE", "NORMALIZE TO CUBE"]);
    let navigation = gtk::DropDown::from_strings(&["Kostka", "Statek kosmiczny"]);
    navigation.set_tooltip_text(Some("Statek: WASD poruszanie, Q/E góra/dół, mysz obrót, kółko ruch."));
    mode.set_tooltip_text(Some(
        "Normalized mode rescales the axes and displays the nebula as an image panel.",
    ));
    let preset = gtk::DropDown::from_strings(&[
        "Reset camera",
        "Front",
        "Back",
        "Left",
        "Right",
        "Top",
        "Bottom",
        "Observer",
    ]);
    controls.append(&gtk::Label::new(Some("Scale")));
    controls.append(&mode);
    controls.append(&navigation);
    controls.append(&gtk::Label::new(Some("View")));
    controls.append(&preset);
    let stars_switch = gtk::Switch::builder().active(true).build();
    let nebula_switch = gtk::Switch::builder().active(true).build();
    let grid_switch = gtk::Switch::builder().active(false).build();
    let is_galaxy = scene.nebulae().any(|n| n.galaxy_model.is_some());
    let depth_switch = gtk::Switch::builder().active(true)
        .tooltip_text("Zmieniaj grubość mgławicy zależnie od jasności zdjęcia.").build();
    if is_galaxy {
        depth_switch.set_active(false);
        depth_switch.set_sensitive(false);
        depth_switch.set_tooltip_text(Some("Grubość galaktyki wynika z ustawień modelu dysku."));
    }
    for (name, widget) in [
        ("Stars", stars_switch.clone().upcast::<gtk::Widget>()),
        (if is_galaxy { "Galaktyka" } else { "Mgławica" }, nebula_switch.clone().upcast()),
        ("Spatial grid", grid_switch.clone().upcast()),
        ("Głębia wg jasności", depth_switch.clone().upcast()),
    ] {
        controls.append(&gtk::Label::new(Some(name)));
        controls.append(&widget);
    }
    let dust_catalogs_button = gtk::MenuButton::builder()
        .label("Katalogi głębi")
        .tooltip_text("Wybierz jedną mapę pyłu lub wyłącz mapy pyłu.")
        .build();
    controls.append(&dust_catalogs_button);
    let close = gtk::Button::with_label("Close");
    let export = gtk::Button::with_label("Eksport GLB…");
    export.set_tooltip_text(Some("Zapisz model 3D z teksturą i gwiazdami w jednym pliku."));
    controls.append(&export);
    controls.append(&close);
    root.append(&controls);
    let status = gtk::Label::builder()
        .halign(gtk::Align::Start)
        .margin_start(12)
        .margin_bottom(6)
        .css_classes(["dim-label"])
        .label(
            if scene
                .nebulae()
                .any(|n| n.placement == NebulaPlacementStatus::UnresolvedDistance)
            {
                "Podgląd zdjęcia mgławicy · odległość nieznana, położenie płaszczyzny jest umowne."
            } else {
                "ICRS scene · astronomical coordinates remain unchanged."
            },
        )
        .build();
    root.append(&status);
    let area = gtk::DrawingArea::builder()
        .hexpand(true)
        .vexpand(true)
        .content_width(900)
        .content_height(600)
        .focusable(true)
        .build();
    root.append(&area);
    window.set_child(Some(&root));
    let gpu = Rc::new(RefCell::new(gpu));
    let scene = Rc::new(scene.clone());
    let rgba = Rc::new(rgba.to_vec());
    let original = Rc::new(original.to_vec());
    let dust_selection = Rc::new(Cell::new(default_dust_source));
    let dust_popover = gtk::Popover::new();
    let dust_list = gtk::Box::new(gtk::Orientation::Vertical, 4);
    dust_list.set_margin_top(8);
    dust_list.set_margin_bottom(8);
    dust_list.set_margin_start(10);
    dust_list.set_margin_end(10);
    dust_list.append(&gtk::Label::builder()
        .label("Wybierz najwyżej jedną mapę. Odznacz ją, aby wyłączyć mapy pyłu.")
        .wrap(true)
        .xalign(0.0)
        .build());
    let available_dust: Vec<_> = scene.nebulae().next()
        .map(|n| n.dust_catalogs.iter().map(|catalog| catalog.source).collect())
        .unwrap_or_default();
    let mut dust_buttons = Vec::new();
    for source in available_dust {
        let button = gtk::CheckButton::with_label(source.name());
        button.set_active(default_dust_source == Some(source));
        dust_list.append(&button);
        dust_buttons.push((source, button));
    }
    if dust_buttons.is_empty() {
        dust_list.append(&gtk::Label::builder().label("Brak dostępnych map pyłu.").xalign(0.0).build());
        dust_catalogs_button.set_sensitive(false);
    }
    dust_popover.set_child(Some(&dust_list));
    dust_catalogs_button.set_popover(Some(&dust_popover));
    let export_dust_selection = dust_selection.clone();
    let export_scene = scene.clone();
    let export_texture = rgba.clone();
    let export_parent = window.clone();
    let export_status = status.clone();
    export.connect_clicked(move |button| {
        let dialog = gtk::FileDialog::builder()
            .title("Eksport modelu 3D")
            .initial_name("dsopus-scene.glb")
            .build();
        let filter = gtk::FileFilter::new();
        filter.set_name(Some("Model glTF binarny (*.glb)"));
        filter.add_pattern("*.glb");
        let filters = gio::ListStore::new::<gtk::FileFilter>();
        filters.append(&filter);
        dialog.set_filters(Some(&filters));
        let scene = export_scene.clone();
        let texture = export_texture.clone();
        let dust_source = export_dust_selection.get();
        let button = button.clone();
        let status = export_status.clone();
        dialog.save(Some(&export_parent), gio::Cancellable::NONE, move |result| {
            let Some(mut path) = result.ok().and_then(|f| f.path()) else { return };
            if path.extension().is_none() { path.set_extension("glb"); }
            let mut scene = (*scene).clone();
            for object in &mut scene.objects {
                if let SceneObject::Nebula(nebula) = object {
                    nebula.dust_catalogs.retain(|catalog| Some(catalog.source) == dust_source);
                }
            }
            let texture = (*texture).clone();
            button.set_sensitive(false);
            status.set_text("Zapisywanie modelu GLB…");
            crate::ui::background(move || {
                let data = prepare_scene(&scene, false).map_err(|e| e.to_string())?;
                let bytes = export::glb(&scene, &data, w, h, &texture)?;
                std::fs::write(&path, bytes).map_err(|e| e.to_string())?;
                Ok::<_, String>(path)
            }, move |result| {
                button.set_sensitive(true);
                match result {
                    Ok(path) => status.set_text(&format!("Zapisano model: {}", path.display())),
                    Err(e) => status.set_text(&format!("Błąd eksportu GLB: {e}")),
                }
            });
        });
    });
    let camera = Rc::new(RefCell::new(observation_camera(&data)));
    let observer = Rc::new(Cell::new(data.observer_position));
    let settings = Rc::new(Cell::new(RenderSettings::default()));
    let g = gpu.clone();
    let c = camera.clone();
    let st = settings.clone();
    area.set_draw_func(move |_, cr, width, height| {
        if let Ok(bytes) = g.borrow_mut().render(
            &c.borrow(),
            st.get(),
            width.max(1) as u32,
            height.max(1) as u32,
        ) {
            if let Ok(surface) = gtk::cairo::ImageSurface::create_for_data(
                bytes,
                gtk::cairo::Format::ARgb32,
                width.max(1),
                height.max(1),
                width.max(1) * 4,
            ) {
                let _ = cr.set_source_surface(&surface, 0.0, 0.0);
                let _ = cr.paint();
            }
        }
    });
    let (scene_mode, texture_mode, gpu_mode, cam_mode, area_mode) = (
        scene.clone(),
        rgba.clone(),
        gpu.clone(),
        camera.clone(),
        area.clone(),
    );
    let original_mode = original.clone();
    let radius = Rc::new(Cell::new(if data.front.is_some() { 1.6 } else { data.camera_radius }));
    let observation = Rc::new(Cell::new(observation_camera(&data)));
    let flight_camera = camera.clone();
    let flight_area = area.clone();
    let flight_observation = observation.clone();
    let flight_navigation = navigation.clone();
    navigation.connect_selected_notify(move |n| {
        if n.selected() == 1 {
            flight_camera.borrow_mut().enter_flight();
            flight_area.grab_focus();
        } else {
            *flight_camera.borrow_mut() = flight_observation.get();
        }
        flight_area.queue_draw();
    });
    let keys = gtk::EventControllerKey::new();
    let key_camera = camera.clone();
    let key_area = area.clone();
    keys.connect_key_pressed(move |_, key, _, _| {
        if !key_camera.borrow().flight { return glib::Propagation::Proceed; }
        let movement = match key.to_unicode().map(|c| c.to_ascii_lowercase()) {
            Some('w') => (0.0, 0.0, 0.08),
            Some('s') => (0.0, 0.0, -0.08),
            Some('a') => (-0.08, 0.0, 0.0),
            Some('d') => (0.08, 0.0, 0.0),
            Some('q') => (0.0, -0.08, 0.0),
            Some('e') => (0.0, 0.08, 0.0),
            _ => return glib::Propagation::Proceed,
        };
        key_camera.borrow_mut().fly(movement.0, movement.1, movement.2);
        key_area.queue_draw();
        glib::Propagation::Stop
    });
    window.add_controller(keys);
    let observation_mode = observation.clone();
    let radius_mode = radius.clone();
    let observer_mode = observer.clone();
    let depth_mode = depth_switch.clone();
    let dust_mode = dust_selection.clone();
    mode.connect_selected_notify(move |m| {
        let normalized = m.selected() == 1;
        let Ok((new_gpu, new_data)) = gpu_for(
            &scene_mode, &texture_mode, &original_mode, w, h, normalized, dust_mode.get(),
        ) else {
            return;
        };
        let mut new_gpu = new_gpu;
        new_gpu.set_artificial_depth(depth_mode.is_active());
        *gpu_mode.borrow_mut() = new_gpu;
        radius_mode.set(if new_data.front.is_some() { 1.6 } else { new_data.camera_radius });
        observer_mode.set(new_data.observer_position);
        observation_mode.set(observation_camera(&new_data));
        *cam_mode.borrow_mut() = observation_mode.get();
        if flight_navigation.selected() == 1 {
            cam_mode.borrow_mut().enter_flight();
        }
        area_mode.queue_draw();
    });
    let dust_guard = Rc::new(Cell::new(false));
    let dust_buttons_ref: Vec<_> = dust_buttons.iter()
        .map(|(source, button)| (*source, button.clone())).collect();
    for (source, button) in dust_buttons {
        let other_buttons = dust_buttons_ref.clone();
        let guard = dust_guard.clone();
        let selection = dust_selection.clone();
        let source_scene = scene.clone();
        let source_texture = rgba.clone();
        let source_original = original.clone();
        let source_gpu = gpu.clone();
        let source_camera = camera.clone();
        let source_radius = radius.clone();
        let source_observer = observer.clone();
        let source_observation = observation.clone();
        let source_navigation = navigation.clone();
        let source_area = area.clone();
        let source_depth = depth_switch.clone();
        let source_mode = mode.clone();
        let source_status = status.clone();
        button.connect_toggled(move |button| {
            if guard.get() { return; }
            guard.set(true);
            let selected = button.is_active().then_some(source);
            if selected.is_some() {
                for (other_source, other_button) in &other_buttons {
                    if *other_source != source { other_button.set_active(false); }
                }
            }
            guard.set(false);
            let normalized = source_mode.selected() == 1;
            let (mut new_gpu, new_data) = match gpu_for(
                &source_scene, &source_texture, &source_original, w, h, normalized, selected,
            ) {
                Ok(result) => result,
                Err(error) => { source_status.set_text(&error); return; }
            };
            new_gpu.set_artificial_depth(source_depth.is_active());
            selection.set(selected);
            *source_gpu.borrow_mut() = new_gpu;
            source_radius.set(if new_data.front.is_some() { 1.6 } else { new_data.camera_radius });
            source_observer.set(new_data.observer_position);
            source_observation.set(observation_camera(&new_data));
            *source_camera.borrow_mut() = source_observation.get();
            if source_navigation.selected() == 1 {
                source_camera.borrow_mut().enter_flight();
            }
            source_area.queue_draw();
        });
    }
    let depth_gpu = gpu.clone();
    let depth_area = area.clone();
    depth_switch.connect_active_notify(move |s| {
        depth_gpu.borrow_mut().set_artificial_depth(s.is_active());
        depth_area.queue_draw();
    });
    let c = camera.clone();
    let a = area.clone();
    let r = radius.clone();
    let o = observer.clone();
    let observation_preset = observation.clone();
    let preset_navigation = navigation.clone();
    preset.connect_selected_notify(move |p| {
        if preset_navigation.selected() == 1 { preset_navigation.set_selected(0); }
        let which = match p.selected() {
            1 => camera::Preset::Front,
            2 => camera::Preset::Back,
            3 => camera::Preset::Left,
            4 => camera::Preset::Right,
            5 => camera::Preset::Top,
            6 => camera::Preset::Bottom,
            7 => camera::Preset::Observer,
            _ => camera::Preset::Reset,
        };
        if which == camera::Preset::Observer {
            c.borrow_mut().fov_y = 1.0;
            c.borrow_mut().look_from(o.get(), Vec3::ZERO);
        } else if which == camera::Preset::Reset || which == camera::Preset::Front {
            *c.borrow_mut() = observation_preset.get();
        } else {
            c.borrow_mut().fov_y = 1.0;
            c.borrow_mut().preset(which, Vec3::ZERO, r.get());
        }
        a.queue_draw();
    });
    for (switch, idx) in [(&stars_switch, 0), (&nebula_switch, 1), (&grid_switch, 2)] {
        let settings = settings.clone();
        let area = area.clone();
        switch.connect_active_notify(move |s| {
            let mut v = settings.get();
            match idx {
                0 => v.show_stars = s.is_active(),
                1 => v.show_nebula = s.is_active(),
                _ => v.show_grid = s.is_active(),
            }
            settings.set(v);
            area.queue_draw();
        });
    }
    let drag = gtk::GestureDrag::new();
    drag.set_button(0);
    let last = Rc::new(Cell::new((0.0, 0.0)));
    let ll = last.clone();
    drag.connect_drag_begin(move |_, _, _| ll.set((0.0, 0.0)));
    let cam = camera.clone();
    let ar = area.clone();
    let last = last.clone();
    drag.connect_drag_update(move |g, dx, dy| {
        let (prev_x, prev_y) = last.get();
        let delta = (dx - prev_x, dy - prev_y);
        last.set((dx, dy));
        if g.current_button() == 1 {
            cam.borrow_mut().fov_y = 1.0;
            cam.borrow_mut().orbit(delta.0, delta.1, 0.006);
        } else if g.current_button() == 3 || g.current_button() == 2 {
            let fov = cam.borrow().fov_y;
            cam.borrow_mut().pan(delta.0, delta.1, ar.height() as f64, fov);
        }
        ar.queue_draw();
    });
    area.add_controller(drag);
    let scroll = gtk::EventControllerScroll::new(gtk::EventControllerScrollFlags::VERTICAL);
    let cam = camera.clone();
    let a = area.clone();
    scroll.connect_scroll(move |_, _, dy| {
        cam.borrow_mut().zoom(-dy);
        a.queue_draw();
        glib::Propagation::Stop
    });
    area.add_controller(scroll);
    let running = Rc::new(Cell::new(true));
    let run = running.clone();
    let a = area.clone();
    let timer = Rc::new(RefCell::new(Some(glib::timeout_add_local(
        Duration::from_millis(40),
        move || {
            if run.get() {
                a.queue_draw();
                glib::ControlFlow::Continue
            } else {
                glib::ControlFlow::Break
            }
        },
    ))));
    let timer_close = timer.clone();
    window.connect_close_request(move |_| {
        running.set(false);
        if let Some(id) = timer_close.borrow_mut().take() {
            id.remove();
        }
        glib::Propagation::Proceed
    });
    let wclose = window.clone();
    close.connect_clicked(move |_| wclose.close());
    window.present();
    Ok(())
}
