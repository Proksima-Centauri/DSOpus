//! Self-contained glTF 2.0 binary export. Geometry is uniformly scaled for
//! interchange; the physical scale is recorded in the glTF asset extras.
use super::PreparedScene;
use crate::scene3d::Scene3d;
use serde_json::{json, Value};

struct Glb {
    bin: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
    meshes: Vec<Value>,
    nodes: Vec<Value>,
}

impl Glb {
    fn new() -> Self {
        Self {
            bin: vec![],
            views: vec![],
            accessors: vec![],
            meshes: vec![],
            nodes: vec![],
        }
    }
    fn view(&mut self, bytes: &[u8], target: Option<u32>) -> usize {
        while self.bin.len() % 4 != 0 {
            self.bin.push(0);
        }
        let offset = self.bin.len();
        self.bin.extend_from_slice(bytes);
        let mut v = json!({"buffer":0,"byteOffset":offset,"byteLength":bytes.len()});
        if let Some(t) = target {
            v["target"] = json!(t);
        }
        self.views.push(v);
        self.views.len() - 1
    }
    fn floats<const N: usize>(&mut self, values: &[[f32; N]], positions: bool) -> usize {
        let bytes: Vec<u8> = values
            .iter()
            .flatten()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let view = self.view(&bytes, Some(34962));
        let mut a = json!({"bufferView":view,"componentType":5126,"count":values.len(),
            "type":format!("VEC{N}")});
        if positions {
            let mut min = [f32::INFINITY; N];
            let mut max = [f32::NEG_INFINITY; N];
            for v in values {
                for i in 0..N {
                    min[i] = min[i].min(v[i]);
                    max[i] = max[i].max(v[i]);
                }
            }
            a["min"] = json!(min.as_slice());
            a["max"] = json!(max.as_slice());
        }
        self.accessors.push(a);
        self.accessors.len() - 1
    }
    fn mesh(&mut self, name: &str, attributes: Value, material: usize) {
        let mesh = self.meshes.len();
        self.meshes
            .push(json!({"primitives":[{"attributes":attributes,"material":material,"mode":4}]}));
        self.nodes.push(json!({"name":name,"mesh":mesh}));
    }
    fn finish(
        mut self,
        image: Option<usize>,
        pc_per_unit: f64,
        illustrative: bool,
        observer: [f64; 3],
    ) -> Vec<u8> {
        while self.bin.len() % 4 != 0 {
            self.bin.push(0);
        }
        let mut doc = json!({
            "asset":{"version":"2.0","generator":"DSOpus","extras":{
                "parsecsPerUnit":pc_per_unit,"illustrativeDepth":illustrative,"observerPosition":observer,
                "description":"Relative scene coordinates; depth is an illustrative reconstruction."}},
            "extensionsUsed":["KHR_materials_unlit"],
            "scene":0,"scenes":[{"nodes":(0..self.nodes.len()).collect::<Vec<_>>()}],
            "nodes":self.nodes,"meshes":self.meshes,
            "buffers":[{"byteLength":self.bin.len()}],"bufferViews":self.views,"accessors":self.accessors,
            "materials":[
                {"name":"Gaia stars","extensions":{"KHR_materials_unlit":{}},"pbrMetallicRoughness":{"metallicFactor":0,"roughnessFactor":1}},
                {"name":"Image volume","extensions":{"KHR_materials_unlit":{}},"doubleSided":true,
                 "alphaMode":"BLEND","pbrMetallicRoughness":{"baseColorTexture":{"index":0},"metallicFactor":0,"roughnessFactor":1}}
            ]
        });
        if let Some(view) = image {
            doc["images"] = json!([{"bufferView":view,"mimeType":"image/png"}]);
            doc["textures"] = json!([{"source":0,"sampler":0}]);
            doc["samplers"] =
                json!([{"magFilter":9729,"minFilter":9729,"wrapS":33071,"wrapT":33071}]);
        } else {
            doc["materials"].as_array_mut().unwrap().truncate(1);
        }
        let mut json = serde_json::to_vec(&doc).unwrap();
        while json.len() % 4 != 0 {
            json.push(b' ');
        }
        let total = 12 + 8 + json.len() + 8 + self.bin.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(json.len() as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend(json);
        out.extend_from_slice(&(self.bin.len() as u32).to_le_bytes());
        out.extend_from_slice(b"BIN\0");
        out.extend(self.bin);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer3d::camera::Vec3;

    #[test]
    fn exports_self_contained_glb() {
        let scene = Scene3d::new("test", None);
        let a = ([-1.0, 1.0, 0.0], [0.0, 0.0]);
        let b = ([1.0, 1.0, 0.0], [1.0, 0.0]);
        let c = ([1.0, -1.0, 0.0], [1.0, 1.0]);
        let d = ([-1.0, -1.0, 0.0], [0.0, 1.0]);
        let data = PreparedScene {
            stars: vec![[0.0, 0.0, 0.5]],
            magnitudes: vec![Some(10.0)],
            colors: vec![None],
            nebula_mesh: vec![a, b, c, a, c, d],
            cube_bounds: [[-1.0; 3], [1.0; 3]],
            camera_radius: 1.0,
            observer_position: Vec3::ZERO,
            front: None,
        };
        let bytes = glb(&scene, &data, 2, 2, &[100, 120, 150, 255].repeat(4)).unwrap();
        assert_eq!(&bytes[..4], b"glTF");
        assert_eq!(
            u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize,
            bytes.len()
        );
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let doc: Value = serde_json::from_slice(&bytes[20..20 + json_len]).unwrap();
        assert_eq!(doc["asset"]["version"], "2.0");
        assert_eq!(doc["images"][0]["mimeType"], "image/png");
        assert_eq!(doc["meshes"].as_array().unwrap().len(), 17);
        assert_eq!(&bytes[24 + json_len..28 + json_len], b"BIN\0");
        if let Some(path) = std::env::var_os("DSOPUS_TEST_GLB") {
            std::fs::write(path, bytes).unwrap();
        }
    }
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}
fn norm(a: [f64; 3]) -> f64 {
    a.iter().map(|x| x * x).sum::<f64>().sqrt()
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Export the true-scale prepared scene, never the axis-normalized UI view.
/// Depth slices are portable textured triangles. They approximate the GPU volume.
pub fn glb(
    scene: &Scene3d,
    data: &PreparedScene,
    w: u32,
    h: u32,
    rgba: &[u8],
) -> Result<Vec<u8>, String> {
    if w == 0 || h == 0 || rgba.len() != w as usize * h as usize * 4 {
        return Err("Nieprawidłowa tekstura sceny.".into());
    }
    let mut out = Glb::new();
    let extent = data
        .stars
        .iter()
        .copied()
        .chain(data.nebula_mesh.iter().map(|v| v.0))
        .map(norm)
        .fold(0.0_f64, f64::max);
    if !extent.is_finite() || extent <= 0.0 {
        return Err("Scena nie ma poprawnych wymiarów.".into());
    }
    let scale = 1.0 / extent;
    let pos = |p: [f64; 3]| p.map(|x| (x * scale) as f32);
    let nebula = scene.nebulae().next();
    let mut image_view = None;
    if !data.nebula_mesh.is_empty() {
        let (processed, sky) = super::background::prepare(w, h, rgba);
        let image = image::RgbaImage::from_raw(w, h, processed).ok_or("Nieprawidłowy obraz.")?;
        let ratio = (2048.0 / w.max(h) as f64).min(1.0);
        let mut image = if ratio < 1.0 {
            image::imageops::resize(
                &image,
                ((w as f64 * ratio).round() as u32).max(1),
                ((h as f64 * ratio).round() as u32).max(1),
                image::imageops::FilterType::Triangle,
            )
        } else {
            image
        };
        let luminance = |p: [f32; 3]| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
        let black = luminance([sky.rgba[0], sky.rgba[1], sky.rgba[2]]);
        let threshold = (2.0 * sky.rgba[3]).max(0.01);
        let (iw, ih) = image.dimensions();
        for (x, y, p) in image.enumerate_pixels_mut() {
            let u = (x as f32 + 0.5) / iw as f32;
            let v = (y as f32 + 0.5) / ih as f32;
            let edge = u.min(1.0 - u).min(v).min(1.0 - v);
            let smooth = |t: f32| {
                let t = t.clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            };
            let light = luminance([
                p[0] as f32 / 255.0,
                p[1] as f32 / 255.0,
                p[2] as f32 / 255.0,
            ]);
            p[3] = (255.0 * smooth(edge / 0.12) * smooth((light - black) / threshold)) as u8;
        }
        let mut png = std::io::Cursor::new(Vec::new());
        image
            .write_to(&mut png, image::ImageFormat::Png)
            .map_err(|e| e.to_string())?;
        image_view = Some(out.view(png.get_ref(), None));

        let corner = |u: f32, v: f32| {
            data.nebula_mesh
                .iter()
                .min_by(|a, b| {
                    let d = |p: &([f64; 3], [f32; 2])| (p.1[0] - u).powi(2) + (p.1[1] - v).powi(2);
                    d(a).total_cmp(&d(b))
                })
                .unwrap()
                .0
        };
        let a = corner(0.0, 0.0);
        let u = sub(corner(1.0, 0.0), a);
        let v = sub(corner(0.0, 1.0), a);
        let normal = cross(u, v);
        let nlen = norm(normal);
        if nlen <= 0.0 || !nlen.is_finite() {
            return Err("Nieprawidłowa geometria obrazu.".into());
        }
        let normal = normal.map(|x| x / nlen);
        let dust = nebula.and_then(|n| n.dust_catalogs.first().map(|catalog| &catalog.volume));
        let thickness = dust
            .map(|d| d.far_pc - d.near_pc)
            .or_else(|| nebula.and_then(|n| n.depth.as_ref().map(|d| d.thickness_pc)))
            .filter(|t| t.is_finite() && *t > 0.0)
            .unwrap_or(norm(v) * 0.65);
        if let Some(galaxy) = nebula.and_then(|n| n.galaxy_model) {
            // Map the illustrative disk coordinates into the scene's sky plane.
            let aspect = w as f64 / h as f64;
            let depth_extent = galaxy.radius * 1.4;
            let layers = 32;
            let step = 2.0 * depth_extent / layers as f64;
            const GRID: usize = 24;
            for layer in 0..layers {
                let z = -depth_extent + (layer as f64 + 0.5) * step;
                let vertex = |x: usize, y: usize| {
                    let p = [
                        (2.0 * x as f64 / GRID as f64 - 1.0) * aspect,
                        1.0 - 2.0 * y as f64 / GRID as f64,
                        z,
                    ];
                    let xy = galaxy.texture_xy(p);
                    let world = std::array::from_fn(|k| {
                        a[k] + u[k] * (p[0] / aspect + 1.0) * 0.5
                            + v[k] * (1.0 - p[1]) * 0.5
                            + normal[k] * p[2] * norm(v) * 0.5
                    });
                    let alpha = (1.0 - (-3.0 * galaxy.density(p) * step).exp()) as f32;
                    (
                        pos(world),
                        [
                            (0.5 + xy[0] / (2.0 * aspect)) as f32,
                            (0.5 - xy[1] * 0.5) as f32,
                        ],
                        [1.0, 1.0, 1.0, alpha],
                    )
                };
                let mut positions = Vec::new();
                let mut uv = Vec::new();
                let mut colors = Vec::new();
                for y in 0..GRID {
                    for x in 0..GRID {
                        for (p, t, c) in [
                            vertex(x, y),
                            vertex(x + 1, y),
                            vertex(x + 1, y + 1),
                            vertex(x, y),
                            vertex(x + 1, y + 1),
                            vertex(x, y + 1),
                        ] {
                            positions.push(p);
                            uv.push(t);
                            colors.push(c);
                        }
                    }
                }
                let p = out.floats(&positions, true);
                let t = out.floats(&uv, false);
                let c = out.floats(&colors, false);
                out.mesh(
                    &format!("Galaxy volume {layer}"),
                    json!({"POSITION":p,"TEXCOORD_0":t,"COLOR_0":c}),
                    1,
                );
            }
        } else {
            let layers = 16;
            let weights: Vec<f64> = (0..layers)
                .map(|i| (-3.0 * (2.0 * (i as f64 + 0.5) / layers as f64 - 1.0).powi(2)).exp())
                .collect();
            let sum: f64 = weights.iter().sum();
            for (i, weight) in weights.iter().enumerate() {
                let t = (i as f64 + 0.5) / layers as f64;
                let offset = (t - 0.5) * thickness;
                let positions: Vec<_> = data
                    .nebula_mesh
                    .iter()
                    .map(|(p, _)| pos(std::array::from_fn(|k| p[k] + normal[k] * offset)))
                    .collect();
                let uv: Vec<_> = data.nebula_mesh.iter().map(|(_, uv)| *uv).collect();
                let colors: Vec<_> = uv
                    .iter()
                    .map(|uv| {
                        let opacity = if let Some(d) = dust {
                            1.0 - (-5.0 * d.sample(uv[0], uv[1], t as f32) / layers as f32).exp()
                        } else {
                            (1.0 - (-5.0 * weight / sum).exp()) as f32
                        };
                        [1.0, 1.0, 1.0, opacity]
                    })
                    .collect();
                let p = out.floats(&positions, true);
                let tex = out.floats(&uv, false);
                let c = out.floats(&colors, false);
                out.mesh(
                    &format!("Image volume {i}"),
                    json!({"POSITION":p,"TEXCOORD_0":tex,"COLOR_0":c}),
                    1,
                );
            }
        }
    }
    if !data.stars.is_empty() {
        // Small unlit octahedra work in viewers that do not support glTF points.
        let radius = (data
            .nebula_mesh
            .iter()
            .map(|v| norm(v.0))
            .fold(0.0_f64, f64::max)
            .max(extent * 0.00001)
            * 0.0008)
            .min(extent * 0.002);
        let axes = [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        let faces = [
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ];
        let mut positions = Vec::new();
        let mut colors = Vec::new();
        for (i, star) in data.stars.iter().enumerate() {
            let bp = data.colors.get(i).copied().flatten().unwrap_or(0.7);
            let color = if bp < 0.5 {
                [0.65, 0.78, 1.0, 1.0]
            } else if bp > 1.4 {
                [1.0, 0.64, 0.36, 1.0]
            } else {
                [1.0, 0.93, 0.82, 1.0]
            };
            let mag = data.magnitudes.get(i).copied().flatten().unwrap_or(10.0);
            let r = radius * 10.0_f64.powf((10.0 - mag) / 10.0).clamp(0.35, 3.0);
            for face in faces {
                for index in face {
                    positions.push(pos(std::array::from_fn(|k| star[k] + axes[index][k] * r)));
                    colors.push(color);
                }
            }
        }
        let p = out.floats(&positions, true);
        let c = out.floats(&colors, false);
        out.mesh("Gaia stars", json!({"POSITION":p,"COLOR_0":c}), 0);
    }
    let observer = pos([
        data.observer_position.x,
        data.observer_position.y,
        data.observer_position.z,
    ])
    .map(f64::from);
    Ok(out.finish(
        image_view,
        1.0 / scale,
        !data.nebula_mesh.is_empty(),
        observer,
    ))
}
