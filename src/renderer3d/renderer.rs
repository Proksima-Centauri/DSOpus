use super::camera::Camera;
use bytemuck::{Pod, Zeroable};
use std::{borrow::Cow, sync::mpsc};
use wgpu::util::DeviceExt;

pub type NebulaMesh<'a> = (u32, u32, &'a [u8], &'a [([f64; 3], [f32; 2])]);

#[derive(Clone, Copy, Debug)]
pub struct RenderSettings {
    pub show_stars: bool,
    pub show_nebula: bool,
    pub show_grid: bool,
}
impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            show_stars: true,
            show_nebula: true,
            show_grid: false,
        }
    }
}
#[derive(Debug)]
pub enum RendererError {
    NoAdapter,
    RequestDevice(String),
    InvalidSize,
    Readback(String),
    InvalidTexture,
}
impl std::fmt::Display for RendererError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoAdapter => write!(f, "No compatible GPU or software adapter was found"),
            Self::RequestDevice(e) => write!(f, "Could not initialize GPU: {e}"),
            Self::InvalidSize => write!(f, "Invalid render size"),
            Self::Readback(e) => write!(f, "GPU frame readback failed: {e}"),
            Self::InvalidTexture => {
                write!(f, "Nebula texture dimensions do not match its pixel data")
            }
        }
    }
}
impl std::error::Error for RendererError {}

/// Fit an image to the device's 2D texture limit. UV coordinates remain
/// unchanged because the entire image is resampled.
fn fit_nebula_texture(
    width: u32,
    height: u32,
    pixels: &[u8],
    limit: u32,
) -> Result<(u32, u32, Cow<'_, [u8]>), RendererError> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4));
    if width == 0 || height == 0 || limit == 0 || expected != Some(pixels.len()) {
        return Err(RendererError::InvalidTexture);
    }
    if width <= limit && height <= limit {
        return Ok((width, height, Cow::Borrowed(pixels)));
    }
    let largest = u64::from(width.max(height));
    let fitted_width = (u64::from(width) * u64::from(limit) / largest).max(1) as u32;
    let fitted_height = (u64::from(height) * u64::from(limit) / largest).max(1) as u32;
    let image = image::ImageBuffer::<image::Rgba<u8>, _>::from_raw(width, height, pixels)
        .ok_or(RendererError::InvalidTexture)?;
    let resized = image::imageops::resize(
        &image,
        fitted_width,
        fitted_height,
        image::imageops::FilterType::Triangle,
    );
    Ok((fitted_width, fitted_height, Cow::Owned(resized.into_raw())))
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    view_proj: [[f32; 4]; 4],
    viewport: [f32; 2],
    padding: [f32; 2],
    sky: [f32; 4],
    sky_noise: [[f32; 4]; 64],
    volume_weights: [f32; 4],
    depth_direction: [f32; 4],
    star_plane: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Quad {
    corner: [f32; 2],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct StarInstance {
    position: [f32; 3],
    size: f32,
    color: [f32; 4],
    profile: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct NebulaVertex {
    position: [f32; 3],
    uv: [f32; 2],
    opacity: f32,
    axis: f32,
    depth_offset: f32,
}
const VOLUME_LAYERS: u32 = 19;
const SIDE_LAYERS: u32 = 48;
struct VolumeGeometry {
    center: [f64; 3],
    axes: [[f64; 3]; 3],
    ranges: [(u32, u32, u32); 3], // first vertex, vertices per slice, slice count
    image_range: Option<(u32, u32)>,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LineVertex {
    position: [f32; 3],
    color: [f32; 4],
}

pub struct GpuRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    format: wgpu::TextureFormat,
    uniform_buffer: wgpu::Buffer,
    uniform_group: wgpu::BindGroup,
    star_pipeline: wgpu::RenderPipeline,
    star_background_pipeline: wgpu::RenderPipeline,
    star_foreground_pipeline: wgpu::RenderPipeline,
    nebula_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    nebula_group: Option<wgpu::BindGroup>,
    _nebula_texture: Option<wgpu::Texture>,
    quad: wgpu::Buffer,
    stars: wgpu::Buffer,
    star_count: u32,
    nebula_vertices: wgpu::Buffer,
    nebula_count: u32,
    volume: Option<VolumeGeometry>,
    artificial_depth: bool,
    dust_volume: bool,
    lines: wgpu::Buffer,
    line_count: u32,
    width: u32,
    height: u32,
    output: wgpu::Texture,
    depth: wgpu::Texture,
    front: Option<FrontBuffers>,
    sky: super::background::Sky,
    background_pipeline: wgpu::RenderPipeline,
    texture_layout: wgpu::BindGroupLayout,
    star_overlay: Option<(wgpu::Texture, wgpu::BindGroup)>,
}

struct FrontBuffers {
    stars: wgpu::Buffer,
    nebula: wgpu::Buffer,
    nebula_count: u32,
    aspect: f64,
    grid: wgpu::Buffer,
    grid_count: u32,
}

fn star_instances(stars: &[[f64; 3]], magnitudes: &[Option<f64>], colors: &[Option<f64>]) -> Vec<StarInstance> {
    stars.iter().enumerate().map(|(i, p)| {
        let size = magnitudes.get(i).copied().flatten()
            .map(|m| (7.0 - m as f32 * 0.28).clamp(1.0, 7.0)).unwrap_or(2.2);
        let c = colors.get(i).copied().flatten().map(bp_rp_color).unwrap_or([0.88, 0.91, 1.0]);
        StarInstance { position: p.map(|v| v as f32), size, color: [c[0], c[1], c[2], 1.0],
            profile: [1.0, 0.8, 0.2, 0.0] }
    }).collect()
}

fn instance_buffer(device: &wgpu::Device, instances: &[StarInstance]) -> wgpu::Buffer {
    let empty = StarInstance::zeroed();
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("star instances"),
        contents: if instances.is_empty() { bytemuck::bytes_of(&empty) } else { bytemuck::cast_slice(instances) },
        usage: wgpu::BufferUsages::VERTEX,
    })
}
impl GpuRenderer {
    pub fn new(
        width: u32,
        height: u32,
        stars: &[[f64; 3]],
        star_magnitudes: &[Option<f64>],
        star_colors: &[Option<f64>],
        nebula: Option<NebulaMesh<'_>>,
        cube_bounds: [[f64; 3]; 2],
    ) -> Result<Self, RendererError> {
        if width == 0 || height == 0 {
            return Err(RendererError::InvalidSize);
        }
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .or_else(|| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
            }))
        })
        .ok_or(RendererError::NoAdapter)?;
        let limits = wgpu::Limits {
            max_texture_dimension_2d: adapter.limits().max_texture_dimension_2d,
            ..wgpu::Limits::downlevel_defaults()
        };
        if width > limits.max_texture_dimension_2d || height > limits.max_texture_dimension_2d {
            return Err(RendererError::InvalidSize);
        }
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("DSOpus 3D device"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
            },
            None,
        ))
        .map_err(|e| RendererError::RequestDevice(e.to_string()))?;
        // The nebula texture is sampled in linear light. Encode the final
        // framebuffer back to sRGB for Cairo's 8-bit display surface.
        let format = wgpu::TextureFormat::Bgra8UnormSrgb;
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera uniform"),
            size: std::mem::size_of::<Uniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("camera layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let uniform_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("camera group"),
            layout: &uniform_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });
        let texture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nebula texture layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("3D scene shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/scene.wgsl").into()),
        });
        let star_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("star pipeline layout"),
            bind_group_layouts: &[&uniform_layout],
            push_constant_ranges: &[],
        });
        let nebula_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nebula pipeline layout"),
            bind_group_layouts: &[&uniform_layout, &texture_layout],
            push_constant_ranges: &[],
        });
        let line_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("line pipeline layout"),
            bind_group_layouts: &[&uniform_layout],
            push_constant_ranges: &[],
        });
        let depth_state = Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: Default::default(),
            bias: Default::default(),
        });
        let blend = Some(wgpu::BlendState::ALPHA_BLENDING);
        let background_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky background"),
            layout: Some(&star_layout),
            vertex: wgpu::VertexState { module: &shader, entry_point: "background_vs", buffers: &[] },
            fragment: Some(wgpu::FragmentState {
                module: &shader, entry_point: "background_fs",
                targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float, depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Always, stencil: Default::default(), bias: Default::default(),
            }),
            multisample: Default::default(), multiview: None,
        });
        let make_star_pipeline = |entry| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("batched stars"),
            layout: Some(&star_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "star_vs",
                buffers: &[
                    wgpu::VertexBufferLayout {
                        array_stride: 8,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![0=>Float32x2],
                    },
                    wgpu::VertexBufferLayout {
                        array_stride: 48,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![1=>Float32x3,2=>Float32,3=>Float32x4,4=>Float32x4],
                    },
                ],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: entry,
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::SrcAlpha,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent::OVER,
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: depth_state.clone().map(|mut state| {
                state.depth_write_enabled = false;
                state
            }),
            multisample: Default::default(),
            multiview: None,
        });
        let star_pipeline = make_star_pipeline("star_fs");
        let star_background_pipeline = make_star_pipeline("star_background_fs");
        let star_foreground_pipeline = make_star_pipeline("star_foreground_fs");
        let nebula_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("nebula image plane"),
            layout: Some(&nebula_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "nebula_vs",
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: 32,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0=>Float32x3,1=>Float32x2,2=>Float32,3=>Float32,4=>Float32],
                }],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "nebula_fs",
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: depth_state.clone().map(|mut state| {
                state.depth_write_enabled = false;
                state
            }),
            multisample: Default::default(),
            multiview: None,
        });
        let line_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("spatial cube and axes"),
            layout: Some(&line_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "line_vs",
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: 28,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0=>Float32x3,1=>Float32x4],
                }],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "line_fs",
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            // Every pipeline used in this pass must declare the same depth
            // attachment format as the render pass. Grid lines participate in
            // depth testing so the cube is occluded by nearer scene geometry.
            depth_stencil: depth_state.clone(),
            multisample: Default::default(),
            multiview: None,
        });
        let quad_data = [
            Quad {
                corner: [-1.0, -1.0],
            },
            Quad {
                corner: [1.0, -1.0],
            },
            Quad { corner: [1.0, 1.0] },
            Quad {
                corner: [-1.0, -1.0],
            },
            Quad { corner: [1.0, 1.0] },
            Quad {
                corner: [-1.0, 1.0],
            },
        ];
        let quad = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("star quad"),
            contents: bytemuck::cast_slice(&quad_data),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let instances = star_instances(stars, star_magnitudes, star_colors);
        let star_buffer = instance_buffer(&device, &instances);
        let cube = make_cube_lines(cube_bounds);
        let line_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cube grid and axes"),
            contents: bytemuck::cast_slice(&cube),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let (nebula_group, nebula_texture, nebula_buffer, nebula_count) =
            if let Some((tw, th, pixels, mesh)) = nebula {
                let (tw, th, pixels) =
                    fit_nebula_texture(tw, th, pixels, device.limits().max_texture_dimension_2d)?;
                let texture = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("astronomical image plane"),
                    size: wgpu::Extent3d {
                        width: tw,
                        height: th,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8UnormSrgb,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                queue.write_texture(
                    wgpu::ImageCopyTexture {
                        texture: &texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    pixels.as_ref(),
                    wgpu::ImageDataLayout {
                        offset: 0,
                        bytes_per_row: Some(4 * tw),
                        rows_per_image: Some(th),
                    },
                    wgpu::Extent3d {
                        width: tw,
                        height: th,
                        depth_or_array_layers: 1,
                    },
                );
                let view = texture.create_view(&Default::default());
                let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
                    label: Some("nebula linear sampler"),
                    address_mode_u: wgpu::AddressMode::ClampToEdge,
                    address_mode_v: wgpu::AddressMode::ClampToEdge,
                    mag_filter: wgpu::FilterMode::Linear,
                    min_filter: wgpu::FilterMode::Linear,
                    ..Default::default()
                });
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("nebula texture group"),
                    layout: &texture_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&sampler),
                        },
                    ],
                });
                let verts: Vec<_> = mesh
                    .iter()
                    .map(|(position, uv)| NebulaVertex {
                        position: position.map(|v| v as f32),
                        uv: *uv,
                        opacity: 1.0,
                        axis: -1.0,
                        depth_offset: 0.0,
                    })
                    .collect();
                let b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("nebula plane vertices"),
                    contents: bytemuck::cast_slice(&verts),
                    usage: wgpu::BufferUsages::VERTEX,
                });
                (Some(group), Some(texture), b, verts.len() as u32)
            } else {
                let b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("empty nebula buffer"),
                    contents: bytemuck::bytes_of(&NebulaVertex::zeroed()),
                    usage: wgpu::BufferUsages::VERTEX,
                });
                (None, None, b, 0)
            };
        let (output, depth) = make_targets(&device, width, height, format);
        Ok(Self {
            device,
            queue,
            format,
            uniform_buffer,
            uniform_group,
            star_pipeline,
            star_background_pipeline,
            star_foreground_pipeline,
            nebula_pipeline,
            line_pipeline,
            nebula_group,
            _nebula_texture: nebula_texture,
            quad,
            stars: star_buffer,
            star_count: instances.len() as u32,
            nebula_vertices: nebula_buffer,
            nebula_count,
            volume: None,
            artificial_depth: true,
            dust_volume: false,
            line_count: cube.len() as u32,
            lines: line_buffer,
            width,
            height,
            output,
            depth,
            front: None,
            sky: super::background::Sky::default(),
            background_pipeline,
            texture_layout,
            star_overlay: None,
        })
    }
    /// Build a soft stack of textured slices around the image surface.
    /// A measured thickness is supplied as a fraction of the image height.
    #[cfg(test)]
    pub fn configure_volume(&mut self, mesh: &[([f64; 3], [f32; 2])], thickness_ratio: Option<f64>) {
        self.configure_volume_with_dust(mesh, thickness_ratio, None);
    }

    /// Build three orthogonal stacks of slices through an inclined galaxy.
    /// Slice colours are sampled from the source image at the disk midplane.
    pub fn configure_galaxy(&mut self, aspect: f64, geometry: crate::galaxy_model::DiskGeometry) {
        const SLICES: usize = 48;
        const GRID: usize = 32;
        let extent = [aspect, 1.0, geometry.radius * 1.4];
        let mut vertices = Vec::with_capacity(3 * SLICES * GRID * GRID * 6);
        let mut ranges = [(0, 0, 0); 3];
        for axis in 0..3 {
            let first = vertices.len() as u32;
            let u = (axis + 1) % 3;
            let v = (axis + 2) % 3;
            let step = 2.0 * extent[axis] / SLICES as f64;
            for layer in 0..SLICES {
                let fixed = -extent[axis] + (layer as f64 + 0.5) * step;
                let mut grid = Vec::with_capacity((GRID + 1) * (GRID + 1));
                for j in 0..=GRID { for i in 0..=GRID {
                    let mut p = [0.0; 3];
                    p[axis] = fixed;
                    p[u] = (2.0 * i as f64 / GRID as f64 - 1.0) * extent[u];
                    p[v] = (2.0 * j as f64 / GRID as f64 - 1.0) * extent[v];
                    let xy = geometry.texture_xy(p);
                    let uv = [(0.5 + xy[0] / (2.0*aspect)) as f32, (0.5 - xy[1] / 2.0) as f32];
                    let opacity = (1.0 - (-3.0 * geometry.density(p) * step).exp()) as f32;
                    grid.push(NebulaVertex { position: p.map(|x| x as f32), uv,
                        opacity, axis: axis as f32, depth_offset: 0.0 });
                }}
                for j in 0..GRID { for i in 0..GRID {
                    let a = grid[j*(GRID+1)+i];
                    let b = grid[j*(GRID+1)+i+1];
                    let c = grid[(j+1)*(GRID+1)+i+1];
                    let d = grid[(j+1)*(GRID+1)+i];
                    vertices.extend([a,b,c,a,c,d]);
                }}
            }
            ranges[axis] = (first, (GRID*GRID*6) as u32, SLICES as u32);
        }
        self.nebula_vertices = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("inclined galaxy disk and bulge"), contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        self.volume = Some(VolumeGeometry { center: [0.0; 3],
            axes: [[1.0,0.0,0.0],[0.0,1.0,0.0],[0.0,0.0,1.0]], ranges, image_range: None });
        self.dust_volume = true; // Keep physical model thickness fixed during orbit.
    }

    pub fn configure_volume_with_dust(&mut self, mesh: &[([f64; 3], [f32; 2])], thickness_ratio: Option<f64>,
        dust: Option<&crate::dust_map::DustVolume>) {
        self.dust_volume = dust.is_some();
        let Some((a, _)) = mesh.iter().min_by(|a, b| {
            (a.1[0] + a.1[1]).total_cmp(&(b.1[0] + b.1[1]))
        }) else { return };
        let b = &mesh.iter().max_by(|a, b| (a.1[0] - a.1[1]).total_cmp(&(b.1[0] - b.1[1]))).unwrap().0;
        let c = &mesh.iter().max_by(|a, b| (a.1[1] - a.1[0]).total_cmp(&(b.1[1] - b.1[0]))).unwrap().0;
        let sub = |p: [f64; 3], q: [f64; 3]| std::array::from_fn::<_, 3, _>(|i| p[i] - q[i]);
        let u = sub(*b, *a);
        let v = sub(*c, *a);
        let length = |p: [f64; 3]| p.iter().map(|x| x*x).sum::<f64>().sqrt();
        let cross = [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]];
        let norm = length(cross);
        let height = length(v);
        if !norm.is_finite() || norm <= 0.0 || !height.is_finite() || height <= 0.0 { return; }
        let direction = cross.map(|x| x / norm);
        let center = std::array::from_fn::<_, 3, _>(|i| (b[i] + c[i]) * 0.5);
        let thickness = height * thickness_ratio.filter(|r| r.is_finite() && *r > 0.0).unwrap_or(0.65);
        // The image-aligned panel needs subdivisions for brightness-dependent depth.
        let tessellated: Vec<_> = if mesh.len() == 6 {
            let mut out = Vec::new();
            const N: usize = 32;
            let point = |x: usize, y: usize| {
                let u = x as f64 / N as f64;
                let v = y as f64 / N as f64;
                (std::array::from_fn(|k| a[k] + u*(b[k]-a[k]) + v*(c[k]-a[k])),
                 [u as f32, v as f32])
            };
            for y in 0..N { for x in 0..N {
                let p = point(x,y); let q = point(x+1,y);
                let r = point(x+1,y+1); let s = point(x,y+1);
                out.extend([p,q,r,p,r,s]);
            }}
            out
        } else { mesh.to_vec() };
        let mesh = tessellated.as_slice();
        let t_at = |i: u32| 2.0 * i as f64 / (VOLUME_LAYERS - 1) as f64 - 1.0;
        let weights: Vec<f64> = (0..VOLUME_LAYERS).map(|i| (-3.0 * t_at(i).powi(2)).exp()).collect();
        let sum: f64 = weights.iter().sum();
        let mut vertices = Vec::with_capacity(mesh.len() * VOLUME_LAYERS as usize);
        for i in 0..VOLUME_LAYERS {
            let t = t_at(i);
            let opacity = (1.0 - (-5.0 * weights[i as usize] / sum).exp()) as f32;
            let taper = 1.0;
            for (p, uv) in mesh {
                let position = std::array::from_fn(|k| {
                    (center[k] + (p[k] - center[k]) * taper + direction[k] * t * thickness * 0.5) as f32
                });
                let opacity = dust.map(|d| {
                    let density = d.sample(uv[0], uv[1], ((t + 1.0) * 0.5) as f32);
                    (1.0 - (-5.0 * density / VOLUME_LAYERS as f32).exp()).max(0.0)
                }).unwrap_or(opacity);
                vertices.push(NebulaVertex { position, uv: *uv, opacity, axis: 0.0,
                    depth_offset: (t * thickness * 0.5) as f32 });
            }
        }
        let u_len = length(u);
        let v_len = length(v);
        let axes = [direction, u.map(|x| x / u_len), v.map(|x| x / v_len)];
        let mut ranges = [(0, mesh.len() as u32, VOLUME_LAYERS), (0, 0, 0), (0, 0, 0)];
        // Orthogonal slices keep the volume visible when viewed edge-on.
        // UVs sample the same image through the depth of each cross-section.
        for axis in 1..=2 {
            let first = vertices.len() as u32;
            let extent = if axis == 1 { u_len } else { v_len };
            const DEPTH_STEPS: u32 = 6;
            const ALONG_STEPS: u32 = 12;
            for i in 0..SIDE_LAYERS {
                let fixed = (i as f64 + 0.5) / SIDE_LAYERS as f64;
                let lateral = 1.0 - 0.14 * (2.0 * fixed - 1.0).powi(8);
                for j in 0..DEPTH_STEPS { for h in 0..ALONG_STEPS {
                    let vertex = |along: f64, depth: f64| {
                        let t = 2.0 * depth - 1.0;
                        let (s, r) = if axis == 1 { (fixed, along) } else { (along, fixed) };
                        let taper = 1.0 - 0.14 * t * t;
                        let position = std::array::from_fn(|k| {
                            (center[k] + (s - 0.5) * u[k] * taper
                                + (r - 0.5) * v[k] * taper
                                + direction[k] * t * thickness * 0.5) as f32
                        });
                        let profile = if depth == 0.0 || depth == 1.0 { 0.0 } else { (-3.0 * t*t).exp() };
                        let opacity = ((1.0 - (-5.0 * extent / thickness / SIDE_LAYERS as f64
                            * profile * lateral / 0.51).exp()) as f32).min(0.98);
                        let opacity = dust.map(|d| {
                            let density = d.sample(s as f32, r as f32, depth as f32) as f64;
                            (1.0 - (-5.0 * extent / thickness / SIDE_LAYERS as f64 * density).exp()) as f32
                        }).unwrap_or(opacity);
                        NebulaVertex { position, uv: [s as f32, r as f32], opacity, axis: axis as f32,
                            depth_offset: (t * thickness * 0.5) as f32 }
                    };
                    let d0 = j as f64 / DEPTH_STEPS as f64;
                    let d1 = (j + 1) as f64 / DEPTH_STEPS as f64;
                    let l0 = h as f64 / ALONG_STEPS as f64;
                    let l1 = (h+1) as f64 / ALONG_STEPS as f64;
                    let a = vertex(l0, d0);
                    let b = vertex(l1, d0);
                    let c = vertex(l1, d1);
                    let d = vertex(l0, d1);
                    vertices.extend([a, b, c, a, c, d]);
                }}
            }
            ranges[axis] = (first, DEPTH_STEPS * ALONG_STEPS * 6, SIDE_LAYERS);
        }
        // Keep the original surface available for a sharp, continuous near-front view.
        // It is composited over the volume near the observation direction,
        // including when a dust map supplies the depth distribution.
        let image_range = (vertices.len() as u32, mesh.len() as u32);
        vertices.extend(mesh.iter().map(|(p, uv)| NebulaVertex {
            position: p.map(|x| x as f32), uv: *uv, opacity: 1.0, axis: -2.0, depth_offset: 0.0,
        }));
        self.nebula_vertices = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("soft nebula volume slices"), contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        self.nebula_count = mesh.len() as u32;
        self.volume = Some(VolumeGeometry { center, axes, ranges,
            image_range: Some(image_range) });
    }
    pub fn set_artificial_depth(&mut self, enabled: bool) {
        self.artificial_depth = enabled;
    }
    pub fn configure_display(&mut self, front: Option<&super::FrontGeometry>,
        magnitudes: &[Option<f64>], colors: &[Option<f64>], sky: super::background::Sky,
        image_stars: bool) {
        self.sky = sky;
        self.front = front.map(|front| {
            let positions: Vec<_> = front.stars.iter().map(|p| {
                if image_stars && p[0].abs() <= front.aspect && p[1].abs() <= 1.0 {
                    [1e9, 1e9, p[2]]
                } else { *p }
            }).collect();
            let stars = instance_buffer(&self.device, &star_instances(&positions, magnitudes, colors));
            let vertices: Vec<_> = front.mesh.iter().map(|(p, uv)| NebulaVertex {
                position: p.map(|v| v as f32), uv: *uv, opacity: 1.0, axis: -1.0, depth_offset: 0.0,
            }).collect();
            let nebula = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("image aligned nebula"), contents: bytemuck::cast_slice(&vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let lines = front_grid(front.aspect);
            let grid = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("image aligned grid"), contents: bytemuck::cast_slice(&lines),
                usage: wgpu::BufferUsages::VERTEX,
            });
            FrontBuffers { stars, nebula, nebula_count: vertices.len() as u32, aspect: front.aspect,
                grid, grid_count: lines.len() as u32 }
        });
    }
    /// Measure radial profiles from the source image and use their distribution
    /// for catalogue stars outside the photographed field.
    pub fn configure_measured_stars(&mut self, front: &super::FrontGeometry, orbit: &[[f64; 3]],
        magnitudes: &[Option<f64>], width: u32, height: u32, rgba: &[u8], image_stars: bool) {
        if width < 4 || height < 4 || rgba.len() != width as usize * height as usize * 4 { return; }
        let pixel = |x: f64, y: f64| -> [f32; 3] {
            let x = x.round().clamp(0.0, width as f64 - 1.0) as usize;
            let y = y.round().clamp(0.0, height as f64 - 1.0) as usize;
            let i = (y * width as usize + x) * 4;
            [rgba[i], rgba[i+1], rgba[i+2]].map(|v| v as f32 / 255.0)
        };
        let lum = |p: [f32; 3]| 0.2126*p[0] + 0.7152*p[1] + 0.0722*p[2];
        let linear = |v: f32| if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) };
        let mut measured = vec![None; front.stars.len()];
        for (i, p) in front.stars.iter().enumerate() {
            let x = (p[0] / front.aspect + 1.0) * width as f64 * 0.5 - 0.5;
            let y = (1.0 - p[1]) * height as f64 * 0.5 - 0.5;
            if x < 16.0 || y < 16.0 || x >= width as f64 - 16.0 || y >= height as f64 - 16.0 { continue; }
            let ring = |r: f64| -> [f32; 3] {
                let mut channels = [Vec::new(), Vec::new(), Vec::new()];
                for k in 0..12 {
                    let a = k as f64 * std::f64::consts::TAU / 12.0;
                    let v = pixel(x + r*a.cos(), y + r*a.sin());
                    for c in 0..3 { channels[c].push(v[c]); }
                }
                channels.map(|mut c| { c.sort_by(f32::total_cmp); c[6] })
            };
            let bg = ring(15.0);
            let core = pixel(x, y);
            let peak = lum(core) - lum(bg);
            if peak < 0.025 { continue; }
            let mut half_radius = 1.0;
            for r in 1..=6 {
                if lum(ring(r as f64)) - lum(bg) < peak * 0.5 {
                    half_radius = r as f64;
                    break;
                }
            }
            let radius = (2.1 * half_radius).clamp(1.5, 7.0);
            let mut profile = [1.0; 4];
            let linear_lum = |p: [f32; 3]| lum(p.map(linear));
            let linear_peak = (linear_lum(core) - linear_lum(bg)).max(1e-6);
            for j in 1..4 {
                profile[j] = ((linear_lum(ring(radius * j as f64 / 3.0)) - linear_lum(bg))
                    / linear_peak).clamp(0.0, 1.0);
                profile[j] = profile[j].min(profile[j-1]);
            }
            profile[3] = 0.0;
            let excess = std::array::from_fn::<_, 3, _>(|c| (linear(core[c]) - linear(bg[c])).max(0.0));
            measured[i] = Some((-(radius as f32 / height as f32),
                [excess[0], excess[1], excess[2], 1.0], profile));
        }
        let mut available: Vec<_> = measured.iter().enumerate().filter_map(|(i, v)| v.map(|v| (i, v))).collect();
        if available.is_empty() { return; }
        let magnitude = |i: usize| magnitudes.get(i).copied().flatten().unwrap_or(15.0);
        available.sort_by(|a, b| magnitude(a.0).total_cmp(&magnitude(b.0)));
        let appearance = |i: usize| {
            measured[i].unwrap_or_else(|| {
                let at = available.partition_point(|a| magnitude(a.0) < magnitude(i));
                let start = at.saturating_sub(6).min(available.len().saturating_sub(12));
                available[start + i.wrapping_mul(2654435761usize) % (available.len() - start).min(12)].1
            })
        };
        let build = |positions: &[[f64; 3]]| -> Vec<StarInstance> {
            positions.iter().enumerate().map(|(i, p)| {
                let (size, color, profile) = appearance(i);
                StarInstance { position: p.map(|x| x as f32), size, color, profile }
            }).collect()
        };
        if orbit.len() == front.stars.len() {
            self.stars = instance_buffer(&self.device, &build(orbit));
            if let Some(buffers) = &mut self.front {
                let mut positions = front.stars.clone();
                if image_stars {
                    for p in &mut positions {
                        if p[0].abs() <= front.aspect && p[1].abs() <= 1.0 { p[0] = 1e9; }
                    }
                }
                buffers.stars = instance_buffer(&self.device, &build(&positions));
            }
        }
    }
    pub fn configure_star_overlay(&mut self, width: u32, height: u32, pixels: &[u8]) -> Result<(), RendererError> {
        let (width, height, pixels) = fit_nebula_texture(
            width, height, pixels, self.device.limits().max_texture_dimension_2d)?;
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("registered image stars"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.queue.write_texture(
            wgpu::ImageCopyTexture { texture: &texture, mip_level: 0,
                origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            pixels.as_ref(),
            wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(width * 4), rows_per_image: Some(height) },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        let view = texture.create_view(&Default::default());
        let sampler = self.device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("registered stars group"), layout: &self.texture_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&sampler) },
            ],
        });
        self.star_overlay = Some((texture, group));
        Ok(())
    }
    pub fn render(
        &mut self,
        camera: &Camera,
        settings: RenderSettings,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, RendererError> {
        if width == 0 || height == 0
            || width > self.device.limits().max_texture_dimension_2d
            || height > self.device.limits().max_texture_dimension_2d
        {
            return Err(RendererError::InvalidSize);
        }
        if width != self.width || height != self.height {
            let (o, d) = make_targets(&self.device, width, height, self.format);
            self.output = o;
            self.depth = d;
            self.width = width;
            self.height = height;
        }
        let near = (camera.distance * 0.0001).max(1e-9);
        let front = self.front.as_ref().filter(|_| camera.front);
        let vp = if camera.flight {
            camera.view_projection(width as f64 / height as f64, camera.fov_y, 0.005, 1000.0)
        } else if let Some(front) = front {
            camera.front_projection(width as f64 / height as f64, front.aspect)
        } else if let Some(image) = &self.front {
            camera.image_orbit_projection(width as f64 / height as f64, image.aspect)
        } else { camera.view_projection(
            width as f64 / height as f64,
            camera.fov_y,
            near,
            (camera.distance * 1000.0).max(near * 2.0),
        ) };
        let facing = self.volume.as_ref().map(|volume| {
            let eye = camera.position();
            let eye = [eye.x, eye.y, eye.z];
            if camera.flight {
                let forward = camera.basis().2;
                let facing = [-forward.x, -forward.y, -forward.z];
                volume.axes.map(|axis| (0..3).map(|i| facing[i] * axis[i]).sum::<f64>())
            } else {
                volume.axes.map(|axis| {
                    (0..3).map(|i| (eye[i] - volume.center[i]) * axis[i]).sum::<f64>()
                })
            }
        }).unwrap_or([0.0; 3]);
        let length = facing.iter().map(|x| x*x).sum::<f64>().sqrt().max(1e-12);
        let raw = facing.map(|x| (x.abs() / length).powi(12));
        let total = raw.iter().sum::<f64>().max(1e-12);
        let mut volume_weights = [0.0; 4];
        for i in 0..3 {
            let cosine = facing[i].abs() / length;
            volume_weights[i] = (raw[i] / total / cosine.max(0.35)) as f32;
        }
        // Near the observation direction, keep fine image detail aligned.
        // Full depth is restored as the viewer turns sideways or enters flight.
        let cosine = facing[0].abs() / length;
        let sin2 = (1.0 - cosine * cosine).clamp(0.0, 1.0);
        volume_weights[3] = if camera.flight || self.dust_volume { 1.0 } else { (0.025 + 0.975 * sin2 * sin2) as f32 };
        // The observed image is best constrained along its normal. Fade its
        // sharp surface into the inferred volume as the viewing angle grows.
        let image_blend = self.volume.as_ref().filter(|v| v.image_range.is_some())
            .filter(|_| self.front.is_some() && !camera.flight)
            .map(|v| {
                let forward = camera.basis().2;
                let cosine = (forward.x * v.axes[0][0] + forward.y * v.axes[0][1]
                    + forward.z * v.axes[0][2]).abs().clamp(0.0, 1.0);
                let angle = cosine.acos().to_degrees();
                let t = ((angle - 8.0) / 32.0).clamp(0.0, 1.0);
                (1.0 - t*t*(3.0 - 2.0*t)) as f32
            }).unwrap_or(0.0);
        self.queue.write_buffer(
            &self.uniform_buffer,
            0,
            bytemuck::bytes_of(&Uniform {
                view_proj: vp,
                viewport: [width as f32, height as f32],
                padding: [self.front.as_ref().map(|f| {
                    let aspect = width as f64 / height as f64;
                    let zoom = if camera.front { camera.front_zoom } else if camera.flight { 1.0 } else { 4.0 / camera.distance };
                    (0.9 * (aspect / f.aspect).min(1.0) * zoom) as f32
                }).unwrap_or(1.0), image_blend],
                sky: self.sky.rgba,
                sky_noise: self.sky.noise,
                volume_weights,
                depth_direction: self.volume.as_ref().map(|v| [
                    v.axes[0][0] as f32, v.axes[0][1] as f32, v.axes[0][2] as f32,
                    if self.artificial_depth && !self.dust_volume { 1.0 } else { 0.0 },
                ]).unwrap_or([0.0; 4]),
                star_plane: self.volume.as_ref().map(|v| {
                    let sign = if facing[0] >= 0.0 { 1.0 } else { -1.0 };
                    let n = v.axes[0].map(|x| x * sign);
                    [n[0] as f32, n[1] as f32, n[2] as f32,
                     (0..3).map(|i| n[i] * v.center[i]).sum::<f64>() as f32]
                }).unwrap_or([0.0; 4]),
            }),
        );
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("scene frame encoder"),
            });
        let view = self.output.create_view(&Default::default());
        let depth = self.depth.create_view(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("astronomical scene pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.0006,
                            g: 0.0011,
                            b: 0.0027,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &self.uniform_group, &[]);
            pass.set_pipeline(&self.background_pipeline);
            pass.draw(0..3, 0..1);
            if settings.show_grid {
                pass.set_pipeline(&self.line_pipeline);
                let (buffer, count) = front.map(|f| (&f.grid, f.grid_count))
                    .unwrap_or((&self.lines, self.line_count));
                pass.set_vertex_buffer(0, buffer.slice(..));
                pass.draw(0..count, 0..1);
            }
            // Write stellar depths before compositing the translucent volume.
            let volume_stars = front.is_none() && self.volume.is_some();
            if volume_stars && settings.show_stars && self.star_count > 0 {
                pass.set_pipeline(&self.star_background_pipeline);
                pass.set_vertex_buffer(0, self.quad.slice(..));
                pass.set_vertex_buffer(1, self.stars.slice(..));
                pass.draw(0..6, 0..self.star_count);
            }
            if settings.show_nebula {
                if let Some(group) = &self.nebula_group {
                    pass.set_pipeline(&self.nebula_pipeline);
                    pass.set_bind_group(1, group, &[]);
                    let (buffer, count) = front.map(|f| (&f.nebula, f.nebula_count))
                        .unwrap_or((&self.nebula_vertices, self.nebula_count));
                    pass.set_vertex_buffer(0, buffer.slice(..));
                    if let Some(volume) = self.volume.as_ref().filter(|_| front.is_none()) {
                        for axis in 0..3 {
                            if volume_weights[axis] < 0.001 { continue; }
                            let (first, stride, layers) = volume.ranges[axis];
                            for k in 0..layers {
                                let layer = if facing[axis] >= 0.0 { k } else { layers - 1 - k };
                                let start = first + layer * stride;
                                pass.draw(start..start + stride, 0..1);
                            }
                        }
                        if image_blend > 0.0 {
                            if let Some((first, count)) = volume.image_range {
                                pass.draw(first..first + count, 0..1);
                            }
                        }
                    } else {
                        pass.draw(0..count, 0..1);
                    }
                }
            }
            if settings.show_stars {
                if let (Some(front), Some((_, group))) = (front, &self.star_overlay) {
                    pass.set_pipeline(&self.nebula_pipeline);
                    pass.set_bind_group(1, group, &[]);
                    pass.set_vertex_buffer(0, front.nebula.slice(..));
                    pass.draw(0..front.nebula_count, 0..1);
                }
            }
            if volume_stars && settings.show_stars && self.star_count > 0 {
                pass.set_pipeline(&self.star_foreground_pipeline);
                pass.set_vertex_buffer(0, self.quad.slice(..));
                pass.set_vertex_buffer(1, self.stars.slice(..));
                pass.draw(0..6, 0..self.star_count);
            }
            if settings.show_stars && self.star_count > 0 && !volume_stars {
                pass.set_pipeline(&self.star_pipeline);
                pass.set_vertex_buffer(0, self.quad.slice(..));
                let stars = front.map(|f| &f.stars).unwrap_or(&self.stars);
                pass.set_vertex_buffer(1, stars.slice(..));
                pass.draw(0..6, 0..self.star_count);
            }
        }
        let padded = align(width * 4, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame readback"),
            size: (padded * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::ImageCopyTexture {
                texture: &self.output,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::ImageCopyBuffer {
                buffer: &buffer,
                layout: wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));
        let slice = buffer.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| RendererError::Readback(e.to_string()))?
            .map_err(|e| RendererError::Readback(e.to_string()))?;
        let mapped = slice.get_mapped_range();
        let mut bytes = Vec::with_capacity((width * height * 4) as usize);
        for row in mapped.chunks(padded as usize).take(height as usize) {
            bytes.extend_from_slice(&row[..(width * 4) as usize]);
        }
        drop(mapped);
        buffer.unmap();
        Ok(bytes)
    }
}
fn align(n: u32, a: u32) -> u32 {
    n.div_ceil(a) * a
}
fn make_targets(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> (wgpu::Texture, wgpu::Texture) {
    let out = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("3D output"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let depth = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("3D depth"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    (out, depth)
}
fn bp_rp_color(c: f64) -> [f32; 3] {
    let t = ((c + 0.5) / 3.5).clamp(0.0, 1.0) as f32;
    if t < 0.5 {
        let q = t * 2.0;
        [0.55 + 0.45 * q, 0.72 + 0.28 * q, 1.0]
    } else {
        let q = (t - 0.5) * 2.0;
        [1.0, 1.0 - 0.30 * q, 1.0 - 0.62 * q]
    }
}
fn front_grid(aspect: f64) -> Vec<LineVertex> {
    let a = aspect as f32 * 2.0;
    let mut lines = Vec::new();
    let mut line = |p: [f32; 3], q: [f32; 3]| {
        for position in [p, q] {
            lines.push(LineVertex { position, color: [0.20, 0.27, 0.39, 0.18] });
        }
    };
    let z = 0.99995;
    for i in -4..=4 {
        let y = i as f32 * 0.5;
        let x = y * aspect as f32;
        line([-a, y, z], [a, y, z]);
        line([x, -2.0, z], [x, 2.0, z]);
    }
    lines
}
fn make_cube_lines(bounds: [[f64; 3]; 2]) -> Vec<LineVertex> {
    let lo = bounds[0];
    let hi = bounds[1];
    let mut v = Vec::new();
    let add = |out: &mut Vec<LineVertex>, a: [f64; 3], b: [f64; 3], color: [f32; 4]| {
        out.push(LineVertex {
            position: a.map(|x| x as f32),
            color,
        });
        out.push(LineVertex {
            position: b.map(|x| x as f32),
            color,
        });
    };
    for i in 0..8 {
        let p = [
            if i & 1 == 0 { lo[0] } else { hi[0] },
            if i & 2 == 0 { lo[1] } else { hi[1] },
            if i & 4 == 0 { lo[2] } else { hi[2] },
        ];
        for bit in [1u32, 2, 4] {
            if i & bit == 0 {
                let mut q = p;
                q[bit.trailing_zeros() as usize] = hi[bit.trailing_zeros() as usize];
                add(&mut v, p, q, [0.35, 0.43, 0.58, 0.72]);
            }
        }
    }
    let n = 4;
    for axis in 0..3 {
        let u=(axis+1)%3;let w=(axis+2)%3;
        for i in 1..n { for j in 1..n {
            let mut a=lo;let mut b=lo;
            a[u]=lo[u]+(hi[u]-lo[u])*i as f64/n as f64;b[u]=a[u];
            a[w]=lo[w]+(hi[w]-lo[w])*j as f64/n as f64;b[w]=a[w];
            b[axis]=hi[axis];
            add(&mut v,a,b,[0.20,0.27,0.39,0.12]);
        }}
    }
    let center = [
        (lo[0] + hi[0]) * 0.5,
        (lo[1] + hi[1]) * 0.5,
        (lo[2] + hi[2]) * 0.5,
    ];
    for axis in 0..3 {
        let mut a = center;
        let mut b = center;
        a[axis] = lo[axis];
        b[axis] = hi[axis];
        let color = match axis {
            0 => [0.9, 0.25, 0.25, 0.9],
            1 => [0.3, 0.85, 0.45, 0.9],
            _ => [0.3, 0.55, 1.0, 0.9],
        };
        add(&mut v, a, b, color);
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    // Some EGL backends cannot initialize multiple headless displays at once.
    static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Optional visual inspection using a matching original/starless pair.
    #[test]
    #[ignore]
    fn export_visual_review() {
        let _gpu = GPU_TEST_LOCK.lock().unwrap();
        let original = image::open(std::env::var("DSOPUS_REVIEW_ORIGINAL").unwrap()).unwrap().to_rgba8();
        let starless = image::open(std::env::var("DSOPUS_REVIEW_STARLESS").unwrap()).unwrap().to_rgba8();
        assert_eq!(original.dimensions(), starless.dimensions());
        let (w,h) = original.dimensions();
        let aspect = w as f64 / h as f64;
        let mut peaks = Vec::new();
        let signal = |x: u32, y: u32| -> f32 {
            let a = original.get_pixel(x,y).0;
            let b = starless.get_pixel(x,y).0;
            (0..3).map(|c| (a[c] as f32 - b[c] as f32).max(0.0)).sum::<f32>() / 765.0
        };
        for y in 17..h-17 { for x in 17..w-17 {
            let s = signal(x,y);
            if s > 0.07 && (-1_i32..=1).all(|dy| (-1_i32..=1).all(|dx|
                signal((x as i32+dx) as u32,(y as i32+dy) as u32) <= s)) {
                peaks.push((x,y,s));
            }
        }}
        peaks.sort_by(|a,b| b.2.total_cmp(&a.2));
        peaks.truncate(4000);
        assert!(!peaks.is_empty());
        let mut stars = Vec::new();
        let mut mags = Vec::new();
        for &(x,y,s) in &peaks {
            let depth = 0.1 + 0.8 * ((x.wrapping_mul(137) ^ y.wrapping_mul(79)) % 997) as f64 / 997.0;
            let p = super::super::image_front_position([x as f64,y as f64],w as f64,h as f64,depth);
            // Diagnostic catalogue covering the surrounding field as well.
            for dy in -1..=1 { for dx in -1..=1 {
                stars.push([p[0] + dx as f64 * 2.0 * aspect, p[1] + dy as f64 * 2.0, depth]);
                mags.push(Some(15.0 - 4.0 * s as f64));
            }}
        }
        let quad = |z: f64| vec![
            ([-aspect,1.0,z],[0.0,0.0]),([aspect,1.0,z],[1.0,0.0]),
            ([aspect,-1.0,z],[1.0,1.0]),([-aspect,1.0,z],[0.0,0.0]),
            ([aspect,-1.0,z],[1.0,1.0]),([-aspect,-1.0,z],[0.0,1.0])];
        let front = super::super::FrontGeometry { stars: stars.clone(), mesh: quad(0.9999), aspect };
        let orbit: Vec<_> = stars.iter().map(|p| [p[0],p[1],(0.5-p[2])*1.5]).collect();
        let mesh = quad(0.0);
        let colors = vec![None; stars.len()];
        let mut gpu = GpuRenderer::new(1200,800,&orbit,&mags,&colors,
            Some((w,h,starless.as_raw(),&mesh)),[[-aspect,-1.0,-1.0],[aspect,1.0,1.0]]).unwrap();
        let (_, sky) = super::super::background::prepare(w,h,original.as_raw());
        gpu.configure_volume(&mesh,None);
        gpu.configure_display(Some(&front),&mags,&colors,sky,true);
        gpu.configure_measured_stars(&front,&orbit,&mags,w,h,original.as_raw(),true);
        let overlay = super::super::background::star_overlay(original.as_raw(),starless.as_raw(),0.0).unwrap();
        gpu.configure_star_overlay(w,h,&overlay).unwrap();
        let dir = std::path::PathBuf::from(std::env::var("DSOPUS_REVIEW_DIR").unwrap());
        std::fs::create_dir_all(&dir).unwrap();
        let mut cam = Camera::new(super::super::camera::Vec3::ZERO,4.0,0.04,400.0);
        cam.front = true;
        cam.front_zoom = 0.75;
        let mut save = |name: &str, cam: &Camera| {
            let mut frame = gpu.render(cam,RenderSettings::default(),1200,800).unwrap();
            for p in frame.chunks_exact_mut(4) { p.swap(0,2); }
            image::RgbaImage::from_raw(1200,800,frame).unwrap().save(dir.join(name)).unwrap();
        };
        save("front.png",&cam);
        cam.front = false;
        cam.yaw = 0.35;
        save("orbit.png",&cam);
        cam.enter_flight();
        cam.fly(0.0,0.0,2.4);
        save("flight.png",&cam);
        original.save(dir.join("source.png")).unwrap();
    }

    #[test]
    fn galaxy_disk_renders_from_the_side() {
        let _gpu = GPU_TEST_LOCK.lock().unwrap();
        let mesh = vec![
            ([-1.0,1.0,0.0],[0.0,0.0]), ([1.0,1.0,0.0],[1.0,0.0]),
            ([1.0,-1.0,0.0],[1.0,1.0]), ([-1.0,1.0,0.0],[0.0,0.0]),
            ([1.0,-1.0,0.0],[1.0,1.0]), ([-1.0,-1.0,0.0],[0.0,1.0]),
        ];
        let mut renderer = match GpuRenderer::new(
            96, 96, &[], &[], &[], Some((1,1,&[210,80,60,255],&mesh)), [[-1.0;3],[1.0;3]]
        ) {
            Ok(renderer) => renderer,
            Err(RendererError::NoAdapter) => return,
            Err(error) => panic!("GPU renderer initialization failed: {error}"),
        };
        let front = super::super::FrontGeometry { stars: vec![], mesh, aspect: 1.0 };
        renderer.configure_display(Some(&front), &[], &[], Default::default(), false);
        renderer.configure_galaxy(1.0, crate::galaxy_model::DiskGeometry {
            center: [0.0,0.0], major: [1.0,0.0], inclination: 0.0,
            radius: 0.8, thickness: 0.08, bulge: 0.2,
        });
        let mut camera = Camera::new(super::super::camera::Vec3::ZERO,4.0,0.1,100.0);
        camera.yaw = std::f64::consts::FRAC_PI_2;
        let side = renderer.render(&camera,RenderSettings::default(),96,96).unwrap();
        assert!(side.chunks_exact(4).filter(|p| p[2] > 80 && p[2] > p[0]).count() > 15);
    }

    #[test]
    fn small_orbit_preserves_observed_image_detail() {
        let _gpu = GPU_TEST_LOCK.lock().unwrap();
        let mesh = vec![
            ([-1.0,1.0,0.0],[0.0,0.0]), ([1.0,1.0,0.0],[1.0,0.0]),
            ([1.0,-1.0,0.0],[1.0,1.0]), ([-1.0,1.0,0.0],[0.0,0.0]),
            ([1.0,-1.0,0.0],[1.0,1.0]), ([-1.0,-1.0,0.0],[0.0,1.0]),
        ];
        let pixels: Vec<u8> = (0..64*64).flat_map(|i| {
            if (i % 64 / 3 + i / 64 / 3) % 2 == 0 { [180,70,50,255] }
            else { [40,20,15,255] }
        }).collect();
        let mut renderer = match GpuRenderer::new(96,96,&[],&[],&[],Some((64,64,&pixels,&mesh)),
            [[-1.0;3],[1.0;3]]) {
            Ok(r) => r, Err(RendererError::NoAdapter) => return,
            Err(e) => panic!("GPU renderer initialization failed: {e}"),
        };
        let front = super::super::FrontGeometry { stars: vec![], mesh: mesh.clone(), aspect: 1.0 };
        renderer.configure_display(Some(&front), &[], &[], Default::default(), false);
        let mut camera = Camera::new(super::super::camera::Vec3::ZERO,4.0,0.1,100.0);
        camera.yaw = 0.12;
        let flat = renderer.render(&camera,RenderSettings::default(),96,96).unwrap();
        renderer.configure_volume(&mesh,Some(0.65));
        let orbit = renderer.render(&camera,RenderSettings::default(),96,96).unwrap();
        let dust = crate::dust_map::DustVolume::test_uniform();
        renderer.configure_volume_with_dust(&mesh, Some(0.65), Some(&dust));
        let dust_orbit = renderer.render(&camera,RenderSettings::default(),96,96).unwrap();
        for frame in [&orbit, &dust_orbit] {
            for y in 20..76 { for x in 20..76 {
                let i = (y*96+x)*4;
                for c in 0..3 {
                    assert!((flat[i+c] as i16 - frame[i+c] as i16).abs() <= 2,
                        "detail changed at ({x}, {y})");
                }
            }}
        }
    }

    #[test]
    fn volume_is_visible_edge_on_and_keeps_front_geometry() {
        let _gpu = GPU_TEST_LOCK.lock().unwrap();
        let mesh = vec![
            ([-1.0, 1.0, 0.0], [0.0, 0.0]), ([1.0, 1.0, 0.0], [1.0, 0.0]),
            ([1.0, -1.0, 0.0], [1.0, 1.0]), ([-1.0, 1.0, 0.0], [0.0, 0.0]),
            ([1.0, -1.0, 0.0], [1.0, 1.0]), ([-1.0, -1.0, 0.0], [0.0, 1.0]),
        ];
        let mut renderer = match GpuRenderer::new(
            96, 96, &[], &[], &[], Some((1, 1, &[210, 80, 60, 255], &mesh)),
            [[-1.0; 3], [1.0; 3]],
        ) {
            Ok(renderer) => renderer,
            Err(RendererError::NoAdapter) => return,
            Err(error) => panic!("GPU renderer initialization failed: {error}"),
        };
        let front = super::super::FrontGeometry {
            stars: vec![], mesh: mesh.clone(), aspect: 1.0,
        };
        renderer.configure_display(Some(&front), &[], &[], Default::default(), false);
        let mut camera = Camera::new(super::super::camera::Vec3::ZERO, 4.0, 0.1, 100.0);
        camera.front = true;
        let before = renderer.render(&camera, RenderSettings::default(), 96, 96).unwrap();
        renderer.configure_volume(&mesh, Some(0.65));
        let after = renderer.render(&camera, RenderSettings::default(), 96, 96).unwrap();
        assert_eq!(before, after);
        camera.front = false;
        camera.yaw = std::f64::consts::FRAC_PI_2;
        camera.pitch = 0.0;
        let side = renderer.render(&camera, RenderSettings::default(), 96, 96).unwrap();
        assert!(side.chunks_exact(4).filter(|p| p[2] > 80 && p[2] > p[0]).count() > 30);
    }

    #[test]
    fn front_star_overlay_reconstructs_source_color() {
        let _gpu = GPU_TEST_LOCK.lock().unwrap();
        let mesh = vec![
            ([-1.0, 1.0, 0.9999], [0.0, 0.0]), ([1.0, 1.0, 0.9999], [1.0, 0.0]),
            ([1.0, -1.0, 0.9999], [1.0, 1.0]), ([-1.0, 1.0, 0.9999], [0.0, 0.0]),
            ([1.0, -1.0, 0.9999], [1.0, 1.0]), ([-1.0, -1.0, 0.9999], [0.0, 1.0]),
        ];
        let base = [40, 50, 60, 255];
        let original = [200, 190, 180, 255];
        let mut renderer = match GpuRenderer::new(
            64, 64, &[], &[], &[], Some((1, 1, &base, &mesh)), [[-1.0; 3], [1.0; 3]],
        ) {
            Ok(renderer) => renderer,
            Err(RendererError::NoAdapter) => return,
            Err(error) => panic!("GPU renderer initialization failed: {error}"),
        };
        let front = super::super::FrontGeometry { stars: vec![], mesh, aspect: 1.0 };
        renderer.configure_display(Some(&front), &[], &[], Default::default(), true);
        let overlay = super::super::background::star_overlay(&original, &base, 0.0).unwrap();
        renderer.configure_star_overlay(1, 1, &overlay).unwrap();
        let mut camera = Camera::new(super::super::camera::Vec3::ZERO, 4.0, 0.1, 100.0);
        camera.front = true;
        let frame = renderer.render(&camera, RenderSettings::default(), 64, 64).unwrap();
        let p = &frame[(32 * 64 + 32) * 4..][..4];
        for (actual, expected) in p[..3].iter().zip([180_u8, 190, 200]) {
            assert!((*actual as i16 - expected as i16).abs() <= 3, "reconstructed pixel: {p:?}");
        }
    }

    #[test]
    fn front_view_places_stars_at_image_coordinates_over_matching_sky() {
        let _gpu = GPU_TEST_LOCK.lock().unwrap();
        let mut renderer = match GpuRenderer::new(
            100, 100, &[[0.0; 3]; 2], &[Some(0.0); 2], &[None; 2], None,
            [[-1.0; 3], [1.0; 3]],
        ) {
            Ok(renderer) => renderer,
            Err(RendererError::NoAdapter) => return,
            Err(error) => panic!("GPU renderer initialization failed: {error}"),
        };
        let front = super::super::FrontGeometry {
            stars: vec![[0.5, 0.5, 0.1], [-0.5, -0.5, 0.9]],
            mesh: vec![([-1.0, 1.0, 0.9999], [0.0, 0.0]); 3],
            aspect: 1.0,
        };
        let sky = super::super::background::Sky {
            rgba: [0.1, 0.2, 0.3, 0.0], ..Default::default()
        };
        renderer.configure_display(Some(&front), &[Some(0.0); 2], &[None; 2], sky, false);
        let mut camera = Camera::new(super::super::camera::Vec3::ZERO, 4.0, 0.1, 100.0);
        camera.front = true;
        let frame = renderer.render(&camera, RenderSettings::default(), 100, 100).unwrap();
        let pixel = |x: usize, y: usize| &frame[(y * 100 + x) * 4..][..4];
        let corner = pixel(0, 0);
        assert!((73..=80).contains(&corner[0]) && (48..=54).contains(&corner[1])
            && (23..=29).contains(&corner[2]), "sky color: {corner:?}");
        for (x, y) in [(72, 27), (27, 72)] {
            assert!((y-3..=y+3).any(|yy| (x-3..=x+3).any(|xx| pixel(xx, yy)[2] > 180)),
                "missing star at {x}, {y}");
        }
    }

    #[test]
    fn nebula_texture_preserves_display_color() {
        let _gpu = GPU_TEST_LOCK.lock().unwrap();
        let mesh = [
            ([-1.0, -1.0, 0.0], [0.0, 0.0]),
            ([1.0, -1.0, 0.0], [1.0, 0.0]),
            ([1.0, 1.0, 0.0], [1.0, 1.0]),
            ([-1.0, -1.0, 0.0], [0.0, 0.0]),
            ([1.0, 1.0, 0.0], [1.0, 1.0]),
            ([-1.0, 1.0, 0.0], [0.0, 1.0]),
        ];
        let mut renderer = match GpuRenderer::new(
            64, 64, &[], &[], &[], Some((1, 1, &[128, 0, 0, 255], &mesh)),
            [[-1.0; 3], [1.0; 3]],
        ) {
            Ok(renderer) => renderer,
            Err(RendererError::NoAdapter) => return,
            Err(error) => panic!("GPU renderer initialization failed: {error}"),
        };
        let camera = Camera::new(super::super::camera::Vec3::ZERO, 4.0, 0.1, 100.0);
        let frame = renderer.render(&camera, RenderSettings::default(), 64, 64).unwrap();
        let center = &frame[(32 * 64 + 32) * 4..][..4];
        assert!(center[0] < 5 && center[1] < 5 && (120..=135).contains(&center[2]),
            "expected sRGB red in BGRA framebuffer, got {center:?}");
    }

    #[test]
    fn stars_and_nebula_are_visible_in_rendered_frame() {
        let _gpu = GPU_TEST_LOCK.lock().unwrap();
        let mesh = [
            ([-1.0, -1.0, 0.0], [0.0, 0.0]),
            ([1.0, -1.0, 0.0], [1.0, 0.0]),
            ([1.0, 1.0, 0.0], [1.0, 1.0]),
            ([-1.0, -1.0, 0.0], [0.0, 0.0]),
            ([1.0, 1.0, 0.0], [1.0, 1.0]),
            ([-1.0, 1.0, 0.0], [0.0, 1.0]),
        ];
        let mut renderer = match GpuRenderer::new(
            64, 64, &[[0.0, 0.0, 0.5]], &[Some(0.0)], &[None],
            Some((1, 1, &[255; 4], &mesh)), [[-1.0; 3], [1.0; 3]],
        ) {
            Ok(renderer) => renderer,
            Err(RendererError::NoAdapter) => return,
            Err(error) => panic!("GPU renderer initialization failed: {error}"),
        };
        let camera = Camera::new(super::super::camera::Vec3::ZERO, 4.0, 0.1, 100.0);
        for (stars, nebula) in [(true, false), (false, true)] {
            let frame = renderer.render(&camera, RenderSettings {
                show_stars: stars, show_nebula: nebula, show_grid: false,
            }, 64, 64).unwrap();
            assert!(frame.chunks_exact(4).any(|p| p[0] > 100 && p[1] > 100 && p[2] > 100),
                "scene geometry was clipped: stars={stars}, nebula={nebula}");
        }
    }

    #[test]
    fn fits_large_images_without_changing_uv_extent() {
        let pixels = vec![127; 3798 * 2112 * 4];
        let (w, h, fitted) = fit_nebula_texture(3798, 2112, &pixels, 2048).unwrap();
        assert_eq!((w, h), (2048, 1138));
        assert_eq!(fitted.len(), w as usize * h as usize * 4);
        assert!(fitted.iter().all(|&v| v == 127));
        let (_, _, unchanged) = fit_nebula_texture(3798, 2112, &pixels, 8192).unwrap();
        assert!(matches!(unchanged, Cow::Borrowed(_)));
        assert!(fit_nebula_texture(2, 2, &[0; 3], 2048).is_err());
        assert!(fit_nebula_texture(2, 2, &[0; 16], 0).is_err());
    }

    #[test]
    fn oversized_nebula_texture_renders() {
        let _gpu = GPU_TEST_LOCK.lock().unwrap();
        let pixels = vec![255; 3798 * 2 * 4];
        let mesh = [
            ([-1.0, -1.0, 0.0], [0.0, 0.0]),
            ([1.0, -1.0, 0.0], [1.0, 0.0]),
            ([0.0, 1.0, 0.0], [0.5, 1.0]),
        ];
        match GpuRenderer::new(
            64, 64, &[], &[], &[], Some((3798, 2, &pixels, &mesh)),
            [[-1.0; 3], [1.0; 3]],
        ) {
            Ok(_) | Err(RendererError::NoAdapter) => (),
            Err(error) => panic!("Nebula texture initialization failed: {error}"),
        }
    }

    #[test]
    fn grid_pipeline_renders_with_the_depth_attachment() {
        let _gpu = GPU_TEST_LOCK.lock().unwrap();
        let mut renderer = match GpuRenderer::new(
            64,
            64,
            &[],
            &[],
            &[],
            None,
            [[-1.0; 3], [1.0; 3]],
        ) {
            Ok(renderer) => renderer,
            Err(RendererError::NoAdapter) => return,
            Err(error) => panic!("GPU renderer initialization failed: {error}"),
        };
        let camera = Camera::new(
            super::super::camera::Vec3::ZERO,
            4.0,
            0.1,
            100.0,
        );
        let frame = renderer
            .render(&camera, RenderSettings::default(), 64, 64)
            .expect("cube/grid pass should render without a pipeline validation error");
        assert_eq!(frame.len(), 64 * 64 * 4);
    }
}
