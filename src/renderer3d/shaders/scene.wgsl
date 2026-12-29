struct CameraUniform {
    view_proj: mat4x4<f32>, viewport: vec2<f32>, _padding: vec2<f32>,
    sky: vec4<f32>, sky_noise: array<vec4<f32>, 64>,
    volume_weights: vec4<f32>,
    depth_direction: vec4<f32>,
    star_plane: vec4<f32>,
};
@group(0) @binding(0) var<uniform> camera: CameraUniform;

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let v = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    return select(v / 12.92, pow((v + 0.055) / 1.055, vec3<f32>(2.4)), v > vec3<f32>(0.04045));
}
fn noise_hash(p: vec2<u32>, seed: u32) -> f32 {
    var n = p.x * 1597334677u ^ p.y * 3812015801u ^ seed;
    n = (n ^ (n >> 16u)) * 2246822519u;
    n = (n ^ (n >> 13u)) * 3266489917u;
    return f32((n ^ (n >> 16u)) & 65535u) / 65535.0;
}
@vertex fn background_vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    return vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.99999, 1.0);
}
@fragment fn background_fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<u32>(pos.xy);
    // Reuse gently scaled RGB residuals from the measured sky.
    let index = min(u32(noise_hash(p, 9173u) * 64.0), 63u);
    return vec4<f32>(srgb_to_linear(camera.sky.rgb + camera.sky_noise[index].rgb), 1.0);
}
struct StarIn { @location(0) corner: vec2<f32>, @location(1) pos: vec3<f32>, @location(2) size: f32, @location(3) color: vec4<f32>, @location(4) profile: vec4<f32> };
struct StarOut { @builtin(position) clip: vec4<f32>, @location(0) corner: vec2<f32>, @location(1) color: vec4<f32>, @location(2) profile: vec4<f32>, @location(3) @interpolate(flat) measured: f32, @location(4) @interpolate(flat) side: f32 };
@vertex fn star_vs(v: StarIn) -> StarOut {
 var o:StarOut; o.clip=camera.view_proj*vec4<f32>(v.pos,1.0); var size=v.size;
 if(size<0.0){size=-size*camera.viewport.y*camera._padding.x;}
 o.clip.x += v.corner.x*size*2.0/camera.viewport.x*o.clip.w; o.clip.y += v.corner.y*size*2.0/camera.viewport.y*o.clip.w; o.corner=v.corner; o.color=v.color; o.profile=v.profile; o.measured=select(0.0,1.0,v.size<0.0); o.side=dot(v.pos,camera.star_plane.xyz)-camera.star_plane.w; return o;
}
fn star_color(v:StarOut)->vec4<f32>{
 let r=length(v.corner); let core=1.0-smoothstep(0.10,0.65,r);
 let halo=(1.0-smoothstep(0.25,1.0,r))*0.28; var a=max(core,halo);
 if(v.measured>0.5){
  let t=clamp(r*3.0,0.0,3.0);
  if(t<1.0){a=mix(v.profile.x,v.profile.y,smoothstep(0.0,1.0,t));}
  else if(t<2.0){a=mix(v.profile.y,v.profile.z,smoothstep(1.0,2.0,t));}
  else{a=mix(v.profile.z,v.profile.w,smoothstep(2.0,3.0,t));}
 }
 a*=v.color.a; if(a<0.001){discard;}return vec4<f32>(v.color.rgb,a);
}
@fragment fn star_fs(v:StarOut)->@location(0) vec4<f32>{ return star_color(v); }
@fragment fn star_background_fs(v:StarOut)->@location(0) vec4<f32>{
 if(v.side>=0.0){discard;} return star_color(v);
}
@fragment fn star_foreground_fs(v:StarOut)->@location(0) vec4<f32>{
 if(v.side<0.0){discard;} return star_color(v);
}

struct NebulaIn { @location(0) pos:vec3<f32>, @location(1) uv:vec2<f32>, @location(2) opacity:f32, @location(3) axis:f32, @location(4) depth_offset:f32 };
struct NebulaOut { @builtin(position) clip:vec4<f32>, @location(0) uv:vec2<f32>, @location(1) opacity:f32, @location(2) @interpolate(flat) axis:f32 };
@group(1) @binding(0) var nebula_tex:texture_2d<f32>;
@group(1) @binding(1) var nebula_sampler:sampler;
@vertex fn nebula_vs(v:NebulaIn)->NebulaOut{
 var p=v.pos;
 if(v.axis>=0.0){
  let scale=camera.volume_weights.w;
  p+=camera.depth_direction.xyz*v.depth_offset*(scale-1.0);
  if(camera.depth_direction.w>0.5){
  let lum=vec3<f32>(0.2126,0.7152,0.0722);
  let signal=dot(textureSampleLevel(nebula_tex,nebula_sampler,v.uv,0.0).rgb,lum);
  let sky=dot(srgb_to_linear(camera.sky.rgb),lum);
  let thickness=0.25+1.5*sqrt(clamp((signal-sky)/max(0.02,0.5-sky),0.0,1.0));
  p+=camera.depth_direction.xyz*v.depth_offset*scale*(thickness-1.0);
  }
 }
 var o:NebulaOut;o.clip=camera.view_proj*vec4<f32>(p,1.0);o.uv=v.uv;o.opacity=v.opacity;o.axis=v.axis;return o;
}
@fragment fn nebula_fs(v:NebulaOut)->@location(0) vec4<f32>{
    var color = textureSampleLevel(nebula_tex, nebula_sampler, v.uv, 0.0);
    let edge = min(min(v.uv.x, 1.0-v.uv.x), min(v.uv.y, 1.0-v.uv.y));
    var feather = 0.035;
    var density = 1.0;
    var opacity = v.opacity;
    if (v.axis >= 0.0) {
        opacity = 1.0 - pow(max(1.0 - opacity, 0.00001), camera.volume_weights[u32(v.axis)]);
        feather = 0.16;
        // Feather only the boundary. Preserve the source texture in the interior.
        // Sky pixels contribute little extinction or emission to the volume.
        let lum = vec3<f32>(0.2126, 0.7152, 0.0722);
        let sky = dot(srgb_to_linear(camera.sky.rgb), lum);
        let limit = dot(srgb_to_linear(camera.sky.rgb + vec3<f32>(max(2.0 * camera.sky.a, 0.01))), lum);
        density = smoothstep(sky, max(limit, sky + 0.001), dot(color.rgb, lum));
    }
    let alpha = smoothstep(0.0, feather, edge) * color.a * opacity * density;
    let image_alpha = select(alpha, alpha * camera._padding.y, v.axis == -2.0);
    if (image_alpha < 0.001) { discard; }
    return vec4<f32>(color.rgb, image_alpha);
}

struct LineIn { @location(0) pos:vec3<f32>, @location(1) color:vec4<f32> };
struct LineOut { @builtin(position) clip:vec4<f32>, @location(0) color:vec4<f32> };
@vertex fn line_vs(v:LineIn)->LineOut{var o:LineOut;o.clip=camera.view_proj*vec4<f32>(v.pos,1.0);o.color=v.color;return o;}
@fragment fn line_fs(v:LineOut)->@location(0) vec4<f32>{return v.color;}
