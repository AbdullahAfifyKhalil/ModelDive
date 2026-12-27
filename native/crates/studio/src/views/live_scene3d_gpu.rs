//! Live's desktop 3-D scene on the GPU (macOS: Metal through the Objective-C runtime, no
//! crates; shaders compiled at run time from the MSL source below).
//!
//! What runs on the GPU: a background wash, instanced sphere impostors (ray-cast per pixel, real
//! depth, PBR-ish shading: hemisphere ambient, Lambert, Blinn–Phong highlight, Schlick rim),
//! instanced boxes (36 vertices generated in the vertex shader; panels show their real values
//! as a heatmap or bar strip sampled from a values atlas texture), ribbons as instanced
//! tessellated segments that read their end points from the node buffer (so they follow morphs
//! and grabbed parts with no CPU work), and an additive glow pass (selection / hover halos and a
//! soft bloom around dense point fields). Depth fog toward the theme page colour, 4× MSAA with
//! alpha-to-coverage for sphere edges.
//!
//! Buffers: `inst` (one 64-byte record per node: position, previous position for morphing, size,
//! colour, panel atlas row) is written only when the scene, colour mode or theme changes. `dyn`
//! (16 bytes per node: spring offset + flags) is shared memory the view writes in place: flags
//! only when selection / hover / hidden / isolate change, offsets only for parts that move.
//! Morphing is a uniform (`ease`) the vertex shaders apply.
//!
//! Round three: dense point fields (every MLP neuron, residual channel and KV entry; `GPt`,
//! instanced with a distance stride as level of detail), dimmed parts as weighted blended
//! order-independent transparency (accumulation + revealage attachments in the same
//! multisampled pass), and a real bloom: an emissive attachment blurred through a five-level
//! down/up sample chain, composited over the scene. In a window the composite goes straight
//! into a `CAMetalLayer` under the canvas (`modeldive_ui::surface`, presented with the window's
//! transaction, no readback); snapshots, recordings and tests read the frame back into the
//! canvas. Labels, inspector and status line stay on the CPU on top. Elsewhere (or without
//! Metal) the CPU canvas path in `live_scene3d.rs` draws instead.

/// One node as the GPU sees it (matches `struct Inst` in the shader).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct GInst {
    pub p: [f32; 3],
    pub size: f32,
    /// Position before the last rebuild (morph start).
    pub q: [f32; 3],
    /// 0 sphere, 1 box, 2 panel, 3 a cell of what a part is built of.
    pub kind: u32,
    pub h: [f32; 3],
    /// RGBA8, little endian.
    pub color: u32,
    pub alpha: f32,
    /// Row in the values atlas, -1 = none.
    pub row: i32,
    /// rows << 16 | cols for heatmaps; 0 = bar strip.
    pub grid: u32,
    pub nvals: u32,
}

/// Per-node state the view updates in place (matches `struct Dyn`).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct GDyn {
    pub off: [f32; 3],
    pub flags: u32,
}

pub const F_SEL: u32 = 1;
pub const F_HOVER: u32 = 2;
pub const F_HIDDEN: u32 = 4;
pub const F_DIM: u32 = 8;
pub const F_PIN: u32 = 16;

/// One ribbon (matches `struct Seg`).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct GSeg {
    pub a: u32,
    pub b: u32,
    pub arc: f32,
    pub w: f32,
    pub color: u32,
    pub _pad: [u32; 3],
}

/// One point of a dense field (every MLP neuron of a layer, residual channels, KV entries):
/// drawn instanced, never through the node list (matches `struct Pt`).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct GPt {
    pub p: [f32; 3],
    /// Strength 0..1 (alpha, size and glow).
    pub v: f32,
    /// RGBA8 base colour.
    pub color: u32,
    pub _pad: [u32; 3],
}

/// How the dense points draw this frame (matches `struct PtU`): every `stride`-th point (level
/// of detail), world radius, dim factor while something is selected.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct PtParams {
    pub stride: u32,
    pub count: u32,
    pub size: f32,
    pub dim: f32,
}

/// Width of the values atlas (one panel per row; `scene::MAX_VALUES`).
pub const ATLAS_W: usize = 4096;

/// Frame constants (matches `struct U`): camera basis, viewport, theme tokens.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Uniforms {
    /// eye xyz, focal (px)
    pub eye: [f32; 4],
    /// right xyz, morph ease
    pub right: [f32; 4],
    /// up xyz, fog distance
    pub up: [f32; 4],
    /// forward xyz, device scale
    pub fwd: [f32; 4],
    /// width, height, centre x, centre y (px)
    pub vp: [f32; 4],
    /// light in view space xyz, dark theme 0/1
    pub light: [f32; 4],
    /// light in world space
    pub light_w: [f32; 4],
    pub page: [f32; 4],
    pub sel: [f32; 4],
    pub surface: [f32; 4],
    pub wash: [f32; 4],
    pub ramp: [[f32; 4]; 8],
    pub div: [[f32; 4]; 2],
    /// time, dim amount, point bloom, 0
    pub misc: [f32; 4],
}

pub fn pack_rgba(r: f32, g: f32, b: f32, a: f32) -> u32 {
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
    q(r) | q(g) << 8 | q(b) << 16 | q(a) << 24
}

#[cfg(target_os = "macos")]
mod imp {
    use super::{GDyn, GInst, GPt, GSeg, Uniforms, ATLAS_W};
    use std::ffi::{c_char, c_void, CString};

    type Id = *mut c_void;
    type Sel = *mut c_void;

    #[link(name = "objc")]
    extern "C" {
        fn objc_getClass(name: *const c_char) -> Id;
        fn sel_registerName(name: *const c_char) -> Sel;
        fn objc_msgSend();
        fn objc_autoreleasePoolPush() -> *mut c_void;
        fn objc_autoreleasePoolPop(p: *mut c_void);
    }
    #[link(name = "Metal", kind = "framework")]
    extern "C" {
        fn MTLCreateSystemDefaultDevice() -> Id;
    }
    #[link(name = "Foundation", kind = "framework")]
    extern "C" {}
    extern "C" {
        static _NSConcreteGlobalBlock: c_void;
    }

    fn sel(s: &str) -> Sel {
        let c = CString::new(s).expect("selector");
        unsafe { sel_registerName(c.as_ptr()) }
    }
    fn class(s: &str) -> Id {
        let c = CString::new(s).expect("class");
        unsafe { objc_getClass(c.as_ptr()) }
    }
    macro_rules! msg {
        ($obj:expr, $sel:expr $(, $t:ty = $a:expr)* => $r:ty) => {{
            let f: unsafe extern "C" fn(Id, Sel $(, $t)*) -> $r = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
            f($obj, sel($sel) $(, $a)*)
        }};
    }

    #[repr(C)]
    struct BlockDesc {
        reserved: usize,
        size: usize,
    }
    #[repr(C)]
    struct PresentedBlock {
        isa: *const c_void,
        flags: i32,
        reserved: i32,
        invoke: extern "C" fn(*const c_void, Id),
        descriptor: *const BlockDesc,
    }
    unsafe impl Send for PresentedBlock {}
    unsafe impl Sync for PresentedBlock {}

    static PRESENTED_DESC: BlockDesc = BlockDesc { reserved: 0, size: std::mem::size_of::<PresentedBlock>() };
    static PRESENTED_BLOCK: std::sync::OnceLock<PresentedBlock> = std::sync::OnceLock::new();
    static PRESENTED_LOG: std::sync::Mutex<Vec<(u64, f64)>> = std::sync::Mutex::new(Vec::new());

    extern "C" fn on_presented(_block: *const c_void, drawable: Id) {
        if drawable.is_null() {
            return;
        }
        unsafe {
            let t = msg!(drawable, "presentedTime" => f64);
            let did = msg!(drawable, "drawableID" => u64);
            if t > 0.0 {
                if let Ok(mut q) = PRESENTED_LOG.lock() {
                    q.push((did, t));
                    if q.len() > 512 {
                        q.drain(..256);
                    }
                }
            }
        }
    }

    fn presented_block_ptr() -> Id {
        let b = PRESENTED_BLOCK.get_or_init(|| PresentedBlock {
            isa: unsafe { &_NSConcreteGlobalBlock as *const c_void },
            flags: 1 << 28,
            reserved: 0,
            invoke: on_presented,
            descriptor: &PRESENTED_DESC,
        });
        b as *const PresentedBlock as Id
    }

    pub const SHADER: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Inst { packed_float3 p; float size; packed_float3 q; uint kind; packed_float3 h; uint color; float alpha; int row; uint grid; uint nvals; };
struct Dyn { packed_float3 off; uint flags; };
struct Seg { uint a; uint b; float arc; float w; uint color; uint p0; uint p1; uint p2; };
struct Pt { packed_float3 p; float v; uint color; uint q0; uint q1; uint q2; };
struct PtU { uint stride; uint count; float size; float dim; };
// Main pass attachments: 0 colour, 1 emissive (bloom source), 2 transparency accumulation,
// 3 revealage (weighted blended order-independent transparency).
struct MainOut { float4 col [[color(0)]]; float4 emi [[color(1)]]; };
struct OitOut { float4 acc [[color(2)]]; float rev [[color(3)]]; };
static OitOut oit(float3 c, float a, float z) {
    float w = a * clamp(10.0 / (1e-5 + pow(z / 5.0, 3.0) + pow(z / 50.0, 6.0)), 1e-2, 3e3);
    OitOut o; o.acc = float4(c * a, a) * w; o.rev = a; return o;
}
struct U { float4 eye; float4 right; float4 up; float4 fwd; float4 vp; float4 light; float4 lightw;
           float4 page; float4 sel; float4 surface; float4 wash; float4 ramp[8]; float4 div[2]; float4 misc; };
constant float ZN = 0.02;
constant float ZF = 400.0;

static float3 worldp(const device Inst& i, const device Dyn& d, constant U& u) {
    return mix(float3(i.q), float3(i.p), u.right.w) + float3(d.off);
}
static float3 viewp(float3 p, constant U& u) {
    float3 d = p - u.eye.xyz;
    return float3(dot(d, u.right.xyz), dot(d, u.up.xyz), dot(d, u.fwd.xyz));
}
static float2 screenp(float3 v, constant U& u) {
    return float2(u.vp.z + v.x * u.eye.w / v.z, u.vp.w - v.y * u.eye.w / v.z);
}
static float4 fromscreen(float2 s, float z, constant U& u) {
    float a = ZF / (ZF - ZN), b = ZF * ZN / (ZF - ZN);
    return float4((s.x / u.vp.x * 2.0 - 1.0) * z, (1.0 - s.y / u.vp.y * 2.0) * z, z * a - b, z);
}
static float4 toclip(float3 v, constant U& u) { return fromscreen(screenp(v, u), v.z, u); }
static float depthof(float z) { float a = ZF / (ZF - ZN), b = ZF * ZN / (ZF - ZN); return a - b / z; }
static float fogof(float z, constant U& u) { return clamp((z - 0.3) / u.up.w, 0.0, 0.8); }
static float3 ramp(float t, constant U& u) {
    float x = clamp(t, 0.0, 1.0) * 7.0;
    int i = min(int(x), 6);
    return mix(u.ramp[i].rgb, u.ramp[i + 1].rgb, x - float(i));
}
static float3 finish(float3 c, float fog, uint flags, constant U& u) {
    if ((flags & 8u) != 0u) c = mix(c, u.page.rgb, u.misc.y);
    return mix(c, u.page.rgb, fog);
}

// Background: page colour with a soft horizon wash band.
struct BV { float4 pos [[position]]; float y; };
vertex BV bg_v(uint vid [[vertex_id]]) {
    float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0);
    BV o; o.pos = float4(p, 1.0, 1.0); o.y = 0.5 - p.y * 0.5; return o;
}
fragment MainOut bg_f(BV in [[stage_in]], constant U& u [[buffer(2)]]) {
    float band = smoothstep(0.38, 0.5, in.y) * (1.0 - smoothstep(0.68, 0.8, in.y));
    MainOut o; o.col = float4(mix(u.page.rgb, u.wash.rgb, band * 0.25 * u.wash.a), 1.0); o.emi = float4(0.0); return o;
}

// Spheres: camera-facing quads, ray-cast in the fragment shader.
struct SV { float4 pos [[position]]; float2 uv; float3 c; float r; float px; float4 col; uint flags [[flat]]; };
vertex SV sph_v(uint vid [[vertex_id]], uint iid [[instance_id]], const device Inst* inst [[buffer(0)]], const device Dyn* dy [[buffer(1)]],
                constant U& u [[buffer(2)]], const device uint* idx [[buffer(3)]], constant uint& mode [[buffer(5)]]) {
    uint k = idx[iid];
    Inst i = inst[k]; Dyn d = dy[k];
    SV o;
    // Pass 0 draws solid parts; pass 1 only the dimmed ones, as true transparency.
    if ((((d.flags & 8u) != 0u) ? 1u : 0u) != mode) { o.pos = float4(0.0, 0.0, -2.0, 1.0); return o; }
    float3 c = viewp(worldp(inst[k], dy[k], u), u);
    float2 q = float2((vid & 1u) ? 1.0 : -1.0, (vid & 2u) ? 1.0 : -1.0);
    if ((d.flags & 4u) != 0u || c.z < 0.03) { o.pos = float4(0.0, 0.0, -2.0, 1.0); return o; }
    float r = i.size;
    float px = r * u.eye.w / c.z;
    // Level of detail: anything under a pixel is drawn as a one-pixel glowing point.
    if (px < 0.9) { r *= 0.9 / px; px = 0.9; }
    float e = (px < 2.0) ? 1.6 : 1.15;
    o.pos = toclip(float3(c.xy + q * r * e, c.z), u);
    o.uv = q * e; o.c = c; o.r = r; o.px = px;
    o.col = unpack_unorm4x8_to_float(i.color); o.col.a = i.alpha; o.flags = d.flags;
    return o;
}
struct SF { float4 col [[color(0)]]; float4 emi [[color(1)]]; float depth [[depth(any)]]; };
static SF sph_shade(SV in, constant U& u, uint flags) {
    SF o;
    float d2 = dot(in.uv, in.uv);
    float fog = fogof(in.c.z, u);
    bool chosen = (in.flags & 3u) != 0u;
    if (in.px < 2.0) {
        // Point field: soft round dot, flat colour (cheap; most neurons at orbit distance).
        float a = clamp(1.0 - sqrt(d2) / 1.6, 0.0, 1.0);
        o.col = float4(finish(in.col.rgb * 1.08, fog, flags, u), a * a * 1.6 * in.col.a);
        o.emi = float4(in.col.rgb * 0.35 * (1.0 - fog), 1.0);
        o.depth = depthof(in.c.z);
        return o;
    }
    float dist = sqrt(d2);
    float cov = clamp((1.0 - dist) * in.px + 0.5, 0.0, 1.0);
    float2 q = in.uv / max(dist, 1.0);
    float nz = sqrt(max(1.0 - dot(q, q), 0.0));
    float3 n = float3(q.x, q.y, -nz);
    float3 L = normalize(u.light.xyz);
    float3 V = float3(0.0, 0.0, -1.0);
    float3 H = normalize(L + V);
    float3 base = in.col.rgb;
    float diff = max(dot(n, L), 0.0);
    float amb = mix(0.32, 0.58, n.y * 0.5 + 0.5);
    float spec = pow(max(dot(n, H), 0.0), 40.0) * 0.45;
    float fres = pow(1.0 - max(dot(n, V), 0.0), 3.0);
    float3 c = base * (amb + 0.62 * diff) + float3(spec) * (1.0 - fog);
    float3 rim = ((in.flags & 3u) != 0u) ? u.sel.rgb : mix(base, float3(1.0), 0.5);
    c += rim * fres * (((in.flags & 3u) != 0u) ? 0.9 : 0.18);
    o.col = float4(finish(min(c, float3(1.0)), fog, flags, u), cov * in.col.a);
    o.emi = float4(chosen ? u.sel.rgb * 0.7 : float3(0.0), 1.0);
    o.depth = depthof(in.c.z - nz * in.r);
    return o;
}
fragment SF sph_f(SV in [[stage_in]], constant U& u [[buffer(2)]]) { return sph_shade(in, u, in.flags); }
fragment OitOut sph_oit_f(SV in [[stage_in]], constant U& u [[buffer(2)]]) {
    SF s = sph_shade(in, u, in.flags & ~8u);
    float d = sqrt(dot(in.uv, in.uv));
    if (d > 1.0 && in.px >= 2.0) discard_fragment();
    return oit(s.col.rgb, s.col.a * u.misc.w, in.c.z);
}

// Boxes and panels: 36 vertices per instance from the face table.
constant float3 FN[6] = { float3(1,0,0), float3(-1,0,0), float3(0,1,0), float3(0,-1,0), float3(0,0,1), float3(0,0,-1) };
constant float3 FC[24] = {
    float3(1,-1,-1), float3(1,1,-1), float3(1,1,1), float3(1,-1,1),
    float3(-1,-1,1), float3(-1,1,1), float3(-1,1,-1), float3(-1,-1,-1),
    float3(-1,1,-1), float3(-1,1,1), float3(1,1,1), float3(1,1,-1),
    float3(-1,-1,1), float3(-1,-1,-1), float3(1,-1,-1), float3(1,-1,1),
    float3(-1,-1,1), float3(1,-1,1), float3(1,1,1), float3(-1,1,1),
    float3(1,-1,-1), float3(-1,-1,-1), float3(-1,1,-1), float3(1,1,-1) };
constant uint TRI[6] = { 0, 1, 2, 0, 2, 3 };
struct XV { float4 pos [[position]]; float3 n; float2 uv; float z; float4 col; uint flags [[flat]]; int row [[flat]]; uint grid [[flat]]; uint nvals [[flat]]; uint kind [[flat]]; float2 ext; };
vertex XV box_v(uint vid [[vertex_id]], uint iid [[instance_id]], const device Inst* inst [[buffer(0)]], const device Dyn* dy [[buffer(1)]],
                constant U& u [[buffer(2)]], const device uint* idx [[buffer(3)]], constant uint& mode [[buffer(5)]]) {
    uint k = idx[iid];
    Inst i = inst[k]; Dyn d = dy[k];
    XV o;
    if ((((d.flags & 8u) != 0u) ? 1u : 0u) != mode) { o.pos = float4(0.0, 0.0, -2.0, 1.0); return o; }
    uint f = vid / 6u; uint cidx = TRI[vid % 6u];
    float3 s = FC[f * 4u + cidx];
    float3 w = worldp(inst[k], dy[k], u) + s * float3(i.h);
    float3 v = viewp(w, u);
    if ((d.flags & 4u) != 0u || v.z < 0.03) { o.pos = float4(0.0, 0.0, -2.0, 1.0); return o; }
    o.pos = toclip(v, u);
    o.n = FN[f];
    o.uv = (abs(FN[f].z) > 0.5) ? float2(s.x * FN[f].z * 0.5 + 0.5, 0.5 - s.y * 0.5) : float2(0.5);
    if (FN[f].z < -0.5) o.uv.x = 1.0 - o.uv.x;
    float3 hh = float3(i.h);
    o.ext = (abs(FN[f].x) > 0.5) ? hh.zy : ((abs(FN[f].y) > 0.5) ? hh.xz : hh.xy);
    float2 fuv = (abs(FN[f].x) > 0.5) ? s.zy : ((abs(FN[f].y) > 0.5) ? s.xz : s.xy);
    if (abs(FN[f].z) <= 0.5) o.uv = fuv * 0.5 + 0.5;
    o.z = v.z; o.col = unpack_unorm4x8_to_float(i.color); o.col.a = i.alpha;
    o.flags = d.flags; o.row = i.row; o.grid = i.grid; o.nvals = i.nvals; o.kind = i.kind;
    return o;
}
static float3 box_shade(XV in, constant U& u, texture2d<float, access::read> atlas, thread bool& edge) {
    float fog = fogof(in.z, u);
    float lam = 0.45 + 0.55 * max(dot(in.n, normalize(u.lightw.xyz)), 0.0);
    float3 base = (in.kind == 2u) ? u.surface.rgb : in.col.rgb;
    float3 c = base * mix(1.0, lam, 0.6 * (1.0 - fog)) ;
    if (in.kind == 2u && abs(in.n.z) > 0.5 && in.row >= 0) {
        float2 p = float2((in.uv.x - 0.05) / 0.9, (in.uv.y - 0.1) / 0.8);
        if (all(p >= 0.0) && all(p <= 1.0)) {
            uint gr = in.grid >> 16, gc = in.grid & 0xffffu;
            if (in.grid != 0u) {
                uint cx = min(uint(p.x * float(gc)), gc - 1u), cy = min(uint(p.y * float(gr)), gr - 1u);
                float v = atlas.read(uint2(min(cy * gc + cx, 4095u), uint(in.row))).r;
                c = ramp(abs(v), u);
            } else if (in.nvals > 0u) {
                uint j = min(uint(p.x * float(in.nvals)), in.nvals - 1u);
                float v = atlas.read(uint2(j, uint(in.row))).r;
                if (1.0 - p.y < abs(v)) c = u.div[v >= 0.0 ? 1 : 0].rgb;
            }
        }
    }
    if (in.kind == 3u) {
        // A cell: lit from above, darker towards its foot, with a bright bevel.
        bool top = in.n.y > 0.5;
        c = base * (top ? 1.12 : 0.42 + 0.5 * max(dot(in.n, normalize(u.lightw.xyz)), 0.0) + 0.22 * in.uv.y);
        float2 e = min(in.uv, 1.0 - in.uv) * in.ext * 2.0 * u.eye.w / in.z;
        if (top && min(e.x, e.y) < 1.4) c = mix(c, float3(1.0), 0.22);
    }
    // Selection / hover outline on every face edge.
    if ((in.flags & 3u) != 0u) {
        float2 e = min(in.uv, 1.0 - in.uv) * in.ext * 2.0 * u.eye.w / in.z;
        if (min(e.x, e.y) < (((in.flags & 1u) != 0u) ? 2.5 : 1.2)) { c = u.sel.rgb; edge = true; }
    }
    return mix(c, u.page.rgb, fog);
}
fragment MainOut box_f(XV in [[stage_in]], constant U& u [[buffer(2)]], texture2d<float, access::read> atlas [[texture(0)]]) {
    bool edge = false;
    float3 c = box_shade(in, u, atlas, edge);
    MainOut o; o.col = float4(c, 1.0); o.emi = float4(edge ? u.sel.rgb * 0.8 : float3(0.0), 1.0); return o;
}
fragment OitOut box_oit_f(XV in [[stage_in]], constant U& u [[buffer(2)]], texture2d<float, access::read> atlas [[texture(0)]]) {
    bool edge = false;
    float3 c = box_shade(in, u, atlas, edge);
    return oit(c, u.misc.w, in.z);
}

// Ribbons: each instance is one edge, tessellated into a strip; end points come from the node
// buffer (morph + spring offsets apply).
constant uint SEGS = 12;
struct RV { float4 pos [[position]]; float side; float4 col; float hot; };
vertex RV rib_v(uint vid [[vertex_id]], uint iid [[instance_id]], const device Inst* inst [[buffer(0)]], const device Dyn* dy [[buffer(1)]],
                constant U& u [[buffer(2)]], const device Seg* seg [[buffer(4)]]) {
    Seg e = seg[iid];
    RV o;
    uint fa = dy[e.a].flags, fb = dy[e.b].flags;
    float3 pa = worldp(inst[e.a], dy[e.a], u), pb = worldp(inst[e.b], dy[e.b], u);
    uint segs = (e.arc != 0.0) ? SEGS : 1u;
    uint i = min(vid / 2u, segs);
    float side = (vid & 1u) ? 1.0 : -1.0;
    float t = float(i) / float(segs);
    float t2 = min(t + 0.02, 1.0), t1 = t2 - 0.02;
    float3 p = mix(pa, pb, t); p.y += e.arc * 4.0 * t * (1.0 - t);
    float3 p1 = mix(pa, pb, t1); p1.y += e.arc * 4.0 * t1 * (1.0 - t1);
    float3 p2 = mix(pa, pb, t2); p2.y += e.arc * 4.0 * t2 * (1.0 - t2);
    float3 v = viewp(p, u), v1 = viewp(p1, u), v2 = viewp(p2, u);
    if (((fa | fb) & 4u) != 0u || v.z < 0.05 || v1.z < 0.05 || v2.z < 0.05) { o.pos = float4(0.0, 0.0, -2.0, 1.0); return o; }
    float2 s = screenp(v, u), d = screenp(v2, u) - screenp(v1, u);
    float2 nrm = normalize(float2(-d.y, d.x) + float2(1e-6, 0.0));
    bool hot = ((fa | fb) & 1u) != 0u;
    float w = (0.6 + e.w * 2.4) * clamp(1.5 / v.z, 0.4, 2.5) * u.fwd.w * (hot ? 2.2 : 1.0) + 1.0;
    o.pos = fromscreen(s + nrm * side * w * 0.5, v.z, u);
    o.side = side;
    float4 c = unpack_unorm4x8_to_float(e.color);
    o.col = float4(finish(c.rgb, fogof(v.z, u), (fa & fb) & 8u, u), (0.25 + 0.6 * e.w) * (hot ? 1.0 : 0.8));
    o.hot = hot ? 1.0 : 0.0;
    return o;
}
fragment float4 rib_f(RV in [[stage_in]]) {
    float edge = 1.0 - abs(in.side);
    float a = in.col.a * clamp(edge * 2.5, 0.0, 1.0);
    float3 c = in.col.rgb + in.hot * 0.12;
    return float4(c, a);
}

// Glow: additive halos for selected / hovered parts, and a faint bloom around tiny points.
struct GV { float4 pos [[position]]; float2 uv; float4 col; };
vertex GV glow_v(uint vid [[vertex_id]], uint iid [[instance_id]], const device Inst* inst [[buffer(0)]], const device Dyn* dy [[buffer(1)]],
                 constant U& u [[buffer(2)]]) {
    Inst i = inst[iid]; Dyn d = dy[iid];
    GV o;
    float3 c = viewp(worldp(inst[iid], dy[iid], u), u);
    float r = (i.kind == 0u) ? i.size : max(max(i.h[0], i.h[1]), i.h[2]);
    float px = r * u.eye.w / max(c.z, 0.03);
    bool chosen = (d.flags & 3u) != 0u;
    bool bloom = i.kind == 0u && px < 2.5 && u.misc.z > 0.0;
    if ((d.flags & 4u) != 0u || c.z < 0.05 || !(chosen || bloom)) { o.pos = float4(0.0, 0.0, -2.0, 1.0); return o; }
    float2 q = float2((vid & 1u) ? 1.0 : -1.0, (vid & 2u) ? 1.0 : -1.0);
    float e = chosen ? max(r * 2.4, 6.0 * c.z / u.eye.w) : max(r * 5.0, 5.0 * c.z / u.eye.w);
    o.pos = toclip(float3(c.xy + q * e, c.z - r), u);
    o.uv = q;
    float4 base = unpack_unorm4x8_to_float(i.color);
    o.col = chosen ? float4(u.sel.rgb, ((d.flags & 1u) != 0u) ? 0.55 : 0.35) : float4(base.rgb, u.misc.z * (1.0 - fogof(c.z, u)));
    return o;
}
fragment MainOut glow_f(GV in [[stage_in]]) {
    float d2 = dot(in.uv, in.uv);
    float a = in.col.a * exp(-d2 * 4.0) * step(d2, 1.0);
    MainOut o; o.col = float4(in.col.rgb, a); o.emi = float4(in.col.rgb, a); return o;
}

// Dense fields: every point of every MLP neuron / residual channel / KV entry, instanced;
// `stride` skips points far away (level of detail) and widens the rest to keep the coverage.
struct PV { float4 pos [[position]]; float2 uv; float4 col; float glow; };
vertex PV pt_v(uint vid [[vertex_id]], uint iid [[instance_id]], const device Pt* pts [[buffer(6)]], constant PtU& pu [[buffer(7)]], constant U& u [[buffer(2)]]) {
    PV o;
    uint k = iid * pu.stride;
    if (k >= pu.count) { o.pos = float4(0.0, 0.0, -2.0, 1.0); return o; }
    Pt p = pts[k];
    float3 c = viewp(float3(p.p), u);
    if (c.z < 0.03) { o.pos = float4(0.0, 0.0, -2.0, 1.0); return o; }
    float px = max(pu.size * u.eye.w / c.z, 0.7) * sqrt(float(pu.stride));
    float r = px * c.z / u.eye.w * (1.0 + p.v);
    float2 q = float2((vid & 1u) ? 1.0 : -1.0, (vid & 2u) ? 1.0 : -1.0);
    o.pos = toclip(float3(c.xy + q * r * 1.5, c.z), u);
    o.uv = q * 1.5;
    float fog = fogof(c.z, u);
    float4 b = unpack_unorm4x8_to_float(p.color);
    o.col = float4(mix(b.rgb, u.page.rgb, fog), (0.18 + 0.82 * p.v) * (1.0 - pu.dim));
    o.glow = p.v * p.v * (1.0 - fog) * (1.0 - pu.dim);
    return o;
}
fragment MainOut pt_f(PV in [[stage_in]]) {
    float d = length(in.uv);
    float a = clamp(1.0 - d / 1.5, 0.0, 1.0);
    MainOut o; o.col = float4(in.col.rgb, in.col.a * a * a); o.emi = float4(in.col.rgb * in.glow * a, 1.0); return o;
}

// Post: bloom as a blur chain (dual-filter down / up samples over five halvings of the
// emissive buffer), then the composite: scene, transparency resolve, bloom.
constexpr sampler LS(filter::linear, address::clamp_to_edge);
struct FV { float4 pos [[position]]; float2 uv; };
vertex FV fs_v(uint vid [[vertex_id]]) {
    float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0);
    FV o; o.pos = float4(p, 0.0, 1.0); o.uv = float2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5); return o;
}
fragment float4 down_f(FV in [[stage_in]], texture2d<float> src [[texture(0)]], constant float4& k [[buffer(0)]]) {
    float2 t = k.xy * 0.5;
    float4 c = src.sample(LS, in.uv) * 4.0;
    c += src.sample(LS, in.uv + float2(-t.x, -t.y)) + src.sample(LS, in.uv + float2(t.x, -t.y));
    c += src.sample(LS, in.uv + float2(-t.x, t.y)) + src.sample(LS, in.uv + float2(t.x, t.y));
    return c / 8.0;
}
fragment float4 up_f(FV in [[stage_in]], texture2d<float> src [[texture(0)]], constant float4& k [[buffer(0)]]) {
    float2 t = k.xy;
    float4 c = src.sample(LS, in.uv + float2(-t.x * 2.0, 0.0)) + src.sample(LS, in.uv + float2(t.x * 2.0, 0.0));
    c += src.sample(LS, in.uv + float2(0.0, -t.y * 2.0)) + src.sample(LS, in.uv + float2(0.0, t.y * 2.0));
    c += (src.sample(LS, in.uv + float2(-t.x, -t.y)) + src.sample(LS, in.uv + float2(t.x, -t.y))) * 2.0;
    c += (src.sample(LS, in.uv + float2(-t.x, t.y)) + src.sample(LS, in.uv + float2(t.x, t.y))) * 2.0;
    return c / 12.0;
}
fragment float4 comp_f(FV in [[stage_in]], texture2d<float, access::read> scene [[texture(0)]], texture2d<float, access::read> acc [[texture(1)]],
                       texture2d<float, access::read> rev [[texture(2)]], texture2d<float> bloom [[texture(3)]], constant float4& k [[buffer(0)]]) {
    uint2 p = uint2(in.pos.xy);
    float3 c = scene.read(p).rgb;
    float4 a = acc.read(p);
    float r = rev.read(p).r;
    if (r < 0.999) c = mix(a.rgb / max(a.a, 1e-4), c, r);
    float3 b = bloom.sample(LS, in.uv).rgb * k.x;
    c = 1.0 - (1.0 - c) * (1.0 - min(b, float3(1.0)));
    return float4(c, 1.0);
}
"#;

    #[repr(C)]
    struct Region {
        origin: [usize; 3],
        size: [usize; 3],
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Clear {
        r: f64,
        g: f64,
        b: f64,
        a: f64,
    }

    const SAMPLES: usize = 4;
    /// Halvings of the emissive buffer in the bloom chain.
    const BLOOM_LEVELS: usize = 5;
    const BGRA8: usize = 80;
    const RGBA16F: usize = 115;
    const R16F: usize = 25;
    const DEPTH32F: usize = 252;

    /// One colour attachment of a pipeline: pixel format, write mask (15 = all, 14 = RGB, 0 =
    /// none) and blend factors (src rgb, dst rgb, src alpha, dst alpha) when blending.
    #[derive(Clone, Copy)]
    struct Att(usize, usize, Option<(usize, usize, usize, usize)>);

    const OVER: Option<(usize, usize, usize, usize)> = Some((4, 5, 1, 5)); // SrcAlpha, 1-SrcAlpha
    const ADD_A: Option<(usize, usize, usize, usize)> = Some((4, 1, 1, 1)); // SrcAlpha, One
    const ONE_ONE: Option<(usize, usize, usize, usize)> = Some((1, 1, 1, 1));
    const REVEAL: Option<(usize, usize, usize, usize)> = Some((0, 3, 0, 3)); // Zero, 1-SrcColour

    /// Whether this Mac has a Metal device at all (tests tell "no GPU" from "did not build").
    #[cfg(test)]
    pub fn has_device() -> bool {
        unsafe { !MTLCreateSystemDefaultDevice().is_null() && std::env::var_os("MODELDIVE_SCENE_CPU").is_none() }
    }

    pub struct SceneGpu {
        device: Id,
        queue: Id,
        bg: Id,
        sph: Id,
        sph_oit: Id,
        boxp: Id,
        box_oit: Id,
        rib: Id,
        glow: Id,
        pts: Id,
        down: Id,
        up: Id,
        comp: Id,
        ds_write: Id,
        ds_test: Id,
        ds_none: Id,
        inst: Id,
        dynb: Id,
        n: usize,
        sph_idx: Id,
        n_sph: usize,
        box_idx: Id,
        n_box: usize,
        segs: Id,
        n_seg: usize,
        atlas: Id,
        points: Id,
        n_pts: usize,
        /// Multisampled attachments (memoryless on Apple GPUs: they never leave tile memory).
        ms: [Id; 5],
        /// Resolved colour, emissive, accumulation, revealage.
        res: [Id; 4],
        chain: Vec<Id>,
        out: Id,
        size: (usize, usize),
        /// Command buffers in flight (retained, tagged with the caller's frame number), read
        /// later so the CPU never waits for the GPU in the window path.
        in_flight: Vec<(Id, u64)>,
        /// Drawable IDs paired with frame tags, resolved asynchronously via `addPresentedHandler:`
        /// without retaining the `CAMetalDrawable` (so the 3-drawable pool is never starved).
        pending_ids: Vec<(u64, u64)>,
        /// The caller's number for the next frame (tags the timings below).
        pub tag: u64,
        /// Finished frames since the caller last drained it: (tag, GPU end time, GPU ms).
        pub done: Vec<(u64, f64, f32)>,
        /// Frames that reached the screen: (tag, `MTLDrawable.presentedTime`).
        pub shown: Vec<(u64, f64)>,
        /// Milliseconds the last finished frame spent on the GPU (command buffer start → end).
        pub gpu_ms: f32,
        /// `GPUEndTime` of the last finished frame and the on-screen time of the last presented
        /// drawable (`MTLDrawable.presentedTime`), in uptime seconds (0 = not known yet).
        pub gpu_end: f64,
        pub presented: f64,
        /// Bloom strength (0 = off) and dimmed-part opacity.
        pub bloom: f32,
        pub points_draw: super::PtParams,
        /// True when the last frame went straight to the window.
        pub direct: bool,
    }

    // The view owns this and uses it from the UI thread only.
    unsafe impl Send for SceneGpu {}

    unsafe fn nsstring(s: &str) -> Id {
        let c = CString::new(s).expect("string");
        msg!(class("NSString"), "stringWithUTF8String:", *const c_char = c.as_ptr() => Id)
    }

    unsafe fn release(o: Id) {
        if !o.is_null() {
            msg!(o, "release" => ());
        }
    }

    unsafe fn pipeline(device: Id, lib: Id, v: &str, f: &str, atts: &[Att], samples: usize, depth: bool, a2c: bool) -> Id {
        let vf = msg!(lib, "newFunctionWithName:", Id = nsstring(v) => Id);
        let ff = msg!(lib, "newFunctionWithName:", Id = nsstring(f) => Id);
        if vf.is_null() || ff.is_null() {
            eprintln!("scene3d metal: no function {v} / {f}");
            return std::ptr::null_mut();
        }
        let desc = msg!(msg!(class("MTLRenderPipelineDescriptor"), "alloc" => Id), "init" => Id);
        msg!(desc, "setVertexFunction:", Id = vf => ());
        msg!(desc, "setFragmentFunction:", Id = ff => ());
        msg!(desc, "setRasterSampleCount:", usize = samples => ());
        if depth {
            msg!(desc, "setDepthAttachmentPixelFormat:", usize = DEPTH32F => ());
        }
        if a2c {
            msg!(desc, "setAlphaToCoverageEnabled:", bool = true => ());
        }
        let cas = msg!(desc, "colorAttachments" => Id);
        for (k, a) in atts.iter().enumerate() {
            let ca = msg!(cas, "objectAtIndexedSubscript:", usize = k => Id);
            msg!(ca, "setPixelFormat:", usize = a.0 => ());
            msg!(ca, "setWriteMask:", usize = a.1 => ());
            if let Some((sr, dr, sa, da)) = a.2 {
                msg!(ca, "setBlendingEnabled:", bool = true => ());
                msg!(ca, "setSourceRGBBlendFactor:", usize = sr => ());
                msg!(ca, "setDestinationRGBBlendFactor:", usize = dr => ());
                msg!(ca, "setSourceAlphaBlendFactor:", usize = sa => ());
                msg!(ca, "setDestinationAlphaBlendFactor:", usize = da => ());
            }
        }
        let mut err: Id = std::ptr::null_mut();
        let p = msg!(device, "newRenderPipelineStateWithDescriptor:error:", Id = desc, *mut Id = &mut err => Id);
        if p.is_null() && !err.is_null() {
            let d = msg!(err, "localizedDescription" => Id);
            let s = msg!(d, "UTF8String" => *const c_char);
            if !s.is_null() {
                eprintln!("scene3d metal pipeline {f}: {}", std::ffi::CStr::from_ptr(s).to_string_lossy());
            }
        }
        release(desc);
        release(vf);
        release(ff);
        p
    }

    unsafe fn depth_state(device: Id, compare: usize, write: bool) -> Id {
        let d = msg!(msg!(class("MTLDepthStencilDescriptor"), "alloc" => Id), "init" => Id);
        msg!(d, "setDepthCompareFunction:", usize = compare => ());
        msg!(d, "setDepthWriteEnabled:", bool = write => ());
        let s = msg!(device, "newDepthStencilStateWithDescriptor:", Id = d => Id);
        release(d);
        s
    }

    unsafe fn buffer(device: Id, bytes: usize) -> Id {
        msg!(device, "newBufferWithLength:options:", usize = bytes.max(64), usize = 0 => Id) // Shared
    }

    unsafe fn fill<T: Copy>(device: Id, data: &[T]) -> Id {
        let b = buffer(device, std::mem::size_of_val(data));
        if !b.is_null() && !data.is_empty() {
            let dst = msg!(b, "contents" => *mut c_void) as *mut T;
            std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
        }
        b
    }

    unsafe fn texture(device: Id, fmt: usize, w: usize, h: usize, samples: usize, usage: usize, storage: usize) -> Id {
        let td = msg!(class("MTLTextureDescriptor"), "texture2DDescriptorWithPixelFormat:width:height:mipmapped:", usize = fmt, usize = w.max(1), usize = h.max(1), bool = false => Id);
        if samples > 1 {
            msg!(td, "setTextureType:", usize = 4 => ()); // 2DMultisample
            msg!(td, "setSampleCount:", usize = samples => ());
        }
        msg!(td, "setUsage:", usize = usage => ());
        msg!(td, "setStorageMode:", usize = storage => ());
        msg!(device, "newTextureWithDescriptor:", Id = td => Id)
    }

    impl SceneGpu {
        pub fn new() -> Option<SceneGpu> {
            if std::env::var_os("MODELDIVE_SCENE_CPU").is_some() {
                return None;
            }
            unsafe {
                let pool = objc_autoreleasePoolPush();
                let r = Self::make();
                objc_autoreleasePoolPop(pool);
                r
            }
        }

        unsafe fn make() -> Option<SceneGpu> {
            let device = MTLCreateSystemDefaultDevice();
            if device.is_null() {
                return None;
            }
            let mut err: Id = std::ptr::null_mut();
            let lib = msg!(device, "newLibraryWithSource:options:error:", Id = nsstring(SHADER), Id = std::ptr::null_mut(), *mut Id = &mut err => Id);
            if lib.is_null() {
                if !err.is_null() {
                    let d = msg!(err, "localizedDescription" => Id);
                    let s = msg!(d, "UTF8String" => *const c_char);
                    if !s.is_null() {
                        eprintln!("scene3d metal: {}", std::ffi::CStr::from_ptr(s).to_string_lossy());
                    }
                }
                release(device);
                return None;
            }
            let none = |f: usize| Att(f, 0, None);
            let solid = [Att(BGRA8, 14, None), Att(RGBA16F, 15, None), none(RGBA16F), none(R16F)];
            let over = [Att(BGRA8, 14, OVER), none(RGBA16F), none(RGBA16F), none(R16F)];
            let points = [Att(BGRA8, 14, OVER), Att(RGBA16F, 15, ONE_ONE), none(RGBA16F), none(R16F)];
            let add = [Att(BGRA8, 14, ADD_A), Att(RGBA16F, 15, ADD_A), none(RGBA16F), none(R16F)];
            let oit = [none(BGRA8), none(RGBA16F), Att(RGBA16F, 15, ONE_ONE), Att(R16F, 15, REVEAL)];
            let bg = pipeline(device, lib, "bg_v", "bg_f", &solid, SAMPLES, true, false);
            let sph = pipeline(device, lib, "sph_v", "sph_f", &solid, SAMPLES, true, true);
            let sph_oit = pipeline(device, lib, "sph_v", "sph_oit_f", &oit, SAMPLES, true, false);
            let boxp = pipeline(device, lib, "box_v", "box_f", &solid, SAMPLES, true, false);
            let box_oit = pipeline(device, lib, "box_v", "box_oit_f", &oit, SAMPLES, true, false);
            let rib = pipeline(device, lib, "rib_v", "rib_f", &over, SAMPLES, true, false);
            let glow = pipeline(device, lib, "glow_v", "glow_f", &add, SAMPLES, true, false);
            let pts = pipeline(device, lib, "pt_v", "pt_f", &points, SAMPLES, true, false);
            let down = pipeline(device, lib, "fs_v", "down_f", &[Att(RGBA16F, 15, None)], 1, false, false);
            let up = pipeline(device, lib, "fs_v", "up_f", &[Att(RGBA16F, 15, ONE_ONE)], 1, false, false);
            let comp = pipeline(device, lib, "fs_v", "comp_f", &[Att(BGRA8, 15, None)], 1, false, false);
            release(lib);
            let queue = msg!(device, "newCommandQueue" => Id);
            let null = std::ptr::null_mut();
            let g = SceneGpu {
                device,
                queue,
                bg,
                sph,
                sph_oit,
                boxp,
                box_oit,
                rib,
                glow,
                pts,
                down,
                up,
                comp,
                ds_write: depth_state(device, 1, true), // Less
                ds_test: depth_state(device, 3, false), // LessEqual
                ds_none: depth_state(device, 7, false), // Always
                inst: null,
                dynb: null,
                n: 0,
                sph_idx: null,
                n_sph: 0,
                box_idx: null,
                n_box: 0,
                segs: null,
                n_seg: 0,
                atlas: null,
                points: null,
                n_pts: 0,
                ms: [null; 5],
                res: [null; 4],
                chain: Vec::new(),
                out: null,
                size: (0, 0),
                in_flight: Vec::new(),
                pending_ids: Vec::new(),
                tag: 0,
                done: Vec::new(),
                shown: Vec::new(),
                gpu_ms: 0.0,
                gpu_end: 0.0,
                presented: 0.0,
                bloom: 0.8,
                points_draw: super::PtParams::default(),
                direct: false,
            };
            if [g.bg, g.sph, g.sph_oit, g.boxp, g.box_oit, g.rib, g.glow, g.pts, g.down, g.up, g.comp, g.queue, g.ds_write, g.ds_test, g.ds_none].iter().any(|p| p.is_null()) {
                return None;
            }
            Some(g)
        }

        /// Upload a new scene (positions, kinds, colours, ribbons, panel values). `atlas` holds
        /// `rows × ATLAS_W` floats, already normalised to −1..1. The dynamic buffer is reset.
        pub fn set_static(&mut self, inst: &[GInst], sph: &[u32], boxes: &[u32], segs: &[GSeg], atlas: &[f32], rows: usize) -> bool {
            unsafe {
                let pool = objc_autoreleasePoolPush();
                for b in [self.inst, self.sph_idx, self.box_idx, self.segs, self.atlas] {
                    release(b);
                }
                self.inst = fill(self.device, inst);
                self.sph_idx = fill(self.device, sph);
                self.box_idx = fill(self.device, boxes);
                self.segs = fill(self.device, segs);
                (self.n, self.n_sph, self.n_box, self.n_seg) = (inst.len(), sph.len(), boxes.len(), segs.len());
                if self.n != self.dyn_len() {
                    release(self.dynb);
                    self.dynb = buffer(self.device, self.n * std::mem::size_of::<GDyn>());
                }
                if !self.dynb.is_null() {
                    std::ptr::write_bytes(msg!(self.dynb, "contents" => *mut c_void) as *mut u8, 0, self.n * std::mem::size_of::<GDyn>());
                }
                let rows = rows.clamp(1, 16384);
                let td = msg!(class("MTLTextureDescriptor"), "texture2DDescriptorWithPixelFormat:width:height:mipmapped:", usize = 55, usize = ATLAS_W, usize = rows, bool = false => Id); // R32Float
                msg!(td, "setUsage:", usize = 1 => ());
                msg!(td, "setStorageMode:", usize = 0 => ());
                self.atlas = msg!(self.device, "newTextureWithDescriptor:", Id = td => Id);
                if !self.atlas.is_null() && atlas.len() >= rows * ATLAS_W {
                    let region = Region { origin: [0, 0, 0], size: [ATLAS_W, rows, 1] };
                    msg!(self.atlas, "replaceRegion:mipmapLevel:withBytes:bytesPerRow:", Region = region, usize = 0, *const c_void = atlas.as_ptr() as *const c_void, usize = ATLAS_W * 4 => ());
                }
                objc_autoreleasePoolPop(pool);
                !(self.inst.is_null() || self.dynb.is_null() || self.atlas.is_null())
            }
        }

        /// Upload the dense point fields (replacing the last ones).
        pub fn set_points(&mut self, pts: &[GPt]) -> bool {
            unsafe {
                release(self.points);
                self.points = fill(self.device, pts);
                self.n_pts = pts.len();
                !self.points.is_null()
            }
        }

        fn dyn_len(&self) -> usize {
            if self.dynb.is_null() {
                return usize::MAX;
            }
            unsafe { msg!(self.dynb, "length" => usize) / std::mem::size_of::<GDyn>() }
        }

        /// The per-node state, written in place (shared memory; the GPU is idle between frames).
        pub fn dyn_mut(&mut self) -> &mut [GDyn] {
            if self.dynb.is_null() || self.n == 0 {
                return &mut [];
            }
            unsafe { std::slice::from_raw_parts_mut(msg!(self.dynb, "contents" => *mut c_void) as *mut GDyn, self.n) }
        }

        unsafe fn target(&mut self, w: usize, h: usize) -> bool {
            if self.size == (w, h) && !self.res[0].is_null() {
                return true;
            }
            for t in self.ms.iter().chain(&self.res).chain(&self.chain).chain([&self.out]) {
                release(*t);
            }
            let d = self.device;
            // Memoryless multisample attachments where the GPU supports it (Apple), else private.
            let ms = |fmt: usize| -> Id {
                let t = texture(d, fmt, w, h, SAMPLES, 4, 3);
                if t.is_null() {
                    texture(d, fmt, w, h, SAMPLES, 4, 2)
                } else {
                    t
                }
            };
            self.ms = [ms(BGRA8), ms(RGBA16F), ms(RGBA16F), ms(R16F), ms(DEPTH32F)];
            self.res = [texture(d, BGRA8, w, h, 1, 5, 2), texture(d, RGBA16F, w, h, 1, 5, 2), texture(d, RGBA16F, w, h, 1, 5, 2), texture(d, R16F, w, h, 1, 5, 2)];
            self.chain = (1..=BLOOM_LEVELS).map(|k| texture(d, RGBA16F, (w >> k).max(1), (h >> k).max(1), 1, 5, 2)).collect();
            self.out = texture(d, BGRA8, w, h, 1, 5, 0); // Shared: read back when not in a window
            self.size = (w, h);
            !(self.ms.iter().chain(&self.res).chain(&self.chain).any(|t| t.is_null()) || self.out.is_null())
        }

        /// Draw a `w × h` pixel frame and read it back as opaque ARGB words (the canvas format).
        pub fn render(&mut self, w: usize, h: usize, u: &Uniforms, out: &mut Vec<u32>) -> bool {
            if w == 0 || h == 0 || w > 16384 || h > 16384 || self.inst.is_null() {
                return false;
            }
            unsafe {
                let pool = objc_autoreleasePoolPush();
                let ok = self.frame(w, h, u, Some(out), std::ptr::null_mut());
                objc_autoreleasePoolPop(pool);
                ok
            }
        }

        /// Draw a `w × h` pixel frame straight into a `CAMetalLayer` (`modeldive_ui::surface`):
        /// presented with the window's own transaction, never read back.
        // `layer` is an Objective-C object from `surface::layer`, only messaged, never read.
        #[allow(clippy::not_unsafe_ptr_arg_deref)]
        pub fn present(&mut self, layer: *mut c_void, w: usize, h: usize, u: &Uniforms) -> bool {
            if w == 0 || h == 0 || w > 16384 || h > 16384 || self.inst.is_null() || layer.is_null() {
                return false;
            }
            unsafe {
                let pool = objc_autoreleasePoolPush();
                let ok = self.frame(w, h, u, None, layer);
                objc_autoreleasePoolPop(pool);
                ok
            }
        }

        /// Read the timings of frames that finished or reached the screen since the last call.
        unsafe fn collect(&mut self) {
            let mut keep = Vec::new();
            for (cb, tag) in std::mem::take(&mut self.in_flight) {
                let st = msg!(cb, "status" => usize);
                if st == 4 {
                    let (s, e) = (msg!(cb, "GPUStartTime" => f64), msg!(cb, "GPUEndTime" => f64));
                    self.gpu_ms = ((e - s) * 1000.0) as f32;
                    self.gpu_end = e;
                    self.done.push((tag, e, self.gpu_ms));
                    release(cb);
                } else if st == 5 || keep.len() >= 3 {
                    release(cb); // Error, or too many waiting
                } else {
                    keep.push((cb, tag));
                }
            }
            self.in_flight = keep;
            let got: Vec<(u64, f64)> = PRESENTED_LOG.lock().map(|mut q| std::mem::take(&mut *q)).unwrap_or_default();
            for (did, t) in got {
                if let Some(pos) = self.pending_ids.iter().position(|&(id, _)| id == did) {
                    let (_, tag) = self.pending_ids.remove(pos);
                    self.presented = t;
                    self.shown.push((tag, t));
                }
            }
            if self.pending_ids.len() > 256 {
                let n = self.pending_ids.len() - 128;
                self.pending_ids.drain(..n);
            }
            if self.done.len() > 512 {
                self.done.drain(..256);
            }
            if self.shown.len() > 512 {
                self.shown.drain(..256);
            }
        }

        /// Wait for the frames in flight and read their timings (tests, latency probes).
        pub fn settle(&mut self) {
            unsafe {
                for (cb, _) in &self.in_flight {
                    msg!(*cb, "waitUntilCompleted" => ());
                }
                self.collect();
            }
        }

        unsafe fn pass(&self, cb: Id, atts: &[(Id, Id, usize, usize, [f64; 4])], depth: Option<Id>) -> Id {
            let pass = msg!(class("MTLRenderPassDescriptor"), "renderPassDescriptor" => Id);
            let cas = msg!(pass, "colorAttachments" => Id);
            for (k, &(tex, resolve, load, store, clear)) in atts.iter().enumerate() {
                let ca = msg!(cas, "objectAtIndexedSubscript:", usize = k => Id);
                msg!(ca, "setTexture:", Id = tex => ());
                if !resolve.is_null() {
                    msg!(ca, "setResolveTexture:", Id = resolve => ());
                }
                msg!(ca, "setLoadAction:", usize = load => ());
                msg!(ca, "setStoreAction:", usize = store => ());
                msg!(ca, "setClearColor:", Clear = Clear { r: clear[0], g: clear[1], b: clear[2], a: clear[3] } => ());
            }
            if let Some(dt) = depth {
                let da = msg!(pass, "depthAttachment" => Id);
                msg!(da, "setTexture:", Id = dt => ());
                msg!(da, "setLoadAction:", usize = 2 => ());
                msg!(da, "setStoreAction:", usize = 0 => ());
                msg!(da, "setClearDepth:", f64 = 1.0 => ());
            }
            msg!(cb, "renderCommandEncoderWithDescriptor:", Id = pass => Id)
        }

        unsafe fn frame(&mut self, w: usize, h: usize, u: &Uniforms, out: Option<&mut Vec<u32>>, layer: Id) -> bool {
            if !self.target(w, h) {
                return false;
            }
            self.collect();
            // Where the composite goes: the window's drawable, or a texture read back.
            let mut drawable: Id = std::ptr::null_mut();
            let target = if layer.is_null() {
                self.out
            } else {
                msg!(layer, "setDevice:", Id = self.device => ());
                drawable = msg!(layer, "nextDrawable" => Id);
                if drawable.is_null() {
                    return false;
                }
                msg!(drawable, "texture" => Id)
            };
            self.direct = !layer.is_null();
            let cb = msg!(self.queue, "commandBuffer" => Id);
            let z = [0.0; 4];
            // 1. Scene: solid parts, dense points, ribbons, glow, then the dimmed parts as
            //    weighted blended transparency, all in one multisampled pass.
            let enc = self.pass(
                cb,
                &[(self.ms[0], self.res[0], 0, 2, z), (self.ms[1], self.res[1], 2, 2, z), (self.ms[2], self.res[2], 2, 2, z), (self.ms[3], self.res[3], 2, 2, [1.0, 1.0, 1.0, 1.0])],
                Some(self.ms[4]),
            );
            let ub = u as *const Uniforms as *const c_void;
            let ul = std::mem::size_of::<Uniforms>();
            let (m0, m1) = (0u32, 1u32);
            msg!(enc, "setVertexBuffer:offset:atIndex:", Id = self.inst, usize = 0, usize = 0 => ());
            msg!(enc, "setVertexBuffer:offset:atIndex:", Id = self.dynb, usize = 0, usize = 1 => ());
            msg!(enc, "setVertexBytes:length:atIndex:", *const c_void = ub, usize = ul, usize = 2 => ());
            msg!(enc, "setFragmentBytes:length:atIndex:", *const c_void = ub, usize = ul, usize = 2 => ());
            msg!(enc, "setVertexBytes:length:atIndex:", *const c_void = &m0 as *const u32 as *const c_void, usize = 4, usize = 5 => ());
            msg!(enc, "setFragmentTexture:atIndex:", Id = self.atlas, usize = 0 => ());
            msg!(enc, "setRenderPipelineState:", Id = self.bg => ());
            msg!(enc, "setDepthStencilState:", Id = self.ds_none => ());
            msg!(enc, "drawPrimitives:vertexStart:vertexCount:", usize = 3, usize = 0, usize = 3 => ());
            msg!(enc, "setDepthStencilState:", Id = self.ds_write => ());
            if self.n_box > 0 {
                msg!(enc, "setRenderPipelineState:", Id = self.boxp => ());
                msg!(enc, "setVertexBuffer:offset:atIndex:", Id = self.box_idx, usize = 0, usize = 3 => ());
                msg!(enc, "drawPrimitives:vertexStart:vertexCount:instanceCount:", usize = 3, usize = 0, usize = 36, usize = self.n_box => ());
            }
            if self.n_sph > 0 {
                msg!(enc, "setRenderPipelineState:", Id = self.sph => ());
                msg!(enc, "setVertexBuffer:offset:atIndex:", Id = self.sph_idx, usize = 0, usize = 3 => ());
                msg!(enc, "drawPrimitives:vertexStart:vertexCount:instanceCount:", usize = 4, usize = 0, usize = 4, usize = self.n_sph => ());
            }
            msg!(enc, "setDepthStencilState:", Id = self.ds_test => ());
            let pd = self.points_draw;
            if self.n_pts > 0 && pd.count > 0 && !self.points.is_null() {
                let pd = super::PtParams { count: pd.count.min(self.n_pts as u32), stride: pd.stride.max(1), ..pd };
                msg!(enc, "setRenderPipelineState:", Id = self.pts => ());
                msg!(enc, "setVertexBuffer:offset:atIndex:", Id = self.points, usize = 0, usize = 6 => ());
                msg!(enc, "setVertexBytes:length:atIndex:", *const c_void = &pd as *const super::PtParams as *const c_void, usize = std::mem::size_of::<super::PtParams>(), usize = 7 => ());
                let n = (pd.count as usize).div_ceil(pd.stride as usize);
                msg!(enc, "drawPrimitives:vertexStart:vertexCount:instanceCount:", usize = 4, usize = 0, usize = 4, usize = n => ());
            }
            if self.n_seg > 0 {
                msg!(enc, "setRenderPipelineState:", Id = self.rib => ());
                msg!(enc, "setVertexBuffer:offset:atIndex:", Id = self.segs, usize = 0, usize = 4 => ());
                msg!(enc, "drawPrimitives:vertexStart:vertexCount:instanceCount:", usize = 4, usize = 0, usize = 26, usize = self.n_seg => ());
            }
            msg!(enc, "setRenderPipelineState:", Id = self.glow => ());
            msg!(enc, "drawPrimitives:vertexStart:vertexCount:instanceCount:", usize = 4, usize = 0, usize = 4, usize = self.n => ());
            // Transparency: only the dimmed parts (mode 1), depth tested, not written.
            msg!(enc, "setVertexBytes:length:atIndex:", *const c_void = &m1 as *const u32 as *const c_void, usize = 4, usize = 5 => ());
            if self.n_box > 0 {
                msg!(enc, "setRenderPipelineState:", Id = self.box_oit => ());
                msg!(enc, "setVertexBuffer:offset:atIndex:", Id = self.box_idx, usize = 0, usize = 3 => ());
                msg!(enc, "drawPrimitives:vertexStart:vertexCount:instanceCount:", usize = 3, usize = 0, usize = 36, usize = self.n_box => ());
            }
            if self.n_sph > 0 {
                msg!(enc, "setRenderPipelineState:", Id = self.sph_oit => ());
                msg!(enc, "setVertexBuffer:offset:atIndex:", Id = self.sph_idx, usize = 0, usize = 3 => ());
                msg!(enc, "drawPrimitives:vertexStart:vertexCount:instanceCount:", usize = 4, usize = 0, usize = 4, usize = self.n_sph => ());
            }
            msg!(enc, "endEncoding" => ());
            // 2. Bloom: downsample the emissive buffer five times, then add each level back up.
            let texel = |t: Id| -> [f32; 4] {
                let (tw, th) = (msg!(t, "width" => usize), msg!(t, "height" => usize));
                [1.0 / tw.max(1) as f32, 1.0 / th.max(1) as f32, 0.0, 0.0]
            };
            let bloom = self.bloom > 0.0 && self.chain.len() == BLOOM_LEVELS;
            if bloom {
                let mut src = self.res[1];
                for k in 0..BLOOM_LEVELS {
                    let dst = self.chain[k];
                    let e = self.pass(cb, &[(dst, std::ptr::null_mut(), 0, 1, z)], None);
                    let t = texel(src);
                    msg!(e, "setRenderPipelineState:", Id = self.down => ());
                    msg!(e, "setFragmentTexture:atIndex:", Id = src, usize = 0 => ());
                    msg!(e, "setFragmentBytes:length:atIndex:", *const c_void = t.as_ptr() as *const c_void, usize = 16, usize = 0 => ());
                    msg!(e, "drawPrimitives:vertexStart:vertexCount:", usize = 3, usize = 0, usize = 3 => ());
                    msg!(e, "endEncoding" => ());
                    src = dst;
                }
                for k in (0..BLOOM_LEVELS - 1).rev() {
                    let (dst, src) = (self.chain[k], self.chain[k + 1]);
                    let e = self.pass(cb, &[(dst, std::ptr::null_mut(), 1, 1, z)], None); // Load, Store
                    let t = texel(src);
                    msg!(e, "setRenderPipelineState:", Id = self.up => ());
                    msg!(e, "setFragmentTexture:atIndex:", Id = src, usize = 0 => ());
                    msg!(e, "setFragmentBytes:length:atIndex:", *const c_void = t.as_ptr() as *const c_void, usize = 16, usize = 0 => ());
                    msg!(e, "drawPrimitives:vertexStart:vertexCount:", usize = 3, usize = 0, usize = 3 => ());
                    msg!(e, "endEncoding" => ());
                }
            }
            // 3. Composite into the target.
            let e = self.pass(cb, &[(target, std::ptr::null_mut(), 0, 1, z)], None);
            let k = [if bloom { self.bloom } else { 0.0 }, 0.0, 0.0, 0.0f32];
            msg!(e, "setRenderPipelineState:", Id = self.comp => ());
            for (i, t) in [self.res[0], self.res[2], self.res[3], if bloom { self.chain[0] } else { self.res[1] }].into_iter().enumerate() {
                msg!(e, "setFragmentTexture:atIndex:", Id = t, usize = i => ());
            }
            msg!(e, "setFragmentBytes:length:atIndex:", *const c_void = k.as_ptr() as *const c_void, usize = 16, usize = 0 => ());
            msg!(e, "drawPrimitives:vertexStart:vertexCount:", usize = 3, usize = 0, usize = 3 => ());
            msg!(e, "endEncoding" => ());
            msg!(cb, "commit" => ());
            if let Some(out) = out {
                msg!(cb, "waitUntilCompleted" => ());
                let (s, e) = (msg!(cb, "GPUStartTime" => f64), msg!(cb, "GPUEndTime" => f64));
                self.gpu_ms = ((e - s) * 1000.0) as f32;
                self.gpu_end = e;
                self.done.push((self.tag, e, self.gpu_ms));
                if msg!(cb, "status" => usize) != 4 {
                    return false; // not Completed
                }
                out.resize(w * h, 0);
                let region = Region { origin: [0, 0, 0], size: [w, h, 1] };
                msg!(self.out, "getBytes:bytesPerRow:fromRegion:mipmapLevel:", *mut c_void = out.as_mut_ptr() as *mut c_void, usize = w * 4, Region = region, usize = 0 => ());
                return true;
            }
            // In the window: scheduled is enough, then attach a global presented handler (no
            // drawable retention) and present inside the window's transaction.
            msg!(cb, "waitUntilScheduled" => ());
            let did = msg!(drawable, "drawableID" => u64);
            msg!(drawable, "addPresentedHandler:", Id = presented_block_ptr() => ());
            msg!(drawable, "present" => ());
            self.in_flight.push((msg!(cb, "retain" => Id), self.tag));
            self.pending_ids.push((did, self.tag));
            true
        }
    }

    impl Drop for SceneGpu {
        fn drop(&mut self) {
            unsafe {
                for (cb, _) in &self.in_flight {
                    msg!(*cb, "waitUntilCompleted" => ());
                }
                for (o, _) in &self.in_flight {
                    release(*o);
                }
                for o in self.ms.iter().chain(&self.res).chain(&self.chain) {
                    release(*o);
                }
                for o in [
                    self.out, self.points, self.atlas, self.segs, self.box_idx, self.sph_idx, self.dynb, self.inst, self.ds_none, self.ds_test, self.ds_write, self.comp, self.up, self.down, self.pts, self.glow, self.rib, self.box_oit, self.boxp, self.sph_oit, self.sph, self.bg, self.queue,
                    self.device,
                ] {
                    release(o);
                }
            }
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod imp {
    //! Linux / Windows: no GPU path yet (see ARCHITECTURE "Desktop 3-D Live" → other platforms);
    //! `new` returns None and the CPU canvas draws.
    use super::{GDyn, GInst, GPt, GSeg, PtParams, Uniforms};
    #[cfg(test)]
    pub fn has_device() -> bool {
        false
    }

    pub struct SceneGpu {
        pub gpu_ms: f32,
        pub gpu_end: f64,
        pub presented: f64,
        pub bloom: f32,
        pub points_draw: PtParams,
        pub direct: bool,
        pub tag: u64,
        pub done: Vec<(u64, f64, f32)>,
        pub shown: Vec<(u64, f64)>,
    }
    impl SceneGpu {
        pub fn new() -> Option<SceneGpu> {
            None
        }
        pub fn set_static(&mut self, _: &[GInst], _: &[u32], _: &[u32], _: &[GSeg], _: &[f32], _: usize) -> bool {
            false
        }
        pub fn dyn_mut(&mut self) -> &mut [GDyn] {
            &mut []
        }
        pub fn render(&mut self, _: usize, _: usize, _: &Uniforms, _: &mut Vec<u32>) -> bool {
            false
        }
        pub fn present(&mut self, _: *mut std::ffi::c_void, _: usize, _: usize, _: &Uniforms) -> bool {
            false
        }
        pub fn set_points(&mut self, _: &[GPt]) -> bool {
            false
        }
        pub fn settle(&mut self) {}
    }
}

pub use imp::SceneGpu;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_match_the_shader() {
        assert_eq!(std::mem::size_of::<GInst>(), 64);
        assert_eq!(std::mem::size_of::<GDyn>(), 16);
        assert_eq!(std::mem::size_of::<GSeg>(), 32);
        assert_eq!(std::mem::size_of::<GPt>(), 32);
        assert_eq!(std::mem::size_of::<PtParams>(), 16);
        assert_eq!(std::mem::size_of::<Uniforms>(), 22 * 16);
        assert_eq!(pack_rgba(1.0, 0.0, 0.0, 1.0), 0xff0000ff);
    }

    /// The Metal renderer, or None only on a machine without any Metal device: when there is one,
    /// a shader or pipeline that does not build fails the test instead of skipping it.
    fn gpu() -> Option<SceneGpu> {
        let g = SceneGpu::new();
        assert!(g.is_some() || !super::imp::has_device(), "a Metal device is present but the scene renderer did not start");
        g
    }

    /// Renders a tiny scene when Metal is present (ignored on other systems): the centre pixel is the
    /// sphere's colour, not the page.
    #[test]
    #[cfg_attr(not(target_os = "macos"), ignore = "Metal is macOS only")]
    fn metal_draws_a_sphere() {
        let Some(mut g) = gpu() else { return };
        let inst = [GInst { p: [0.0, 0.0, 2.0], size: 0.5, q: [0.0, 0.0, 2.0], kind: 0, color: pack_rgba(1.0, 0.0, 0.0, 1.0), alpha: 1.0, row: -1, ..Default::default() }];
        assert!(g.set_static(&inst, &[0], &[], &[], &vec![0.0; ATLAS_W], 1));
        let u = Uniforms {
            eye: [0.0, 0.0, 0.0, 100.0],
            right: [1.0, 0.0, 0.0, 1.0],
            up: [0.0, 1.0, 0.0, 8.0],
            fwd: [0.0, 0.0, 1.0, 1.0],
            vp: [64.0, 64.0, 32.0, 32.0],
            light: [0.0, 0.0, -1.0, 0.0],
            light_w: [0.0, 0.0, -1.0, 0.0],
            page: [1.0, 1.0, 1.0, 1.0],
            ..Default::default()
        };
        let mut out = Vec::new();
        assert!(g.render(64, 64, &u, &mut out));
        let c = out[32 * 64 + 32];
        assert!((c >> 16) & 0xff > ((c >> 8) & 0xff) + 60, "centre {c:08x}");
        assert_eq!(out[0] >> 24, 0xff);
        assert!(out[0] & 0xff > 200, "corner is page: {:08x}", out[0]);
    }

    fn uniforms() -> Uniforms {
        Uniforms {
            eye: [0.0, 0.0, 0.0, 100.0],
            right: [1.0, 0.0, 0.0, 1.0],
            up: [0.0, 1.0, 0.0, 8.0],
            fwd: [0.0, 0.0, 1.0, 1.0],
            vp: [64.0, 64.0, 32.0, 32.0],
            light: [0.0, 0.0, -1.0, 0.0],
            light_w: [0.0, 0.0, -1.0, 0.0],
            page: [1.0, 1.0, 1.0, 1.0],
            misc: [0.0, 0.55, 0.0, 0.3],
            ..Default::default()
        }
    }

    /// A dimmed sphere in front of a red one is see-through (order-independent transparency):
    /// the centre keeps red, mixed with the dimmed blue.
    #[test]
    #[cfg_attr(not(target_os = "macos"), ignore = "Metal is macOS only")]
    fn metal_dimmed_parts_are_transparent() {
        let Some(mut g) = gpu() else { return };
        let s = |z: f32, c: u32| GInst { p: [0.0, 0.0, z], size: 0.5, q: [0.0, 0.0, z], kind: 0, color: c, alpha: 1.0, row: -1, ..Default::default() };
        let inst = [s(3.0, pack_rgba(1.0, 0.0, 0.0, 1.0)), s(2.0, pack_rgba(0.0, 0.0, 1.0, 1.0))];
        assert!(g.set_static(&inst, &[0, 1], &[], &[], &vec![0.0; ATLAS_W], 1));
        g.bloom = 0.0;
        let mut out = Vec::new();
        assert!(g.render(64, 64, &uniforms(), &mut out));
        let c = out[32 * 64 + 32];
        assert!(c & 0xff > ((c >> 16) & 0xff) + 60, "front sphere solid blue: {c:08x}");
        g.dyn_mut()[1].flags = F_DIM;
        assert!(g.render(64, 64, &uniforms(), &mut out));
        let c = out[32 * 64 + 32];
        let (r, b) = ((c >> 16) & 0xff, c & 0xff);
        assert!(r > 120 && b > 30, "red shows through the dimmed blue: {c:08x}");
    }

    /// Dense points draw, and the bloom chain spreads light from a selected sphere past its edge.
    #[test]
    #[cfg_attr(not(target_os = "macos"), ignore = "Metal is macOS only")]
    fn metal_points_and_bloom() {
        let Some(mut g) = gpu() else { return };
        let inst = [GInst { p: [0.0, 0.0, 4.0], size: 0.3, q: [0.0, 0.0, 4.0], kind: 0, color: pack_rgba(0.2, 0.2, 0.2, 1.0), alpha: 1.0, row: -1, ..Default::default() }];
        assert!(g.set_static(&inst, &[0], &[], &[], &vec![0.0; ATLAS_W], 1));
        let mut u = uniforms();
        u.page = [0.0, 0.0, 0.0, 1.0];
        u.sel = [1.0, 1.0, 0.0, 1.0];
        g.dyn_mut()[0].flags = F_SEL;
        let mut out = Vec::new();
        g.bloom = 0.0;
        assert!(g.render(64, 64, &u, &mut out));
        let probe = |o: &Vec<u32>| (o[32 * 64 + 54] >> 16) & 0xff;
        let without = probe(&out);
        g.bloom = 2.0;
        assert!(g.render(64, 64, &u, &mut out));
        assert!(probe(&out) > without + 3, "bloom reaches past the halo: {} vs {without}", probe(&out));
        let pts: Vec<GPt> = (0..400).map(|i| GPt { p: [(i % 20) as f32 * 0.05 - 0.5, (i / 20) as f32 * 0.05 - 0.5, 2.0], v: 1.0, color: pack_rgba(0.0, 1.0, 0.0, 1.0), _pad: [0; 3] }).collect();
        assert!(g.set_points(&pts));
        g.points_draw = PtParams { stride: 1, count: 400, size: 0.01, dim: 0.0 };
        g.dyn_mut()[0].flags = 0;
        assert!(g.render(64, 64, &u, &mut out));
        let green = out.iter().filter(|c| (*c >> 8) & 0xff > 100).count();
        assert!(green > 100, "points drawn: {green}");
    }
}
