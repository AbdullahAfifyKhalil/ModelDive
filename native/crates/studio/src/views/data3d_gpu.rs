//! Datasets 3-D on the GPU (macOS, Metal through the Objective-C runtime, no crates): the point
//! sprites — the costly part of a frame with 100k–1M points — are drawn as instanced quads,
//! one instance per point, in the back-to-front order the CPU already sorted them in, with
//! premultiplied "over" blending. The fragment shader shades each sprite like the CPU sprite
//! (Lambert from the upper left, a soft highlight, antialiased edge, a ring for selected
//! points). The frame is read back into the canvas (the UI is a pixel buffer); grid, axes,
//! edges and labels stay on the CPU. Elsewhere (Windows, Linux) or if Metal is missing, the
//! CPU sprite path runs.

/// One point as the GPU draws it: screen position and radius in device pixels, colour packed
/// little-endian R, G, B, A (alpha = opacity, not premultiplied), and the selection ring radius
/// (0 = none).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Inst {
    pub x: f32,
    pub y: f32,
    pub r: f32,
    pub color: u32,
    pub ring: f32,
    pub _pad: f32,
}

#[cfg(target_os = "macos")]
mod imp {
    use super::Inst;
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

    const SHADER: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Inst { float x; float y; float r; uint color; float ring; float pad; };
struct U { float2 vp; float2 pad; float4 ring; };
struct V { float4 pos [[position]]; float2 uv; float4 col; float r [[flat]]; float ring [[flat]]; };
vertex V vmain(uint vid [[vertex_id]], uint iid [[instance_id]], const device Inst* inst [[buffer(0)]], constant U& u [[buffer(1)]]) {
    Inst p = inst[iid];
    float2 c = float2((vid & 1u) ? 1.0 : -1.0, (vid & 2u) ? 1.0 : -1.0);
    float ext = max(p.r, p.ring) + 1.5;
    float2 px = float2(p.x, p.y) + c * ext;
    V o;
    o.pos = float4(px.x / u.vp.x * 2.0 - 1.0, 1.0 - px.y / u.vp.y * 2.0, 0.0, 1.0);
    o.uv = c * ext;
    o.col = unpack_unorm4x8_to_float(p.color);
    o.r = p.r;
    o.ring = p.ring;
    return o;
}
fragment float4 fmain(V in [[stage_in]], constant U& u [[buffer(1)]]) {
    float d = length(in.uv);
    float r = max(in.r, 0.5);
    float cov = clamp(r + 0.5 - d, 0.0, 1.0);
    float2 n2 = in.uv / r;
    float nz = sqrt(max(1.0 - dot(n2, n2), 0.0));
    float l = max(-0.45 * n2.x - 0.55 * n2.y + 0.7 * nz, 0.0);
    float shade = min(0.55 + 0.45 * l + pow(l, 12.0) * 0.35, 1.3);
    float a = cov * in.col.a;
    float4 o = float4(min(in.col.rgb * shade, 1.0) * a, a);
    if (in.ring > 0.0) {
        float ra = clamp(1.0 - abs(d - in.ring), 0.0, 1.0) * u.ring.a;
        o = float4(u.ring.rgb * ra, ra) + o * (1.0 - ra);
    }
    return o;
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

    pub struct Gpu {
        queue: Id,
        device: Id,
        pipeline: Id,
        buffer: Id,
        cap: usize,
        texture: Id,
        size: (usize, usize),
    }

    // Metal objects are thread-safe to use from one thread at a time; the view owns this.
    unsafe impl Send for Gpu {}

    impl Gpu {
        pub fn new() -> Option<Gpu> {
            if std::env::var_os("MODELDIVE_DATA3D_CPU").is_some() {
                return None;
            }
            unsafe {
                let pool = objc_autoreleasePoolPush();
                let r = Self::make();
                objc_autoreleasePoolPop(pool);
                r
            }
        }

        unsafe fn nsstring(s: &str) -> Id {
            let c = CString::new(s).expect("string");
            msg!(class("NSString"), "stringWithUTF8String:", *const c_char = c.as_ptr() => Id)
        }

        unsafe fn make() -> Option<Gpu> {
            let device = MTLCreateSystemDefaultDevice();
            if device.is_null() {
                return None;
            }
            let queue = msg!(device, "newCommandQueue" => Id);
            let mut err: Id = std::ptr::null_mut();
            let lib = msg!(device, "newLibraryWithSource:options:error:", Id = Self::nsstring(SHADER), Id = std::ptr::null_mut(), *mut Id = &mut err => Id);
            if lib.is_null() {
                return None;
            }
            let vf = msg!(lib, "newFunctionWithName:", Id = Self::nsstring("vmain") => Id);
            let ff = msg!(lib, "newFunctionWithName:", Id = Self::nsstring("fmain") => Id);
            let desc = msg!(msg!(class("MTLRenderPipelineDescriptor"), "alloc" => Id), "init" => Id);
            msg!(desc, "setVertexFunction:", Id = vf => ());
            msg!(desc, "setFragmentFunction:", Id = ff => ());
            let ca = msg!(msg!(desc, "colorAttachments" => Id), "objectAtIndexedSubscript:", usize = 0 => Id);
            msg!(ca, "setPixelFormat:", usize = 80 => ()); // BGRA8Unorm
            msg!(ca, "setBlendingEnabled:", bool = true => ());
            msg!(ca, "setSourceRGBBlendFactor:", usize = 1 => ()); // One
            msg!(ca, "setDestinationRGBBlendFactor:", usize = 5 => ()); // OneMinusSourceAlpha
            msg!(ca, "setSourceAlphaBlendFactor:", usize = 1 => ());
            msg!(ca, "setDestinationAlphaBlendFactor:", usize = 5 => ());
            let pipeline = msg!(device, "newRenderPipelineStateWithDescriptor:error:", Id = desc, *mut Id = &mut err => Id);
            msg!(desc, "release" => ());
            msg!(vf, "release" => ());
            msg!(ff, "release" => ());
            msg!(lib, "release" => ());
            if pipeline.is_null() {
                return None;
            }
            Some(Gpu { queue, device, pipeline, buffer: std::ptr::null_mut(), cap: 0, texture: std::ptr::null_mut(), size: (0, 0) })
        }

        /// Draw `inst` (already back to front) into a transparent `w × h` frame and read it back
        /// as premultiplied ARGB words (the canvas format).
        pub fn render(&mut self, w: usize, h: usize, inst: &[Inst], ring: [f32; 4], out: &mut Vec<u32>) -> bool {
            if w == 0 || h == 0 || w > 16384 || h > 16384 {
                return false;
            }
            unsafe {
                let pool = objc_autoreleasePoolPush();
                let ok = self.frame(w, h, inst, ring, out);
                objc_autoreleasePoolPop(pool);
                ok
            }
        }

        unsafe fn frame(&mut self, w: usize, h: usize, inst: &[Inst], ring: [f32; 4], out: &mut Vec<u32>) -> bool {
            if self.size != (w, h) || self.texture.is_null() {
                if !self.texture.is_null() {
                    msg!(self.texture, "release" => ());
                }
                let td = msg!(class("MTLTextureDescriptor"), "texture2DDescriptorWithPixelFormat:width:height:mipmapped:", usize = 80, usize = w, usize = h, bool = false => Id);
                msg!(td, "setUsage:", usize = 5 => ()); // ShaderRead | RenderTarget
                msg!(td, "setStorageMode:", usize = 0 => ()); // Shared
                self.texture = msg!(self.device, "newTextureWithDescriptor:", Id = td => Id);
                if self.texture.is_null() {
                    return false;
                }
                self.size = (w, h);
            }
            let bytes = std::mem::size_of_val(inst).max(64);
            if self.cap < bytes {
                if !self.buffer.is_null() {
                    msg!(self.buffer, "release" => ());
                }
                let cap = bytes.next_power_of_two();
                self.buffer = msg!(self.device, "newBufferWithLength:options:", usize = cap, usize = 0 => Id);
                if self.buffer.is_null() {
                    self.cap = 0;
                    return false;
                }
                self.cap = cap;
            }
            let dst = msg!(self.buffer, "contents" => *mut c_void) as *mut Inst;
            std::ptr::copy_nonoverlapping(inst.as_ptr(), dst, inst.len());
            let cb = msg!(self.queue, "commandBuffer" => Id);
            let pass = msg!(class("MTLRenderPassDescriptor"), "renderPassDescriptor" => Id);
            let ca = msg!(msg!(pass, "colorAttachments" => Id), "objectAtIndexedSubscript:", usize = 0 => Id);
            msg!(ca, "setTexture:", Id = self.texture => ());
            msg!(ca, "setLoadAction:", usize = 2 => ()); // Clear
            msg!(ca, "setStoreAction:", usize = 1 => ()); // Store
            msg!(ca, "setClearColor:", Clear = Clear { r: 0.0, g: 0.0, b: 0.0, a: 0.0 } => ());
            let enc = msg!(cb, "renderCommandEncoderWithDescriptor:", Id = pass => Id);
            msg!(enc, "setRenderPipelineState:", Id = self.pipeline => ());
            let u: [f32; 8] = [w as f32, h as f32, 0.0, 0.0, ring[0], ring[1], ring[2], ring[3]];
            msg!(enc, "setVertexBuffer:offset:atIndex:", Id = self.buffer, usize = 0, usize = 0 => ());
            msg!(enc, "setVertexBytes:length:atIndex:", *const c_void = u.as_ptr() as *const c_void, usize = 32, usize = 1 => ());
            msg!(enc, "setFragmentBytes:length:atIndex:", *const c_void = u.as_ptr() as *const c_void, usize = 32, usize = 1 => ());
            if !inst.is_empty() {
                msg!(enc, "drawPrimitives:vertexStart:vertexCount:instanceCount:", usize = 4, usize = 0, usize = 4, usize = inst.len() => ());
            }
            msg!(enc, "endEncoding" => ());
            msg!(cb, "commit" => ());
            msg!(cb, "waitUntilCompleted" => ());
            out.resize(w * h, 0);
            let region = Region { origin: [0, 0, 0], size: [w, h, 1] };
            msg!(self.texture, "getBytes:bytesPerRow:fromRegion:mipmapLevel:", *mut c_void = out.as_mut_ptr() as *mut c_void, usize = w * 4, Region = region, usize = 0 => ());
            true
        }
    }

    impl Drop for Gpu {
        fn drop(&mut self) {
            unsafe {
                for o in [self.texture, self.buffer, self.pipeline, self.queue] {
                    if !o.is_null() {
                        msg!(o, "release" => ());
                    }
                }
            }
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod imp {
    use super::Inst;
    pub struct Gpu;
    impl Gpu {
        pub fn new() -> Option<Gpu> {
            None
        }
        pub fn render(&mut self, _w: usize, _h: usize, _inst: &[Inst], _ring: [f32; 4], _out: &mut Vec<u32>) -> bool {
            false
        }
    }
}

pub use imp::Gpu;
