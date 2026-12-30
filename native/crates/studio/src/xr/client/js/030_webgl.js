  // ------------------------------------------------------------------------------------------
  // WebGL

  const canvas = $('gl');
  const gl = canvas.getContext('webgl2', { antialias: true, alpha: true, xrCompatible: true });
  if (!gl) {
    setStatus(T('This browser has no WebGL 2'), 'bad');
    return;
  }

  function compile(vs, fs) {
    const p = gl.createProgram();
    for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const s = gl.createShader(type);
      gl.shaderSource(s, '#version 300 es\nprecision highp float;\n' + src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      gl.attachShader(p, s);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const u = {};
    const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) { const a = gl.getActiveUniform(p, i); u[a.name] = gl.getUniformLocation(p, a.name); }
    return { p, u };
  }

  const LIGHT = `
     // Shading shared by meshes, tubes and terrain: GGX key light + hemisphere ambient, Schlick
     // fresnel rim, emissive ramp, subtle surface noise, depth fog, ACES tone mapping (when the
     // frame is not post-processed).
     uniform vec3 uEye; uniform vec4 uFog; uniform float uTone; uniform float uTime; uniform vec3 uLight; uniform vec3 uLightCol;
     float hash(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
     vec3 aces(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }
     vec3 shade(vec3 base, vec3 N, vec3 P, float rough, float metal, float emit, float dist) {
       vec3 V = normalize(uEye - P);
       vec3 L = normalize(dot(uLight, uLight) > 0.0 ? uLight : vec3(0.45, 1.0, 0.55));
       vec3 H = normalize(L + V);
       float nl = max(dot(N, L), 0.0), nv = max(dot(N, V), 1e-3), nh = max(dot(N, H), 0.0);
       float a = rough * rough, a2 = a * a;
       float d = a2 / (3.14159 * pow(nh * nh * (a2 - 1.0) + 1.0, 2.0));
       vec3 f0 = mix(vec3(0.04), base, metal);
       vec3 F = f0 + (1.0 - f0) * pow(1.0 - max(dot(H, V), 0.0), 5.0);
       float k = (rough + 1.0) * (rough + 1.0) / 8.0;
       float g = (nl / (nl * (1.0 - k) + k)) * (nv / (nv * (1.0 - k) + k));
       vec3 spec = d * F * g / max(4.0 * nl * nv, 1e-3);
       vec3 diff = (1.0 - F) * (1.0 - metal) * base / 3.14159;
       vec3 sky = vec3(0.55, 0.62, 0.8), ground = vec3(0.12, 0.1, 0.09);
       vec3 amb = mix(ground, sky, N.y * 0.5 + 0.5) * base * 0.55;
       float rim = pow(1.0 - nv, 3.0);
       float grain = 0.985 + 0.03 * hash(floor(P * 900.0));
       vec3 lc = dot(uLightCol, uLightCol) > 0.0 ? uLightCol : vec3(1.0);
       vec3 c = ((diff * 3.2 * nl + spec * 2.2 * nl) * lc + amb) * grain + rim * mix(base, vec3(0.6, 0.8, 1.0), 0.2) * 0.6 + base * emit;
       float f = clamp((dist - uFog.w * 0.6) / (uFog.w * 1.6), 0.0, 0.85);
       c = mix(c, uFog.rgb, f);
       if (uTone < 0.5) return c;
       // Tone mapping pales strong colours: give them their strength back, greys stay grey.
       c = aces(c); return clamp(mix(vec3(dot(c, vec3(0.2126, 0.7152, 0.0722))), c, 1.45), 0.0, 1.0);
     }`;
  // Instanced meshes (smooth icospheres, rounded slabs). Instances morph from their previous
  // place and size (uMorph 0 → 1) so changes flow instead of jumping; active parts pulse.
  const meshProg = compile(
    `layout(location=0) in vec3 aPos; layout(location=1) in vec3 aNor;
     layout(location=2) in vec3 iOff; layout(location=3) in vec3 iScale; layout(location=4) in vec4 iCol;
     layout(location=5) in vec3 iPrev; layout(location=6) in vec3 iPrevScale; layout(location=7) in float iNode;
     uniform mat4 uProj, uView, uModel; uniform int uHi, uSel; uniform float uMorph, uTime;
     uniform highp sampler2D uOffTex; vec4 offOf(float i) { int k = int(i + 0.5); return texelFetch(uOffTex, ivec2(k % 1024, k / 1024), 0); }
     vec3 midOf(float i) { int k = int(i + 0.5); return texelFetch(uOffTex, ivec2(k % 1024, k / 1024 + textureSize(uOffTex, 0).y / 2), 0).xyz; }
     out vec3 vNor; out vec4 vCol; out float vGlow; out float vDist; out vec3 vWorld; out float vEmit; out float vLy;
     void main() {
       float m = uMorph * uMorph * (3.0 - 2.0 * uMorph);
       // Grab offsets and per-part scale live in a small texture (one texel per node), so
       // physics and resizing never rebuild the instance buffers.
       vec4 go = offOf(iNode);
       vec3 at = mix(iPrev, iOff, m), sc = mix(iPrevScale, iScale, m) * go.w;
       // What a part is built of grows with it, about the part's middle.
       if (go.w != 1.0 && iNode > 0.5) { vec3 c = midOf(iNode); at = c + (at - c) * go.w; }
       vec3 off = at + go.xyz;
       // Emissive parts (alpha > 1 encodes glow) breathe slowly.
       float glow = max(iCol.a - 1.0, 0.0);
       float pulse = 1.0 + glow * 0.06 * sin(uTime * 3.0 + off.x * 20.0 + off.y * 13.0);
       vec4 w = uModel * vec4(off + aPos * sc * pulse, 1.0); vLy = off.y + aPos.y * sc.y;
       vNor = normalize(mat3(uModel) * (aNor / max(sc, vec3(1e-4)))); vCol = vec4(iCol.rgb, min(iCol.a, 1.0)); vEmit = glow;
       vGlow = gl_InstanceID == uHi ? 0.55 : (gl_InstanceID == uSel ? 0.8 : 0.0);
       vec4 v = uView * w; vDist = -v.z; vWorld = w.xyz;
       gl_Position = uProj * v;
     }`,
    `in vec3 vNor; in vec4 vCol; in float vGlow; in float vDist; in vec3 vWorld; in float vEmit; in float vLy; uniform float uWave; out vec4 o;
     ` + LIGHT + `
     void main() {
       vec3 N = normalize(vNor);
       vec3 Nf = gl_FrontFacing ? N : -N;
       float wv = exp(-pow((vLy - uWave) / 0.06, 2.0));
       float scan = pow(max(0.0, sin(vLy * 7.5 - uTime * 1.35)), 16.0) * 0.22;
       vec3 V = normalize(uEye - vWorld);
       float edgeRim = pow(1.0 - max(dot(Nf, V), 0.0), 3.2);
       vec3 holoTint = mix(vec3(0.22, 0.74, 0.98), vec3(0.55, 0.50, 1.0), clamp(vLy * 0.6 + 0.3, 0.0, 1.0));
       vec3 base = mix(vCol.rgb, holoTint, edgeRim * 0.32 + scan * 0.45);
       vec3 c = shade(base, Nf, vWorld, 0.34, 0.24, vEmit * 1.6 + vGlow * 1.5 + wv * 2.2 + scan * 0.45 + edgeRim * 0.22, vDist);
       o = vec4(c, max(vCol.a + wv * 0.4, vGlow));
     }`
  );
  // Tubes and ribbons: every edge is a camera-facing ribbon whose width is its real weight, with
  // light pulses flowing from source to target.
  const tubeProg = compile(
    `layout(location=0) in vec3 aA; layout(location=1) in vec3 aB; layout(location=2) in vec4 aCol; layout(location=3) in vec3 aSide; layout(location=4) in vec4 aNodes;
     uniform mat4 uProj, uView, uModel; uniform float uWidth, uCap; uniform highp sampler2D uOffTex; vec4 offOf(float i) { int k = int(i + 0.5); return texelFetch(uOffTex, ivec2(k % 1024, k / 1024), 0); } out vec4 vCol; out float vU; out float vAcross; out float vDist; out vec3 vWorld;
     void main() {
       // Arc offsets are linear in t for a quadratic Bezier whose ends move: mix(oa, ob, t).
       vec3 oa = offOf(aNodes.x).xyz, ob = offOf(aNodes.y).xyz;
       vec4 a = uView * uModel * vec4(aA + mix(oa, ob, aNodes.z), 1.0), b = uView * uModel * vec4(aB + mix(oa, ob, aNodes.w), 1.0);
       vec4 p = aSide.y < 0.5 ? a : b;
       vec2 d = normalize((b.xy / max(-b.z, 1e-3)) - (a.xy / max(-a.z, 1e-3)) + vec2(1e-6));
       vec2 n = vec2(-d.y, d.x);
       p.xy += n * aSide.x * (uCap > 0.0 ? clamp(aSide.z * uWidth, -p.z * 0.0007, -p.z * uCap) : max(aSide.z * uWidth, -p.z * 0.0009));
       vCol = aCol; vU = aSide.y; vAcross = aSide.x; vDist = -p.z; vWorld = (inverse(uView) * p).xyz;
       gl_Position = uProj * p;
     }`,
    `in vec4 vCol; in float vU; in float vAcross; in float vDist; in vec3 vWorld; uniform float uTime; uniform vec4 uFog; uniform float uTone; uniform float uInk; uniform float uGain; uniform float uMax, uFlow, uSheer; out vec4 o;
     vec3 aces(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }
     void main() {
       float core = 1.0 - vAcross * vAcross;
       if (uMax > 0.5) {
         // In a headset: a thin glass thread. What is behind it stays in view, and the strong ones stand out.
         if (vDist < 0.05) discard; float r = sqrt(max(0.0, core)), run = uFlow * smoothstep(0.90, 1.0, sin((vCol.a * 7.0 + vU) * 6.2832 - uTime * 4.0));
         vec3 k = vCol.rgb * uGain * (0.35 + 0.9 * vCol.a) * (0.25 + 1.15 * r) + vec3(0.16) * pow(r, 18.0) * vCol.a + vCol.rgb * run * 0.7 * r;
         float fade = 1.0 - clamp((vDist - uFog.w * 0.6) / (uFog.w * 1.6), 0.0, 0.85); o = vec4(uTone > 0.5 ? aces(k) : k, min(0.85, (0.20 + 0.52 * vCol.a) * uSheer + 0.4 * run) * smoothstep(0.0, 0.6, r) * fade * smoothstep(0.05, 0.3, vDist)); return; }
       float flow = pow(0.5 + 0.5 * sin((vCol.a * 7.0 + vU) * 6.2832 - uTime * 4.0), 6.0);
       vec3 c = (vCol.rgb * (0.35 + 0.9 * core) + vCol.rgb * flow * 1.8 * core) * uGain;
       float f = clamp((vDist - uFog.w * 0.6) / (uFog.w * 1.6), 0.0, 0.85);
       // On a light page ribbons are ink, not light: darker, more opaque, less fog.
       c = mix(c * (1.0 - 0.5 * uInk), uFog.rgb, f * (1.0 - 0.6 * uInk));
       o = vec4(uTone > 0.5 ? aces(c) : c, min(1.0, (0.25 + 0.75 * core) * (0.35 + 0.65 * vCol.a) * (1.0 + 1.2 * uInk)));
     }`
  );
  // Smooth shaded height fields (weights as terrain).
  const surfProg = compile(
    `layout(location=0) in vec3 aPos; layout(location=1) in vec3 aNor; layout(location=2) in vec4 aCol;
     uniform mat4 uProj, uView, uModel; uniform float uSwell, uTime; out vec3 vNor; out vec4 vCol; out float vDist; out vec3 vWorld;
     void main() {
       // The swell runs outwards from the core while the model works, larger where the weights are.
       float ph = length(aPos.xz) * 34.0 - uTime * 3.6 + aPos.y * 9.0, big = clamp(dot(aCol.rgb, vec3(0.7)), 0.15, 1.0), sw = uSwell * big;
       vec3 pw = aPos + vec3(0.0, sw * 0.016 * (0.5 + 0.5 * sin(ph)), 0.0); vec2 rd = aPos.xz / max(1e-4, length(aPos.xz));
       vec3 nw = normalize(aNor + vec3(-rd.x, 0.0, -rd.y) * sw * 0.27 * cos(ph));
       vec4 w = uModel * vec4(pw, 1.0); vNor = mat3(uModel) * nw; vCol = vec4(aCol.rgb * (1.0 + sw * 0.5 * max(0.0, sin(ph))), aCol.a); vec4 v = uView * w; vDist = -v.z; vWorld = w.xyz; gl_Position = uProj * v; }`,
    `in vec3 vNor; in vec4 vCol; in float vDist; in vec3 vWorld; out vec4 o;
     ` + LIGHT + `
     void main() { vec3 N = normalize(vNor);
       // A glow below nothing asks for a dull, dark body (stands, the cockpit): no bright rim.
       if (vCol.a < 0.0) { vec3 M = gl_FrontFacing ? N : -N; o = vec4(vCol.rgb * (0.45 + 0.9 * max(0.0, dot(M, normalize(vec3(0.35, 1.0, 0.5))))), 1.0); return; }
       o = vec4(shade(vCol.rgb, gl_FrontFacing ? N : -N, vWorld, 0.55, 0.05, vCol.a * 0.9, vDist), 1.0); }`
  );
  const lineProg = compile(
    `layout(location=0) in vec3 aPos; layout(location=1) in vec4 aCol;
     uniform mat4 uProj, uView, uModel; out vec4 vCol;
     void main() { vCol = aCol; gl_Position = uProj * uView * uModel * vec4(aPos, 1.0); }`,
    `in vec4 vCol; out vec4 o; void main() { o = vCol; }`
  );
  // The same line list in a headset: one pixel is a hair there and shimmers, so each line is a
  // ribbon that faces the eye, about a tenth of a degree wide and never thinner than uMin metres.
  const beamProg = compile(
    `layout(location=0) in vec3 aA; layout(location=1) in vec4 aCa; layout(location=2) in vec3 aB; layout(location=3) in vec4 aCb;
     uniform mat4 uProj, uView; uniform float uMin; out vec4 vCol; out float vAcross;
     void main() {
       vec3 a = (uView * vec4(aA, 1.0)).xyz, b = (uView * vec4(aB, 1.0)).xyz;
       if (a.z > -0.03 && b.z < -0.03) a = mix(a, b, (a.z + 0.03) / (a.z - b.z)); else if (b.z > -0.03 && a.z < -0.03) b = mix(b, a, (b.z + 0.03) / (b.z - a.z));
       int k = gl_VertexID; float end = (k == 1 || k == 2 || k == 4) ? 1.0 : 0.0, side = (k == 0 || k == 1 || k == 3) ? -1.0 : 1.0;
       vec3 p = mix(a, b, end), n = cross(b - a, p); n = length(n) > 1e-7 ? normalize(n) : vec3(1.0, 0.0, 0.0);
       p += n * side * max(uMin, -p.z * 0.0011);
       vCol = mix(aCa, aCb, end); vAcross = side; gl_Position = uProj * vec4(p, 1.0);
     }`,
    `in vec4 vCol; in float vAcross; out vec4 o; void main() { o = vec4(vCol.rgb, vCol.a * (1.0 - smoothstep(0.35, 1.0, abs(vAcross)))); }`
  );
  // Dense fields (hidden channels, KV cache): one glowing point per real value, additive.
  const pointProg = compile(
    `layout(location=0) in vec3 aPos; layout(location=1) in vec4 aCol; layout(location=2) in float aSize; layout(location=3) in float aNode;
     uniform mat4 uProj, uView, uModel; uniform float uPx, uWave, uSwell, uTime; out vec4 vCol; uniform highp sampler2D uOffTex; vec4 offOf(float i) { int k = int(i + 0.5); return texelFetch(uOffTex, ivec2(k % 1024, k / 1024), 0); }
     void main() { float ph = length(aPos.xz) * 26.0 - uTime * 3.6 + atan(aPos.z, aPos.x) * 5.0; vec4 v = uView * uModel * vec4(aPos + offOf(aNode).xyz + vec3(0.0, uSwell * 0.012 * aCol.a * sin(ph), 0.0), 1.0); gl_Position = uProj * v; float wv = exp(-pow((aPos.y - uWave) / 0.06, 2.0)) + uSwell * 0.25 * max(0.0, sin(ph)); gl_PointSize = clamp(aSize * (1.0 + wv) * uPx / max(0.05, -v.z), 1.0, 48.0); vCol = vec4(aCol.rgb, aCol.a * (1.0 + 3.0 * wv)); }`,
    `in vec4 vCol; uniform float uGain, uPre; out vec4 o; void main() { vec2 d = gl_PointCoord - 0.5; float r = dot(d, d) * 4.0; if (r > 1.0) discard; float g = exp(-r * 3.0); o = vec4(vCol.rgb * (0.6 + 0.8 * g), vCol.a * g * uGain); if (uPre > 0.5) { o.a = min(o.a, 0.8); o.rgb = min(o.rgb, 1.0) * o.a; } }`
  );
  const labelProg = compile(
    `layout(location=0) in vec2 aCorner; layout(location=1) in vec3 iAt; layout(location=2) in vec2 iSize; layout(location=3) in vec4 iUv; layout(location=4) in float iKind;
     uniform mat4 uProj, uView, uModel; uniform float uScale; out vec2 vUv; out vec2 vP; out vec2 vHalf; out float vKind;
     void main() {
       vec4 v = uView * uModel * vec4(iAt, 1.0);
       // Pull label slightly forward in view space so billboards never Z-clip into adjacent slabs in VR.
       v.z += min(0.06, max(0.0, -v.z) * 0.08);
       v.xy += aCorner * iSize * uScale;
       vUv = iUv.xy + (aCorner * vec2(1.0, -1.0) + 0.5) * iUv.zw;
       vP = aCorner * iSize; vHalf = iSize * 0.5; vKind = iKind;
       gl_Position = uProj * v;
     }`,
    `in vec2 vUv; in vec2 vP; in vec2 vHalf; in float vKind; uniform sampler2D uTex; uniform vec4 uInk, uPlate, uRim, uHot; out vec4 o;
     void main() {
       // The text: the field's 0.5 contour, as sharp as this pixel allows.
       float s = texture(uTex, vUv).r, w = max(fwidth(s) * 0.7, 0.004), ink = smoothstep(0.5 - w, 0.5 + w, s);
       if (vKind > 1.5) { if (ink < 0.02) discard; o = vec4(uInk.rgb, ink * uInk.a); return; }
       // The plate: a rounded box with a rim, in the label's own units.
       float r = vHalf.y * 0.42, m = vHalf.y * 0.07; vec2 q = abs(vP) - (vHalf - vec2(m) - vec2(r));
       float d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r, aa = max(fwidth(d), 1e-6);
       float plate = 1.0 - smoothstep(-aa, aa, d), rim = plate * smoothstep(-aa, aa, d + vHalf.y * 0.075);
       vec4 rc = vKind > 0.5 ? uHot : uRim;
       vec4 c = vec4(mix(uPlate.rgb, rc.rgb, rim * rc.a), plate * mix(uPlate.a, 1.0, rim * rc.a));
       c = vec4(mix(c.rgb, uInk.rgb, ink), max(c.a, ink * plate));
       if (c.a < 0.02) discard; o = c;
     }`
  );

  function icosphere(levels = 3) {
    const t = (1 + Math.sqrt(5)) / 2;
    let v = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]].map((p) => { const l = len(p); return p.map((x) => x / l); });
    let f = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
    const mid = {};
    const m = (a, b) => {
      const k = a < b ? a + '_' + b : b + '_' + a;
      if (mid[k] !== undefined) return mid[k];
      const p = [(v[a][0] + v[b][0]) / 2, (v[a][1] + v[b][1]) / 2, (v[a][2] + v[b][2]) / 2];
      const l = len(p);
      v.push(p.map((x) => x / l));
      return (mid[k] = v.length - 1);
    };
    for (let level = 0; level < levels; level++) {
      const g = [];
      for (const [a, b, c] of f) { const ab = m(a, b), bc = m(b, c), ca = m(c, a); g.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]); }
      f = g;
    }
    const out = [];
    for (const tri of f) for (const i of tri) out.push(...v[i], ...v[i]);
    return new Float32Array(out);
  }
  // A rounded slab: a subdivided cube pushed onto a box with 18 % rounded edges, smooth normals.
  function cube() {
    const out = [], r = 0.18, N = 6;
    const faces0 = [[[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[-1, 0, 0], [0, 1, 0], [0, 0, -1]], [[0, 1, 0], [0, 0, 1], [1, 0, 0]], [[0, -1, 0], [0, 0, -1], [1, 0, 0]], [[0, 0, 1], [1, 0, 0], [0, 1, 0]], [[0, 0, -1], [-1, 0, 0], [0, 1, 0]]];
    const vert = (p) => { const inner = p.map((x) => Math.max(-(1 - r), Math.min(1 - r, x))); const d = [p[0] - inner[0], p[1] - inner[1], p[2] - inner[2]]; const l = len(d) || 1; const n = d.map((x) => x / l); return [...inner.map((x, i) => x + n[i] * r), ...n]; };
    for (const [n, u, w] of faces0) {
      const c = (a, b) => [n[0] + u[0] * a + w[0] * b, n[1] + u[1] * a + w[1] * b, n[2] + u[2] * a + w[2] * b];
      for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
        const a0 = -1 + 2 * i / N, a1 = -1 + 2 * (i + 1) / N, b0 = -1 + 2 * j / N, b1 = -1 + 2 * (j + 1) / N;
        for (const [a, b] of [[a0, b0], [a1, b0], [a1, b1], [a0, b0], [a1, b1], [a0, b1]]) out.push(...vert(c(a, b)));
      }
    }
    return new Float32Array(out);
  }
  function cubeFlat() {
    const out = [];
    const faces = [[[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[-1, 0, 0], [0, 1, 0], [0, 0, -1]], [[0, 1, 0], [0, 0, 1], [1, 0, 0]], [[0, -1, 0], [0, 0, -1], [1, 0, 0]], [[0, 0, 1], [1, 0, 0], [0, 1, 0]], [[0, 0, -1], [-1, 0, 0], [0, 1, 0]]];
    for (const [n, u, w] of faces) {
      const c = (a, b) => [n[0] + u[0] * a + w[0] * b, n[1] + u[1] * a + w[1] * b, n[2] + u[2] * a + w[2] * b];
      for (const [a, b] of [[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]]) out.push(...c(a, b), ...n);
    }
    return new Float32Array(out);
  }

  function meshVao(verts) {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vb);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);
    const ib = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, ib);
    for (const [loc, size, off] of [[2, 3, 0], [3, 3, 12], [4, 4, 24], [5, 3, 40], [6, 3, 52], [7, 1, 64]]) {
      gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 68, off); gl.vertexAttribDivisor(loc, 1);
    }
    gl.bindVertexArray(null);
    return { vao, vb, ib, count: verts.length / 6, n: 0, ids: [] };
  }
  const points = (() => {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const b = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 36, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 36, 12);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 36, 28);
    gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 1, gl.FLOAT, false, 36, 32);
    gl.bindVertexArray(null);
    return { vao, b, n: 0, pick: null };
  })();
  const spheres = meshVao(icosphere());
  // A headset draws thousands of small spheres twice per frame: near ones with 320 triangles, the
  // rest with 80 (1,280 each took most of the GPU's frame).
  const nearSpheres = meshVao(icosphere(2)), farSpheres = meshVao(icosphere(1));
  const MESHES = () => [spheres, nearSpheres, farSpheres, boxes, farBoxes, rings, gems, pillars];
  // Boxes too small to show their rounded edges (a model's stream is thousands) are plain ones.
  const boxes = meshVao(cube()), farBoxes = meshVao(cubeFlat());

  const tubes = (() => {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const b = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    for (const [loc, size, off] of [[0, 3, 0], [1, 3, 12], [2, 4, 24], [3, 3, 40], [4, 4, 52]]) { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 68, off); }
    gl.bindVertexArray(null);
    return { vao, b, n: 0 };
  })();
  const surf = (() => {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const b = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    for (const [loc, size, off] of [[0, 3, 0], [1, 3, 12], [2, 4, 24]]) { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 40, off); }
    gl.bindVertexArray(null);
    return { vao, b, n: 0 };
  })();
  const morph = { prev: new Map(), start: 0 };
  // Per-node grab offset (xyz) and size factor (w) on the GPU: RGBA32F, 1024 texels per row,
  // texel 0 = "no node" (ghosts, timeline). The second half holds the middles of resized parts. Rebuilt buffers carry node indices; physics,
  // two-hand stretch and wheel resizing only re-upload this texture (a few KB).
  const offs = { tex: gl.createTexture(), idx: new Map(), rows: 0, data: null, dirty: true };
  function uploadOffsets() {
    offs.dirty = false;
    const n = offs.idx.size + 1, half = Math.max(1, Math.ceil(n / 1024)), rows = half * 2;
    if (!offs.data || offs.data.length !== rows * 4096) offs.data = new Float32Array(rows * 4096);
    const d = offs.data; d.fill(0); for (let i = 3; i < d.length; i += 4) d[i] = 1;
    for (const g of phys.values()) for (const id of g.ids) { const i = offs.idx.get(id); if (i) { d[i * 4] = g.x[0]; d[i * 4 + 1] = g.x[1]; d[i * 4 + 2] = g.x[2]; } }
    for (const id in S.scale) { const i = offs.idx.get(id); if (i) { d[i * 4 + 3] = S.scale[id]; const m = S.nodes.get(id), at = half * 4096 + i * 4; if (m) { d[at] = m.p[0]; d[at + 1] = m.p[1]; d[at + 2] = m.p[2]; } } }
    gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, offs.tex);
    if (offs.rows !== rows) {
      offs.rows = rows;
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 1024, rows, 0, gl.RGBA, gl.FLOAT, d);
      for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
    } else gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 1024, rows, gl.RGBA, gl.FLOAT, d);
    gl.activeTexture(gl.TEXTURE0);
  }

