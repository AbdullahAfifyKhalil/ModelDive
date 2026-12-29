  // ------------------------------------------------------------------------------------------
  // Post-processing (2-D page): HDR scene in a 4× MSAA float target → bright pass → blur at a
  // quarter size → composite with bloom + ACES tone mapping + vignette. Headsets render straight
  // to their layer (tone mapping in the shaders; emissive parts stand in for bloom).

  const post = { active: false, w: 0, h: 0 };
  const quadVs = `layout(location=0) in vec2 aCorner; out vec2 vUv; void main() { vUv = aCorner + 0.5; gl_Position = vec4(aCorner * 2.0, 0.0, 1.0); }`;
  const copyProg = compile(quadVs, `in vec2 vUv; uniform sampler2D uTex; out vec4 o; void main() { o = vec4(texture(uTex, vUv).rgb, 1.0); }`);
  const brightProg = compile(quadVs, `in vec2 vUv; uniform sampler2D uTex; uniform vec2 uPx; out vec4 o; void main() { vec3 c = vec3(0.0); for (int i = -1; i <= 1; i++) for (int j = -1; j <= 1; j++) c += texture(uTex, vUv + vec2(i, j) * uPx).rgb; c /= 9.0; float l = max(c.r, max(c.g, c.b)); o = vec4(c * smoothstep(0.55, 1.4, l), 1.0); }`);
  const blurProg = compile(quadVs, `in vec2 vUv; uniform sampler2D uTex; uniform vec2 uDir; out vec4 o; void main() { float w[5] = float[](0.227, 0.194, 0.121, 0.054, 0.016); vec3 c = texture(uTex, vUv).rgb * w[0]; for (int i = 1; i < 5; i++) { c += texture(uTex, vUv + uDir * float(i)).rgb * w[i]; c += texture(uTex, vUv - uDir * float(i)).rgb * w[i]; } o = vec4(c, 1.0); }`);
  // Final pass (2-D page): bloom, then (round six) screen-space ambient occlusion from the depth
  // buffer, depth of field around the focus distance (the chosen part, else the orbit target)
  // from a quarter-size blurred copy, and volumetric fog — a short ray march from the eye to the
  // surface through a height-falling, slowly drifting density lit toward the key light.
  const compProg = compile(quadVs, `in vec2 vUv; uniform sampler2D uTex, uBloom, uBlur; uniform highp sampler2D uDepth; uniform float uBloomK, uLightTheme, uFx, uNear, uFar, uFocus, uAperture, uTime; uniform vec2 uPx; uniform mat4 uInvProj, uInvView; uniform vec3 uFogCol, uLightDir; out vec4 o;
    vec3 aces(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }
    float lin(float d) { float z = d * 2.0 - 1.0; return 2.0 * uNear * uFar / (uFar + uNear - z * (uFar - uNear)); }
    float n3(vec3 p) { vec3 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f); float a = fract(sin(dot(i, vec3(7.1, 157.3, 113.7))) * 43758.5);
      float b = fract(sin(dot(i + vec3(1, 0, 0), vec3(7.1, 157.3, 113.7))) * 43758.5), c = fract(sin(dot(i + vec3(0, 1, 0), vec3(7.1, 157.3, 113.7))) * 43758.5), d = fract(sin(dot(i + vec3(1, 1, 0), vec3(7.1, 157.3, 113.7))) * 43758.5);
      float e = fract(sin(dot(i + vec3(0, 0, 1), vec3(7.1, 157.3, 113.7))) * 43758.5), g = fract(sin(dot(i + vec3(1, 0, 1), vec3(7.1, 157.3, 113.7))) * 43758.5), h = fract(sin(dot(i + vec3(0, 1, 1), vec3(7.1, 157.3, 113.7))) * 43758.5), k = fract(sin(dot(i + vec3(1, 1, 1), vec3(7.1, 157.3, 113.7))) * 43758.5);
      return mix(mix(mix(a, b, f.x), mix(c, d, f.x), f.y), mix(mix(e, g, f.x), mix(h, k, f.x), f.y), f.z); }
    void main() {
      vec3 c = texture(uTex, vUv).rgb + texture(uBloom, vUv).rgb * uBloomK; vec2 d = vUv - 0.5;
      if (uFx > 0.5) {
        float raw = texture(uDepth, vUv).r, z = lin(raw); bool sky = raw >= 0.99999;
        // Ambient occlusion: eight taps on a ring that shrinks with distance.
        if (!sky) { float occ = 0.0; float r = clamp(0.035 / z, 0.002, 0.03);
          for (int i = 0; i < 8; i++) { float a = float(i) * 0.785 + 0.39; vec2 off = vec2(cos(a), sin(a)) * r * (0.5 + 0.5 * float(i % 2)); float zs = lin(texture(uDepth, vUv + off * vec2(uPx.y / uPx.x, 1.0)).r); float dz = z - zs; occ += clamp(dz / (0.05 * z), 0.0, 1.0) * (1.0 - smoothstep(0.1 * z, 0.4 * z, dz)); }
          c *= 1.0 - (uLightTheme > 0.5 ? 0.32 : 0.45) * occ / 8.0; }
        // Depth of field: mix toward the blurred copy by the circle of confusion.
        float coc = sky ? 0.6 : clamp(abs(z - uFocus) / max(uFocus, 0.05) * uAperture, 0.0, 1.0);
        c = mix(c, texture(uBlur, vUv).rgb + texture(uBloom, vUv).rgb * uBloomK, coc * 0.85);
        // Volumetric fog: 8 steps from the eye to the surface (or 6 units through empty space).
        vec4 pv = uInvProj * vec4(vUv * 2.0 - 1.0, 1.0, 1.0); vec3 dirV = normalize(pv.xyz / pv.w);
        vec3 eye = (uInvView * vec4(0, 0, 0, 1)).xyz, dirW = normalize((uInvView * vec4(dirV, 0.0)).xyz);
        float far = sky ? 6.0 : min(z / max(-dirV.z, 1e-3), 6.0), dt = far / 8.0, tr = 1.0; vec3 fog = vec3(0.0);
        float sun = pow(max(dot(dirW, normalize(uLightDir)), 0.0), 6.0);
        for (int i = 0; i < 8; i++) { vec3 p = eye + dirW * (float(i) + 0.5) * dt; float dens = (uLightTheme > 0.5 ? 0.04 : 0.07) * exp(-max(p.y + 0.4, 0.0) * 0.9) * (0.55 + 0.9 * n3(p * 2.2 + vec3(uTime * 0.05, 0.0, uTime * 0.03)));
          float a = 1.0 - exp(-dens * dt); fog += tr * a * (uFogCol * (0.75 + 1.2 * sun)); tr *= 1.0 - a; }
        c = c * tr + fog;
      }
      // Light theme: ACES would pull the pale background and slabs to grey (the "washed-out
      // tower"); keep paper white and lift contrast instead; no dark vignette.
      if (uLightTheme > 0.5) { c = clamp(c, 0.0, 1.0); c = mix(c, c * c * (3.0 - 2.0 * c), 0.35); } else { c = aces(c * 1.05); c *= 1.0 - dot(d, d) * 0.55; }
      o = vec4(c, 1.0); }`);
  function target(w, h, float) {
    const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, float ? gl.RGBA16F : gl.RGBA8, w, h, 0, gl.RGBA, float ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE, null);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    const f = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
    return { t, f, w, h };
  }
  function setupPost(w, h) {
    if (post.w === w && post.h === h && post.ok !== undefined) return post.ok;
    post.w = w; post.h = h;
    const float = !!gl.getExtension('EXT_color_buffer_float');
    try {
      const samples = Math.min(4, gl.getParameter(gl.MAX_SAMPLES));
      post.msaa = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, post.msaa);
      const cb = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, cb); gl.renderbufferStorageMultisample(gl.RENDERBUFFER, samples, float ? gl.RGBA16F : gl.RGBA8, w, h);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, cb);
      const db = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, db); gl.renderbufferStorageMultisample(gl.RENDERBUFFER, samples, gl.DEPTH_COMPONENT24, w, h);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, db);
      post.scene = target(w, h, float);
      // Depth for AO / DOF / fog: a single-sample depth texture the MSAA depth is resolved into.
      post.depth = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, post.depth);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.DEPTH_COMPONENT24, w, h, 0, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, null);
      for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
      gl.bindFramebuffer(gl.FRAMEBUFFER, post.scene.f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, post.depth, 0);
      const qw = Math.max(1, w >> 2), qh = Math.max(1, h >> 2);
      post.a = target(qw, qh, float); post.b = target(qw, qh, float); post.c = target(qw, qh, float);
      post.ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    } catch (_) { post.ok = false; }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return post.ok;
  }
  function fullQuad(prog, tex, extra) {
    gl.useProgram(prog.p); gl.bindVertexArray(labels.vao);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex); gl.uniform1i(prog.u.uTex, 0);
    if (extra) extra(prog);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
  }
  function finishPost(w, h) {
    gl.disable(gl.DEPTH_TEST); gl.disable(gl.BLEND);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, post.msaa); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, post.scene.f);
    gl.blitFramebuffer(0, 0, w, h, 0, 0, w, h, gl.COLOR_BUFFER_BIT, gl.LINEAR);
    const fx = S.quality !== 'fast' && S.fx !== false;
    if (fx) gl.blitFramebuffer(0, 0, w, h, 0, 0, w, h, gl.DEPTH_BUFFER_BIT, gl.NEAREST);
    const q = post.a;
    if (fx) {
      // The blurred copy for depth of field (quarter size, two blur passes).
      gl.bindFramebuffer(gl.FRAMEBUFFER, post.c.f); gl.viewport(0, 0, q.w, q.h); fullQuad(copyProg, post.scene.t);
      gl.bindFramebuffer(gl.FRAMEBUFFER, post.b.f); fullQuad(blurProg, post.c.t, (p) => gl.uniform2f(p.u.uDir, 2.0 / q.w, 0));
      gl.bindFramebuffer(gl.FRAMEBUFFER, post.c.f); fullQuad(blurProg, post.b.t, (p) => gl.uniform2f(p.u.uDir, 0, 2.0 / q.h));
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, q.f); gl.viewport(0, 0, q.w, q.h);
    fullQuad(brightProg, post.scene.t, (p) => gl.uniform2f(p.u.uPx, 1 / w, 1 / h));
    for (let i = 0; i < 2; i++) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, post.b.f); fullQuad(blurProg, post.a.t, (p) => gl.uniform2f(p.u.uDir, 1.5 / q.w, 0));
      gl.bindFramebuffer(gl.FRAMEBUFFER, post.a.f); fullQuad(blurProg, post.b.t, (p) => gl.uniform2f(p.u.uDir, 0, 1.5 / q.h));
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, w, h);
    const pc = post.cam || {};
    fullQuad(compProg, post.scene.t, (p) => {
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, post.a.t); gl.uniform1i(p.u.uBloom, 1);
      gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, post.c.t); gl.uniform1i(p.u.uBlur, 2);
      gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, post.depth); gl.uniform1i(p.u.uDepth, 3);
      gl.uniform1f(p.u.uBloomK, S.lightTheme ? 0.14 : 0.38); gl.uniform1f(p.u.uLightTheme, S.lightTheme ? 1 : 0);
      gl.uniform1f(p.u.uFx, fx && pc.proj ? 1 : 0); gl.uniform2f(p.u.uPx, 1 / w, 1 / h);
      if (pc.proj) {
        gl.uniform1f(p.u.uNear, pc.near); gl.uniform1f(p.u.uFar, pc.far); gl.uniform1f(p.u.uFocus, pc.focus); gl.uniform1f(p.u.uAperture, inside.on ? 0.25 : 0.55);
        gl.uniform1f(p.u.uTime, performance.now() / 1000);
        gl.uniformMatrix4fv(p.u.uInvProj, false, M.invert(pc.proj)); gl.uniformMatrix4fv(p.u.uInvView, false, M.invert(pc.view));
        gl.uniform3fv(p.u.uFogCol, S.lightTheme ? [0.86, 0.89, 0.94] : [0.16, 0.2, 0.28]); gl.uniform3fv(p.u.uLightDir, S.light ? S.light.dir : [0.45, 1.0, 0.55]);
      }
      gl.activeTexture(gl.TEXTURE0);
    });
    gl.enable(gl.DEPTH_TEST); gl.enable(gl.BLEND);
  }
  const lines = (() => {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const b = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);
    gl.bindVertexArray(null);
    return { vao, b, n: 0 };
  })();
  const extra = (() => {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const b = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);
    gl.bindVertexArray(null);
    return { vao, b };
  })();
  const beam = (() => {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, extra.b);
    for (const [loc, size, off] of [[0, 3, 0], [1, 4, 12], [2, 3, 28], [3, 4, 40]]) { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 56, off); gl.vertexAttribDivisor(loc, 1); }
    gl.bindVertexArray(null);
    return { vao };
  })();

  // Labels: signed-distance-field text, generated here (round nine; it replaces the canvas
  // atlas of drawn bitmaps). Every distinct string is shaped and rasterised once by the browser
  // (whole runs, so Arabic joins and bidirectional text are the shaper's own), turned into a
  // distance field by an exact Euclidean distance transform (two passes of the lower-envelope
  // algorithm, sub-pixel edge offsets from the antialiased coverage) and kept in one slot of a
  // single-channel texture until it has not been wanted for a while. The fragment shader finds
  // the edge with its own screen-space derivative, so a label is sharp at any size (near in a
  // headset, far on the page), and draws the plate and rim behind it itself — colour is no
  // longer baked in, so a theme change costs nothing.
  const SDF = { W: 4096, H: 4096, sw: 512, sh: 64, spread: 7, px: 40, slots: new Map(), tick: 0, made: 0, ms: 0 };
  SDF.free = []; for (let i = SDF.W / SDF.sw * (SDF.H / SDF.sh) - 1; i >= 0; i--) SDF.free.push(i);
  const sdfCv = document.createElement('canvas'); sdfCv.width = SDF.sw; sdfCv.height = SDF.sh;
  const sctx = sdfCv.getContext('2d', { willReadFrequently: true });
  const EDT = { f: new Float64Array(520), d: new Float64Array(520), v: new Int16Array(520), z: new Float64Array(521), out: new Float64Array(SDF.sw * SDF.sh), inn: new Float64Array(SDF.sw * SDF.sh), px: new Uint8Array(SDF.sw * SDF.sh) };
  // One-dimensional squared distance transform (lower envelope of parabolas), in place over a
  // row or column of `grid` (start `o`, stride `st`, length `n`).
  function edt1(grid, o, st, n) {
    const { f, d, v, z } = EDT; let k = 0;
    for (let q = 0; q < n; q++) f[q] = grid[o + q * st];
    v[0] = 0; z[0] = -1e20; z[1] = 1e20;
    for (let q = 1; q < n; q++) {
      let sx;
      do { const r = v[k]; sx = (f[q] - f[r] + q * q - r * r) / (2 * (q - r)); } while (sx <= z[k] && --k > -1);
      k++; v[k] = q; z[k] = sx; z[k + 1] = 1e20;
    }
    k = 0;
    for (let q = 0; q < n; q++) { while (z[k + 1] < q) k++; const r = v[k]; d[q] = (q - r) * (q - r) + f[r]; }
    for (let q = 0; q < n; q++) grid[o + q * st] = d[q];
  }
  // The distance field of `w × h` coverage values (alpha, 0–255): 0.5 at the edge, more inside.
  function sdfOf(alpha, w, h) {
    const { out, inn, px } = EDT, n = w * h, INF = 1e20;
    for (let i = 0; i < n; i++) {
      const a = alpha[i * 4 + 3] / 255;
      if (a >= 1) { out[i] = 0; inn[i] = INF; } else if (a <= 0) { out[i] = INF; inn[i] = 0; } else { const dd = 0.5 - a; out[i] = dd > 0 ? dd * dd : 0; inn[i] = dd < 0 ? dd * dd : 0; }
    }
    for (let x = 0; x < w; x++) { edt1(out, x, w, h); edt1(inn, x, w, h); }
    for (let y = 0; y < h; y++) { edt1(out, y * w, 1, w); edt1(inn, y * w, 1, w); }
    const k = 255 / (2 * SDF.spread);
    for (let i = 0; i < n; i++) { const dist = Math.sqrt(out[i]) - Math.sqrt(inn[i]); const v = 127.5 - dist * k; px[i] = v < 0 ? 0 : v > 255 ? 255 : v; }
    return px;
  }
  // The slot of a string (made now when it is new; null when this frame's time for making
  // fields is spent — the label comes a frame later).
  function sdfSlot(text, budget) {
    let sl = SDF.slots.get(text);
    if (sl) { sl.tick = SDF.tick; return sl; }
    if (budget && budget.left <= 0) return null;
    const t0 = performance.now();
    if (!SDF.free.length) { let old = null, ok = null; for (const [k2, v2] of SDF.slots) if (v2.tick < SDF.tick - 1 && (!old || v2.tick < old.tick)) { old = v2; ok = k2; } if (!old) return null; SDF.slots.delete(ok); SDF.free.push(old.i); }
    const i = SDF.free.pop(), cols = SDF.W / SDF.sw, x = (i % cols) * SDF.sw, y = Math.floor(i / cols) * SDF.sh;
    sctx.clearRect(0, 0, SDF.sw, SDF.sh);
    sctx.font = '600 ' + SDF.px + 'px system-ui, "Geeza Pro", "Noto Sans Arabic", sans-serif'; sctx.textBaseline = 'middle'; sctx.textAlign = 'left'; sctx.direction = document.documentElement.dir === 'rtl' ? 'rtl' : 'ltr'; sctx.fillStyle = '#fff';
    const tw = Math.min(SDF.sw - 30, Math.ceil(sctx.measureText(text).width)), w = Math.min(SDF.sw, tw + 30);
    sctx.fillText(text, 15, SDF.sh / 2 + 1, SDF.sw - 30);
    const px = sdfOf(sctx.getImageData(0, 0, w, SDF.sh).data, w, SDF.sh);
    gl.bindTexture(gl.TEXTURE_2D, labelTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, x, y, w, SDF.sh, gl.RED, gl.UNSIGNED_BYTE, px.subarray(0, w * SDF.sh));
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    sl = { i, w, tick: SDF.tick, u: [x / SDF.W, y / SDF.H, w / SDF.W, SDF.sh / SDF.H] };
    SDF.slots.set(text, sl); SDF.made++;
    const dt = performance.now() - t0; SDF.ms += dt; if (budget) budget.left -= dt;
    return sl;
  }
  const labelTex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, labelTex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, SDF.W, SDF.H, 0, gl.RED, gl.UNSIGNED_BYTE, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  const labels = (() => {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const q = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, q);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-0.5, -0.5, 0.5, -0.5, 0.5, 0.5, -0.5, -0.5, 0.5, 0.5, -0.5, 0.5]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 8, 0);
    const ib = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, ib);
    for (const [loc, size, off] of [[1, 3, 0], [2, 2, 12], [3, 4, 20], [4, 1, 36]]) {
      gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 40, off); gl.vertexAttribDivisor(loc, 1);
    }
    gl.bindVertexArray(null);
    return { vao, ib, n: 0, key: '' };
  })();
  const MAX_LABELS = 256;

  function arcPoints(a, b, h) {
    if (!h) return [a, b];
    const pts = [];
    const m = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + h * 2, (a[2] + b[2]) / 2];
    for (let i = 0; i <= 12; i++) {
      const t = i / 12, u = 1 - t;
      pts.push([u * u * a[0] + 2 * u * t * m[0] + t * t * b[0], u * u * a[1] + 2 * u * t * m[1] + t * t * b[1], u * u * a[2] + 2 * u * t * m[2] + t * t * b[2]]);
    }
    return pts;
  }

  function timelineBar() {
    if (!S.timeline || S.timeline.count < 2 || S.nodes.has('ca0') || S.nodes.has('r0') || (S.session && netOn())) return null;   // a chain is its own timeline
    if (hall.on) return S.session ? { y: hall.Y(0) - 0.3, x0: -0.45, x1: 0.45, z: hall.R + 0.3 } : null;
    let lo = Infinity;
    for (const n of S.nodes.values()) lo = Math.min(lo, n.p[1] - (n.b ? n.b[1] : n.s));
    if (!isFinite(lo)) lo = 0;
    return { y: lo - 0.12, x0: -0.45, x1: 0.45, z: 0.25 };
  }

