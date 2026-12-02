const MESH_VS = `#version 300 es
in vec3 aPos;
in vec2 aUv;

uniform mat4 uMvp;

out vec2 vUv;

void main() {
  vUv = aUv;
  gl_Position = uMvp * vec4(aPos, 1.0);
}
`;

const MESH_FS = `#version 300 es
precision highp float;

in vec2 vUv;
out vec4 outColor;

uniform sampler2D uTex;

void main() {
  outColor = texture(uTex, vUv);
}
`;

const SPLAT_VS = `#version 300 es
in vec3 aPos;
in vec2 aUv;

uniform mat4 uMvp;
uniform float uPointScale;

out vec2 vUv;

void main() {
  vUv = aUv;
  vec4 clip = uMvp * vec4(aPos, 1.0);
  gl_Position = clip;
  gl_PointSize = clamp(uPointScale / max(0.3, clip.w), 2.0, 40.0);
}
`;

const SPLAT_FS = `#version 300 es
precision highp float;

in vec2 vUv;
out vec4 outColor;

uniform sampler2D uTex;

void main() {
  vec2 d = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(d, d);
  if (r2 > 1.0) discard;
  float w = exp(-r2 * 2.8);
  if (w < 0.08) discard;
  vec3 col = texture(uTex, vUv).rgb;
  outColor = vec4(col, w);
}
`;

function compileShader(gl, type, source) {
  const s = gl.createShader(type);
  gl.shaderSource(s, source);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(s);
    gl.deleteShader(s);
    throw new Error(`3D Shader 编译失败: ${info}`);
  }
  return s;
}

function createProgram(gl, vsSrc, fsSrc) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const info = gl.getProgramInfoLog(prog);
    gl.deleteProgram(prog);
    throw new Error(`3D Program 链接失败: ${info}`);
  }
  return prog;
}

function createTexture(gl) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  return tex;
}

function mat4Perspective(fovRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovRad * 0.5);
  const nf = 1.0 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far + near) * nf, -1,
    0, 0, 2 * far * near * nf, 0,
  ]);
}

function mat4LookAt(eye, target, up) {
  let zx = eye[0] - target[0];
  let zy = eye[1] - target[1];
  let zz = eye[2] - target[2];
  let len = Math.hypot(zx, zy, zz) || 1;
  zx /= len;
  zy /= len;
  zz /= len;

  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  len = Math.hypot(xx, xy, xz) || 1;
  xx /= len;
  xy /= len;
  xz /= len;

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  return new Float32Array([
    xx, yx, zx, 0,
    xy, yy, zy, 0,
    xz, yz, zz, 0,
    -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
    -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
    -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
    1,
  ]);
}

function mat4Multiply(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] =
        a[0 * 4 + r] * b[c * 4 + 0] +
        a[1 * 4 + r] * b[c * 4 + 1] +
        a[2 * 4 + r] * b[c * 4 + 2] +
        a[3 * 4 + r] * b[c * 4 + 3];
    }
  }
  return out;
}

function sampleGridDepth(source, gridW, gridH) {
  const c = document.createElement('canvas');
  c.width = gridW;
  c.height = gridH;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(source, 0, 0, gridW, gridH);
  const { data } = ctx.getImageData(0, 0, gridW, gridH);
  const out = new Float32Array(gridW * gridH);
  for (let i = 0; i < gridW * gridH; i++) {
    out[i] = data[i * 4] / 255.0;
  }
  return out;
}

const DEFAULT_DIST = 2.45;
const MAX_YAW_RAD = (35 * Math.PI) / 180;
const MAX_PITCH_RAD = (22 * Math.PI) / 180;

export class True3DRenderer {
  constructor(canvas, container) {
    this.canvas = canvas;
    this.container = container;

    const gl = canvas.getContext('webgl2', {
      preserveDrawingBuffer: true,
      antialias: true,
      alpha: false,
    });
    if (!gl) {
      throw new Error('当前浏览器不支持 WebGL2');
    }
    this.gl = gl;

    this.meshProg = createProgram(gl, MESH_VS, MESH_FS);
    this.meshLocs = {
      aPos: gl.getAttribLocation(this.meshProg, 'aPos'),
      aUv: gl.getAttribLocation(this.meshProg, 'aUv'),
      uMvp: gl.getUniformLocation(this.meshProg, 'uMvp'),
      uTex: gl.getUniformLocation(this.meshProg, 'uTex'),
    };

    this.splatProg = createProgram(gl, SPLAT_VS, SPLAT_FS);
    this.splatLocs = {
      aPos: gl.getAttribLocation(this.splatProg, 'aPos'),
      aUv: gl.getAttribLocation(this.splatProg, 'aUv'),
      uMvp: gl.getUniformLocation(this.splatProg, 'uMvp'),
      uTex: gl.getUniformLocation(this.splatProg, 'uTex'),
      uPointScale: gl.getUniformLocation(this.splatProg, 'uPointScale'),
    };

    this.fgTex = createTexture(gl);
    this.bgTex = createTexture(gl);

    this.fgVao = gl.createVertexArray();
    this.fgVbo = gl.createBuffer();
    this.fgIbo = gl.createBuffer();
    this.fgIndexCount = 0;
    this.fgVertexCount = 0;

    this.bgVao = gl.createVertexArray();
    this.bgVbo = gl.createBuffer();
    this.bgIbo = gl.createBuffer();
    this.bgIndexCount = 0;
    this.bgVertexCount = 0;

    this.hasScene = false;
    this.imageWidth = 16;
    this.imageHeight = 9;
    this.gridW = 240;
    this.gridH = 135;

    this.fgDepthArr = null;
    this.bgDepthArr = null;

    this.strength = 0.045;
    this.focus = 0.55;
    this.renderStyle = 'mesh'; // 'mesh' | 'splat'

    this.targetYaw = 0;
    this.targetPitch = 0;
    this.targetDist = DEFAULT_DIST;
    this.currentYaw = 0;
    this.currentPitch = 0;
    this.currentDist = DEFAULT_DIST;

    this.onBeforeRender = null;
    this._rafId = null;
    this._lastTime = performance.now();

    this._resizeRaf = null;
    this._resizeObserver = new ResizeObserver(() => {
      if (this._resizeRaf !== null) cancelAnimationFrame(this._resizeRaf);
      this._resizeRaf = requestAnimationFrame(() => {
        this._resizeRaf = null;
        this.resize();
      });
    });
    if (this.container) {
      this._resizeObserver.observe(this.container);
    }
  }

  setScene({ imageSource, depthCanvas, bgImageSource, bgDepthCanvas }) {
    const { gl } = this;
    this.imageWidth = imageSource.width || imageSource.naturalWidth || 16;
    this.imageHeight = imageSource.height || imageSource.naturalHeight || 9;

    gl.bindTexture(gl.TEXTURE_2D, this.fgTex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, imageSource);

    gl.bindTexture(gl.TEXTURE_2D, this.bgTex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bgImageSource);

    const aspect = this.imageWidth / Math.max(1, this.imageHeight);
    this.gridW = 240;
    this.gridH = Math.max(80, Math.min(300, Math.round(this.gridW / Math.max(0.4, aspect))));

    this.fgDepthArr = sampleGridDepth(depthCanvas, this.gridW, this.gridH);
    this.bgDepthArr = sampleGridDepth(bgDepthCanvas, this.gridW, this.gridH);

    this.rebuildGeometry();
    this.hasScene = true;
    this.resize();
  }

  rebuildGeometry() {
    if (!this.fgDepthArr || !this.bgDepthArr) return;
    const { gl, gridW, gridH } = this;
    const aspect = this.imageWidth / Math.max(1, this.imageHeight);
    const depthScale = this.strength * 9.5;
    const count = gridW * gridH;

    const buildVertices = (depthArr, zBias) => {
      const verts = new Float32Array(count * 5);
      for (let r = 0; r < gridH; r++) {
        const v = 1.0 - r / (gridH - 1); // flipped vertically so UV matches UNPACK_FLIP_Y_WEBGL
        const ndcY = v * 2.0 - 1.0;
        for (let c = 0; c < gridW; c++) {
          const idx = r * gridW + c;
          const u = c / (gridW - 1);
          const ndcX = u * 2.0 - 1.0;

          const d = depthArr[idx];
          const z = (d - this.focus) * depthScale + zBias;
          const perspScale = Math.max(0.25, (DEFAULT_DIST - z) / DEFAULT_DIST);

          const p5 = idx * 5;
          verts[p5] = ndcX * aspect * perspScale;
          verts[p5 + 1] = ndcY * perspScale;
          verts[p5 + 2] = z;
          verts[p5 + 3] = u;
          verts[p5 + 4] = v;
        }
      }
      return verts;
    };

    const fgVerts = buildVertices(this.fgDepthArr, 0.0);
    const bgVerts = buildVertices(this.bgDepthArr, -0.02);

    // Layer 0 (Foreground): cut quads spanning sharp depth cliffs
    const fgIndices = [];
    const cliffCut = 0.06;
    for (let r = 0; r < gridH - 1; r++) {
      for (let c = 0; c < gridW - 1; c++) {
        const i00 = r * gridW + c;
        const i10 = i00 + 1;
        const i01 = i00 + gridW;
        const i11 = i01 + 1;

        const d00 = this.fgDepthArr[i00];
        const d10 = this.fgDepthArr[i10];
        const d01 = this.fgDepthArr[i01];
        const d11 = this.fgDepthArr[i11];
        const minD = Math.min(d00, d10, d01, d11);
        const maxD = Math.max(d00, d10, d01, d11);

        if (maxD - minD > cliffCut) continue;

        fgIndices.push(i00, i01, i10, i10, i01, i11);
      }
    }

    // Layer 1 (AI-Inpainted Background): continuous watertight mesh
    const bgIndices = new Uint32Array((gridW - 1) * (gridH - 1) * 6);
    let ptr = 0;
    for (let r = 0; r < gridH - 1; r++) {
      for (let c = 0; c < gridW - 1; c++) {
        const i00 = r * gridW + c;
        const i10 = i00 + 1;
        const i01 = i00 + gridW;
        const i11 = i01 + 1;
        bgIndices[ptr++] = i00;
        bgIndices[ptr++] = i01;
        bgIndices[ptr++] = i10;
        bgIndices[ptr++] = i10;
        bgIndices[ptr++] = i01;
        bgIndices[ptr++] = i11;
      }
    }

    const fgIdxArr = new Uint32Array(fgIndices);
    this.fgIndexCount = fgIdxArr.length;
    this.fgVertexCount = count;
    this.bgIndexCount = bgIndices.length;
    this.bgVertexCount = count;

    const uploadLayer = (vao, vbo, ibo, verts, indices) => {
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
      gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);

      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 20, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 20, 12);

      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
      gl.bindVertexArray(null);
    };

    uploadLayer(this.fgVao, this.fgVbo, this.fgIbo, fgVerts, fgIdxArr);
    uploadLayer(this.bgVao, this.bgVbo, this.bgIbo, bgVerts, bgIndices);
  }

  setTargetPose(nx, ny, immediate = false) {
    this.targetYaw = Math.max(-1, Math.min(1, nx)) * MAX_YAW_RAD;
    this.targetPitch = Math.max(-1, Math.min(1, ny)) * MAX_PITCH_RAD;
    if (immediate) {
      this.currentYaw = this.targetYaw;
      this.currentPitch = this.targetPitch;
    }
  }

  addOrbitDelta(dxNorm, dyNorm) {
    this.targetYaw = Math.max(
      -MAX_YAW_RAD,
      Math.min(MAX_YAW_RAD, this.targetYaw + dxNorm * MAX_YAW_RAD * 2.2)
    );
    this.targetPitch = Math.max(
      -MAX_PITCH_RAD,
      Math.min(MAX_PITCH_RAD, this.targetPitch + dyNorm * MAX_PITCH_RAD * 2.2)
    );
  }

  addZoomDelta(deltaY) {
    this.targetDist = Math.max(1.3, Math.min(3.4, this.targetDist + deltaY * 0.0015));
  }

  resetCamera() {
    this.targetYaw = 0;
    this.targetPitch = 0;
    this.targetDist = DEFAULT_DIST;
  }

  setParams({ strength, focus, renderStyle }) {
    let geoChanged = false;
    if (typeof strength === 'number' && strength !== this.strength) {
      this.strength = strength;
      geoChanged = true;
    }
    if (typeof focus === 'number' && focus !== this.focus) {
      this.focus = focus;
      geoChanged = true;
    }
    if (renderStyle === 'mesh' || renderStyle === 'splat') {
      this.renderStyle = renderStyle;
    }
    if (geoChanged && this.hasScene) {
      this.rebuildGeometry();
    }
  }

  resize() {
    if (!this.container) return;
    const rect = this.container.getBoundingClientRect();
    const pad = this.container.classList.contains('is-fullscreen') ? 0 : 16;
    const availW = Math.max(100, rect.width - pad);
    const availH = Math.max(100, rect.height - pad);
    const aspect = this.imageWidth / Math.max(1, this.imageHeight);

    let cssW = availW;
    let cssH = cssW / aspect;
    if (cssH > availH) {
      cssH = availH;
      cssW = cssH * aspect;
    }

    this.canvas.style.width = `${Math.floor(cssW)}px`;
    this.canvas.style.height = `${Math.floor(cssH)}px`;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const pixelW = Math.max(2, Math.min(4096, Math.round(cssW * dpr)) & ~1);
    const pixelH = Math.max(2, Math.min(4096, Math.round(cssH * dpr)) & ~1);

    if (this.canvas.width !== pixelW || this.canvas.height !== pixelH) {
      this.canvas.width = pixelW;
      this.canvas.height = pixelH;
    }
    this.gl.viewport(0, 0, this.canvas.width, this.canvas.height);
  }

  renderFrame(now = performance.now()) {
    const dt = Math.min(0.1, (now - this._lastTime) / 1000);
    this._lastTime = now;

    this.onBeforeRender?.(now, dt);

    const alpha = 1 - Math.pow(1 - 0.14, Math.max(0.1, dt * 60));
    this.currentYaw += (this.targetYaw - this.currentYaw) * alpha;
    this.currentPitch += (this.targetPitch - this.currentPitch) * alpha;
    this.currentDist += (this.targetDist - this.currentDist) * alpha;

    const { gl } = this;
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.clearColor(0.043, 0.055, 0.078, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    if (!this.hasScene) return;

    const aspect = this.imageWidth / Math.max(1, this.imageHeight);
    const fovRad = (42 * Math.PI) / 180;
    const proj = mat4Perspective(fovRad, aspect, 0.1, 25.0);

    const cosP = Math.cos(this.currentPitch);
    const eye = [
      this.currentDist * cosP * Math.sin(this.currentYaw),
      this.currentDist * Math.sin(this.currentPitch),
      this.currentDist * cosP * Math.cos(this.currentYaw),
    ];
    const view = mat4LookAt(eye, [0, 0, 0], [0, 1, 0]);
    const mvp = mat4Multiply(proj, view);

    if (this.renderStyle === 'splat') {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.useProgram(this.splatProg);
      gl.uniformMatrix4fv(this.splatLocs.uMvp, false, mvp);
      const pointScale = (this.canvas.height / this.gridH) * 11.0;
      gl.uniform1f(this.splatLocs.uPointScale, pointScale);

      // Draw Layer 1 background splats, then Layer 0 foreground splats
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.bgTex);
      gl.uniform1i(this.splatLocs.uTex, 0);
      gl.bindVertexArray(this.bgVao);
      gl.drawArrays(gl.POINTS, 0, this.bgVertexCount);

      gl.bindTexture(gl.TEXTURE_2D, this.fgTex);
      gl.bindVertexArray(this.fgVao);
      gl.drawArrays(gl.POINTS, 0, this.fgVertexCount);

      gl.bindVertexArray(null);
      gl.disable(gl.BLEND);
    } else {
      gl.disable(gl.BLEND);
      gl.useProgram(this.meshProg);
      gl.uniformMatrix4fv(this.meshLocs.uMvp, false, mvp);

      gl.activeTexture(gl.TEXTURE0);
      gl.uniform1i(this.meshLocs.uTex, 0);

      gl.bindTexture(gl.TEXTURE_2D, this.bgTex);
      gl.bindVertexArray(this.bgVao);
      gl.drawElements(gl.TRIANGLES, this.bgIndexCount, gl.UNSIGNED_INT, 0);

      gl.bindTexture(gl.TEXTURE_2D, this.fgTex);
      gl.bindVertexArray(this.fgVao);
      gl.drawElements(gl.TRIANGLES, this.fgIndexCount, gl.UNSIGNED_INT, 0);

      gl.bindVertexArray(null);
    }
  }

  start() {
    if (this._rafId !== null) return;
    this._lastTime = performance.now();
    const tick = (now) => {
      this.renderFrame(now);
      this._rafId = requestAnimationFrame(tick);
    };
    this._rafId = requestAnimationFrame(tick);
  }

  stop() {
    if (this._rafId !== null) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
  }

  destroy() {
    this.stop();
    if (this._resizeRaf !== null) {
      cancelAnimationFrame(this._resizeRaf);
      this._resizeRaf = null;
    }
    this._resizeObserver.disconnect();
    const { gl } = this;
    gl.deleteTexture(this.fgTex);
    gl.deleteTexture(this.bgTex);
    gl.deleteBuffer(this.fgVbo);
    gl.deleteBuffer(this.fgIbo);
    gl.deleteVertexArray(this.fgVao);
    gl.deleteBuffer(this.bgVbo);
    gl.deleteBuffer(this.bgIbo);
    gl.deleteVertexArray(this.bgVao);
    gl.deleteProgram(this.meshProg);
    gl.deleteProgram(this.splatProg);
  }
}
