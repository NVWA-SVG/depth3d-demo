const VERTEX_SHADER = `#version 300 es
in vec2 aPos;
in vec2 aUv;
out vec2 vUv;

void main() {
  vUv = aUv;
  gl_Position = vec4(aPos, 0.0, 1.0);
}
`;

const FRAGMENT_SHADER = `#version 300 es
precision highp float;

in vec2 vUv;
out vec4 outColor;

uniform sampler2D uImage;
uniform sampler2D uDepth;
uniform sampler2D uBgImage;
uniform vec2 uOffset;
uniform float uZoomZ;
uniform float uStrength;
uniform float uFocus;
uniform float uDof;
uniform float uLight;
uniform int uPopout;
uniform int uShowDepth;
uniform float uAspect;
uniform vec2 uTexelSize;

const vec2 VOGEL[12] = vec2[12](
  vec2( 0.204,  0.000),
  vec2(-0.262,  0.239),
  vec2( 0.039, -0.454),
  vec2( 0.352,  0.413),
  vec2(-0.614, -0.072),
  vec2( 0.483, -0.493),
  vec2(-0.044,  0.745),
  vec2(-0.562, -0.577),
  vec2( 0.858,  0.068),
  vec2(-0.629,  0.659),
  vec2( 0.009, -0.955),
  vec2( 0.678,  0.735)
);

void main() {
  // Off-axis frustum perspective
  float baseZoom = max(1.01, 1.04 + uStrength * 1.15 + uZoomZ * 0.28);
  vec2 centered = (vUv - 0.5) / baseZoom;
  float persp = max(0.65, 1.0 + dot(centered, uOffset) * (uStrength * 1.4));
  vec2 uv = centered / persp + 0.5;

  // Relief mapping: 28-step linear raymarch + 6-step binary refinement
  vec2 off = uOffset * uStrength;
  vec2 pStart = uv + off * (1.0 - uFocus);
  vec2 pEnd = uv + off * (0.0 - uFocus);

  const int STEPS = 28;
  float prevT = 0.0;
  float currT = 1.0;
  bool hit = false;

  for (int i = 0; i <= STEPS; i++) {
    float t = float(i) / float(STEPS);
    float z = 1.0 - t;
    vec2 p = mix(pStart, pEnd, t);
    float d = texture(uDepth, p).r;
    if (d >= z) {
      currT = t;
      hit = true;
      break;
    }
    prevT = t;
  }

  if (!hit) {
    prevT = 1.0;
    currT = 1.0;
  }

  float lo = prevT;
  float hi = currT;
  for (int j = 0; j < 6; j++) {
    float mid = 0.5 * (lo + hi);
    float z = 1.0 - mid;
    vec2 p = mix(pStart, pEnd, mid);
    if (texture(uDepth, p).r >= z) {
      hi = mid;
    } else {
      lo = mid;
    }
  }

  float finalT = 0.5 * (lo + hi);
  vec2 pHit = mix(pStart, pEnd, finalT);
  float dHit = texture(uDepth, pHit).r;

  if (uShowDepth == 1) {
    outColor = vec4(vec3(dHit), 1.0);
    return;
  }

  // Depth gradient & disocclusion blending
  vec2 stepUv = uTexelSize * 2.0;
  float dL = texture(uDepth, pHit - vec2(stepUv.x, 0.0)).r;
  float dR = texture(uDepth, pHit + vec2(stepUv.x, 0.0)).r;
  float dB = texture(uDepth, pHit - vec2(0.0, stepUv.y)).r;
  float dT = texture(uDepth, pHit + vec2(0.0, stepUv.y)).r;

  vec2 dGrad = vec2(dR - dL, dT - dB);
  float minD = min(min(dL, dR), min(dB, dT));

  float offLen = length(off);
  float cliff = offLen > 0.0005 ? max(0.0, -dot(dGrad, off / offLen)) : 0.0;
  float disocc = smoothstep(0.05, 0.20, cliff) * smoothstep(0.002, 0.015, offLen);

  vec2 pBg = uv + off * (minD - uFocus);
  vec3 col = mix(texture(uImage, pHit).rgb, texture(uBgImage, pBg).rgb, disocc);

  // Depth-of-field bokeh
  float coc = abs(dHit - uFocus) * uDof * 0.011;
  if (coc > 0.0005) {
    vec2 aspectScale = vec2(1.0 / max(0.25, uAspect), 1.0) * coc;
    vec3 blurAccum = col;
    float weightSum = 1.0;

    for (int k = 0; k < 12; k++) {
      vec2 tapUv = pHit + VOGEL[k] * aspectScale;
      float dTap = texture(uDepth, tapUv).r;
      float w = (dTap >= dHit - 0.08 || dHit > uFocus) ? 1.0 : 0.25;
      vec3 tapCol = mix(texture(uImage, tapUv).rgb, texture(uBgImage, tapUv).rgb, disocc * 0.5);
      blurAccum += tapCol * w;
      weightSum += w;
    }
    col = blurAccum / weightSum;
  }

  // Subtle 3D normal dynamic lighting
  if (uLight > 0.001) {
    vec3 normal = normalize(vec3(-dGrad.x * 5.0, -dGrad.y * 5.0, 1.0));
    vec3 lightDir = normalize(vec3(uOffset.x * 0.75 + 0.25, uOffset.y * 0.75 + 0.35, 1.0));
    float shade = 0.86 + (dot(normal, lightDir) * 0.5 + 0.5) * 0.28;
    col *= mix(1.0, shade, uLight);
  }

  // Pop-out 3D gallery frame
  if (uPopout == 1) {
    float marginX = 0.065;
    float marginY = clamp(marginX * uAspect, 0.045, 0.11);
    float borderX = 0.0065;
    float borderY = clamp(borderX * uAspect, 0.0045, 0.011);

    float inWinX = step(marginX, vUv.x) * step(vUv.x, 1.0 - marginX);
    float inWinY = step(marginY, vUv.y) * step(vUv.y, 1.0 - marginY);
    float insideWindow = inWinX * inWinY;

    float outBordX = step(marginX - borderX, vUv.x) * step(vUv.x, 1.0 - marginX + borderX);
    float outBordY = step(marginY - borderY, vUv.y) * step(vUv.y, 1.0 - marginY + borderY);
    float onBorder = clamp(outBordX * outBordY - insideWindow, 0.0, 1.0);

    vec3 matteCol = vec3(0.043, 0.055, 0.078);
    vec3 borderCol = vec3(0.94, 0.96, 1.0);
    vec3 frameCol = mix(matteCol, borderCol, onBorder);

    float popMask = smoothstep(uFocus + 0.04, uFocus + 0.10, dHit);

    // Subtle soft drop shadow cast on the frame near popped-out foreground
    vec2 shadowUv = pHit - vec2(0.008, -0.01) * vec2(1.0 / max(0.25, uAspect), 1.0);
    float dShadow = texture(uDepth, shadowUv).r;
    float shadowMask = smoothstep(uFocus + 0.04, uFocus + 0.12, dShadow) * (1.0 - popMask) * onBorder;
    frameCol *= (1.0 - shadowMask * 0.45);

    col = mix(frameCol, col, max(insideWindow, popMask));
  }

  outColor = vec4(col, 1.0);
}
`;

function compileShader(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(shader);
    gl.deleteShader(shader);
    throw new Error(`Shader 编译失败: ${info}`);
  }
  return shader;
}

function createProgram(gl, vsSource, fsSource) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSource);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSource);
  const program = gl.createProgram();
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.linkProgram(program);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const info = gl.getProgramInfoLog(program);
    gl.deleteProgram(program);
    throw new Error(`WebGL Program 链接失败: ${info}`);
  }
  return program;
}

function createConfiguredTexture(gl) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  return tex;
}

function createFlatDepthCanvas(width = 4, height = 4) {
  const c = document.createElement('canvas');
  c.width = width;
  c.height = height;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#808080';
  ctx.fillRect(0, 0, width, height);
  return c;
}

export class ParallaxRenderer {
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

    this.program = createProgram(gl, VERTEX_SHADER, FRAGMENT_SHADER);
    this.uniforms = {
      uImage: gl.getUniformLocation(this.program, 'uImage'),
      uDepth: gl.getUniformLocation(this.program, 'uDepth'),
      uBgImage: gl.getUniformLocation(this.program, 'uBgImage'),
      uOffset: gl.getUniformLocation(this.program, 'uOffset'),
      uZoomZ: gl.getUniformLocation(this.program, 'uZoomZ'),
      uStrength: gl.getUniformLocation(this.program, 'uStrength'),
      uFocus: gl.getUniformLocation(this.program, 'uFocus'),
      uDof: gl.getUniformLocation(this.program, 'uDof'),
      uLight: gl.getUniformLocation(this.program, 'uLight'),
      uPopout: gl.getUniformLocation(this.program, 'uPopout'),
      uShowDepth: gl.getUniformLocation(this.program, 'uShowDepth'),
      uAspect: gl.getUniformLocation(this.program, 'uAspect'),
      uTexelSize: gl.getUniformLocation(this.program, 'uTexelSize'),
    };

    // Fullscreen quad: [x, y, u, v]
    const quadData = new Float32Array([
      -1, -1, 0, 0,
       1, -1, 1, 0,
      -1,  1, 0, 1,
       1,  1, 1, 1,
    ]);
    this.vao = gl.createVertexArray();
    this.vbo = gl.createBuffer();
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
    gl.bufferData(gl.ARRAY_BUFFER, quadData, gl.STATIC_DRAW);

    const aPos = gl.getAttribLocation(this.program, 'aPos');
    const aUv = gl.getAttribLocation(this.program, 'aUv');
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 16, 0);
    gl.enableVertexAttribArray(aUv);
    gl.vertexAttribPointer(aUv, 2, gl.FLOAT, false, 16, 8);
    gl.bindVertexArray(null);

    this.imageTex = createConfiguredTexture(gl);
    this.depthTex = createConfiguredTexture(gl);
    this.bgTex = createConfiguredTexture(gl);

    this.hasImage = false;
    this.imageWidth = 16;
    this.imageHeight = 9;
    this.depthWidth = 4;
    this.depthHeight = 4;

    this.strength = 0.045;
    this.focus = 0.55;
    this.dof = 0.35;
    this.light = 0.25;
    this.popout = false;
    this.showDepth = false;

    this.targetOffset = { x: 0, y: 0 };
    this.currentOffset = { x: 0, y: 0 };
    this.targetZoomZ = 0;
    this.currentZoomZ = 0;

    // Optional per-frame hook (used by auto-animation mode).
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

    // Initialize neutral depth texture.
    this.setDepthSource(createFlatDepthCanvas());
  }

  setImageSource(source) {
    const { gl } = this;
    this.imageWidth = source.width || source.naturalWidth || 16;
    this.imageHeight = source.height || source.naturalHeight || 9;

    gl.bindTexture(gl.TEXTURE_2D, this.imageTex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);

    // Also initialize background texture with the image until inpainted bg arrives.
    this.setBgSource(source);

    this.hasImage = true;
    this.resize();
  }

  setDepthSource(source) {
    const { gl } = this;
    this.depthWidth = Math.max(1, source.width || source.naturalWidth || 4);
    this.depthHeight = Math.max(1, source.height || source.naturalHeight || 4);
    gl.bindTexture(gl.TEXTURE_2D, this.depthTex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
  }

  setBgSource(source) {
    const { gl } = this;
    gl.bindTexture(gl.TEXTURE_2D, this.bgTex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
  }

  setTargetPose(x, y, z = 0, immediate = false) {
    this.targetOffset.x = Math.max(-1, Math.min(1, x));
    this.targetOffset.y = Math.max(-1, Math.min(1, y));
    this.targetZoomZ = Math.max(-0.3, Math.min(0.4, z));
    if (immediate) {
      this.currentOffset.x = this.targetOffset.x;
      this.currentOffset.y = this.targetOffset.y;
      this.currentZoomZ = this.targetZoomZ;
    }
  }

  setTargetOffset(x, y, immediate = false) {
    this.setTargetPose(x, y, 0, immediate);
  }

  setParams({ strength, focus, dof, light, popout, showDepth }) {
    if (typeof strength === 'number') this.strength = strength;
    if (typeof focus === 'number') this.focus = focus;
    if (typeof dof === 'number') this.dof = dof;
    if (typeof light === 'number') this.light = light;
    if (typeof popout === 'boolean') this.popout = popout;
    if (typeof showDepth === 'boolean') this.showDepth = showDepth;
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
    // Keep backing resolution crisp and even-aligned for video encoding.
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

    // Frame-rate normalized smoothing equivalent to lerp 0.12 at 60fps.
    const alpha = 1 - Math.pow(1 - 0.12, Math.max(0.1, dt * 60));
    this.currentOffset.x += (this.targetOffset.x - this.currentOffset.x) * alpha;
    this.currentOffset.y += (this.targetOffset.y - this.currentOffset.y) * alpha;
    this.currentZoomZ += (this.targetZoomZ - this.currentZoomZ) * alpha;

    const { gl } = this;
    gl.clearColor(0.043, 0.055, 0.078, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);

    if (!this.hasImage) return;

    const aspect = this.imageWidth / Math.max(1, this.imageHeight);

    gl.useProgram(this.program);
    gl.bindVertexArray(this.vao);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.imageTex);
    gl.uniform1i(this.uniforms.uImage, 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.depthTex);
    gl.uniform1i(this.uniforms.uDepth, 1);

    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.bgTex);
    gl.uniform1i(this.uniforms.uBgImage, 2);

    gl.uniform2f(this.uniforms.uOffset, this.currentOffset.x, this.currentOffset.y);
    gl.uniform1f(this.uniforms.uZoomZ, this.currentZoomZ);
    gl.uniform1f(this.uniforms.uStrength, this.strength);
    gl.uniform1f(this.uniforms.uFocus, this.focus);
    gl.uniform1f(this.uniforms.uDof, this.dof);
    gl.uniform1f(this.uniforms.uLight, this.light);
    gl.uniform1i(this.uniforms.uPopout, this.popout ? 1 : 0);
    gl.uniform1i(this.uniforms.uShowDepth, this.showDepth ? 1 : 0);
    gl.uniform1f(this.uniforms.uAspect, aspect);
    gl.uniform2f(
      this.uniforms.uTexelSize,
      1.0 / this.depthWidth,
      1.0 / this.depthHeight
    );

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.bindVertexArray(null);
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
    gl.deleteTexture(this.imageTex);
    gl.deleteTexture(this.depthTex);
    gl.deleteTexture(this.bgTex);
    gl.deleteBuffer(this.vbo);
    gl.deleteVertexArray(this.vao);
    gl.deleteProgram(this.program);
  }
}
