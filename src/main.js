import './style.css';
import { estimateDepth, postProcessDepth, resetDepthEstimatorCache } from './depth.js';
import { ParallaxRenderer } from './renderer.js';
import { True3DRenderer } from './scene3d.js';

const MAX_IMAGE_DIM = 2048;
const GPU_BACKEND_URL = 'http://127.0.0.1:7865';

const els = {
  statusDot: document.getElementById('statusDot'),
  statusText: document.getElementById('statusText'),
  deviceBadge: document.getElementById('deviceBadge'),
  progressBar: document.getElementById('progressBar'),
  dropzone: document.getElementById('dropzone'),
  glCanvas: document.getElementById('glCanvas'),
  gl3dCanvas: document.getElementById('gl3dCanvas'),
  fullscreenBtn: document.getElementById('fullscreenBtn'),
  fsExitBtn: document.getElementById('fsExitBtn'),
  emptyOverlay: document.getElementById('emptyOverlay'),
  busyOverlay: document.getElementById('busyOverlay'),
  busyLabel: document.getElementById('busyLabel'),
  uploadTriggerBtn: document.getElementById('uploadTriggerBtn'),
  reuploadBtn: document.getElementById('reuploadBtn'),
  samplePrimaryBtn: document.getElementById('samplePrimaryBtn'),
  sampleButtons: document.querySelectorAll('.sample-btn'),
  imageInput: document.getElementById('imageInput'),
  customDepthInput: document.getElementById('customDepthInput'),
  gpuStatusBadge: document.getElementById('gpuStatusBadge'),
  engineButtons: document.querySelectorAll('.eng-btn'),
  generate3dBtn: document.getElementById('generate3dBtn'),
  true3dControls: document.getElementById('true3dControls'),
  styleButtons: document.querySelectorAll('.style-btn'),
  resetCamBtn: document.getElementById('resetCamBtn'),
  downloadBgBtn: document.getElementById('downloadBgBtn'),
  engineHint: document.getElementById('engineHint'),
  modeButtons: document.querySelectorAll('.seg-btn'),
  modeHint: document.getElementById('modeHint'),
  strengthSlider: document.getElementById('strengthSlider'),
  strengthVal: document.getElementById('strengthVal'),
  focusSlider: document.getElementById('focusSlider'),
  focusVal: document.getElementById('focusVal'),
  dofField: document.getElementById('dofField'),
  dofSlider: document.getElementById('dofSlider'),
  dofVal: document.getElementById('dofVal'),
  lightField: document.getElementById('lightField'),
  lightSlider: document.getElementById('lightSlider'),
  lightVal: document.getElementById('lightVal'),
  speedSlider: document.getElementById('speedSlider'),
  speedVal: document.getElementById('speedVal'),
  popoutField: document.getElementById('popoutField'),
  popoutCheck: document.getElementById('popoutCheck'),
  showDepthField: document.getElementById('showDepthField'),
  showDepthCheck: document.getElementById('showDepthCheck'),
  sourceSelect: document.getElementById('sourceSelect'),
  downloadDepthBtn: document.getElementById('downloadDepthBtn'),
  exportVideoBtn: document.getElementById('exportVideoBtn'),
  exportHint: document.getElementById('exportHint'),
};

const isNative = Boolean(window.Capacitor?.isNativePlatform?.());
const isLocalDesktop =
  !isNative &&
  (location.hostname === 'localhost' || location.hostname === '127.0.0.1');

const state = {
  engine: '2.5d', // '2.5d' | '3d'
  mode: 'auto', // 'auto' | 'pointer' | 'gyro'
  animSpeed: 1.0,
  animTime: 0,
  isRecording: false,
  depthCanvas: null,
  bgCanvas: null,
  imageCanvas: null,
  activeJobId: 0,
  gyroAttached: false,
  gpuOnline: false,
  dragging3d: false,
  lastPtrX: 0,
  lastPtrY: 0,
};

const renderer25d = new ParallaxRenderer(els.glCanvas, els.dropzone);
const renderer3d = new True3DRenderer(els.gl3dCanvas, els.dropzone);

renderer25d.onBeforeRender = (_now, dt) => {
  if (state.engine === '2.5d' && state.mode === 'auto') {
    state.animTime += dt * state.animSpeed;
    const t = state.animTime * ((Math.PI * 2) / 4.0);
    renderer25d.setTargetOffset(Math.sin(t), Math.cos(t * 0.6));
  }
};

renderer3d.onBeforeRender = (_now, dt) => {
  if (state.engine === '3d' && state.mode === 'auto') {
    state.animTime += dt * state.animSpeed;
    const t = state.animTime * ((Math.PI * 2) / 5.0);
    renderer3d.setTargetPose(Math.sin(t), Math.cos(t * 0.6) * 0.65);
  }
};

renderer25d.start();
renderer3d.start();

function setStatus(text, kind = 'idle', progress = null, deviceText = null) {
  els.statusText.textContent = text;
  els.statusDot.className = 'status-dot';
  if (kind === 'loading') els.statusDot.classList.add('loading');
  else if (kind === 'ready') els.statusDot.classList.add('ready');
  else if (kind === 'error') els.statusDot.classList.add('error');

  if (typeof progress === 'number') {
    els.progressBar.style.width = `${Math.max(0, Math.min(100, progress))}%`;
  }
  if (deviceText) {
    els.deviceBadge.textContent = deviceText;
  }
}

function setBusy(busy, label = '正在估计深度…') {
  els.busyOverlay.classList.toggle('hidden', !busy);
  els.busyLabel.textContent = label;
}

function loadImageElement(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('图片加载失败'));
    img.src = src;
  });
}

function downscaleToCanvas(img, maxDim = MAX_IMAGE_DIM) {
  const srcW = img.naturalWidth || img.width;
  const srcH = img.naturalHeight || img.height;
  const scale = Math.min(1, maxDim / Math.max(srcW, srcH));
  const w = Math.max(2, Math.round(srcW * scale));
  const h = Math.max(2, Math.round(srcH * scale));

  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(img, 0, 0, w, h);
  return canvas;
}

function imageToCanvas(img) {
  const c = document.createElement('canvas');
  c.width = img.naturalWidth || img.width;
  c.height = img.naturalHeight || img.height;
  c.getContext('2d').drawImage(img, 0, 0);
  return c;
}

function setEngine(nextEngine) {
  if (nextEngine === '3d' && !renderer3d.hasScene) {
    setStatus('请先点击「本机 GPU 生成真 3D 场景」', 'idle');
    return;
  }

  state.engine = nextEngine;
  for (const btn of els.engineButtons) {
    btn.classList.toggle('active', btn.dataset.engine === nextEngine);
  }

  const is3d = nextEngine === '3d';
  els.glCanvas.classList.toggle('hidden', is3d);
  els.gl3dCanvas.classList.toggle('hidden', !is3d);
  els.true3dControls.classList.toggle('hidden', !is3d && !renderer3d.hasScene);

  // Hide 2.5D-only shader controls while in True 3D mesh/splat mode
  els.dofField.classList.toggle('hidden', is3d);
  els.lightField.classList.toggle('hidden', is3d);
  els.popoutField.classList.toggle('hidden', is3d);
  els.showDepthField.classList.toggle('hidden', is3d);

  if (is3d) {
    els.engineHint.textContent =
      '真 3D 场景已激活：鼠标按住左键拖拽可大角度旋转，滚轮缩放，可切换点云风格。';
    requestAnimationFrame(() => renderer3d.resize());
  } else {
    els.engineHint.textContent =
      '真 3D 模式调用本机 RTX 显卡运行 Depth-Anything-V2-Large + LaMa AI 补全，支持大角度自由旋转。';
    requestAnimationFrame(() => renderer25d.resize());
  }
  updateModeHint();
}

async function probeLocalGpuBackend() {
  if (!isLocalDesktop) {
    els.gpuStatusBadge.textContent = isNative ? '仅桌面端可用' : '需本机桌面端';
    els.gpuStatusBadge.classList.remove('online');
    return false;
  }
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 1800);
  try {
    const res = await fetch(`${GPU_BACKEND_URL}/api/health`, { signal: ctrl.signal });
    clearTimeout(timer);
    if (!res.ok) throw new Error('health check failed');
    const info = await res.json();
    state.gpuOnline = Boolean(info.ok);
    if (state.gpuOnline) {
      const shortName = (info.gpuName || 'GPU').replace('NVIDIA GeForce ', '');
      els.gpuStatusBadge.textContent = `${shortName} 已连接`;
      els.gpuStatusBadge.classList.add('online');
      return true;
    }
  } catch {
    clearTimeout(timer);
  }
  state.gpuOnline = false;
  els.gpuStatusBadge.textContent = '未检测到本机 GPU 后端';
  els.gpuStatusBadge.classList.remove('online');
  return false;
}

async function generateTrue3DScene() {
  if (!state.imageCanvas) {
    setStatus('请先上传图片或选择示例图', 'error');
    return;
  }

  const online = await probeLocalGpuBackend();
  if (!online) {
    setStatus('未检测到本机 GPU 后端，请先双击「启动GPU真3D后端.bat」', 'error');
    return;
  }

  els.generate3dBtn.disabled = true;
  setBusy(true, '本机 RTX GPU 正在生成高精度深度 + AI 补全背景（首次需加载大模型）…');
  setStatus('正在调用本机 GPU 生成真 3D 场景…', 'loading', 50, 'RTX GPU');

  try {
    const blob = await new Promise((resolve) =>
      state.imageCanvas.toBlob(resolve, 'image/png')
    );
    const form = new FormData();
    form.append('file', blob, 'scene.png');

    const res = await fetch(`${GPU_BACKEND_URL}/api/generate3d`, {
      method: 'POST',
      body: form,
    });
    const data = await res.json();
    if (!res.ok || data.error) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }

    const [fgDepthImg, bgColorImg, bgDepthImg] = await Promise.all([
      loadImageElement(`data:image/png;base64,${data.depthPng}`),
      loadImageElement(`data:image/png;base64,${data.bgImagePng}`),
      loadImageElement(`data:image/png;base64,${data.bgDepthPng}`),
    ]);

    const fgDepthCanvas = imageToCanvas(fgDepthImg);
    const bgColorCanvas = imageToCanvas(bgColorImg);
    const bgDepthCanvas = imageToCanvas(bgDepthImg);

    state.depthCanvas = fgDepthCanvas;
    state.bgCanvas = bgColorCanvas;
    els.downloadDepthBtn.disabled = false;
    els.downloadBgBtn.disabled = false;

    // Also upgrade 2.5D renderer with the high-precision CUDA depth + LaMa inpaint
    renderer25d.setDepthSource(fgDepthCanvas);
    renderer25d.setBgSource(bgColorCanvas);

    renderer3d.setScene({
      imageSource: state.imageCanvas,
      depthCanvas: fgDepthCanvas,
      bgImageSource: bgColorCanvas,
      bgDepthCanvas,
    });
    renderer3d.resetCamera();
    els.true3dControls.classList.remove('hidden');
    setEngine('3d');

    setBusy(false);
    const shortGpu = (data.gpuName || 'RTX GPU').replace('NVIDIA GeForce ', '');
    setStatus(
      `真 3D 场景生成完成（Large + LaMa）：耗时 ${data.elapsedMs} ms`,
      'ready',
      100,
      shortGpu
    );
  } catch (err) {
    console.error(err);
    setBusy(false);
    setStatus(`真 3D 生成失败：${err?.message || '请检查 GPU 后端日志'}`, 'error');
  } finally {
    els.generate3dBtn.disabled = !state.imageCanvas;
  }
}

async function processImageSource(src, isObjectUrl = false) {
  const jobId = ++state.activeJobId;

  try {
    setBusy(true, '正在读取图片…');
    setStatus('正在加载图片…', 'loading', 0);

    const img = await loadImageElement(src);
    if (isObjectUrl) {
      URL.revokeObjectURL(src);
    }
    if (jobId !== state.activeJobId) return;

    const scaledCanvas = downscaleToCanvas(img);
    state.imageCanvas = scaledCanvas;
    state.depthCanvas = null;
    state.bgCanvas = null;
    renderer3d.hasScene = false;
    els.downloadBgBtn.disabled = true;
    els.true3dControls.classList.add('hidden');
    setEngine('2.5d');

    els.emptyOverlay.classList.add('hidden');
    renderer25d.setImageSource(scaledCanvas);
    els.exportVideoBtn.disabled = false;
    els.generate3dBtn.disabled = false;
    els.downloadDepthBtn.disabled = true;

    const result = await estimateDepth(scaledCanvas, {
      targetWidth: scaledCanvas.width,
      targetHeight: scaledCanvas.height,
      sourceKey: els.sourceSelect.value,
      onStatus: ({ stage, device, hostKey }) => {
        if (jobId !== state.activeJobId) return;
        const sourceLabels = {
          local: '内置模型',
          mirror: '镜像源',
          huggingface: '官方源',
        };
        const sourceLabel = sourceLabels[hostKey] || '内置模型';
        if (stage === 'loading') {
          setBusy(true, `正在加载 AI 深度模型（${sourceLabel} / ${device}）…`);
          setStatus(`正在准备模型（${sourceLabel}）…`, 'loading', null, device);
        } else if (stage === 'inferring') {
          setBusy(true, '正在估计深度…');
          setStatus('正在估计深度…', 'loading', 100, device);
        }
      },
      onProgress: (ev) => {
        if (jobId !== state.activeJobId) return;
        if (ev.status === 'progress' && typeof ev.percent === 'number') {
          setBusy(true, `正在下载模型 ${ev.percent}%…`);
          setStatus(`正在下载深度模型：${ev.percent}%`, 'loading', ev.percent);
        }
      },
    });

    if (jobId !== state.activeJobId) return;

    state.depthCanvas = result.depthCanvas;
    renderer25d.setDepthSource(result.depthCanvas);
    if (result.bgCanvas) {
      state.bgCanvas = result.bgCanvas;
      renderer25d.setBgSource(result.bgCanvas);
    }
    els.downloadDepthBtn.disabled = false;

    setBusy(false);
    setStatus(
      `深度估计完成：耗时 ${result.elapsedMs} ms`,
      'ready',
      100,
      result.device
    );
  } catch (err) {
    if (isObjectUrl) {
      try {
        URL.revokeObjectURL(src);
      } catch {
        // ignore
      }
    }
    if (jobId !== state.activeJobId) return;
    console.error(err);
    setBusy(false);
    setStatus(
      `深度估计失败：${err?.message || '请检查网络或尝试上传自定义深度图'}`,
      'error',
      0
    );
  }
}

async function handleMainFile(file) {
  if (!file || !file.type.startsWith('image/')) {
    setStatus('请选择有效的图片文件（JPG / PNG / WebP）', 'error');
    return;
  }
  const url = URL.createObjectURL(file);
  await processImageSource(url, true);
}

async function handleCustomDepthFile(file) {
  if (!file || !file.type.startsWith('image/')) {
    setStatus('请选择有效的深度图图片文件', 'error');
    return;
  }
  const url = URL.createObjectURL(file);
  try {
    const img = await loadImageElement(url);
    URL.revokeObjectURL(url);

    state.activeJobId += 1;
    setBusy(false);

    const w = state.imageCanvas?.width || img.naturalWidth;
    const h = state.imageCanvas?.height || img.naturalHeight;
    const processed = postProcessDepth(img, w, h, state.imageCanvas);

    state.depthCanvas = processed.depthCanvas;
    renderer25d.setDepthSource(processed.depthCanvas);
    if (processed.bgCanvas) {
      state.bgCanvas = processed.bgCanvas;
      renderer25d.setBgSource(processed.bgCanvas);
    }
    els.downloadDepthBtn.disabled = false;
    if (state.imageCanvas) {
      els.exportVideoBtn.disabled = false;
      els.generate3dBtn.disabled = false;
    }
    setStatus('已应用自定义深度图', 'ready', 100, '自定义');
  } catch (err) {
    URL.revokeObjectURL(url);
    console.error(err);
    setStatus('自定义深度图加载失败', 'error');
  }
}

function updateModeHint() {
  if (state.mode === 'auto') {
    els.modeHint.textContent =
      state.engine === '3d'
        ? '当前：自动 3D 环绕视角'
        : '当前：自动 Lissajous 环绕视差';
  } else if (state.mode === 'pointer') {
    els.modeHint.textContent =
      state.engine === '3d'
        ? '当前：按住左键拖拽自由旋转真 3D 视角，滚轮缩放'
        : '当前：移动鼠标或手指拖动查看 3D 视差';
  } else if (state.mode === 'gyro') {
    els.modeHint.textContent = '当前：倾斜手机控制裸眼 3D 视角';
  }
}

function setMode(nextMode) {
  state.mode = nextMode;
  for (const btn of els.modeButtons) {
    btn.classList.toggle('active', btn.dataset.mode === nextMode);
  }
  updateModeHint();
}

function handleDeviceOrientation(e) {
  if (state.mode !== 'gyro') return;
  if (e.gamma == null || e.beta == null) return;
  const x = Math.max(-1, Math.min(1, e.gamma / 28));
  const y = Math.max(-1, Math.min(1, (e.beta - 45) / 28));
  if (state.engine === '3d') {
    renderer3d.setTargetPose(x, -y);
  } else {
    renderer25d.setTargetOffset(x, -y);
  }
}

async function enableGyroMode() {
  if (typeof window.DeviceOrientationEvent === 'undefined') {
    setStatus('当前设备或浏览器不支持陀螺仪', 'error');
    return;
  }
  if (typeof DeviceOrientationEvent.requestPermission === 'function') {
    try {
      const perm = await DeviceOrientationEvent.requestPermission();
      if (perm !== 'granted') {
        setStatus('未授予陀螺仪权限', 'error');
        return;
      }
    } catch (err) {
      console.error(err);
      setStatus('请求陀螺仪权限失败', 'error');
      return;
    }
  }
  if (!state.gyroAttached) {
    window.addEventListener('deviceorientation', handleDeviceOrientation);
    state.gyroAttached = true;
  }
  setMode('gyro');
}

function updatePointerOffset(clientX, clientY) {
  if (state.mode !== 'pointer' || state.engine !== '2.5d' || !renderer25d.hasImage) return;
  const rect = els.glCanvas.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return;
  const nx = ((clientX - rect.left) / rect.width) * 2 - 1;
  const ny = ((clientY - rect.top) / rect.height) * 2 - 1;
  renderer25d.setTargetOffset(nx, -ny);
}

function downloadCanvasPng(canvas, filename) {
  if (!canvas) return;
  canvas.toBlob((blob) => {
    if (!blob) return;
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }, 'image/png');
}

function pickVideoMimeType() {
  if (typeof MediaRecorder === 'undefined') return null;
  if (MediaRecorder.isTypeSupported('video/webm;codecs=vp9')) {
    return 'video/webm;codecs=vp9';
  }
  if (MediaRecorder.isTypeSupported('video/webm')) {
    return 'video/webm';
  }
  return null;
}

async function exportWebmVideo() {
  const activeCanvas = state.engine === '3d' ? els.gl3dCanvas : els.glCanvas;
  const hasContent =
    state.engine === '3d' ? renderer3d.hasScene : renderer25d.hasImage;
  if (!hasContent || state.isRecording) return;

  const mimeType = pickVideoMimeType();
  if (!mimeType || typeof activeCanvas.captureStream !== 'function') {
    setStatus('当前浏览器不支持 WebM 视频导出', 'error');
    return;
  }

  const prevMode = state.mode;
  const prevSpeed = state.animSpeed;

  state.isRecording = true;
  els.exportVideoBtn.disabled = true;
  els.exportVideoBtn.textContent = '正在录制 (0%)…';
  els.exportHint.textContent = '正在录制完整视差动画，请勿切换页面…';

  state.animSpeed = 1.0;
  state.animTime = 0;
  setMode('auto');

  const stream = activeCanvas.captureStream(30);
  const recorder = new MediaRecorder(stream, {
    mimeType,
    videoBitsPerSecond: 6_000_000,
  });

  const chunks = [];
  recorder.ondataavailable = (e) => {
    if (e.data && e.data.size > 0) chunks.push(e.data);
  };

  const durationMs = state.engine === '3d' ? 5000 : 4000;
  const startAt = performance.now();

  const progressTimer = setInterval(() => {
    const pct = Math.min(99, Math.round(((performance.now() - startAt) / durationMs) * 100));
    els.exportVideoBtn.textContent = `正在录制 (${pct}%)…`;
  }, 150);

  recorder.onstop = () => {
    clearInterval(progressTimer);
    for (const track of stream.getTracks()) track.stop();

    const blob = new Blob(chunks, { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = state.engine === '3d' ? 'true3d.webm' : 'depth3d.webm';
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 2000);

    state.isRecording = false;
    state.animSpeed = prevSpeed;
    setMode(prevMode);
    els.exportVideoBtn.disabled = false;
    els.exportVideoBtn.textContent = '导出 3D 视频 (WebM)';
    els.exportHint.textContent = '已导出 WebM 视频文件。';
    setStatus('3D 视频导出完成', 'ready');
  };

  recorder.start();
  setTimeout(() => {
    if (recorder.state === 'recording') {
      recorder.stop();
    }
  }, durationMs);
}

// Event bindings
els.uploadTriggerBtn.addEventListener('click', (e) => {
  e.stopPropagation();
  els.imageInput.click();
});

els.reuploadBtn.addEventListener('click', () => {
  els.imageInput.click();
});

els.imageInput.addEventListener('change', (e) => {
  const file = e.target.files?.[0];
  e.target.value = '';
  if (file) handleMainFile(file);
});

els.customDepthInput.addEventListener('change', (e) => {
  const file = e.target.files?.[0];
  e.target.value = '';
  if (file) handleCustomDepthFile(file);
});

els.samplePrimaryBtn.addEventListener('click', (e) => {
  e.stopPropagation();
  processImageSource('samples/cyberpunk-cat.jpg');
});

for (const btn of els.sampleButtons) {
  btn.addEventListener('click', () => {
    processImageSource(btn.dataset.sample);
  });
}

els.dropzone.addEventListener('click', () => {
  if (!renderer25d.hasImage) {
    els.imageInput.click();
  }
});

els.dropzone.addEventListener('dragover', (e) => {
  e.preventDefault();
  els.dropzone.classList.add('drag-over');
});

els.dropzone.addEventListener('dragleave', () => {
  els.dropzone.classList.remove('drag-over');
});

els.dropzone.addEventListener('drop', (e) => {
  e.preventDefault();
  els.dropzone.classList.remove('drag-over');
  const file = e.dataTransfer?.files?.[0];
  if (file) handleMainFile(file);
});

// Pointer & 3D orbit interactions
els.dropzone.addEventListener('pointerdown', (e) => {
  if (state.engine === '3d') {
    state.dragging3d = true;
    state.lastPtrX = e.clientX;
    state.lastPtrY = e.clientY;
    if (state.mode !== 'pointer') {
      setMode('pointer');
    }
  } else if (state.mode === 'pointer') {
    updatePointerOffset(e.clientX, e.clientY);
  }
});

els.dropzone.addEventListener('pointermove', (e) => {
  if (state.engine === '3d' && state.dragging3d) {
    const rect = els.gl3dCanvas.getBoundingClientRect();
    const dx = (e.clientX - state.lastPtrX) / Math.max(100, rect.width);
    const dy = (e.clientY - state.lastPtrY) / Math.max(100, rect.height);
    state.lastPtrX = e.clientX;
    state.lastPtrY = e.clientY;
    renderer3d.addOrbitDelta(-dx, dy);
  } else {
    updatePointerOffset(e.clientX, e.clientY);
  }
});

window.addEventListener('pointerup', () => {
  state.dragging3d = false;
});

els.dropzone.addEventListener('pointerleave', () => {
  if (state.engine === '2.5d' && state.mode === 'pointer') {
    renderer25d.setTargetOffset(0, 0);
  }
});

els.dropzone.addEventListener(
  'wheel',
  (e) => {
    if (state.engine === '3d' && renderer3d.hasScene) {
      e.preventDefault();
      renderer3d.addZoomDelta(e.deltaY);
    }
  },
  { passive: false }
);

// Engine & style switching
for (const btn of els.engineButtons) {
  btn.addEventListener('click', () => {
    setEngine(btn.dataset.engine);
  });
}

for (const btn of els.styleButtons) {
  btn.addEventListener('click', () => {
    const nextStyle = btn.dataset.style;
    for (const b of els.styleButtons) {
      b.classList.toggle('active', b.dataset.style === nextStyle);
    }
    renderer3d.setParams({ renderStyle: nextStyle });
  });
}

els.generate3dBtn.addEventListener('click', generateTrue3DScene);
els.resetCamBtn.addEventListener('click', () => {
  renderer3d.resetCamera();
});
els.downloadBgBtn.addEventListener('click', () => {
  downloadCanvasPng(state.bgCanvas, 'inpainted-bg.png');
});

// Mode switching
for (const btn of els.modeButtons) {
  btn.addEventListener('click', () => {
    const next = btn.dataset.mode;
    if (next === 'gyro') {
      enableGyroMode();
    } else {
      setMode(next);
    }
  });
}

// Sliders & toggles
els.strengthSlider.addEventListener('input', () => {
  const val = parseFloat(els.strengthSlider.value);
  els.strengthVal.textContent = val.toFixed(3);
  renderer25d.setParams({ strength: val });
  renderer3d.setParams({ strength: val });
});

els.focusSlider.addEventListener('input', () => {
  const val = parseFloat(els.focusSlider.value);
  els.focusVal.textContent = val.toFixed(2);
  renderer25d.setParams({ focus: val });
  renderer3d.setParams({ focus: val });
});

els.dofSlider.addEventListener('input', () => {
  const val = parseFloat(els.dofSlider.value);
  els.dofVal.textContent = val.toFixed(2);
  renderer25d.setParams({ dof: val });
});

els.lightSlider.addEventListener('input', () => {
  const val = parseFloat(els.lightSlider.value);
  els.lightVal.textContent = val.toFixed(2);
  renderer25d.setParams({ light: val });
});

els.speedSlider.addEventListener('input', () => {
  const val = parseFloat(els.speedSlider.value);
  state.animSpeed = val;
  els.speedVal.textContent = `${val.toFixed(1)}x`;
});

els.popoutCheck.addEventListener('change', () => {
  renderer25d.setParams({ popout: els.popoutCheck.checked });
});

els.showDepthCheck.addEventListener('change', () => {
  renderer25d.setParams({ showDepth: els.showDepthCheck.checked });
});

els.sourceSelect.addEventListener('change', () => {
  resetDepthEstimatorCache();
  setStatus('已切换模型下载源，下次估计时生效', 'idle');
});

els.downloadDepthBtn.addEventListener('click', () => {
  downloadCanvasPng(state.depthCanvas, 'depth-map.png');
});
els.exportVideoBtn.addEventListener('click', exportWebmVideo);

// Native Capacitor vs Web adjustments
const apkLink = document.getElementById('apkLink');
if (!isNative && apkLink) {
  apkLink.classList.remove('hidden');
}
if (isNative) {
  els.downloadDepthBtn.classList.add('hidden');
  els.exportVideoBtn.classList.add('hidden');
  document.getElementById('sourceSection')?.classList.add('hidden');
  document.getElementById('engineSection')?.classList.add('hidden');
  els.exportHint.textContent = 'App 版暂不支持导出，可用网页版导出';
}

// Fullscreen with pseudo-fullscreen fallback
function setPseudoFullscreen(active) {
  els.dropzone.classList.toggle('pseudo-fs', active);
  els.dropzone.classList.toggle('is-fullscreen', active);
  els.fullscreenBtn.textContent = active ? '退出全屏' : '⛶ 全屏';
  requestAnimationFrame(() => {
    renderer25d.resize();
    renderer3d.resize();
  });
}

async function toggleFullscreen() {
  const fsEl = document.fullscreenElement || document.webkitFullscreenElement;
  if (fsEl) {
    try {
      if (document.exitFullscreen) await document.exitFullscreen();
      else if (document.webkitExitFullscreen) await document.webkitExitFullscreen();
    } catch {
      setPseudoFullscreen(false);
    }
    return;
  }

  if (els.dropzone.classList.contains('pseudo-fs')) {
    setPseudoFullscreen(false);
    return;
  }

  if (isNative) {
    setPseudoFullscreen(true);
    return;
  }

  try {
    const req = els.dropzone.requestFullscreen
      ? els.dropzone.requestFullscreen()
      : els.dropzone.webkitRequestFullscreen
        ? els.dropzone.webkitRequestFullscreen()
        : null;

    if (req && typeof req.then === 'function') {
      await Promise.race([
        req,
        new Promise((resolve) => setTimeout(resolve, 400)),
      ]);
    }

    if (!(document.fullscreenElement || document.webkitFullscreenElement)) {
      setPseudoFullscreen(true);
    }
  } catch {
    setPseudoFullscreen(true);
  }
}

function handleFullscreenChange() {
  if (els.dropzone.classList.contains('pseudo-fs')) return;
  const isFs = Boolean(document.fullscreenElement || document.webkitFullscreenElement);
  els.dropzone.classList.toggle('is-fullscreen', isFs);
  els.fullscreenBtn.textContent = isFs ? '退出全屏' : '⛶ 全屏';
  requestAnimationFrame(() => {
    renderer25d.resize();
    renderer3d.resize();
  });
}

els.fullscreenBtn.addEventListener('click', toggleFullscreen);
els.fsExitBtn.addEventListener('click', (e) => {
  e.stopPropagation();
  toggleFullscreen();
});
els.glCanvas.addEventListener('dblclick', toggleFullscreen);
els.gl3dCanvas.addEventListener('dblclick', toggleFullscreen);
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && els.dropzone.classList.contains('pseudo-fs')) {
    setPseudoFullscreen(false);
    return;
  }
  if (e.key === 'f' || e.key === 'F') {
    const tag = e.target?.tagName;
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
    e.preventDefault();
    toggleFullscreen();
  }
});
document.addEventListener('fullscreenchange', handleFullscreenChange);
document.addEventListener('webkitfullscreenchange', handleFullscreenChange);

probeLocalGpuBackend();
