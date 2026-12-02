import { pipeline, env } from '@huggingface/transformers';

export const MODEL_ID = 'onnx-community/depth-anything-v2-base';

export const MODEL_HOSTS = {
  mirror: 'https://hf-mirror.com/',
  huggingface: 'https://huggingface.co/',
};

const SOURCE_ORDER = ['local', 'huggingface', 'mirror'];

// Point ONNX Runtime WASM to locally bundled assets so no external CDN (jsdelivr) is needed.
if (typeof document !== 'undefined' && env.backends?.onnx?.wasm) {
  env.backends.onnx.wasm.wasmPaths = {
    mjs: new URL('ort/ort-wasm-simd-threaded.asyncify.mjs', document.baseURI).href,
    wasm: new URL('ort/ort-wasm-simd-threaded.asyncify.wasm', document.baseURI).href,
  };
}

let cachedPipeline = null;
let cachedConfig = null;
let loadingPromise = null;

// Precomputed exp(-x) lookup table for fast joint bilateral filtering.
const EXP_LUT_MAX = 12.0;
const EXP_LUT_LEN = 1024;
const EXP_LUT = new Float32Array(EXP_LUT_LEN);
for (let i = 0; i < EXP_LUT_LEN; i++) {
  EXP_LUT[i] = Math.exp(-(i / (EXP_LUT_LEN - 1)) * EXP_LUT_MAX);
}
function fastExpNeg(x) {
  if (x >= EXP_LUT_MAX) return 0;
  if (x <= 0) return 1;
  return EXP_LUT[Math.floor((x / EXP_LUT_MAX) * (EXP_LUT_LEN - 1))];
}

function buildProgressTracker(onProgress) {
  const fileTotals = new Map();
  return (event) => {
    if (!onProgress || !event) return;

    if (event.status === 'initiate' && event.file) {
      if (!fileTotals.has(event.file)) {
        fileTotals.set(event.file, { loaded: 0, total: 0 });
      }
      onProgress({
        status: event.status,
        file: event.file,
        percent: null,
      });
      return;
    }

    if (event.status === 'progress' && event.file) {
      const total = typeof event.total === 'number' ? event.total : 0;
      const loaded = typeof event.loaded === 'number' ? event.loaded : 0;
      fileTotals.set(event.file, { loaded, total });

      let sumLoaded = 0;
      let sumTotal = 0;
      for (const item of fileTotals.values()) {
        sumLoaded += item.loaded;
        sumTotal += item.total;
      }

      const percent =
        sumTotal > 0
          ? Math.min(100, Math.round((sumLoaded / sumTotal) * 100))
          : typeof event.progress === 'number'
            ? Math.min(100, Math.round(event.progress))
            : null;

      onProgress({
        status: 'progress',
        file: event.file,
        percent,
        loaded: sumLoaded,
        total: sumTotal,
      });
      return;
    }

    if (event.status === 'done' && event.file) {
      const prev = fileTotals.get(event.file);
      if (prev && prev.total > 0) {
        fileTotals.set(event.file, { loaded: prev.total, total: prev.total });
      }
      onProgress({
        status: 'done',
        file: event.file,
      });
    }
  };
}

async function createPipeline(device, dtype, sourceKey, onProgress) {
  if (sourceKey === 'local') {
    env.allowLocalModels = true;
    env.allowRemoteModels = false;
    // Must be a pathname (not http/https URL) so transformers.js v4 _get_file_metadata probes it via getFile().
    env.localModelPath = new URL('models/', document.baseURI).pathname;
  } else {
    env.allowLocalModels = false;
    env.allowRemoteModels = true;
    env.remoteHost = MODEL_HOSTS[sourceKey] || MODEL_HOSTS.huggingface;
  }

  const progress_callback = buildProgressTracker(onProgress);
  return pipeline('depth-estimation', MODEL_ID, {
    device,
    dtype,
    progress_callback,
  });
}

/**
 * Load (or reuse cached) Depth Anything V2 small pipeline.
 * Automatically tries WebGPU (fp16) -> WASM (q8), and falls back across local/remote sources if needed.
 */
export async function getDepthEstimator({
  sourceKey = 'local',
  onProgress,
  onStatus,
} = {}) {
  const normalizedSource = SOURCE_ORDER.includes(sourceKey) ? sourceKey : 'local';

  if (cachedPipeline && cachedConfig?.sourceKey === normalizedSource) {
    return { estimator: cachedPipeline, ...cachedConfig };
  }

  if (loadingPromise) {
    return loadingPromise;
  }

  loadingPromise = (async () => {
    const hasWebGPU = typeof navigator !== 'undefined' && Boolean(navigator.gpu);
    const deviceCandidates = hasWebGPU
      ? [
          { device: 'webgpu', dtype: 'fp16', label: 'WebGPU' },
          { device: 'wasm', dtype: 'q8', label: 'WASM' },
        ]
      : [{ device: 'wasm', dtype: 'q8', label: 'WASM' }];

    const sourceCandidates = [
      normalizedSource,
      ...SOURCE_ORDER.filter((k) => k !== normalizedSource),
    ];

    let lastError = null;

    for (const candidateKey of sourceCandidates) {
      for (const dev of deviceCandidates) {
        try {
          onStatus?.({
            stage: 'loading',
            device: dev.label,
            hostKey: candidateKey,
          });
          const pipe = await createPipeline(
            dev.device,
            dev.dtype,
            candidateKey,
            onProgress
          );
          cachedPipeline = pipe;
          cachedConfig = {
            device: dev.label,
            dtype: dev.dtype,
            sourceKey: candidateKey,
            hostKey: candidateKey,
          };
          return { estimator: cachedPipeline, ...cachedConfig };
        } catch (err) {
          lastError = err;
          console.warn(
            `[depth] 加载失败 (source=${candidateKey}, device=${dev.device}):`,
            err
          );
        }
      }
    }

    throw lastError || new Error('模型加载失败');
  })();

  try {
    return await loadingPromise;
  } finally {
    loadingPromise = null;
  }
}

export function resetDepthEstimatorCache() {
  cachedPipeline = null;
  cachedConfig = null;
}

function createScaledImageData(source, width, height) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(source, 0, 0, width, height);
  return ctx.getImageData(0, 0, width, height);
}

/**
 * Build edge-preserving filtered depth map + disocclusion background inpaint map.
 */
export function buildSceneMaps(imageSource, rawDepthSource) {
  const srcW = imageSource.width || imageSource.naturalWidth || rawDepthSource.width || 512;
  const srcH = imageSource.height || imageSource.naturalHeight || rawDepthSource.height || 512;

  const maxWork = 512;
  const scale = Math.min(1, maxWork / Math.max(srcW, srcH));
  const workW = Math.max(32, Math.round(srcW * scale));
  const workH = Math.max(32, Math.round(srcH * scale));
  const n = workW * workH;

  const imgData = createScaledImageData(imageSource, workW, workH).data;
  const depthData = createScaledImageData(rawDepthSource, workW, workH).data;

  // 1. Percentile contrast normalization (1st–99th percentile -> [0.02, 0.98])
  const hist = new Uint32Array(256);
  for (let i = 0; i < n; i++) {
    hist[depthData[i * 4]]++;
  }
  const lowTarget = Math.floor(n * 0.01);
  const highTarget = Math.ceil(n * 0.99);
  let acc = 0;
  let pLow = 0;
  let pHigh = 255;
  for (let v = 0; v < 256; v++) {
    acc += hist[v];
    if (acc >= lowTarget) {
      pLow = v;
      break;
    }
  }
  acc = 0;
  for (let v = 0; v < 256; v++) {
    acc += hist[v];
    if (acc >= highTarget) {
      pHigh = v;
      break;
    }
  }
  const span = Math.max(1, pHigh - pLow);
  const normDepth = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const raw = depthData[i * 4];
    const t = Math.max(0, Math.min(1, (raw - pLow) / span));
    normDepth[i] = 0.02 + t * 0.96;
  }

  // 2. Joint Bilateral Filter guided by RGB color edges
  const radius = 3;
  const sigmaS = 2.5;
  const sigmaC = 28.0;
  const inv2SigmaS2 = 1 / (2 * sigmaS * sigmaS);
  const inv2SigmaC2 = 1 / (2 * sigmaC * sigmaC);

  const spatialKernel = [];
  for (let dy = -radius; dy <= radius; dy++) {
    for (let dx = -radius; dx <= radius; dx++) {
      spatialKernel.push({
        dx,
        dy,
        sw: Math.exp(-(dx * dx + dy * dy) * inv2SigmaS2),
      });
    }
  }

  const filteredDepth = new Float32Array(n);
  for (let y = 0; y < workH; y++) {
    const rowOff = y * workW;
    for (let x = 0; x < workW; x++) {
      const idx = rowOff + x;
      const p4 = idx * 4;
      const r0 = imgData[p4];
      const g0 = imgData[p4 + 1];
      const b0 = imgData[p4 + 2];

      let sumW = 0;
      let sumD = 0;

      for (let k = 0; k < spatialKernel.length; k++) {
        const tap = spatialKernel[k];
        const nx = Math.max(0, Math.min(workW - 1, x + tap.dx));
        const ny = Math.max(0, Math.min(workH - 1, y + tap.dy));
        const nIdx = ny * workW + nx;
        const n4 = nIdx * 4;

        const dr = imgData[n4] - r0;
        const dg = imgData[n4 + 1] - g0;
        const db = imgData[n4 + 2] - b0;
        const cw = fastExpNeg((dr * dr + dg * dg + db * db) * inv2SigmaC2);
        const w = tap.sw * cw;

        sumW += w;
        sumD += w * normDepth[nIdx];
      }

      filteredDepth[idx] = sumW > 0 ? sumD / sumW : normDepth[idx];
    }
  }

  const depthCanvas = document.createElement('canvas');
  depthCanvas.width = workW;
  depthCanvas.height = workH;
  const dCtx = depthCanvas.getContext('2d');
  const dImg = dCtx.createImageData(workW, workH);
  for (let i = 0; i < n; i++) {
    const v = Math.max(0, Math.min(255, Math.round(filteredDepth[i] * 255)));
    const p4 = i * 4;
    dImg.data[p4] = v;
    dImg.data[p4 + 1] = v;
    dImg.data[p4 + 2] = v;
    dImg.data[p4 + 3] = 255;
  }
  dCtx.putImageData(dImg, 0, 0);

  // 3. Disocclusion Background Inpaint (diffuse deeper background colors under foreground silhouettes)
  let bgR = new Float32Array(n);
  let bgG = new Float32Array(n);
  let bgB = new Float32Array(n);
  let bgD = new Float32Array(filteredDepth);

  for (let i = 0; i < n; i++) {
    const p4 = i * 4;
    bgR[i] = imgData[p4];
    bgG[i] = imgData[p4 + 1];
    bgB[i] = imgData[p4 + 2];
  }

  let nextR = new Float32Array(bgR);
  let nextG = new Float32Array(bgG);
  let nextB = new Float32Array(bgB);
  let nextD = new Float32Array(bgD);

  const offsets4 = [
    [-1, 0],
    [1, 0],
    [0, -1],
    [0, 1],
  ];
  const offsets8 = [
    [-1, 0],
    [1, 0],
    [0, -1],
    [0, 1],
    [-1, -1],
    [1, -1],
    [-1, 1],
    [1, 1],
  ];

  const iterations = 14;
  for (let iter = 0; iter < iterations; iter++) {
    const offsets = iter < 2 ? offsets8 : offsets4;
    for (let y = 0; y < workH; y++) {
      const rowOff = y * workW;
      for (let x = 0; x < workW; x++) {
        const idx = rowOff + x;
        const curD = bgD[idx];

        let minD = curD;
        for (let k = 0; k < offsets.length; k++) {
          const nx = x + offsets[k][0];
          const ny = y + offsets[k][1];
          if (nx < 0 || nx >= workW || ny < 0 || ny >= workH) continue;
          const nd = bgD[ny * workW + nx];
          if (nd < minD) minD = nd;
        }

        if (curD - minD > 0.035) {
          const thresh = minD + 0.04;
          let sumR = 0;
          let sumG = 0;
          let sumB = 0;
          let cnt = 0;
          for (let k = 0; k < offsets.length; k++) {
            const nx = x + offsets[k][0];
            const ny = y + offsets[k][1];
            if (nx < 0 || nx >= workW || ny < 0 || ny >= workH) continue;
            const nIdx = ny * workW + nx;
            if (bgD[nIdx] <= thresh) {
              sumR += bgR[nIdx];
              sumG += bgG[nIdx];
              sumB += bgB[nIdx];
              cnt++;
            }
          }
          if (cnt > 0) {
            const inv = 1 / cnt;
            nextR[idx] = bgR[idx] * 0.25 + sumR * inv * 0.75;
            nextG[idx] = bgG[idx] * 0.25 + sumG * inv * 0.75;
            nextB[idx] = bgB[idx] * 0.25 + sumB * inv * 0.75;
            nextD[idx] = curD * 0.25 + minD * 0.75;
            continue;
          }
        }
        nextR[idx] = bgR[idx];
        nextG[idx] = bgG[idx];
        nextB[idx] = bgB[idx];
        nextD[idx] = curD;
      }
    }

    [bgR, nextR] = [nextR, bgR];
    [bgG, nextG] = [nextG, bgG];
    [bgB, nextB] = [nextB, bgB];
    [bgD, nextD] = [nextD, bgD];
  }

  const bgCanvas = document.createElement('canvas');
  bgCanvas.width = workW;
  bgCanvas.height = workH;
  const bCtx = bgCanvas.getContext('2d');
  const bImg = bCtx.createImageData(workW, workH);
  for (let i = 0; i < n; i++) {
    const p4 = i * 4;
    bImg.data[p4] = Math.max(0, Math.min(255, Math.round(bgR[i])));
    bImg.data[p4 + 1] = Math.max(0, Math.min(255, Math.round(bgG[i])));
    bImg.data[p4 + 2] = Math.max(0, Math.min(255, Math.round(bgB[i])));
    bImg.data[p4 + 3] = 255;
  }
  bCtx.putImageData(bImg, 0, 0);

  return { depthCanvas, bgCanvas };
}

/**
 * Post-process a depth canvas. When imageCanvas is provided, builds edge-preserving
 * joint-bilateral depth + disocclusion background inpaint maps.
 */
export function postProcessDepth(sourceCanvas, targetWidth, targetHeight, imageCanvas = null) {
  if (imageCanvas) {
    return buildSceneMaps(imageCanvas, sourceCanvas);
  }

  const blurPx = Math.max(1, Math.min(12, targetWidth * 0.005));
  const pad = Math.ceil(blurPx * 2);

  const padded = document.createElement('canvas');
  padded.width = targetWidth + pad * 2;
  padded.height = targetHeight + pad * 2;
  const pCtx = padded.getContext('2d');
  pCtx.drawImage(sourceCanvas, 0, 0, padded.width, padded.height);
  pCtx.drawImage(sourceCanvas, pad, pad, targetWidth, targetHeight);

  const blurred = document.createElement('canvas');
  blurred.width = padded.width;
  blurred.height = padded.height;
  const bCtx = blurred.getContext('2d');
  bCtx.filter = `blur(${blurPx.toFixed(2)}px)`;
  bCtx.drawImage(padded, 0, 0);

  const out = document.createElement('canvas');
  out.width = targetWidth;
  out.height = targetHeight;
  const oCtx = out.getContext('2d');
  oCtx.drawImage(
    blurred,
    pad,
    pad,
    targetWidth,
    targetHeight,
    0,
    0,
    targetWidth,
    targetHeight
  );

  return { depthCanvas: out, bgCanvas: null };
}

/**
 * Estimate depth for an image URL/canvas/Image element and return edge-preserving
 * depthCanvas + disocclusion bgCanvas.
 */
export async function estimateDepth(
  imageInput,
  { targetWidth, targetHeight, sourceKey = 'local', onProgress, onStatus } = {}
) {
  const { estimator, device, hostKey } = await getDepthEstimator({
    sourceKey,
    onProgress,
    onStatus,
  });

  onStatus?.({ stage: 'inferring', device, hostKey });
  const t0 = performance.now();
  const output = await estimator(imageInput);
  const elapsedMs = Math.round(performance.now() - t0);

  const rawDepth = Array.isArray(output) ? output[0].depth : output.depth;
  const width = targetWidth || rawDepth.width;
  const height = targetHeight || rawDepth.height;

  const rawCanvas = rawDepth.toCanvas();
  const { depthCanvas, bgCanvas } = postProcessDepth(
    rawCanvas,
    width,
    height,
    imageInput instanceof HTMLCanvasElement ? imageInput : null
  );

  return {
    depthCanvas,
    bgCanvas,
    device,
    hostKey,
    elapsedMs,
  };
}
