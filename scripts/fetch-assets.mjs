import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');

const MODEL_REPOS = [
  {
    repoId: 'onnx-community/depth-anything-v2-base',
    files: [
      'config.json',
      'preprocessor_config.json',
      'onnx/model_fp16.onnx',
      'onnx/model_quantized.onnx',
    ],
  },
];

const ORT_SRC_DIR = path.join(rootDir, 'node_modules', 'onnxruntime-web', 'dist');
const ORT_DEST_DIR = path.join(rootDir, 'public', 'ort');
const ORT_FILES = [
  'ort-wasm-simd-threaded.asyncify.mjs',
  'ort-wasm-simd-threaded.asyncify.wasm',
];

const BASES = process.env.CI
  ? ['https://huggingface.co/', 'https://hf-mirror.com/']
  : ['https://hf-mirror.com/', 'https://huggingface.co/'];

function ensureDir(dir) {
  fs.mkdirSync(dir, { recursive: true });
}

function fileExistsNonEmpty(filePath) {
  try {
    return fs.statSync(filePath).size > 0;
  } catch {
    return false;
  }
}

async function downloadFile(url, destPath) {
  const partPath = `${destPath}.part`;
  ensureDir(path.dirname(destPath));
  if (fs.existsSync(partPath)) {
    fs.rmSync(partPath, { force: true });
  }

  const res = await fetch(url, { redirect: 'follow' });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} ${res.statusText}`);
  }

  const total = Number(res.headers.get('content-length') || 0);
  const reader = res.body?.getReader();
  if (!reader) {
    const buf = Buffer.from(await res.arrayBuffer());
    fs.writeFileSync(partPath, buf);
    fs.renameSync(partPath, destPath);
    return buf.length;
  }

  const stream = fs.createWriteStream(partPath);
  let received = 0;
  let lastLoggedPct = -10;

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      received += value.byteLength;
      if (!stream.write(value)) {
        await new Promise((resolve) => stream.once('drain', resolve));
      }
      if (total > 0) {
        const pct = Math.floor((received / total) * 100);
        if (pct >= lastLoggedPct + 25 || pct === 100) {
          lastLoggedPct = pct;
          console.log(
            `  [assets] ${path.basename(destPath)}: ${pct}% (${(received / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MB)`
          );
        }
      }
    }
    await new Promise((resolve, reject) => {
      stream.end(resolve);
      stream.on('error', reject);
    });
    fs.renameSync(partPath, destPath);
    return received;
  } catch (err) {
    stream.destroy();
    if (fs.existsSync(partPath)) {
      fs.rmSync(partPath, { force: true });
    }
    throw err;
  }
}

async function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function fetchModelFiles() {
  for (const { repoId, files } of MODEL_REPOS) {
    const destRoot = path.join(rootDir, 'public', 'models', ...repoId.split('/'));
    for (const relFile of files) {
      const destPath = path.join(destRoot, ...relFile.split('/'));
      if (fileExistsNonEmpty(destPath)) {
        const sizeMb = (fs.statSync(destPath).size / 1048576).toFixed(2);
        console.log(`[assets] skip existing ${repoId}/${relFile} (${sizeMb} MB)`);
        continue;
      }

      let ok = false;
      let lastErr = null;
      for (const base of BASES) {
        const url = `${base}${repoId}/resolve/main/${relFile}`;
        for (let attempt = 1; attempt <= 3; attempt++) {
          console.log(`[assets] downloading ${url} (attempt ${attempt}/3)`);
          try {
            const bytes = await downloadFile(url, destPath);
            console.log(
              `[assets] saved ${repoId}/${relFile} (${(bytes / 1048576).toFixed(2)} MB)`
            );
            ok = true;
            break;
          } catch (err) {
            lastErr = err;
            console.warn(`[assets] failed from ${base}: ${err.message}`);
            if (attempt < 3) {
              await sleep(attempt * 2500);
            }
          }
        }
        if (ok) break;
      }

      if (!ok) {
        throw new Error(
          `Failed to download ${repoId}/${relFile} from all hosts: ${lastErr?.message}`
        );
      }
      await sleep(500);
    }
  }
}

function copyOrtFiles() {
  ensureDir(ORT_DEST_DIR);
  for (const file of ORT_FILES) {
    const srcPath = path.join(ORT_SRC_DIR, file);
    const destPath = path.join(ORT_DEST_DIR, file);
    if (!fs.existsSync(srcPath)) {
      throw new Error(`Missing ONNX Runtime file: ${srcPath}`);
    }
    const srcSize = fs.statSync(srcPath).size;
    if (fs.existsSync(destPath) && fs.statSync(destPath).size === srcSize) {
      console.log(`[assets] skip existing ort/${file} (${(srcSize / 1048576).toFixed(2)} MB)`);
      continue;
    }
    fs.copyFileSync(srcPath, destPath);
    console.log(`[assets] copied ort/${file} (${(srcSize / 1048576).toFixed(2)} MB)`);
  }
}

async function main() {
  copyOrtFiles();
  await fetchModelFiles();
  console.log('[assets] all offline model & runtime assets ready.');
}

main().catch((err) => {
  console.error('[assets] ERROR:', err);
  process.exit(1);
});
