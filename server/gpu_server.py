import asyncio
import base64
import io
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
HF_CACHE_DIR = MODELS_DIR / "hf_cache"
LAMA_PATH = MODELS_DIR / "big-lama.pt"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = str(HF_CACHE_DIR)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import scipy.ndimage as ndi
import torch
import torch.nn.functional as F
from aiohttp import web
from PIL import Image

DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Large-hf"
LAMA_URLS = [
    "https://hf-mirror.com/fashn-ai/LaMa/resolve/main/big-lama.pt",
    "https://huggingface.co/fashn-ai/LaMa/resolve/main/big-lama.pt",
]
ENDPOINTS = ["https://hf-mirror.com", "https://huggingface.co"]

_model_lock = threading.Lock()
_gpu_exec_lock = None
_depth_processor = None
_depth_model = None
_lama_model = None


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def download_file_with_fallback(urls, dest_path: Path) -> None:
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    if part_path.exists():
        part_path.unlink()

    last_err = None
    for url in urls:
        for attempt in range(1, 4):
            print(f"[gpu_server] Downloading {url} (attempt {attempt}/3)...", flush=True)
            try:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "Depth3D-GPU-Server/1.0"},
                )
                with urllib.request.urlopen(req, timeout=120) as resp:
                    total = int(resp.headers.get("Content-Length") or 0)
                    received = 0
                    last_pct = -20
                    with open(part_path, "wb") as f:
                        while True:
                            chunk = resp.read(1024 * 512)
                            if not chunk:
                                break
                            f.write(chunk)
                            received += len(chunk)
                            if total > 0:
                                pct = int(received * 100 / total)
                                if pct >= last_pct + 20 or pct == 100:
                                    last_pct = pct
                                    print(
                                        f"  [gpu_server] {dest_path.name}: {pct}% ({received/1048576:.1f}/{total/1048576:.1f} MB)",
                                        flush=True,
                                    )
                part_path.replace(dest_path)
                return
            except Exception as exc:
                last_err = exc
                print(f"[gpu_server] Download failed from {url}: {exc}", flush=True)
                if part_path.exists():
                    part_path.unlink()
                time.sleep(attempt * 2)
    raise RuntimeError(f"Failed to download {dest_path.name}: {last_err}")


def ensure_models_loaded():
    global _depth_processor, _depth_model, _lama_model
    if _depth_processor is not None and _depth_model is not None and _lama_model is not None:
        return

    with _model_lock:
        if _depth_processor is not None and _depth_model is not None and _lama_model is not None:
            return

        import huggingface_hub.constants as hf_const
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        device = get_device()
        depth_dtype = torch.float16 if device.type == "cuda" else torch.float32

        last_err = None
        for endpoint in ENDPOINTS:
            try:
                os.environ["HF_ENDPOINT"] = endpoint
                hf_const.ENDPOINT = endpoint
                print(
                    f"[gpu_server] Loading {DEPTH_MODEL_ID} from {endpoint} on {device}...",
                    flush=True,
                )
                proc = AutoImageProcessor.from_pretrained(
                    DEPTH_MODEL_ID,
                    cache_dir=str(HF_CACHE_DIR),
                )
                mdl = AutoModelForDepthEstimation.from_pretrained(
                    DEPTH_MODEL_ID,
                    cache_dir=str(HF_CACHE_DIR),
                    torch_dtype=depth_dtype,
                ).to(device)
                mdl.eval()
                _depth_processor = proc
                _depth_model = mdl
                break
            except Exception as exc:
                last_err = exc
                print(f"[gpu_server] Failed loading depth model from {endpoint}: {exc}", flush=True)

        if _depth_model is None:
            raise RuntimeError(f"Failed to load Depth-Anything-V2-Large: {last_err}")

        download_file_with_fallback(LAMA_URLS, LAMA_PATH)
        print(f"[gpu_server] Loading Big-LaMa ({LAMA_PATH.name}) on {device}...", flush=True)
        lama = torch.jit.load(str(LAMA_PATH), map_location=device)
        lama.eval()
        _lama_model = lama
        print("[gpu_server] All GPU models loaded and ready.", flush=True)


def encode_png_b64(arr_u8: np.ndarray) -> str:
    img = Image.fromarray(arr_u8)
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=4)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def run_true3d_pipeline(pil_image: Image.Image) -> dict:
    t0 = time.perf_counter()
    ensure_models_loaded()
    device = get_device()

    rgb_img = pil_image.convert("RGB")
    orig_w, orig_h = rgb_img.size

    max_side = 1024
    scale = min(1.0, max_side / max(orig_w, orig_h))
    work_w = max(64, int(round(orig_w * scale)) // 8 * 8)
    work_h = max(64, int(round(orig_h * scale)) // 8 * 8)
    work_img = rgb_img.resize((work_w, work_h), Image.Resampling.LANCZOS)
    img_np = np.asarray(work_img, dtype=np.float32) / 255.0

    # 1. Ultra-HD Depth Estimation on CUDA (Depth-Anything-V2-Large)
    inputs = _depth_processor(images=work_img, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(
        device=device,
        dtype=torch.float16 if device.type == "cuda" else torch.float32,
    )
    with torch.no_grad():
        outputs = _depth_model(pixel_values=pixel_values)
        pred = outputs.predicted_depth
        pred_resized = F.interpolate(
            pred.unsqueeze(1).float(),
            size=(work_h, work_w),
            mode="bicubic",
            align_corners=False,
        ).squeeze()
        depth_raw = pred_resized.cpu().numpy()

    p_low, p_high = np.percentile(depth_raw, [1.0, 99.0])
    span = max(1e-5, float(p_high - p_low))
    depth = np.clip((depth_raw - p_low) / span, 0.0, 1.0)
    depth = (0.02 + depth * 0.96).astype(np.float32)

    # 2. Disocclusion Mask Detection around sharp depth cliffs
    gx = ndi.sobel(depth, axis=1) * 0.125
    gy = ndi.sobel(depth, axis=0) * 0.125
    grad = np.hypot(gx, gy)
    cliff_thresh = float(np.clip(np.percentile(grad, 92), 0.035, 0.11))
    cliff = grad > cliff_thresh

    dilate_px = max(8, int(round(work_w * 0.035)))
    band = ndi.binary_dilation(cliff, iterations=dilate_px)
    win_size = max(11, (dilate_px // 2) * 2 + 1)
    local_min = ndi.minimum_filter(depth, size=win_size)
    fg_near_cliff = band & ((depth - local_min) > 0.07)
    cliff_fg = cliff & ((depth - local_min) > 0.03)
    mask = ndi.binary_dilation(fg_near_cliff | cliff_fg, iterations=4)

    # 3. Big-LaMa AI Inpainting on CUDA
    if np.any(mask) and np.any(~mask):
        img_t = (
            torch.from_numpy(img_np)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device=device, dtype=torch.float32)
        )
        mask_t = (
            torch.from_numpy(mask.astype(np.float32))
            .unsqueeze(0)
            .unsqueeze(0)
            .to(device=device, dtype=torch.float32)
        )
        with torch.no_grad():
            inpainted_t = _lama_model(img_t, mask_t)
            inpainted_np = (
                inpainted_t[0].permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy()
            )

        alpha = ndi.gaussian_filter(mask.astype(np.float32), sigma=1.5)[..., None]
        bg_img_np = img_np * (1.0 - alpha) + inpainted_np * alpha

        # 4. Smooth Background Depth Extrapolation
        _, indices = ndi.distance_transform_edt(mask, return_indices=True)
        nearest_d = depth[indices[0], indices[1]]
        smooth_d = ndi.gaussian_filter(nearest_d, sigma=6.0)
        bg_depth = np.where(mask, smooth_d, depth)
        bg_depth = np.minimum(bg_depth, depth).astype(np.float32)
    else:
        bg_img_np = img_np
        bg_depth = depth.copy()

    depth_u8 = np.clip(np.round(depth * 255.0), 0, 255).astype(np.uint8)
    bg_depth_u8 = np.clip(np.round(bg_depth * 255.0), 0, 255).astype(np.uint8)
    bg_img_u8 = np.clip(np.round(bg_img_np * 255.0), 0, 255).astype(np.uint8)

    elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    return {
        "width": work_w,
        "height": work_h,
        "gpuName": gpu_name,
        "elapsedMs": elapsed_ms,
        "depthPng": encode_png_b64(depth_u8),
        "bgImagePng": encode_png_b64(bg_img_u8),
        "bgDepthPng": encode_png_b64(bg_depth_u8),
    }


@web.middleware
async def cors_middleware(request, handler):
    if request.method == "OPTIONS":
        resp = web.Response(status=204)
    else:
        resp = await handler(request)
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return resp


async def handle_health(_request):
    has_cuda = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else "CPU"
    models_ready = (
        _depth_model is not None and _lama_model is not None
    )
    return web.json_response(
        {
            "ok": True,
            "cuda": has_cuda,
            "gpuName": gpu_name,
            "modelsReady": models_ready,
        }
    )


async def handle_generate3d(request: web.Request):
    global _gpu_exec_lock
    if _gpu_exec_lock is None:
        _gpu_exec_lock = asyncio.Lock()

    try:
        content_type = (request.content_type or "").lower()
        img_bytes = None

        if "multipart/form-data" in content_type:
            reader = await request.multipart()
            while True:
                part = await reader.next()
                if part is None:
                    break
                if part.name in ("file", "image"):
                    img_bytes = await part.read()
                    break
        elif "application/json" in content_type:
            payload = await request.json()
            b64 = payload.get("imageBase64", "")
            if "," in b64:
                b64 = b64.split(",", 1)[1]
            img_bytes = base64.b64decode(b64)
        else:
            img_bytes = await request.read()

        if not img_bytes:
            return web.json_response({"error": "未收到图片数据"}, status=400)

        pil_img = Image.open(io.BytesIO(img_bytes))
        loop = asyncio.get_running_loop()
        async with _gpu_exec_lock:
            result = await loop.run_in_executor(None, run_true3d_pipeline, pil_img)
        return web.json_response(result)
    except Exception as exc:
        import traceback

        traceback.print_exc()
        return web.json_response({"error": str(exc)}, status=500)


def main():
    port = int(os.environ.get("DEPTH3D_GPU_PORT", "7865"))
    app = web.Application(
        middlewares=[cors_middleware],
        client_max_size=32 * 1024 * 1024,
    )
    app.router.add_get("/api/health", handle_health)
    app.router.add_post("/api/generate3d", handle_generate3d)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[gpu_server] Starting on http://127.0.0.1:{port} (device={gpu_name})", flush=True)
    web.run_app(app, host="0.0.0.0", port=port, print=None)


if __name__ == "__main__":
    main()
