"""Runpod serverless handler for monocular depth estimation.

Loads Depth-Anything-V2 (or compatible DPT) depth estimation pipelines on
demand and returns one or more of:
    depth:        raw float32 depth array (compressed npz b64 or normalized PNG)
    colorized:    matplotlib-style colormap applied to normalized depth (PNG)
    normals:      surface normals computed from depth gradient (RGB PNG)
    disparity:    1/(depth+eps) normalized to 0-255 (PNG)
    point_cloud:  top-down (x, y, d) projection rendered to PNG preview

Input shape (event["input"]):
    image_url:        string (single URL)
    image_urls:       string[] (multiple URLs)
    image_b64:        string (raw base64 or data: URI)
    images:           [{type: "url"|"b64", data: string}, ...]
    model:            one of ALLOWED_MODELS keys (default Depth-Anything-V2-Small)
    tasks:            list subset of {depth, colorized, normals, disparity, point_cloud}
    colormap:         viridis|magma|inferno|plasma|turbo|gray (default viridis)
    normalize:        bool (default True) — normalize depth to [0, 1] for visualization
    output_format:    png|webp|jpg (default png)
    max_size:         longest edge for inference (default 1024)
    invert:           bool — invert the depth map (default False)
    include_raw:      bool — include raw float32 depth in `depth` task (default False)
    dtype:            float16|float32 (default float16 on GPU, float32 on CPU)
"""
from __future__ import annotations

import base64
import io
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import requests

try:
    import runpod
except Exception:
    runpod = None

try:
    import numpy as np
except Exception as e:
    raise RuntimeError("numpy is required.") from e

try:
    from PIL import Image
except Exception as e:
    raise RuntimeError("Pillow is required.") from e

try:
    import torch
except Exception as e:
    raise RuntimeError("torch is required.") from e

try:
    from transformers import (
        AutoImageProcessor,
        AutoModelForDepthEstimation,
        pipeline as hf_pipeline,
    )
except Exception as e:
    raise RuntimeError("transformers is required.") from e

try:
    import cv2
except Exception:
    cv2 = None

try:
    import matplotlib.cm as mpl_cm
except Exception:
    mpl_cm = None



ALLOWED_MODELS: List[str] = [
    "depth-anything/Depth-Anything-V2-Small-hf",
    "depth-anything/Depth-Anything-V2-Base-hf",
    "depth-anything/Depth-Anything-V2-Large-hf",
    "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf",
    "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
    "Intel/dpt-large",
]

METRIC_MODELS = {
    "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf",
    "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
}

ALLOWED_TASKS = ("depth", "colorized", "normals", "disparity", "point_cloud")
ALLOWED_COLORMAPS = ("viridis", "magma", "inferno", "plasma", "turbo", "gray")
ALLOWED_FORMATS = ("png", "webp", "jpg", "jpeg")



_PIPELINE_CACHE: Dict[Tuple[str, str, str], Any] = {}


def _resolve_device() -> str:
    if torch is not None and getattr(torch, "cuda", None) and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _resolve_dtype(name: Optional[str], device: str) -> Any:
    """Return torch dtype for the requested precision (or sensible default)."""
    if torch is None:
        return None
    if name is None:
        return torch.float16 if device == "cuda" else torch.float32
    n = str(name).lower().strip()
    if n in ("fp16", "float16", "half"):
        return torch.float16
    if n in ("bf16", "bfloat16"):
        return torch.bfloat16
    return torch.float32


def get_pipeline(model_name: str, device: str, dtype_name: Optional[str] = None) -> Any:
    """Construct (or return cached) HF depth-estimation pipeline for (model, device, dtype)."""
    if model_name not in ALLOWED_MODELS:
        raise ValueError(
            f"Unknown model '{model_name}'. Valid: {ALLOWED_MODELS}"
        )
    dtype_key = (dtype_name or ("float16" if device == "cuda" else "float32")).lower()
    key = (model_name, device, dtype_key)
    cached = _PIPELINE_CACHE.get(key)
    if cached is not None:
        return cached

    dtype = _resolve_dtype(dtype_key, device)
    kwargs: Dict[str, Any] = {
        "task": "depth-estimation",
        "model": model_name,
    }
    if device == "cuda":
        kwargs["device"] = 0
        if dtype is not None:
            kwargs["torch_dtype"] = dtype
    else:
        kwargs["device"] = -1

    pipe = hf_pipeline(**kwargs)
    _PIPELINE_CACHE[key] = pipe
    return pipe




def _to_py_scalar(x: Any) -> Any:
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, bytes):
        return base64.b64encode(obj).decode("ascii")
    return _to_py_scalar(obj)



_DATA_URI_RE = re.compile(r"^data:([^;,]+);base64,(.+)$", re.IGNORECASE | re.DOTALL)


def decode_image_b64(s: str) -> bytes:
    """Decode raw base64 or data URI into image bytes."""
    if not isinstance(s, str) or not s:
        raise ValueError("image base64 data must be a non-empty string")
    m = _DATA_URI_RE.match(s.strip())
    payload = m.group(2) if m else s
    payload = "".join(payload.split())
    try:
        return base64.b64decode(payload, validate=False)
    except Exception as e:
        raise ValueError(f"invalid base64 image data: {e}") from e


def download_bytes(url: str, timeout: int = 60) -> bytes:
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    return r.content


def collect_inputs(inp: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Normalize image_url/image_urls/image_b64/images into a typed list."""
    items: List[Dict[str, Any]] = []

    image_urls = inp.get("image_urls")
    if isinstance(image_urls, str):
        image_urls = [image_urls]
    if not image_urls:
        single = inp.get("image_url")
        image_urls = [single] if single else []
    for u in image_urls or []:
        if isinstance(u, str) and u:
            items.append({"kind": "url", "url": u})

    if inp.get("image_b64"):
        try:
            b = decode_image_b64(inp["image_b64"])
            items.append({"kind": "b64", "bytes": b})
        except Exception as e:
            items.append({"kind": "b64", "error": str(e)})

    images = inp.get("images") or []
    if isinstance(images, dict):
        images = [images]
    for i, img in enumerate(images):
        if not isinstance(img, dict):
            items.append({"kind": "b64", "error": f"images[{i}] is not an object"})
            continue
        t = img.get("type")
        data = img.get("data")
        if t == "url":
            if not isinstance(data, str) or not data:
                items.append({"kind": "url", "error": f"images[{i}].data missing"})
            else:
                items.append({"kind": "url", "url": data})
        elif t == "b64":
            try:
                b = decode_image_b64(data)
                items.append({"kind": "b64", "bytes": b})
            except Exception as e:
                items.append({"kind": "b64", "error": str(e)})
        else:
            items.append({"kind": "b64", "error": f"images[{i}].type must be 'url' or 'b64'"})

    return items




def open_image(image_bytes: bytes) -> Image.Image:
    """Open image bytes as RGB PIL image."""
    with Image.open(io.BytesIO(image_bytes)) as im:
        return im.convert("RGB")


def resize_to_max(im: Image.Image, max_size: int) -> Image.Image:
    """Resize so the longest edge is at most max_size; preserve aspect ratio."""
    if max_size is None or max_size <= 0:
        return im
    w, h = im.size
    longest = max(w, h)
    if longest <= max_size:
        return im
    scale = float(max_size) / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return im.resize((new_w, new_h), Image.LANCZOS)


def encode_image(arr_or_pil: Any, fmt: str = "png", quality: int = 95) -> bytes:
    """Encode a numpy array (HxW or HxWx3 uint8) or PIL.Image into bytes in the requested format."""
    fmt = (fmt or "png").lower()
    if isinstance(arr_or_pil, np.ndarray):
        a = arr_or_pil
        if a.dtype != np.uint8:
            a = a.astype(np.uint8)
        if a.ndim == 2:
            pil = Image.fromarray(a, mode="L")
        elif a.ndim == 3 and a.shape[2] == 3:
            pil = Image.fromarray(a, mode="RGB")
        elif a.ndim == 3 and a.shape[2] == 4:
            pil = Image.fromarray(a, mode="RGBA")
        else:
            raise ValueError(f"unsupported array shape for encode: {a.shape}")
    elif isinstance(arr_or_pil, Image.Image):
        pil = arr_or_pil
    else:
        raise TypeError("encode_image expects numpy.ndarray or PIL.Image")

    buf = io.BytesIO()
    if fmt == "png":
        pil.save(buf, format="PNG", optimize=False)
    elif fmt in ("jpg", "jpeg"):
        if pil.mode != "RGB":
            pil = pil.convert("RGB")
        pil.save(buf, format="JPEG", quality=int(quality))
    elif fmt == "webp":
        pil.save(buf, format="WEBP", quality=int(quality))
    else:
        raise ValueError(f"unsupported output_format: {fmt}")
    return buf.getvalue()




def depth_to_array(depth_obj: Any, target_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """Extract a float32 2D ndarray from a pipeline output value.

    The HF depth-estimation pipeline output may be a PIL Image, a torch.Tensor,
    or a numpy array. We coerce all of these into a 2D float32 array.
    """
    if depth_obj is None:
        raise ValueError("depth output is None")

    arr: np.ndarray
    if isinstance(depth_obj, Image.Image):
        arr = np.asarray(depth_obj).astype(np.float32)
    elif "torch" in str(type(depth_obj)).lower():
        try:
            arr = depth_obj.detach().cpu().numpy().astype(np.float32)
        except Exception:
            arr = np.asarray(depth_obj).astype(np.float32)
    elif isinstance(depth_obj, np.ndarray):
        arr = depth_obj.astype(np.float32)
    else:
        arr = np.asarray(depth_obj).astype(np.float32)

    while arr.ndim > 2:
        if arr.shape[0] == 1:
            arr = arr[0]
        elif arr.shape[-1] == 1:
            arr = arr[..., 0]
        else:
            arr = arr[0] if arr.shape[0] < arr.shape[-1] else arr[..., 0]

    if target_size is not None:
        tw, th = target_size
        h, w = arr.shape[:2]
        if (w, h) != (tw, th):
            arr = resize_array(arr, (tw, th))
    return arr.astype(np.float32, copy=False)


def resize_array(arr: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Resize a 2D float array to (width, height). Uses cv2 if available, else PIL."""
    tw, th = int(size[0]), int(size[1])
    if cv2 is not None:
        try:
            return cv2.resize(arr.astype(np.float32), (tw, th), interpolation=cv2.INTER_LINEAR)
        except Exception:
            pass
    mn = float(arr.min()) if arr.size else 0.0
    mx = float(arr.max()) if arr.size else 1.0
    rng = mx - mn if mx > mn else 1.0
    norm = ((arr - mn) / rng * 255.0).clip(0, 255).astype(np.uint8)
    pil = Image.fromarray(norm, mode="L").resize((tw, th), Image.BILINEAR)
    out = np.asarray(pil).astype(np.float32) / 255.0 * rng + mn
    return out


def normalize_depth(depth: np.ndarray, invert: bool = False) -> np.ndarray:
    """Linearly normalize depth to [0, 1]."""
    d = depth.astype(np.float32, copy=False)
    mn = float(np.min(d)) if d.size else 0.0
    mx = float(np.max(d)) if d.size else 1.0
    if mx <= mn:
        n = np.zeros_like(d, dtype=np.float32)
    else:
        n = (d - mn) / (mx - mn)
    if invert:
        n = 1.0 - n
    return n.astype(np.float32, copy=False)


def _fallback_colormap(name: str, normalized: np.ndarray) -> np.ndarray:
    """Tiny pure-numpy fallback colormaps for when matplotlib is unavailable."""
    name = name.lower()
    n = normalized.clip(0.0, 1.0)
    if name == "gray":
        g = (n * 255.0).astype(np.uint8)
        return np.stack([g, g, g], axis=-1)
    if name == "viridis":
        r = (np.clip(0.27 + 0.45 * n + 0.35 * n ** 2, 0, 1) * 255).astype(np.uint8)
        g = (np.clip(0.00 + 1.10 * n - 0.20 * n ** 2, 0, 1) * 255).astype(np.uint8)
        b = (np.clip(0.33 + 0.55 * (1 - n) - 0.30 * n, 0, 1) * 255).astype(np.uint8)
    elif name == "magma":
        r = (np.clip(0.0 + 1.25 * n, 0, 1) * 255).astype(np.uint8)
        g = (np.clip(0.0 + 0.65 * n ** 1.5, 0, 1) * 255).astype(np.uint8)
        b = (np.clip(0.3 + 0.5 * (1 - n) - 0.3 * n ** 2, 0, 1) * 255).astype(np.uint8)
    elif name == "inferno":
        r = (np.clip(0.0 + 1.4 * n, 0, 1) * 255).astype(np.uint8)
        g = (np.clip(0.0 + 0.5 * n ** 2, 0, 1) * 255).astype(np.uint8)
        b = (np.clip(0.3 * (1 - n), 0, 1) * 255).astype(np.uint8)
    elif name == "plasma":
        r = (np.clip(0.25 + 0.85 * n, 0, 1) * 255).astype(np.uint8)
        g = (np.clip(0.0 + 0.6 * n ** 1.5, 0, 1) * 255).astype(np.uint8)
        b = (np.clip(0.5 + 0.4 * (1 - n) - 0.6 * n ** 2, 0, 1) * 255).astype(np.uint8)
    elif name == "turbo":
        r = (np.clip(np.abs(2 * n - 0.5), 0, 1) * 255).astype(np.uint8)
        g = (np.clip(1.5 - np.abs(2 * n - 1.0) * 1.5, 0, 1) * 255).astype(np.uint8)
        b = (np.clip(np.abs(2 * (1 - n) - 0.5), 0, 1) * 255).astype(np.uint8)
    else:
        g = (n * 255).astype(np.uint8)
        return np.stack([g, g, g], axis=-1)
    return np.stack([r, g, b], axis=-1)


def apply_colormap(normalized: np.ndarray, colormap: str = "viridis") -> np.ndarray:
    """Map a [0, 1] depth array to an RGB uint8 image via matplotlib's colormap (or fallback)."""
    name = (colormap or "viridis").lower()
    if name not in ALLOWED_COLORMAPS:
        raise ValueError(f"unsupported colormap '{colormap}'. Valid: {ALLOWED_COLORMAPS}")
    n = np.clip(normalized.astype(np.float32, copy=False), 0.0, 1.0)
    if mpl_cm is not None:
        try:
            cmap = mpl_cm.get_cmap(name)
            rgba = cmap(n)
            rgb = (rgba[..., :3] * 255.0).clip(0, 255).astype(np.uint8)
            return rgb
        except Exception:
            pass
    return _fallback_colormap(name, n)


def compute_normals(depth: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Compute a surface-normals map from a depth array.

    Returns an HxWx3 uint8 image with normals encoded into the standard [0, 1]
    normal-map convention: R=(nx+1)/2, G=(ny+1)/2, B=(nz+1)/2.
    """
    d = depth.astype(np.float32, copy=False)
    if cv2 is not None:
        try:
            dzdx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3)
            dzdy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3)
        except Exception:
            dzdy, dzdx = np.gradient(d)
    else:
        dzdy, dzdx = np.gradient(d)

    nx = -dzdx * float(scale)
    ny = -dzdy * float(scale)
    nz = np.ones_like(d, dtype=np.float32)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    norm = np.where(norm == 0, 1.0, norm)
    nx /= norm
    ny /= norm
    nz /= norm
    r = ((nx + 1.0) * 0.5 * 255.0).clip(0, 255).astype(np.uint8)
    g = ((ny + 1.0) * 0.5 * 255.0).clip(0, 255).astype(np.uint8)
    b = ((nz + 1.0) * 0.5 * 255.0).clip(0, 255).astype(np.uint8)
    return np.stack([r, g, b], axis=-1)


def compute_disparity(depth: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Compute disparity = 1 / (depth + eps), normalized to [0, 255] uint8."""
    d = depth.astype(np.float32, copy=False)
    mn = float(np.min(d))
    if mn < 0:
        d = d - mn
    disp = 1.0 / (d + float(eps))
    lo, hi = np.percentile(disp, [1.0, 99.0]) if disp.size else (0.0, 1.0)
    if hi <= lo:
        hi = lo + 1.0
    disp = np.clip(disp, lo, hi)
    disp = (disp - lo) / (hi - lo)
    return (disp * 255.0).clip(0, 255).astype(np.uint8)


def render_point_cloud_preview(
    depth: np.ndarray,
    rgb: Optional[np.ndarray] = None,
    grid: int = 512,
    point_size: int = 1,
) -> np.ndarray:
    """Render a top-down (x, depth) preview of the implicit point cloud.

    For each pixel we treat (x_pixel, depth_value) as a 2D point and project it
    into a `grid x grid` raster. Color is taken from `rgb` if provided, else
    from the viridis-colored depth.
    """
    g = int(max(64, grid))
    canvas = np.zeros((g, g, 3), dtype=np.uint8)
    if depth.size == 0:
        return canvas

    h, w = depth.shape[:2]
    d = depth.astype(np.float32, copy=False)
    d_min = float(np.min(d))
    d_max = float(np.max(d))
    if d_max <= d_min:
        d_max = d_min + 1.0

    stride_y = max(1, h // g)
    stride_x = max(1, w // g)
    ys = np.arange(0, h, stride_y)
    xs = np.arange(0, w, stride_x)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    dvals = d[yy, xx]

    px = ((xx.astype(np.float32) / max(1, w - 1)) * (g - 1)).astype(np.int32)
    py = (((dvals - d_min) / (d_max - d_min)) * (g - 1)).astype(np.int32)
    py = (g - 1) - py

    if rgb is not None and rgb.ndim == 3 and rgb.shape[2] >= 3:
        cy = (yy.astype(np.float32) / max(1, h) * rgb.shape[0]).astype(np.int32)
        cx = (xx.astype(np.float32) / max(1, w) * rgb.shape[1]).astype(np.int32)
        cy = np.clip(cy, 0, rgb.shape[0] - 1)
        cx = np.clip(cx, 0, rgb.shape[1] - 1)
        colors = rgb[cy, cx, :3].astype(np.uint8)
    else:
        norm = (dvals - d_min) / (d_max - d_min)
        colors = apply_colormap(norm, "viridis")

    px = np.clip(px, 0, g - 1).ravel()
    py = np.clip(py, 0, g - 1).ravel()
    cflat = colors.reshape(-1, 3)

    ps = max(1, int(point_size))
    for i in range(px.size):
        x0 = int(px[i])
        y0 = int(py[i])
        x1 = min(g, x0 + ps)
        y1 = min(g, y0 + ps)
        canvas[y0:y1, x0:x1] = cflat[i]
    return canvas




def _depth_b64_npz(depth: np.ndarray) -> str:
    """Compress a float32 depth array as a base64 .npz payload."""
    buf = io.BytesIO()
    np.savez_compressed(buf, depth=depth.astype(np.float32, copy=False))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def run_tasks_for_image(
    image_bytes: bytes,
    *,
    pipe: Any,
    tasks: List[str],
    colormap: str,
    normalize: bool,
    output_format: str,
    quality: int,
    max_size: int,
    invert: bool,
    include_raw: bool,
    point_cloud_grid: int,
    model_name: str,
) -> Dict[str, Any]:
    """Run requested tasks on a single image and return a JSON-safe dict."""
    t0 = time.time()
    im = open_image(image_bytes)
    orig_w, orig_h = im.size
    inf_im = resize_to_max(im, max_size)
    inf_w, inf_h = inf_im.size

    raw_out = pipe(inf_im)
    depth_obj = None
    if isinstance(raw_out, dict):
        depth_obj = raw_out.get("predicted_depth")
        if depth_obj is None:
            depth_obj = raw_out.get("depth")
    elif isinstance(raw_out, list) and raw_out:
        first = raw_out[0]
        if isinstance(first, dict):
            depth_obj = first.get("predicted_depth") or first.get("depth")
        else:
            depth_obj = first
    else:
        depth_obj = raw_out

    depth = depth_to_array(depth_obj, target_size=(inf_w, inf_h))
    if (inf_w, inf_h) != (orig_w, orig_h):
        depth = resize_array(depth, (orig_w, orig_h))

    out: Dict[str, Any] = {
        "model": model_name,
        "metric": model_name in METRIC_MODELS,
        "width": int(orig_w),
        "height": int(orig_h),
        "inference_size": [int(inf_w), int(inf_h)],
        "depth_min": float(np.min(depth)),
        "depth_max": float(np.max(depth)),
        "depth_mean": float(np.mean(depth)),
        "tasks": list(tasks),
    }

    normalized = normalize_depth(depth, invert=invert) if normalize else depth

    if "depth" in tasks:
        d_norm = normalize_depth(depth, invert=invert)
        d16 = (d_norm * 65535.0).clip(0, 65535).astype(np.uint16)
        depth_pil = Image.fromarray(d16, mode="I;16")
        buf = io.BytesIO()
        depth_pil.save(buf, format="PNG")
        out["depth_png_b64"] = base64.b64encode(buf.getvalue()).decode("ascii")
        out["depth_png_mime"] = "image/png"
        if include_raw:
            out["depth_npz_b64"] = _depth_b64_npz(depth)

    if "colorized" in tasks:
        col = apply_colormap(normalized if normalize else normalize_depth(depth, invert=invert), colormap)
        body = encode_image(col, fmt=output_format, quality=quality)
        out["colorized_b64"] = base64.b64encode(body).decode("ascii")
        out["colorized_mime"] = f"image/{output_format if output_format != 'jpg' else 'jpeg'}"
        out["colormap"] = colormap

    if "normals" in tasks:
        n_rgb = compute_normals(depth, scale=1.0)
        body = encode_image(n_rgb, fmt=output_format, quality=quality)
        out["normals_b64"] = base64.b64encode(body).decode("ascii")
        out["normals_mime"] = f"image/{output_format if output_format != 'jpg' else 'jpeg'}"

    if "disparity" in tasks:
        disp = compute_disparity(depth)
        body = encode_image(disp, fmt=output_format, quality=quality)
        out["disparity_b64"] = base64.b64encode(body).decode("ascii")
        out["disparity_mime"] = f"image/{output_format if output_format != 'jpg' else 'jpeg'}"

    if "point_cloud" in tasks:
        rgb_arr = np.asarray(im, dtype=np.uint8)
        pc = render_point_cloud_preview(depth, rgb=rgb_arr, grid=point_cloud_grid)
        body = encode_image(pc, fmt=output_format, quality=quality)
        out["point_cloud_b64"] = base64.b64encode(body).decode("ascii")
        out["point_cloud_mime"] = f"image/{output_format if output_format != 'jpg' else 'jpeg'}"
        out["point_cloud_grid"] = int(point_cloud_grid)

    out["elapsed_sec"] = round(time.time() - t0, 3)
    return out




def _resolve_bool(v: Any, default: bool) -> bool:
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "y", "on")
    return default


def handler(event: Dict[str, Any]) -> Dict[str, Any]:
    inp = event.get("input") or {}

    items = collect_inputs(inp)
    if not items:
        return {
            "error": "Missing input. Provide 'image_url', 'image_urls', 'image_b64', or 'images'."
        }

    model_name = inp.get("model") or os.environ.get(
        "DEPTH_MODEL", "depth-anything/Depth-Anything-V2-Small-hf"
    )
    if model_name not in ALLOWED_MODELS:
        return {"error": f"Unknown model '{model_name}'. Valid: {ALLOWED_MODELS}"}

    tasks = inp.get("tasks") or ["depth"]
    if isinstance(tasks, str):
        tasks = [tasks]
    bad = [t for t in tasks if t not in ALLOWED_TASKS]
    if bad:
        return {
            "error": f"Unknown task(s): {bad}. Valid: {list(ALLOWED_TASKS)}"
        }

    colormap = str(inp.get("colormap", "viridis")).lower()
    if colormap not in ALLOWED_COLORMAPS:
        return {
            "error": f"Unknown colormap '{colormap}'. Valid: {list(ALLOWED_COLORMAPS)}"
        }

    output_format = str(inp.get("output_format", "png")).lower()
    if output_format not in ALLOWED_FORMATS:
        return {
            "error": f"Unknown output_format '{output_format}'. Valid: {list(ALLOWED_FORMATS)}"
        }
    if output_format == "jpeg":
        output_format = "jpg"

    normalize = _resolve_bool(inp.get("normalize"), True)
    invert = _resolve_bool(inp.get("invert"), False)
    include_raw = _resolve_bool(inp.get("include_raw"), False)
    max_size = int(inp.get("max_size", 1024) or 1024)
    quality = int(inp.get("quality", inp.get("jpeg_quality", 95)) or 95)
    point_cloud_grid = int(inp.get("point_cloud_grid", 512) or 512)
    dtype_name = inp.get("dtype")

    device = _resolve_device()
    try:
        pipe = get_pipeline(model_name, device, dtype_name=dtype_name)
    except Exception as e:
        return {"error": f"failed to load model '{model_name}': {e}"}

    results: List[Dict[str, Any]] = []
    total_t0 = time.time()
    for idx, item in enumerate(items):
        entry: Dict[str, Any] = {"index": idx, "input": {"kind": item["kind"]}}
        if item["kind"] == "url":
            entry["input"]["url"] = item.get("url")
        if "error" in item:
            entry["error"] = item["error"]
            results.append(entry)
            continue
        try:
            if item["kind"] == "url":
                image_bytes = download_bytes(item["url"])
            else:
                image_bytes = item["bytes"]
        except Exception as e:
            entry["error"] = f"fetch failed: {e}"
            results.append(entry)
            continue
        try:
            r = run_tasks_for_image(
                image_bytes,
                pipe=pipe,
                tasks=tasks,
                colormap=colormap,
                normalize=normalize,
                output_format=output_format,
                quality=quality,
                max_size=max_size,
                invert=invert,
                include_raw=include_raw,
                point_cloud_grid=point_cloud_grid,
                model_name=model_name,
            )
            entry.update(r)
        except Exception as e:
            entry["error"] = f"depth failed: {e}"
        results.append(entry)

    total = time.time() - total_t0
    cuda_available = bool(getattr(torch, "cuda", None) and torch.cuda.is_available())
    response: Dict[str, Any] = {
        "results": results,
        "model": model_name,
        "tasks": tasks,
        "colormap": colormap,
        "output_format": output_format,
        "normalize": normalize,
        "invert": invert,
        "include_raw": include_raw,
        "max_size": max_size,
        "point_cloud_grid": point_cloud_grid,
        "device": device,
        "cuda_available": cuda_available,
        "count": len(results),
        "elapsed_sec": round(total, 3),
    }
    return json_safe(response)


if runpod is not None:
    runpod.serverless.start({"handler": handler})
