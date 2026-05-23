"""CPU-runnable test harness for the depth handler.

This file injects light-weight mocks for the heavy dependencies (torch,
transformers, cv2, matplotlib.cm) so the handler module can be imported and
exercised without GPU or large model downloads. The fake pipeline returns a
PIL grayscale image as the depth output. We test the helpers individually and
the full handler dispatch.
"""
from __future__ import annotations

import base64
import io
import os
import sys
import types

import numpy as np
from PIL import Image




def _inject_torch_mock() -> None:
    """Minimal torch shim used during handler import + pipeline construction."""
    torch_mod = types.ModuleType("torch")

    class _Cuda:
        @staticmethod
        def is_available() -> bool:
            return False

    torch_mod.cuda = _Cuda()
    torch_mod.float16 = "float16"
    torch_mod.float32 = "float32"
    torch_mod.bfloat16 = "bfloat16"

    class FakeTensor:
        def __init__(self, arr):
            self._arr = np.asarray(arr)

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    torch_mod.Tensor = FakeTensor
    sys.modules["torch"] = torch_mod


def _inject_transformers_mock() -> None:
    """Mock transformers.pipeline / AutoImageProcessor / AutoModelForDepthEstimation."""
    tx_mod = types.ModuleType("transformers")

    class _Pipeline:
        def __init__(self, model_name: str):
            self.model_name = model_name

        def __call__(self, image, **kwargs):
            if hasattr(image, "size"):
                w, h = image.size
            else:
                w, h = 64, 64
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            cy, cx = h / 2.0, w / 2.0
            dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            dist = (dist / max(1.0, dist.max()) * 255.0).astype(np.uint8)
            depth_pil = Image.fromarray(dist, mode="L")
            return {"depth": depth_pil, "predicted_depth": depth_pil}

    def fake_pipeline(**kwargs):
        return _Pipeline(kwargs.get("model", "mock-model"))

    class _AutoStub:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

    tx_mod.pipeline = fake_pipeline
    tx_mod.AutoImageProcessor = _AutoStub
    tx_mod.AutoModelForDepthEstimation = _AutoStub
    sys.modules["transformers"] = tx_mod


def _inject_cv2_mock() -> None:
    """Mock cv2 Sobel / resize. Routes through numpy."""
    cv2_mod = types.ModuleType("cv2")
    cv2_mod.CV_32F = 5
    cv2_mod.INTER_LINEAR = 1

    def fake_resize(arr, size, interpolation=1):
        tw, th = int(size[0]), int(size[1])
        if arr.size == 0:
            return arr
        h, w = arr.shape[:2]
        if (w, h) == (tw, th):
            return arr.astype(np.float32, copy=False)
        a = arr.astype(np.float32)
        mn, mx = float(a.min()), float(a.max())
        rng = mx - mn if mx > mn else 1.0
        u8 = ((a - mn) / rng * 255.0).clip(0, 255).astype(np.uint8)
        pil = Image.fromarray(u8, mode="L").resize((tw, th), Image.BILINEAR)
        out = np.asarray(pil).astype(np.float32) / 255.0 * rng + mn
        return out

    def fake_sobel(src, ddepth, dx, dy, ksize=3):
        gy, gx = np.gradient(src.astype(np.float32))
        if dx == 1 and dy == 0:
            return gx
        if dx == 0 and dy == 1:
            return gy
        return gx + gy

    cv2_mod.resize = fake_resize
    cv2_mod.Sobel = fake_sobel
    sys.modules["cv2"] = cv2_mod


def _inject_matplotlib_mock() -> None:
    """Mock matplotlib.cm with a tiny get_cmap that returns a sane viridis-ish ramp."""
    mpl_mod = types.ModuleType("matplotlib")
    cm_mod = types.ModuleType("matplotlib.cm")

    def get_cmap(name: str):
        def cmap(n):
            n = np.asarray(n, dtype=np.float32).clip(0.0, 1.0)
            r = np.clip(0.27 + 0.45 * n + 0.35 * n ** 2, 0, 1)
            g = np.clip(0.00 + 1.10 * n - 0.20 * n ** 2, 0, 1)
            b = np.clip(0.33 + 0.55 * (1 - n) - 0.30 * n, 0, 1)
            a = np.ones_like(n)
            return np.stack([r, g, b, a], axis=-1)

        return cmap

    cm_mod.get_cmap = get_cmap
    mpl_mod.cm = cm_mod
    sys.modules["matplotlib"] = mpl_mod
    sys.modules["matplotlib.cm"] = cm_mod


def _inject_runpod_mock() -> None:
    rp = types.ModuleType("runpod")

    class _Sl:
        @staticmethod
        def start(cfg):
            return None

    rp.serverless = _Sl()
    sys.modules["runpod"] = rp


_inject_torch_mock()
_inject_transformers_mock()
_inject_cv2_mock()
_inject_matplotlib_mock()
_inject_runpod_mock()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import handler




def _png_bytes(width: int = 64, height: int = 48) -> bytes:
    """Build a small RGB PNG with a horizontal gradient."""
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[..., 0] = np.tile(np.linspace(0, 255, width, dtype=np.uint8), (height, 1))
    arr[..., 1] = np.tile(np.linspace(0, 255, height, dtype=np.uint8)[:, None], (1, width))
    arr[..., 2] = 128
    pil = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return buf.getvalue()


def _b64_png() -> str:
    return base64.b64encode(_png_bytes()).decode("ascii")


def _decode_b64_image(b64: str) -> Image.Image:
    data = base64.b64decode(b64)
    return Image.open(io.BytesIO(data))




def test_colormap_helper() -> None:
    """apply_colormap should produce an HxWx3 uint8 RGB image with non-constant values."""
    depth = np.linspace(0, 1, 32, dtype=np.float32).reshape(4, 8)
    out = handler.apply_colormap(depth, "viridis")
    assert out.dtype == np.uint8, "colormap output must be uint8"
    assert out.shape == (4, 8, 3), f"unexpected colormap shape: {out.shape}"
    assert out.max() > out.min(), "colormap output must vary"
    for name in handler.ALLOWED_COLORMAPS:
        c = handler.apply_colormap(depth, name)
        assert c.shape == (4, 8, 3)
        assert c.dtype == np.uint8
    print("  [ok] colormap helper")


def test_normals_helper() -> None:
    """compute_normals should return HxWx3 uint8 and respond to depth slope."""
    h, w = 16, 24
    depth = (np.arange(h)[:, None].astype(np.float32) + np.arange(w)[None, :].astype(np.float32))
    n_rgb = handler.compute_normals(depth, scale=1.0)
    assert n_rgb.shape == (h, w, 3)
    assert n_rgb.dtype == np.uint8
    assert n_rgb[..., 2].mean() > 200, "nz channel should dominate"
    assert n_rgb[..., 0].mean() < 120, f"slope should push R below 128 (got {n_rgb[..., 0].mean()})"
    assert n_rgb[..., 1].mean() < 120, f"slope should push G below 128 (got {n_rgb[..., 1].mean()})"

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bumpy = (yy - h / 2) ** 2 + (xx - w / 2) ** 2
    n_rgb2 = handler.compute_normals(bumpy, scale=1.0)
    assert n_rgb2[..., 0].std() > 0 or n_rgb2[..., 1].std() > 0, "non-uniform depth should give varying normals"
    print("  [ok] normals helper")


def test_disparity_helper() -> None:
    """compute_disparity must invert depth and clip to uint8."""
    depth = np.array([[1.0, 2.0, 4.0], [8.0, 16.0, 32.0]], dtype=np.float32)
    disp = handler.compute_disparity(depth)
    assert disp.dtype == np.uint8
    assert disp.shape == (2, 3)
    assert disp[0, 0] > disp[1, 2], "depth=1 should produce larger disparity than depth=32"
    print("  [ok] disparity helper")


def test_input_dispatch() -> None:
    """collect_inputs should normalize url, b64, and 'images' lists."""
    items = handler.collect_inputs({"image_url": "https://example.com/a.png"})
    assert len(items) == 1 and items[0]["kind"] == "url"

    items = handler.collect_inputs({"image_urls": ["https://example.com/a.png", "https://example.com/b.png"]})
    assert len(items) == 2 and all(i["kind"] == "url" for i in items)

    items = handler.collect_inputs({"image_b64": _b64_png()})
    assert len(items) == 1 and items[0]["kind"] == "b64" and "bytes" in items[0]

    items = handler.collect_inputs({
        "images": [
            {"type": "url", "data": "https://example.com/a.png"},
            {"type": "b64", "data": _b64_png()},
        ]
    })
    assert len(items) == 2
    assert items[0]["kind"] == "url"
    assert items[1]["kind"] == "b64"

    items = handler.collect_inputs({"images": [{"type": "b64", "data": "!!notbase64!!"}]})
    assert len(items) == 1

    assert handler.collect_inputs({}) == []
    print("  [ok] input dispatch")


def test_end_to_end_depth() -> None:
    """handler({input: image_b64 + tasks=depth}) returns a depth PNG b64."""
    event = {"input": {"image_b64": _b64_png(), "tasks": ["depth"], "max_size": 64}}
    resp = handler.handler(event)
    assert "error" not in resp, f"unexpected top-level error: {resp.get('error')}"
    assert resp["count"] == 1
    r = resp["results"][0]
    assert "error" not in r, f"unexpected per-image error: {r.get('error')}"
    assert "depth_png_b64" in r
    im = _decode_b64_image(r["depth_png_b64"])
    assert im.size[0] > 0 and im.size[1] > 0
    print("  [ok] end-to-end depth task")


def test_end_to_end_colorized() -> None:
    """colorized task returns a 3-channel RGB image whose colors vary with depth."""
    event = {
        "input": {
            "image_b64": _b64_png(),
            "tasks": ["colorized"],
            "colormap": "magma",
            "max_size": 64,
            "output_format": "png",
        }
    }
    resp = handler.handler(event)
    assert "error" not in resp
    r = resp["results"][0]
    assert "colorized_b64" in r
    im = _decode_b64_image(r["colorized_b64"])
    assert im.mode == "RGB", f"colorized output must be RGB (got {im.mode})"
    arr = np.asarray(im)
    assert arr.shape[-1] == 3
    assert arr.max() - arr.min() > 10
    print("  [ok] end-to-end colorized task")


def test_end_to_end_normals() -> None:
    """normals task returns an RGB normal map."""
    event = {
        "input": {
            "image_b64": _b64_png(),
            "tasks": ["normals"],
            "max_size": 64,
        }
    }
    resp = handler.handler(event)
    r = resp["results"][0]
    assert "normals_b64" in r
    im = _decode_b64_image(r["normals_b64"])
    assert im.mode == "RGB"
    print("  [ok] end-to-end normals task")


def test_max_size_resize_is_honored() -> None:
    """When max_size is smaller than the image, inference_size should be capped."""
    arr = np.zeros((128, 256, 3), dtype=np.uint8)
    arr[..., 0] = np.tile(np.linspace(0, 255, 256, dtype=np.uint8), (128, 1))
    pil = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    event = {"input": {"image_b64": b64, "tasks": ["depth"], "max_size": 96}}
    resp = handler.handler(event)
    r = resp["results"][0]
    assert "error" not in r
    inf_w, inf_h = r["inference_size"]
    assert max(inf_w, inf_h) <= 96, f"max_size not honored: inference_size={r['inference_size']}"
    assert r["width"] == 256 and r["height"] == 128
    print("  [ok] max_size resize is honored")


def test_multi_task_in_one_call() -> None:
    """Single image, multiple tasks in one call."""
    event = {
        "input": {
            "image_b64": _b64_png(),
            "tasks": ["depth", "colorized", "normals", "disparity", "point_cloud"],
            "colormap": "turbo",
            "max_size": 64,
            "point_cloud_grid": 96,
        }
    }
    resp = handler.handler(event)
    r = resp["results"][0]
    assert "depth_png_b64" in r
    assert "colorized_b64" in r
    assert "normals_b64" in r
    assert "disparity_b64" in r
    assert "point_cloud_b64" in r
    print("  [ok] multi-task in one call")


def test_unknown_task_and_colormap_errors() -> None:
    """Unknown task and colormap should surface a clean error, not raise."""
    resp = handler.handler({"input": {"image_b64": _b64_png(), "tasks": ["bogus"]}})
    assert "error" in resp and "Unknown task" in resp["error"]

    resp = handler.handler({"input": {"image_b64": _b64_png(), "colormap": "rainbow"}})
    assert "error" in resp and "colormap" in resp["error"]
    print("  [ok] unknown task / colormap errors")


def test_missing_input_returns_error() -> None:
    resp = handler.handler({"input": {}})
    assert "error" in resp
    print("  [ok] missing input returns error")


def main() -> int:
    tests = [
        test_colormap_helper,
        test_normals_helper,
        test_disparity_helper,
        test_input_dispatch,
        test_end_to_end_depth,
        test_end_to_end_colorized,
        test_end_to_end_normals,
        test_max_size_resize_is_honored,
        test_multi_task_in_one_call,
        test_unknown_task_and_colormap_errors,
        test_missing_input_returns_error,
    ]
    for t in tests:
        print(f"running {t.__name__}")
        t()
    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
