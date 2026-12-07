"""Develop Bayer RAW files and optionally denoise their linear RGB data."""
from pathlib import Path
import sys
import threading

import numpy as np
from PIL import Image

_LOCK = threading.Lock()
_TREENET_CACHE = (None, None)


def clear_cache():
    global _TREENET_CACHE
    with _LOCK:
        _TREENET_CACHE = (None, None)


def _get_treenet(model_path, device):
    global _TREENET_CACHE
    key = (str(model_path), model_path.stat().st_mtime_ns, device)
    with _LOCK:
        if _TREENET_CACHE[0] == key and _TREENET_CACHE[1] is not None:
            return _TREENET_CACHE[1]
        _TREENET_CACHE = (None, None)
    if device == "CUDA":
        try:
            import torch  # ensure bundled CUDA/cuDNN DLLs are loaded for ONNX Runtime
        except ImportError:
            pass
    import onnxruntime as ort
    providers = ["CPUExecutionProvider"]
    if device == "CUDA" and "CUDAExecutionProvider" in ort.get_available_providers():
        providers.insert(0, "CUDAExecutionProvider")
    session = ort.InferenceSession(str(model_path), providers=providers)
    with _LOCK:
        _TREENET_CACHE = (key, session)
    return session

RAW_EXT = (".dng", ".nef", ".nrw", ".cr2", ".cr3", ".arw", ".orf", ".rw2", ".pef", ".raf")
WEIGHT = "ShadowWeightedL1_24_deep_500.onnx"
URL = "https://github.com/rymuelle/RawForge/releases/download/onnx_v1.0.0/" + WEIGHT


def decode(path, heavy=False, device="CPU", check=lambda: None, preview=False):
    vendor = str(Path(__file__).resolve().parent / "vendor")
    if vendor not in sys.path:
        sys.path.insert(0, vendor)
    import rawpy
    try:
        with rawpy.imread(str(path)) as raw:
            if heavy and (raw.raw_pattern is None or raw.raw_pattern.shape != (2, 2)):
                raise ValueError("TreeNetDenoiseHeavy requires a Bayer RAW image.")
            linear = raw.postprocess(output_color=rawpy.ColorSpace.Rec2020, gamma=(1, 1),
                                     no_auto_bright=True, use_camera_wb=True, output_bps=16,
                                     half_size=preview)
    except rawpy.LibRawError as exc:
        raise ValueError(f"Cannot decode RAW: {exc}") from exc
    check()
    if heavy:
        linear = denoise(linear, path, device, check)
    return to_display(linear, check)


def denoise_rendered(frame, device, check):
    rgb = np.asarray(frame.convert("RGB"))
    linear = np.empty(rgb.shape, np.uint16)
    matrix = np.float32([[0.627404,0.329283,0.043313],[0.069097,0.919540,0.011362],
                         [0.016391,0.088013,0.895595]])
    for y in range(0, len(rgb), 128):
        check()
        strip = rgb[y:y+128].astype(np.float32) / 255
        strip = np.where(strip <= 0.04045, strip/12.92, ((strip+0.055)/1.055)**2.4)
        linear[y:y+128] = ((strip @ matrix.T).clip(0,1)*65535).round().astype(np.uint16)
    return to_display(denoise(linear, None, device, check), check)


def to_display(linear, check):
    # Convert linear BT.2020 to display sRGB in strips to bound working memory.
    matrix = np.float32([[1.660491,-0.587641,-0.072850],[-0.124550,1.132900,-0.008349],
                         [-0.018151,-0.100579,1.118730]])
    display = np.empty(linear.shape, np.uint8)
    for y in range(0, len(linear), 128):
        check()
        strip = linear[y:y+128].astype(np.float32) / 65535
        rgb = (strip @ matrix.T).clip(0, 1)
        rgb = np.where(rgb <= 0.0031308, 12.92*rgb, 1.055*rgb**(1/2.4)-0.055)
        display[y:y+128] = (rgb*255).round().astype(np.uint8)
    return Image.fromarray(display)


def denoise(linear, path, device, check):
    iso = 0
    if path is not None:
        import exifread
        with path.open("rb") as stream:
            tags = exifread.process_file(stream, details=False)
        tag = tags.get("EXIF ISOSpeedRatings") or tags.get("Image ISOSpeedRatings")
        iso = float(tag.values[0]) if tag and tag.values else 0
    cond = np.array([[min(iso, 65535)/6400]], np.float16)
    model = Path(__file__).resolve().parent / "checkpoints" / WEIGHT
    session = _get_treenet(model, device)
    result = np.empty_like(linear)
    h, w = linear.shape[:2]
    # Each 192-pixel output tile sees 32 pixels of surrounding context.
    for y in range(0, h, 192):
        for x in range(0, w, 192):
            check()
            yy = np.clip(np.arange(y-32, y+224), 0, h-1)
            xx = np.clip(np.arange(x-32, x+224), 0, w-1)
            tile = linear[yy[:,None], xx].astype(np.float32) / 65535
            batch = np.ascontiguousarray(tile.transpose(2,0,1)[None], dtype=np.float16)
            out = session.run(["output"], {"input": batch, "cond": cond})[0][0]
            dh, dw = min(192,h-y), min(192,w-x)
            crop = out[:,32:32+dh,32:32+dw].transpose(1,2,0).astype(np.float32)
            result[y:y+dh,x:x+dw] = (crop.clip(0,1)*65535).round().astype(np.uint16)
    return result
