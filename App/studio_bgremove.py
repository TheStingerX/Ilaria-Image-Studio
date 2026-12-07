"""ONNX background removal (RMBG-1.4, ISNet General, ISNet Anime) with session caching."""
from pathlib import Path
import sys
import threading

import numpy as np
from PIL import Image

BG_MODELS = {
    "RMBG-1.4 FP16 (Fast / General)": (
        "rmbg_1.4_fp16.onnx", 1024, (0.5, 0.5, 0.5), (1.0, 1.0, 1.0),
        "https://huggingface.co/briaai/RMBG-1.4/resolve/main/onnx/model_fp16.onnx",
        "9fdfdb41866d872e0acf4a010c35c1a8547bf0eebe0d1544406bbf1c824cb59d",
    ),
    "ISNet General (Photos / Objects)": (
        "isnet-general-use.onnx", 1024, (0.5, 0.5, 0.5), (1.0, 1.0, 1.0),
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx",
        None,
    ),
    "ISNet Anime (Anime / Illustrations)": (
        "isnet-anime.onnx", 1024, (0.485, 0.456, 0.406), (1.0, 1.0, 1.0),
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-anime.onnx",
        None,
    ),
}
DEFAULT_BG_MODEL = "RMBG-1.4 FP16 (Fast / General)"
BG_URLS = {info[0]: info[4] for info in BG_MODELS.values()}
BG_HASHES = {info[0]: info[5] for info in BG_MODELS.values() if info[5]}

_LOCK = threading.Lock()
_CACHE = (None, None)


def weight_name(name):
    return BG_MODELS[name][0]


def clear_cache():
    global _CACHE
    with _LOCK:
        _CACHE = (None, None)


def load_bg_model(name, device="CPU", threads=0):
    global _CACHE
    filename, size, mean, std, _, _ = BG_MODELS[name]
    path = Path(__file__).resolve().parent / "checkpoints" / filename
    key = (name, path.stat().st_mtime_ns, device, int(threads))
    with _LOCK:
        if _CACHE[0] == key and _CACHE[1] is not None:
            return _CACHE[1]
        _CACHE = (None, None)
    if device == "CUDA":
        try:
            import torch  # ensure bundled CUDA/cuDNN DLLs are registered for ONNX Runtime
        except ImportError:
            pass
    import onnxruntime as ort
    providers = ["CPUExecutionProvider"]
    if device == "CUDA" and "CUDAExecutionProvider" in ort.get_available_providers():
        providers.insert(0, "CUDAExecutionProvider")
    opts = ort.SessionOptions()
    if threads > 0:
        opts.intra_op_num_threads = threads
    session = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
    bundle = (session, size, mean, std)
    with _LOCK:
        _CACHE = (key, bundle)
    return bundle


def predict_mask(image, bundle, check=lambda: None):
    """Return a PIL 'L' foreground matte matching `image.size`."""
    vendor = str(Path(__file__).resolve().parent / "vendor")
    if vendor not in sys.path:
        sys.path.insert(0, vendor)
    import cv2
    session, size, mean, std = bundle
    w, h = image.size
    rgb = np.asarray(image.convert("RGB"))
    interp = cv2.INTER_AREA if (size < w or size < h) else cv2.INTER_CUBIC
    small = cv2.resize(rgb, (size, size), interpolation=interp).astype(np.float32)
    peak = float(small.max())
    if peak > 0.0:
        small *= (1.0 / 255.0)
    mean_arr = np.asarray(mean, dtype=np.float32)
    std_arr = np.asarray(std, dtype=np.float32)
    norm = (small - mean_arr) / std_arr
    inp = session.get_inputs()[0]
    dtype = np.float16 if "float16" in inp.type else np.float32
    tensor = np.ascontiguousarray(norm.transpose(2, 0, 1)[None], dtype=dtype)
    check()
    raw = session.run(None, {inp.name: tensor})[0]
    pred = np.squeeze(raw).astype(np.float32)
    if pred.ndim == 3:
        pred = pred[0]
    lo, hi = float(pred.min()), float(pred.max())
    if hi - lo > 1e-6:
        pred = (pred - lo) / (hi - lo)
    else:
        pred = np.clip(pred, 0.0, 1.0)
    check()
    if (w, h) != (pred.shape[1], pred.shape[0]):
        up_interp = cv2.INTER_CUBIC if (w > pred.shape[1] or h > pred.shape[0]) else cv2.INTER_AREA
        pred = cv2.resize(pred, (w, h), interpolation=up_interp)
    matte = (np.clip(pred, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return Image.fromarray(matte, mode="L")
