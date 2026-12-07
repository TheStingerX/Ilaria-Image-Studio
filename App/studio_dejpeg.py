"""1x JPEG / social-media compression artifact removal using SCUNet via Spandrel."""
from pathlib import Path
import sys
import threading

import numpy as np
from PIL import Image

DEJPEG_WEIGHT = "scunet_color_real_gan.pth"
DEJPEG_URL = "https://github.com/cszn/KAIR/releases/download/v1.0/" + DEJPEG_WEIGHT

_LOCK = threading.Lock()
_CACHE = (None, None)


def clear_cache():
    global _CACHE
    with _LOCK:
        _CACHE = (None, None)


def _ensure_spandrel():
    portable = Path(__file__).resolve().parent / "hat_dependencies"
    if portable.is_dir() and str(portable) not in sys.path:
        sys.path.insert(0, str(portable))
    from spandrel import ModelLoader
    return ModelLoader


def load_dejpeg(device="CPU"):
    global _CACHE
    path = Path(__file__).resolve().parent / "checkpoints" / DEJPEG_WEIGHT
    target = "cuda" if device == "CUDA" else "cpu"
    key = (str(path), path.stat().st_mtime_ns, target)
    with _LOCK:
        if _CACHE[0] == key and _CACHE[1] is not None:
            return _CACHE[1]
        _CACHE = (None, None)
    ModelLoader = _ensure_spandrel()
    descriptor = ModelLoader().load_from_file(str(path)).eval().to(target)
    with _LOCK:
        _CACHE = (key, descriptor)
    return descriptor


def clean_jpeg(image, device="CPU", check=lambda: None, tile=256, pad=32):
    """Run tiled 1x SCUNet restoration on a PIL RGB image, preserving exact resolution."""
    import torch
    from torch.nn import functional as F
    descriptor = load_dejpeg(device)
    target = "cuda" if device == "CUDA" else "cpu"
    req = descriptor.size_requirements
    mult = max(1, int(getattr(req, "multiple_of", 1) or 1))
    min_dim = max(1, int(getattr(req, "minimum", 1) or 1))
    arr = np.asarray(image.convert("RGB"))
    h, w = arr.shape[:2]
    out = np.empty_like(arr)
    for y in range(0, h, tile):
        y1 = min(h, y + tile)
        top = max(0, y - pad)
        bottom = min(h, y1 + pad)
        for x in range(0, w, tile):
            check()
            x1 = min(w, x + tile)
            left = max(0, x - pad)
            right = min(w, x1 + pad)
            patch = np.ascontiguousarray(arr[top:bottom, left:right]).copy()
            ph, pw = patch.shape[:2]
            tensor = torch.from_numpy(patch).permute(2, 0, 1).unsqueeze(0).to(target, dtype=torch.float32).div_(255.0)
            pad_h = max(min_dim - ph, (mult - ph % mult) % mult)
            pad_w = max(min_dim - pw, (mult - pw % mult) % mult)
            if pad_h or pad_w:
                tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode="replicate")
            with torch.inference_mode():
                pred = descriptor(tensor)[:, :, :ph, :pw]
            pixels = pred[0].clamp(0.0, 1.0).mul(255.0).round().byte().permute(1, 2, 0).cpu().numpy()
            out[y:y1, x:x1] = pixels[y - top:y1 - top, x - left:x1 - left]
    return Image.fromarray(out, mode="RGB")
